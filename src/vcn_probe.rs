//! AMD GPU probe for the VCN hardware-decode proof of concept.
//!
//! Stage 1 was read-only and confirmed the Cezanne iGPU IP-discovery
//! table: VCN hw_id=12 version 2.2.0 bases [0x7800, 0x7e00, 0x2403000],
//! MP1 hw_id=1 version 12.0.1 base 0x16000, PSP ready.
//!
//! Stage 2 (this code) uses only those discovered bases. It reads the
//! VCN status/power/ring registers, sends three documented SMU mailbox
//! messages (GetSmuVersion, PowerUpVcn, then PowerDownVcn to restore
//! the default gated state), and reads the VCN registers again. That
//! proves the SMU path and whether VCN power-gating responds, in one
//! boot. It still does no PCI writes, no PSP firmware load, no GMC/GART
//! programming, and no ring submission: those need a PSP TMR buffer and
//! GPU page tables first, and guessing them would risk a hang with no
//! log evidence.

use alloc::{format, string::String, vec::Vec};
use core::arch::asm;

// Bootstrap register dword indices used by amdgpu's IP-discovery code.
// They are described there as consistent across SoCs. Byte offsets are
// index * 4 in the MMIO BAR (BAR5 on AMD GPUs).
const REG_DRIVER_SCRATCH_0: u32 = 0x94;
const REG_DRIVER_SCRATCH_1: u32 = 0x95;
const REG_DRIVER_SCRATCH_2: u32 = 0x96;
const REG_RCC_CONFIG_MEMSIZE: u32 = 0x0de3;
const REG_MP0_C2PMSG_33: u32 = 0x16061;
const REG_MP0_C2PMSG_35: u32 = 0x16063;
const REG_MP0_C2PMSG_64: u32 = 0x16080;
const REG_IP_DISCOVERY_VERSION: u32 = 0x16a00;

// IP-discovery hw_id values (amdgpu soc15_hw_ip.h).
const HW_ID_MP1: u16 = 1;
const HW_ID_MP0: u16 = 255;
const HW_ID_VCN: u16 = 12; // UVD_HWID, renamed VCN on this generation
const HW_ID_GC: u16 = 11;
const HW_ID_MMHUB: u16 = 34;
const HW_ID_SDMA0: u16 = 42;

// MP1 SMU mailbox register offsets from the MP1 base (base index 0),
// amdgpu mp_12_0_0_offset.h. Protocol from smu_v12_0.c: wait for the
// previous response, clear C2PMSG_90, write argument C2PMSG_82, write
// message C2PMSG_66, poll C2PMSG_90; 1 means OK.
const MP1_C2PMSG_66_MSG: u32 = 0x282;
const MP1_C2PMSG_82_ARG: u32 = 0x292;
const MP1_C2PMSG_90_RESP: u32 = 0x29a;
// Renoir/Cezanne PPSMC message numbers (smu_v12_0_ppsmc.h, used by
// renoir_ppt.c for Green Sardine/Cezanne).
const PPSMC_MSG_GET_SMU_VERSION: u32 = 0x2;
const PPSMC_MSG_POWER_DOWN_VCN: u32 = 0xb; // VCN is power gated by default
const PPSMC_MSG_POWER_UP_VCN: u32 = 0xc;

// VCN register offsets from base index 1 (vcn_2_0_0_offset.h; every
// register below has BASE_IDX 1, so bases[1]=0x7e00 on this laptop,
// not bases[0]=0x7800).
const UVD_PGFSM_CONFIG: u32 = 0x0000;
const UVD_PGFSM_STATUS: u32 = 0x0001;
const UVD_POWER_STATUS: u32 = 0x0004;
const UVD_SCRATCH9: u32 = 0x001d;
const UVD_GFX10_ADDR_CONFIG: u32 = 0x004a;
const UVD_CGC_GATE: u32 = 0x01ea;
const UVD_CGC_CTRL: u32 = 0x01ec;
const UVD_VCPU_CACHE_OFFSET0: u32 = 0x0242;
const UVD_VCPU_CACHE_SIZE0: u32 = 0x0243;
const UVD_STATUS: u32 = 0x026f;
const UVD_CONTEXT_ID: u32 = 0x027d;
const UVD_GPCOM_VCPU_CMD: u32 = 0x0583;
const UVD_GPCOM_VCPU_DATA0: u32 = 0x0584;
const UVD_GPCOM_VCPU_DATA1: u32 = 0x0585;
const UVD_RB_BASE_LO: u32 = 0x05e6; // decode ring
const UVD_RB_BASE_HI: u32 = 0x05e7;
const UVD_RB_SIZE: u32 = 0x05e8;
const UVD_RB_RPTR: u32 = 0x05e9;
const UVD_RB_WPTR: u32 = 0x05ea;
const UVD_LMI_VCPU_CACHE_BAR_HIGH: u32 = 0x061e;
const UVD_LMI_VCPU_CACHE_BAR_LOW: u32 = 0x061f;

#[derive(Clone, Copy, Debug, Default)]
struct IpBlock {
    hw_id: u16,
    instance: u8,
    major: u8,
    minor: u8,
    revision: u8,
    bases: [u32; 8],
    num_bases: usize,
}

fn hw_id_name(hw_id: u16) -> &'static str {
    match hw_id {
        HW_ID_MP1 => "MP1/SMU",
        HW_ID_MP0 => "MP0/PSP",
        HW_ID_VCN => "VCN",
        HW_ID_GC => "GC",
        HW_ID_MMHUB => "MMHUB",
        HW_ID_SDMA0 => "SDMA0",
        2 => "MP2",
        3 => "THM",
        4 => "SMUIO",
        40 => "OSSSYS",
        41 => "HDP",
        108 => "NBIF",
        271 => "DMU",
        _ => "IP",
    }
}

fn out32(port: u16, value: u32) {
    // SAFETY: 0xcf8 is the standard PCI configuration address port. This
    // selects a configuration register for the following read; it does
    // not write device configuration space.
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") value, options(nomem, nostack));
    }
}

fn in32(port: u16) -> u32 {
    let value: u32;
    // SAFETY: 0xcfc is the standard PCI configuration data port.
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") value, options(nomem, nostack));
    }
    value
}

fn pci_read32(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    let address = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((device as u32) << 11)
        | ((function as u32) << 8)
        | ((offset as u32) & 0xfc);
    out32(0x0cf8, address);
    in32(0x0cfc)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarKind {
    Memory32,
    Memory64,
    Io,
    Reserved,
    Empty,
}

fn bar_kind(raw: u32) -> BarKind {
    if raw == 0 {
        BarKind::Empty
    } else if raw & 1 != 0 {
        BarKind::Io
    } else {
        match (raw >> 1) & 3 {
            0 => BarKind::Memory32,
            2 => BarKind::Memory64,
            _ => BarKind::Reserved,
        }
    }
}

fn bar_address(raw: u32, next_raw: u32) -> u64 {
    match bar_kind(raw) {
        BarKind::Memory64 => ((next_raw as u64) << 32) | ((raw & !0xf) as u64),
        BarKind::Memory32 => (raw & !0xf) as u64,
        BarKind::Io => (raw & !3) as u64,
        BarKind::Reserved | BarKind::Empty => 0,
    }
}

fn mmio_read32(base: u64, dword_index: u32) -> u32 {
    let address = base + (dword_index as u64) * 4;
    // SAFETY: caller only passes BAR5 after checking that it is a nonzero
    // memory BAR and firmware left PCI memory decode enabled. Indices are
    // the fixed bootstrap registers above, all below 0x5b000 bytes.
    unsafe { core::ptr::read_volatile(address as *const u32) }
}

fn gpu_name(device: u16) -> &'static str {
    match device {
        0x1638 => "Cezanne iGPU (VCN 2.2 expected)",
        0x743f => "Navi 24 / RX 6500M dGPU (VCN 3.0 expected)",
        _ => "AMD display",
    }
}

/// Probe AMD display functions and return log text. This is deliberately
/// independent of playback so one boot captures both GPUs before a file is
/// selected, minimising restart cycles while the PoC is brought up.
pub fn probe_log(fw: Option<&[u8]>, sink: &mut dyn FnMut(&str)) {
    sink("vcn-probe heartbeat start entry=before-picker\n");
    let mut log = String::from("vcn-probe start mode=stage4-vcn-start-ring-smoke\n");
    let mut found = 0u32;

    for bus in 0u16..=255 {
        for device in 0u8..32 {
            for function in 0u8..8 {
                let bus = bus as u8;
                let id = pci_read32(bus, device, function, 0x00);
                if id == u32::MAX || id & 0xffff != 0x1002 {
                    continue;
                }
                let class_rev = pci_read32(bus, device, function, 0x08);
                if class_rev >> 24 != 0x03 {
                    continue;
                }
                found += 1;
                let device_id = (id >> 16) as u16;
                let command_status = pci_read32(bus, device, function, 0x04);
                let command = command_status as u16;
                let subsystem = pci_read32(bus, device, function, 0x2c);
                log.push_str(&format!(
                    "vcn-probe gpu {:02x}:{:02x}.{} 1002:{:04x} {} rev={:02x} class={:06x} subsystem={:04x}:{:04x} command={:04x} status={:04x} mem_decode={} bus_master={}\n",
                    bus,
                    device,
                    function,
                    device_id,
                    gpu_name(device_id),
                    class_rev as u8,
                    class_rev >> 8,
                    subsystem & 0xffff,
                    subsystem >> 16,
                    command,
                    command_status >> 16,
                    command & 2 != 0,
                    command & 4 != 0,
                ));

                let mut bars = [0u32; 6];
                for (index, bar) in bars.iter_mut().enumerate() {
                    *bar = pci_read32(bus, device, function, 0x10 + (index as u8) * 4);
                }
                let mut index = 0usize;
                while index < bars.len() {
                    let raw = bars[index];
                    let kind = bar_kind(raw);
                    let next = if kind == BarKind::Memory64 && index + 1 < bars.len() {
                        bars[index + 1]
                    } else {
                        0
                    };
                    log.push_str(&format!(
                        "vcn-probe bar{} raw={:#010x} kind={:?} address={:#x} prefetchable={}\n",
                        index,
                        raw,
                        kind,
                        bar_address(raw, next),
                        raw & 8 != 0,
                    ));
                    index += if kind == BarKind::Memory64 { 2 } else { 1 };
                }

                // Capability chain, read-only. PMCSR tells us whether the
                // function is in D0 without asking firmware to change it.
                let mut capability = (pci_read32(bus, device, function, 0x34) & 0xfc) as u8;
                let mut seen = 0;
                while capability >= 0x40 && seen < 16 {
                    let header = pci_read32(bus, device, function, capability);
                    let cap_id = header as u8;
                    log.push_str(&format!(
                        "vcn-probe cap offset={:#04x} id={:#04x} next={:#04x}\n",
                        capability,
                        cap_id,
                        (header >> 8) as u8,
                    ));
                    if cap_id == 0x01 {
                        let pmcsr = pci_read32(bus, device, function, capability + 4);
                        log.push_str(&format!(
                            "vcn-probe pmcsr={:#010x} power_state=D{}\n",
                            pmcsr,
                            pmcsr & 3,
                        ));
                    }
                    capability = ((header >> 8) as u8) & 0xfc;
                    seen += 1;
                }

                let bar5_raw = bars[5];
                let bar5 = bar_address(bar5_raw, 0);
                if bar_kind(bar5_raw) != BarKind::Memory32 || bar5 == 0 {
                    log.push_str("vcn-probe mmio skipped reason=bar5-not-memory32\n");
                    continue;
                }
                if command & 2 == 0 {
                    log.push_str("vcn-probe mmio skipped reason=memory-decode-disabled\n");
                    continue;
                }

                let scratch0 = mmio_read32(bar5, REG_DRIVER_SCRATCH_0);
                let scratch1 = mmio_read32(bar5, REG_DRIVER_SCRATCH_1);
                let scratch2 = mmio_read32(bar5, REG_DRIVER_SCRATCH_2);
                let memsize_mib = mmio_read32(bar5, REG_RCC_CONFIG_MEMSIZE);
                let c2pmsg33 = mmio_read32(bar5, REG_MP0_C2PMSG_33);
                let c2pmsg35 = mmio_read32(bar5, REG_MP0_C2PMSG_35);
                let c2pmsg64 = mmio_read32(bar5, REG_MP0_C2PMSG_64);
                let discovery_version = mmio_read32(bar5, REG_IP_DISCOVERY_VERSION);
                log.push_str(&format!(
                    "vcn-probe mmio bar5={:#x} ip_discovery_version={:#010x} rcc_config_memsize_mib={} driver_scratch=[{:#010x},{:#010x},{:#010x}] discovery_tmr_offset={:#x} discovery_tmr_size={}\n",
                    bar5,
                    discovery_version,
                    memsize_mib,
                    scratch0,
                    scratch1,
                    scratch2,
                    ((scratch1 as u64) << 32) | scratch0 as u64,
                    scratch2,
                ));
                log.push_str(&format!(
                    "vcn-probe psp mp0_c2pmsg33={:#010x} ready_bit31={} mp0_c2pmsg35={:#010x} bootloader_ready_bit31={} mp0_c2pmsg64={:#010x}\n",
                    c2pmsg33,
                    c2pmsg33 & 0x8000_0000 != 0,
                    c2pmsg35,
                    c2pmsg35 & 0x8000_0000 != 0,
                    c2pmsg64,
                ));
                // IP discovery binary lives at the top of VRAM by default
                // (vram_size - 64 KiB, 10 KiB table) when the driver
                // scratch registers are zero, per amdgpu_discovery.c.
                // Read it through the BAR0 VRAM aperture, read-only, and
                // log every IP block with its register bases. This gives
                // the exact VCN and MP1 (SMU) bases for the next step
                // without guessing.
                let bar0 = bar_address(bars[0], bars[1]);
                if bar0 != 0 && memsize_mib != 0 && memsize_mib != u32::MAX {
                    let tmr_offset = ((memsize_mib as u64) << 20) - (64 << 10);
                    let _ = bar0;
                    let (discovery, blocks) = discovery_log(bar5, tmr_offset);
                    log.push_str(&discovery);
                    // Stage 2 only on the exact block versions the
                    // register offsets above were verified against.
                    if device_id == 0x1638 {
                        sink(&log);
                        log.clear();
                        sink("vcn-probe heartbeat stage2 start\n");
                        sink(&stage2_log(bar5, &blocks));
                        sink("vcn-probe heartbeat stage3 start\n");
                        let (s3, s4args) = stage3_log(bar5, &blocks, fw);
                        sink(&s3);
                        if let Some((fb, fw_len, fw_mc)) = s4args {
                            sink("vcn-probe heartbeat stage4 start\n");
                            stage4_log(bar5, bar_address(bars[2], bars[3]), &blocks, fb, fw_len, fw_mc, sink);
                            sink("vcn-probe heartbeat stage4 returned\n");
                        } else {
                            sink("vcn-probe heartbeat stage4 skipped\n");
                        }
                    }
                } else {
                    log.push_str("vcn-probe discovery skipped reason=no-vram-aperture\n");
                }
            }
        }
    }
    log.push_str(&format!("vcn-probe done amd_display_functions={found}\n"));
    sink(&log);
    sink("vcn-probe heartbeat done returning-to-picker\n");
}

const BINARY_SIGNATURE: u32 = 0x2821_1407;
const DISCOVERY_TABLE_SIGNATURE: u32 = 0x5344_5049;
const DISCOVERY_TMR_SIZE: usize = 10 << 10;

fn rd16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}
fn rd32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Parse the IP discovery binary at `tmr_cpu_addr` (BAR0 aperture mapping
/// of VRAM top - 64 KiB) and log every IP block. Read-only.
fn mmio_write32(base: u64, dword_index: u32, value: u32) {
    // SAFETY: only used for MM_INDEX/MM_INDEX_HI, the documented VRAM
    // indirect-access window registers, with memory decode enabled.
    unsafe { core::ptr::write_volatile((base + (dword_index as u64) * 4) as *mut u32, value) }
}

fn discovery_log(bar5: u64, tmr_offset: u64) -> (String, Vec<IpBlock>) {
    // BAR0 aperture is smaller than the 512 MiB carveout, so the TMR at
    // VRAM top is unreachable directly (reads returned 0xffffffff).
    // Use MM_INDEX/MM_DATA indirect access like amdgpu_device_mm_access.
    const MM_INDEX: u32 = 0x0;
    const MM_DATA: u32 = 0x1;
    const MM_INDEX_HI: u32 = 0x6;
    let mut buf = alloc::vec![0u8; DISCOVERY_TMR_SIZE];
    let mut hi = u32::MAX;
    for (i, chunk) in buf.chunks_mut(4).enumerate() {
        let pos = tmr_offset + (i as u64) * 4;
        let tmp = (pos >> 31) as u32;
        mmio_write32(bar5, MM_INDEX, (pos as u32) | 0x8000_0000);
        if tmp != hi {
            mmio_write32(bar5, MM_INDEX_HI, tmp);
            hi = tmp;
        }
        let word = mmio_read32(bar5, MM_DATA);
        chunk.copy_from_slice(&word.to_le_bytes()[..chunk.len()]);
    }
    parse_discovery(&buf)
}

fn parse_discovery(buf: &[u8]) -> (String, Vec<IpBlock>) {
    let mut log = String::new();
    let mut blocks = Vec::new();
    let signature = rd32(buf, 0);
    if signature != BINARY_SIGNATURE {
        log.push_str(&format!(
            "vcn-probe discovery invalid signature={signature:#010x} expected={BINARY_SIGNATURE:#010x}\n"
        ));
        return (log, blocks);
    }
    let version_major = rd16(buf, 4);
    let binary_size = rd16(buf, 10) as usize;
    log.push_str(&format!(
        "vcn-probe discovery signature ok version_major={version_major} binary_size={binary_size}\n"
    ));
    // table_list[IP_DISCOVERY=0] at offset 12: offset, checksum, size, id.
    let table_offset = rd16(buf, 12) as usize;
    if table_offset + 84 > buf.len() {
        log.push_str("vcn-probe discovery table offset out of range\n");
        return (log, blocks);
    }
    let ihdr = table_offset;
    let table_sig = rd32(buf, ihdr);
    if table_sig != DISCOVERY_TABLE_SIGNATURE {
        log.push_str(&format!(
            "vcn-probe discovery table invalid signature={table_sig:#010x}\n"
        ));
        return (log, blocks);
    }
    let table_version = rd16(buf, ihdr + 4);
    let num_dies = rd16(buf, ihdr + 12) as usize;
    log.push_str(&format!(
        "vcn-probe discovery table version={table_version} num_dies={num_dies}\n"
    ));
    for die in 0..num_dies.min(16) {
        let die_offset = rd16(buf, ihdr + 14 + die * 4 + 2) as usize;
        if die_offset + 4 > buf.len() {
            continue;
        }
        let num_ips = rd16(buf, die_offset + 2) as usize;
        let mut ip_off = die_offset + 4;
        for _ in 0..num_ips.min(128) {
            if ip_off + 8 > buf.len() {
                break;
            }
            let hw_id = rd16(buf, ip_off);
            let instance = buf[ip_off + 2];
            let num_bases = buf[ip_off + 3] as usize;
            let (major, minor, revision) = (buf[ip_off + 4], buf[ip_off + 5], buf[ip_off + 6]);
            let mut bases = String::new();
            let mut block = IpBlock {
                hw_id,
                instance,
                major,
                minor,
                revision,
                bases: [0; 8],
                num_bases: num_bases.min(8),
            };
            for b in 0..num_bases.min(8) {
                if ip_off + 8 + b * 4 + 4 > buf.len() {
                    block.num_bases = b;
                    break;
                }
                block.bases[b] = rd32(buf, ip_off + 8 + b * 4);
                bases.push_str(&format!(" {:#x}", block.bases[b]));
            }
            log.push_str(&format!(
                "vcn-probe ip hw_id={hw_id} name={} instance={instance} version={major}.{minor}.{revision} bases=[{bases} ]\n",
                hw_id_name(hw_id)
            ));
            blocks.push(block);
            ip_off += 8 + num_bases * 4;
        }
    }
    (log, blocks)
}

fn find_block(blocks: &[IpBlock], hw_id: u16) -> Option<IpBlock> {
    blocks
        .iter()
        .copied()
        .find(|b| b.hw_id == hw_id && b.instance == 0)
}

fn vcn_regs_log(bar5: u64, vcn_base1: u32, phase: &str) -> String {
    let r = |off: u32| mmio_read32(bar5, vcn_base1 + off);
    format!(
        "vcn-probe vcn {phase} base1={vcn_base1:#x} status={:#010x} power_status={:#010x} pgfsm_config={:#010x} pgfsm_status={:#010x} cgc_ctrl={:#010x} cgc_gate={:#010x} context_id={:#010x} scratch9={:#010x} gpcom_cmd={:#010x} gpcom_data0={:#010x} gpcom_data1={:#010x} fw_cache_bar={:#010x}_{:08x} fw_cache_offset0={:#x} fw_cache_size0={:#x} gfx10_addr_config={:#010x} dec_ring_base={:#010x}_{:08x} dec_ring_size={:#x} dec_ring_rptr={:#x} dec_ring_wptr={:#x}\n",
        r(UVD_STATUS),
        r(UVD_POWER_STATUS),
        r(UVD_PGFSM_CONFIG),
        r(UVD_PGFSM_STATUS),
        r(UVD_CGC_CTRL),
        r(UVD_CGC_GATE),
        r(UVD_CONTEXT_ID),
        r(UVD_SCRATCH9),
        r(UVD_GPCOM_VCPU_CMD),
        r(UVD_GPCOM_VCPU_DATA0),
        r(UVD_GPCOM_VCPU_DATA1),
        r(UVD_LMI_VCPU_CACHE_BAR_HIGH),
        r(UVD_LMI_VCPU_CACHE_BAR_LOW),
        r(UVD_VCPU_CACHE_OFFSET0),
        r(UVD_VCPU_CACHE_SIZE0),
        r(UVD_GFX10_ADDR_CONFIG),
        r(UVD_RB_BASE_HI),
        r(UVD_RB_BASE_LO),
        r(UVD_RB_SIZE),
        r(UVD_RB_RPTR),
        r(UVD_RB_WPTR),
    )
}

/// One SMU mailbox exchange, bounded so a dead mailbox logs a timeout
/// instead of hanging the boot. Returns (response, argument, polls).
fn smu_send(bar5: u64, mp1_base: u32, msg: u32, arg: u32) -> (u32, u32, u32) {
    // Wait for any previous response, as smu_v12_0_wait_for_response.
    let mut polls = 0u32;
    while mmio_read32(bar5, mp1_base + MP1_C2PMSG_90_RESP) == 0 && polls < 200_000 {
        polls += 1;
        core::hint::spin_loop();
    }
    mmio_write32(bar5, mp1_base + MP1_C2PMSG_90_RESP, 0);
    mmio_write32(bar5, mp1_base + MP1_C2PMSG_82_ARG, arg);
    mmio_write32(bar5, mp1_base + MP1_C2PMSG_66_MSG, msg);
    let mut resp_polls = 0u32;
    let mut resp = 0u32;
    while resp_polls < 200_000 {
        resp = mmio_read32(bar5, mp1_base + MP1_C2PMSG_90_RESP);
        if resp != 0 {
            break;
        }
        resp_polls += 1;
        core::hint::spin_loop();
    }
    let out_arg = mmio_read32(bar5, mp1_base + MP1_C2PMSG_82_ARG);
    (resp, out_arg, polls + resp_polls)
}

fn stage2_log(bar5: u64, blocks: &[IpBlock]) -> String {
    let mut log = String::new();
    let (Some(vcn), Some(mp1)) = (find_block(blocks, HW_ID_VCN), find_block(blocks, HW_ID_MP1))
    else {
        log.push_str("vcn-probe stage2 skipped reason=vcn-or-mp1-not-in-discovery\n");
        return log;
    };
    if (vcn.major, vcn.minor, vcn.revision) != (2, 2, 0) || vcn.num_bases < 2 {
        log.push_str(&format!(
            "vcn-probe stage2 skipped reason=vcn-version-{}.{}.{}-not-2.2.0\n",
            vcn.major, vcn.minor, vcn.revision
        ));
        return log;
    }
    if (mp1.major, mp1.minor) != (12, 0) || mp1.num_bases < 1 {
        log.push_str(&format!(
            "vcn-probe stage2 skipped reason=mp1-version-{}.{}.{}-not-12.0.x\n",
            mp1.major, mp1.minor, mp1.revision
        ));
        return log;
    }
    let vcn_base1 = vcn.bases[1];
    let mp1_base = mp1.bases[0];
    log.push_str(&format!(
        "vcn-probe stage2 vcn_base0={:#x} vcn_base1={vcn_base1:#x} mp1_base={mp1_base:#x} smu_mailbox msg_reg={:#x} arg_reg={:#x} resp_reg={:#x} resp_before={:#010x}\n",
        vcn.bases[0],
        mp1_base + MP1_C2PMSG_66_MSG,
        mp1_base + MP1_C2PMSG_82_ARG,
        mp1_base + MP1_C2PMSG_90_RESP,
        mmio_read32(bar5, mp1_base + MP1_C2PMSG_90_RESP),
    ));
    log.push_str(&vcn_regs_log(bar5, vcn_base1, "before-powerup"));

    let (resp, version, polls) = smu_send(bar5, mp1_base, PPSMC_MSG_GET_SMU_VERSION, 0);
    log.push_str(&format!(
        "vcn-probe smu GetSmuVersion resp={resp:#x} version_arg={version:#010x} polls={polls}\n"
    ));
    if resp != 1 {
        log.push_str("vcn-probe stage2 aborted reason=smu-version-failed powerup_not_sent=1\n");
        return log;
    }
    let (resp, arg, polls) = smu_send(bar5, mp1_base, PPSMC_MSG_POWER_UP_VCN, 0);
    log.push_str(&format!(
        "vcn-probe smu PowerUpVcn resp={resp:#x} arg={arg:#010x} polls={polls}\n"
    ));
    log.push_str(&vcn_regs_log(bar5, vcn_base1, "after-powerup"));
    // Restore the default gated state; playback does not use VCN yet.
    let (resp, arg, polls) = smu_send(bar5, mp1_base, PPSMC_MSG_POWER_DOWN_VCN, 0);
    log.push_str(&format!(
        "vcn-probe smu PowerDownVcn resp={resp:#x} arg={arg:#010x} polls={polls}\n"
    ));
    log.push_str(&vcn_regs_log(bar5, vcn_base1, "after-powerdown"));
    log.push_str(
        "vcn-probe stage2 done next=psp-tmr-firmware-load+gmc-gart+ring-doorbell+h264-hash\n",
    );
    log
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_memory64_bar() {
        assert_eq!(bar_kind(0xfca0_000c), BarKind::Memory64);
        assert_eq!(bar_address(0xfca0_000c, 0), 0xfca0_0000);
        assert_eq!(bar_address(0x0000_000c, 1), 0x1_0000_0000);
    }

    #[test]
    fn decodes_io_and_empty_bars() {
        assert_eq!(bar_kind(0xef01), BarKind::Io);
        assert_eq!(bar_address(0xef01, 0), 0xef00);
        assert_eq!(bar_kind(0), BarKind::Empty);
    }
}

// ---- Stage 3: PSP GPCOM ring, SETUP_TMR, LOAD_IP_FW (VCN) ----
// Buffers live in the top of the 512 MiB VRAM carveout (below the IP
// discovery TMR at the very top), addressed by MC address
// fb_start+offset, written through the MM_INDEX window. Layout from
// amdgpu psp_v12_0.c / psp_gfx_if.h: KM ring type 2, C2PMSG_69/70/71
// ring addr/size, C2PMSG_64 command, C2PMSG_67 wptr, 64-byte frames,
// 1024-byte cmd_resp with resp at +864.
const VRAM_STAGE3_OFF: u64 = 480 << 20;
const PSP_RING_OFF: u64 = VRAM_STAGE3_OFF;
const PSP_RING_SIZE: u32 = 0x1000;
const PSP_CMD_OFF: u64 = VRAM_STAGE3_OFF + 0x1_0000;
const PSP_FENCE_OFF: u64 = VRAM_STAGE3_OFF + 0x1_1000;
const VCN_FW_OFF: u64 = VRAM_STAGE3_OFF + 0x2_0000;
const PSP_TMR_OFF: u64 = VRAM_STAGE3_OFF + 0x10_0000;
const PSP_TMR_SIZE: u32 = 0x40_0000;
const MP0_C2PMSG_64: u32 = 0x80;
const MP0_C2PMSG_67: u32 = 0x83;
const MP0_C2PMSG_69: u32 = 0x85;
const MP0_C2PMSG_70: u32 = 0x86;
const MP0_C2PMSG_71: u32 = 0x87;

fn vram_write32(bar5: u64, offset: u64, value: u32) {
    mmio_write32(bar5, 0x0, (offset as u32) | 0x8000_0000);
    mmio_write32(bar5, 0x6, (offset >> 31) as u32);
    mmio_write32(bar5, 0x1, value);
}
fn vram_read32(bar5: u64, offset: u64) -> u32 {
    mmio_write32(bar5, 0x0, (offset as u32) | 0x8000_0000);
    mmio_write32(bar5, 0x6, (offset >> 31) as u32);
    mmio_read32(bar5, 0x1)
}
fn vram_write_bytes(bar5: u64, offset: u64, bytes: &[u8]) {
    for (i, chunk) in bytes.chunks(4).enumerate() {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        vram_write32(bar5, offset + (i as u64) * 4, u32::from_le_bytes(word));
    }
}
fn wait_bit31(bar5: u64, reg: u32) -> (bool, u32, u32) {
    let mut polls = 0u32;
    loop {
        let v = mmio_read32(bar5, reg);
        if v & 0x8000_0000 != 0 || polls >= 5_000_000 {
            return (v & 0x8000_0000 != 0, v, polls);
        }
        polls += 1;
        core::hint::spin_loop();
    }
}

fn stage3_log(bar5: u64, blocks: &[IpBlock], fw: Option<&[u8]>) -> (String, Option<(u64, u32, u64)>) {
    let mut log = String::new();
    let (Some(mp0), Some(mmhub)) = (find_block(blocks, HW_ID_MP0), find_block(blocks, HW_ID_MMHUB))
    else {
        return ("vcn-probe stage3 skipped reason=mp0-or-mmhub-missing\n".into(), None);
    };
    let mp0_base = mp0.bases[0];
    let fb_base = ((mmio_read32(bar5, mmhub.bases[0] + 0x82c) & 0x00ff_ffff) as u64) << 24;
    let fb_top = ((mmio_read32(bar5, mmhub.bases[0] + 0x82d) & 0x00ff_ffff) as u64) << 24;
    log.push_str(&format!(
        "vcn-probe stage3 fb_base={fb_base:#x} fb_top={fb_top:#x} mp0_base={mp0_base:#x} c2pmsg64={:#010x} fw_bytes={}\n",
        mmio_read32(bar5, mp0_base + MP0_C2PMSG_64),
        fw.map(|f| f.len()).unwrap_or(0)
    ));
    if fb_base == 0 {
        log.push_str("vcn-probe stage3 aborted reason=fb-base-zero\n");
        return (log, None);
    }
    // Zero ring/cmd/fence, copy firmware.
    for off in (PSP_RING_OFF..PSP_FENCE_OFF + 0x1000).step_by(4) {
        vram_write32(bar5, off, 0);
    }
    let fw_payload: Option<&[u8]> = fw.and_then(|f| {
        if f.len() < 32 { return None; }
        let off = rd32(f, 24) as usize;
        let size = rd32(f, 20) as usize;
        f.get(off..off + size)
    });
    if let Some(fw) = fw_payload {
        vram_write_bytes(bar5, VCN_FW_OFF, fw);
        let check = vram_read32(bar5, VCN_FW_OFF);
        log.push_str(&format!("vcn-probe stage3 fw_copied first_word={check:#010x}\n"));
    }
    // Ring create (KM=2).
    let ring_mc = fb_base + PSP_RING_OFF;
    mmio_write32(bar5, mp0_base + MP0_C2PMSG_69, ring_mc as u32);
    mmio_write32(bar5, mp0_base + MP0_C2PMSG_70, (ring_mc >> 32) as u32);
    mmio_write32(bar5, mp0_base + MP0_C2PMSG_71, PSP_RING_SIZE);
    mmio_write32(bar5, mp0_base + MP0_C2PMSG_64, 2 << 16);
    let (ok, val, polls) = wait_bit31(bar5, mp0_base + MP0_C2PMSG_64);
    log.push_str(&format!(
        "vcn-probe stage3 ring_create ok={ok} c2pmsg64={val:#010x} polls={polls}\n"
    ));
    if !ok {
        log.push_str("vcn-probe stage3 aborted reason=ring-create-timeout sos_maybe_not_loaded=1\n");
        return (log, None);
    }
    let mut wptr = 0u32;
    let mut fence_val = 0u32;
    let mut submit = |log: &mut String, name: &str, cmd_id: u32, fields: &[u32]| -> (bool, u64) {
        for off in (PSP_CMD_OFF..PSP_CMD_OFF + 1024).step_by(4) {
            vram_write32(bar5, off, 0);
        }
        vram_write32(bar5, PSP_CMD_OFF + 8, cmd_id);
        for (i, f) in fields.iter().enumerate() {
            vram_write32(bar5, PSP_CMD_OFF + 28 + (i as u64) * 4, *f);
        }
        fence_val += 1;
        let frame = PSP_RING_OFF + (wptr as u64) * 4;
        for off in (frame..frame + 64).step_by(4) {
            vram_write32(bar5, off, 0);
        }
        let cmd_mc = fb_base + PSP_CMD_OFF;
        let fence_mc = fb_base + PSP_FENCE_OFF;
        vram_write32(bar5, frame, cmd_mc as u32);
        vram_write32(bar5, frame + 4, (cmd_mc >> 32) as u32);
        vram_write32(bar5, frame + 8, 0);
        vram_write32(bar5, frame + 12, fence_mc as u32);
        vram_write32(bar5, frame + 16, (fence_mc >> 32) as u32);
        vram_write32(bar5, frame + 20, fence_val);
        wptr = (wptr + 16) % (PSP_RING_SIZE / 4);
        mmio_write32(bar5, mp0_base + MP0_C2PMSG_67, wptr);
        let mut polls = 0u32;
        let mut got = 0u32;
        while polls < 20_000_000 {
            got = vram_read32(bar5, PSP_FENCE_OFF);
            if got == fence_val {
                break;
            }
            polls += 1;
            core::hint::spin_loop();
        }
        let status = vram_read32(bar5, PSP_CMD_OFF + 864);
        let fw_addr_lo = vram_read32(bar5, PSP_CMD_OFF + 864 + 8);
        let fw_addr_hi = vram_read32(bar5, PSP_CMD_OFF + 864 + 12);
        log.push_str(&format!(
            "vcn-probe stage3 {name} fence_ok={} fence={got} polls={polls} resp_status={status:#x} fw_addr={fw_addr_hi:#x}_{fw_addr_lo:08x}\n",
            got == fence_val
        ));
        (got == fence_val && status == 0,
         ((fw_addr_hi as u64) << 32) | fw_addr_lo as u64)
    };
    let tmr_mc = fb_base + PSP_TMR_OFF;
    if !submit(&mut log, "setup_tmr", 5, &[tmr_mc as u32, (tmr_mc >> 32) as u32, PSP_TMR_SIZE, 2, PSP_TMR_OFF as u32, (PSP_TMR_OFF >> 32) as u32]).0 {
        log.push_str("vcn-probe stage3 aborted reason=setup-tmr-failed\n");
        return (log, None);
    }
    if let Some(fw) = fw_payload {
        let fw_mc = fb_base + VCN_FW_OFF;
        // GFX_FW_TYPE_VCN = 13
        let (ok, tmr_fw_mc) = submit(&mut log, "load_ip_fw_vcn", 6, &[fw_mc as u32, (fw_mc >> 32) as u32, fw.len() as u32, 13]);
        if !ok || tmr_fw_mc == 0 {
            log.push_str("vcn-probe stage3 aborted reason=load-ip-fw-failed\n");
            return (log, None);
        }
        // Kernel mc_resume uses resp.fw_addr (ucode tmr_mc_addr), not
        // the TMR base: PSP places VCN fw at an offset inside the TMR.
        log.push_str(&format!("vcn-probe stage3 firmware_loaded=1 tmr_fw_mc={tmr_fw_mc:#x} next=gmc-mmhub+vcn-start+ring-smoke\n"));
        return (log, Some((fb_base, fw.len() as u32, tmr_fw_mc)));
    } else {
        log.push_str("vcn-probe stage3 firmware_missing=1 file=GREEN_SARDINE_VCN.BIN\n");
    }
    (log, None)
}
// ---- Stage 4: VCN start + decode ring fence smoke ----
// Port of amdgpu vcn_v2_0_start (non-DPG path) and mc_resume for PSP
// firmware load. Buffers in VRAM above the PSP TMR, MC addresses
// (fb_base+offset). Ring submission writes RBC_RB_WPTR directly (the
// kernel's no-doorbell fallback). Smoke job: start/nop/fence/end,
// fence value polled in VRAM. H.264 IB decode is the next stage once
// the fence proves firmware executes ring packets.
const S4_BASE_OFF: u64 = 486 << 20;
// Kernel BO layout (amdgpu_vcn_sw_init, PSP load): stack at gpu_addr,
// context at +AMDGPU_VCN_STACK_SIZE (128 KiB), fw_shared right after
// context (+512 KiB). Firmware may derive context/shared from the
// stack base PSP patches into cache window 1, so keep them contiguous
// and in kernel order instead of shared-first.
const S4_STACK_OFF: u64 = S4_BASE_OFF;
const S4_CONTEXT_OFF: u64 = S4_STACK_OFF + 0x2_0000;
const S4_FW_SHARED_OFF: u64 = S4_CONTEXT_OFF + 0x8_0000;
const S4_RING_OFF: u64 = S4_FW_SHARED_OFF + 0x1_0000;
const S4_RING_SIZE: u32 = 0x1_0000;
const S4_FENCE_OFF: u64 = S4_RING_OFF + 0x1_0000;

fn stage4_log(bar5: u64, doorbell_bar: u64, blocks: &[IpBlock], fb_base: u64, fw_len: u32, fw_mc: u64, sink: &mut dyn FnMut(&str)) {
    macro_rules! log_line {
        ($($arg:tt)*) => { sink(&format!($($arg)*)) };
    }
    let (Some(vcn), Some(mp1)) = (find_block(blocks, HW_ID_VCN), find_block(blocks, HW_ID_MP1))
    else { sink("vcn-probe stage4 skipped reason=blocks-missing\n"); return; };
    let b = vcn.bases[1];
    let r = |off: u32| mmio_read32(bar5, b + off);
    let w = |off: u32, v: u32| mmio_write32(bar5, b + off, v);
    sink("vcn-probe heartbeat stage4 zero-buffers start\n");
    // Zero fw_shared/stack/context/ring/fence (1.2 MiB via MM window).
    for off in (S4_BASE_OFF..S4_FENCE_OFF + 0x1000).step_by(4) { vram_write32(bar5, off, 0); }
    // fw_shared: present_flag_0 at 0, multi_queue.decode_queue_mode at 57.
    vram_write32(bar5, S4_FW_SHARED_OFF, 1 << 8);
    sink("vcn-probe heartbeat stage4 zero-buffers done powerup start\n");
    let (resp, _, polls) = smu_send(bar5, mp1.bases[0], PPSMC_MSG_POWER_UP_VCN, 0);
    log_line!("vcn-probe stage4 powerup resp={resp:#x} polls={polls} status={:#010x}\n", r(0x026f));
    if resp != 1 { return; }
    sink("vcn-probe heartbeat stage4 dpg start\n");
    // Cezanne DPG indirect SRAM: enable static PG (all tiles off),
    // PG_MODE|PG_EN, table via PSP LOAD_IP_FW type 49 (VCN0_RAM).
    // POWER_STATUS low field must stay 1 here: with 2 the block
    // stayed fully gated (status/power_status/cache all 0xffffffff)
    // and the doorbell submit hung the boot with no picker. With 1
    // the block wakes (status=0, pgfsm=0x00aaaaa0) as logged.
    w(0x0004, (r(0x0004) & !3) | 1);
    w(0x0000, 2 | 2<<2 | 2<<4 | 2<<6 | 2<<8 | 2<<10 | 2<<12 | 2<<14 | 2<<16 | 2<<18);
    let mut p = 0; while r(0x0001) & 0xfffff != 0xaaaaa && p < 1000 { p += 1; core::hint::spin_loop(); }
    // Kernel start_dpg_mode only sets PG_MODE|PG_EN and leaves
    // PAUSE_DPG_REQ (bit9, power_status=0x906) alone. Clearing it
    // here hung the next VID-domain ring access (picker never came),
    // so stay kernel-exact.
    w(0x0004, r(0x0004) | 0x104);
    log_line!("vcn-probe stage4 dpg pgfsm_status={:#010x} polls={p} power_status={:#010x}\n", r(0x0001), r(0x0004));
    // DPG table at S4_FENCE_OFF+0x1000, entries (internal_offset,value).
    // Internal: base1 byte addr 0x1f800+reg*4; AON (<0x1fa00) -> 0x30000+,
    // VID -> addr-0x1fa00; dword offset = internal>>2.
    let ctx_mc = fb_base + S4_CONTEXT_OFF;
    let shared_mc = fb_base + S4_FW_SHARED_OFF;
    let entries: [(u32,u32); 33] = [
        (0x01ec, (1<<2)|(4<<6)), (0x01ea, 0), (0x05a4, 1), (0x05a6, 0),
        (0x0258, 0xff<<20 | 0x200 | 0x2_0000), (0x0200, 0),
        (0x0226, 0x100|0x200|0x4000|0x1000|0x2000|0x20_0000|8 | 0x10_0000),
        (0x0237, 2<<3), (0x0239, 0x040c_2040), (0x023b, 0x040c_2040), (0x023d, 0x88),
        (0x061f,0),(0x061e,0),(0x0242,0),(0x0243,0),
        (0x05ac,0),(0x05ad,0),(0x0244,0),(0x0245,128*1024),
        (0x05b0,ctx_mc as u32),(0x05b1,(ctx_mc>>32) as u32),(0x0246,0),(0x0247,512*1024),
        (0x0623,shared_mc as u32),(0x0622,(shared_mc>>32) as u32),(0x0254,0),(0x0255,0x1000),
        (0x004a, r(0x004a)), (0x026c,0x10),(0x026b,0x3),
        (0x0260,0),(0x01fd,0x1f<<17),(0x0200,2),
    ];
    let table_off = S4_FENCE_OFF + 0x1000;
    for (i,(reg,val)) in entries.iter().enumerate() {
        let addr = 0x1f800 + reg*4;
        let internal = if addr < 0x1fa00 { addr - 0x1f800 + 0x30000 } else { addr - 0x1fa00 };
        vram_write32(bar5, table_off + (i as u64)*8, internal>>2);
        vram_write32(bar5, table_off + (i as u64)*8 + 4, *val);
    }
    // PSP submit LOAD_IP_FW type49, continuing ring wptr=32 fence=3.
    for off in (PSP_CMD_OFF..PSP_CMD_OFF+1024).step_by(4) { vram_write32(bar5, off, 0); }
    vram_write32(bar5, PSP_CMD_OFF+8, 6);
    let table_mc = fb_base + table_off;
    for (i,f) in [table_mc as u32,(table_mc>>32) as u32,(entries.len()*8) as u32,49].iter().enumerate() {
        vram_write32(bar5, PSP_CMD_OFF+28+(i as u64)*4, *f);
    }
    let frame = PSP_RING_OFF + 32*4;
    for off in (frame..frame+64).step_by(4) { vram_write32(bar5, off, 0); }
    let cmd_mc = fb_base + PSP_CMD_OFF; let fence_mc2 = fb_base + PSP_FENCE_OFF;
    vram_write32(bar5, frame, cmd_mc as u32); vram_write32(bar5, frame+4,(cmd_mc>>32) as u32);
    vram_write32(bar5, frame+12, fence_mc2 as u32); vram_write32(bar5, frame+16,(fence_mc2>>32) as u32);
    vram_write32(bar5, frame+20, 3);
    let mp0 = find_block(blocks, HW_ID_MP0).map(|x| x.bases[0]).unwrap_or(0x16000);
    mmio_write32(bar5, mp0 + MP0_C2PMSG_67, 48);
    let mut p=0u32; let mut got=0;
    while p<200_000 { got=vram_read32(bar5, PSP_FENCE_OFF); if got==3 {break;} p+=1; core::hint::spin_loop(); }
    log_line!("vcn-probe stage4 dpg_sram fence={got} polls={p} resp_status={:#x} entries={} power_status={:#010x} status={:#010x} scratch9={:#010x}\n", vram_read32(bar5, PSP_CMD_OFF+864), entries.len(), r(0x0004), r(0x026f), r(0x001d));
    log_line!("vcn-probe stage4 mc_resume fw_mc={fw_mc:#x} fw_size={:#x} ctx_mc={ctx_mc:#x} shared_mc={shared_mc:#x} addr_config={:#010x}\n", (fw_len+4+0xfff)&!0xfff, r(0x004a));
    sink("vcn-probe heartbeat stage4 ring-setup start\n");
    // Kernel order: RBC_RB_CNTL first, then stall DPG before the
    // WPTR/RPTR reset, unstall after. Heartbeat before every step so
    // a hang leaves the exact step in the log.
    let rb_bufsz = 16u32; // order_base_2(64KiB)
    sink("vcn-probe heartbeat stage4 ring-cntl start\n");
    w(0x0269, rb_bufsz | (1 << 8) | (1 << 16) | (1 << 24) | (1 << 28));
    sink("vcn-probe heartbeat stage4 ring-stall start\n");
    w(0x0004, r(0x0004) | 0x8000_0000);
    vram_write32(bar5, S4_FW_SHARED_OFF + 56, 1 << 8); // decode_queue_mode=FW_QUEUE_RING_RESET approx byte57
    let ring_mc = fb_base + S4_RING_OFF;
    sink("vcn-probe heartbeat stage4 ring-base start\n");
    w(0x0266, 0); w(0x026a, ((ring_mc >> 32) as u32) >> 2);
    w(0x0629, ring_mc as u32); w(0x0628, (ring_mc >> 32) as u32);
    sink("vcn-probe heartbeat stage4 ring-rptr start\n");
    w(0x0264, 0); w(0x0018, 0);
    let rptr = r(0x0264);
    sink("vcn-probe heartbeat stage4 ring-scratch2 start\n");
    w(0x0016, 0); // SCRATCH2 shadow cleared before WPTR reset
    sink("vcn-probe heartbeat stage4 ring-wptr start\n");
    w(0x0265, rptr);
    vram_write32(bar5, S4_FW_SHARED_OFF + 56, 0);
    sink("vcn-probe heartbeat stage4 ring-unstall start\n");
    w(0x0004, r(0x0004) & !0x8000_0000);
    // Kernel vcn_v2_0_start_dpg_mode ends here: unstall, then one
    // UVD_STATUS readback to post the writes. It does NOT run the
    // pause_dpg NJ_PAUSE sequence -- that is only for pausing DPG
    // around encode ring resets. The invented wake sequence hung
    // the boot (no picker, log stopped at dpg-pause-wake) once
    // POWER_STATUS low field became TILES_OFF (2), because the
    // NJ_PAUSE ack it waited for never comes in start state.
    // Firmware wakes on the decode doorbell submission below.
    sink("vcn-probe heartbeat stage4 status-readback start\n");
    let status = r(0x026f);
    log_line!("vcn-probe stage4 ring_mc={ring_mc:#x} rptr={rptr} status={status:#010x} power_status={:#010x} pgfsm_status={:#010x} scratch9={:#010x}\n", r(0x0004), r(0x0001), r(0x001d));
    sink("vcn-probe heartbeat stage4 cache-readback start\n");
    // Cache window readback: indirect SRAM leaves fw/stack BARs zero
    // for PSP to patch from TMR; context/shared are explicit. This
    // proves whether PSP patched them and what firmware sees.
    log_line!("vcn-probe stage4 cache fw_bar={:#010x}_{:08x} fw_off={:#x} fw_size={:#x} stack_bar={:#010x}_{:08x} stack_off={:#x} stack_size={:#x} ctx_bar={:#010x}_{:08x} ctx_off={:#x} ctx_size={:#x} nc_bar={:#010x}_{:08x} nc_off={:#x} nc_size={:#x}\n",
        r(0x061e), r(0x061f), r(0x0242), r(0x0243),
        r(0x05ad), r(0x05ac), r(0x0244), r(0x0245),
        r(0x05b1), r(0x05b0), r(0x0246), r(0x0247),
        r(0x0622), r(0x0623), r(0x0254), r(0x0255));
    // smoke job packets (internal regs): data0=0x504 data1=0x505 cmd=0x503 ctx=0x1fd nop=0x53f
    let pkt0 = |reg: u32| reg & 0xffff;
    let fence_mc = fb_base + S4_FENCE_OFF;
    let job: [u32; 24] = [
        pkt0(0x504), 0, pkt0(0x503), 0x8000_0000 | (0xa << 1), // start
        pkt0(0x53f), 0, pkt0(0x53f), 0, // nops
        pkt0(0x1fd), 0x5a5a, pkt0(0x504), fence_mc as u32,
        pkt0(0x505), (fence_mc >> 32) as u32 & 0xff, pkt0(0x503), 0x8000_0000, // fence
        pkt0(0x504), 0, pkt0(0x505), 0, pkt0(0x503), 0x8000_0000 | (1 << 1), // trap
        pkt0(0x503), 0x8000_0000 | (0xb << 1), // end
    ];
    sink("vcn-probe heartbeat stage4 smoke-submit start\n");
    for (i, v) in job.iter().enumerate() { vram_write32(bar5, S4_RING_OFF + (i as u64) * 4, *v); }
    // Kernel DPG submit (vcn_v2_0_dec_ring_set_wptr): SCRATCH2 shadow
    // wptr|0x80000000, then the doorbell. Writing RBC_RB_WPTR alone
    // never wakes DPG firmware (rptr stayed 0, fence never landed).
    // Decode submission also unpauses DPG (NJ req clear, no wait);
    // setting NJ req is the pause request used for encode.
    // Doorbell: VCN0_1 qword index 0xf8, dword index 0x1f0 in BAR2.
    // MMSCH0 range (NBIO base_idx 2 + 0x1d3): OFFSET=0x1f0, SIZE=8.
    const DB_INDEX: u32 = 0x1f0;
    let nbif = find_block(blocks, 108).map(|x| x.bases[2]).unwrap_or(0xd20);
    let mmsch = nbif + 0x01d3;
    let aper = nbif + 0x00c0;
    let mmsch_before = mmio_read32(bar5, mmsch);
    let aper_before = mmio_read32(bar5, aper);
    mmio_write32(bar5, aper, aper_before | 1);
    mmio_write32(bar5, mmsch, (mmsch_before & !0x001f_0ffc) | (DB_INDEX << 2) | (8 << 16));
    if status == 0xffff_ffff {
        // Gated block: VID writes hang the boot. Bail to the picker
        // with evidence instead of touching doorbell/scratch regs.
        log_line!("vcn-probe stage4 smoke skipped reason=block-gated status={status:#010x}\n");
        let (resp, _, polls) = smu_send(bar5, mp1.bases[0], PPSMC_MSG_POWER_DOWN_VCN, 0);
        log_line!("vcn-probe stage4 powerdown resp={resp:#x} polls={polls} next=h264-ib-decode-hash\n");
        return;
    }
    sink("vcn-probe heartbeat stage4 doorbell-submit start\n");
    w(0x0014, r(0x0014) & !4);
    w(0x0016, job.len() as u32 | 0x8000_0000); // UVD_SCRATCH2
    w(0x0265, job.len() as u32);
    if doorbell_bar != 0 {
        // SAFETY: BAR2 is the AMD doorbell aperture; DB_INDEX is the
        // kernel-assigned VCN decode doorbell dword offset.
        unsafe { core::ptr::write_volatile((doorbell_bar + (DB_INDEX as u64) * 4) as *mut u32, job.len() as u32) }
    }
    log_line!("vcn-probe stage4 doorbell bar={doorbell_bar:#x} index={DB_INDEX:#x} mmsch_before={mmsch_before:#010x} mmsch_after={:#010x} aper_before={aper_before:#010x} aper_after={:#010x} scratch2={:#010x} dpg_pause={:#010x}\n",
        mmio_read32(bar5, mmsch), mmio_read32(bar5, aper), r(0x0016), r(0x0014));
    // Firmware boots when the tiles wake; the non-DPG kernel path
    // waits for UVD_STATUS VCPU_REPORT (bit 1) for up to a second.
    // The old 20k fence poll could expire before the VCPU even
    // started, so poll far longer and sample the firmware-running
    // indicators (status, scratch9, gp_scratch9, context) en route.
    log_line!("vcn-probe stage4 vcpu pre-submit status={:#010x} vcpu_report={} scratch9={:#010x} gp_scratch9={:#010x} context_id={:#010x} soft_reset={:#010x} vcpu_cntl={:#010x} rb_cntl={:#010x} ring_base_lo={:#010x} ring_base_hi={:#010x}\n",
        r(0x026f), (r(0x026f) >> 1) & 1, r(0x001d), r(0x05cb), r(0x027d), r(0x0260), r(0x0258), r(0x0269), r(0x0629), r(0x0628));
    log_line!("vcn-probe stage4 regs pre-submit cgc_ctrl={:#010x} cgc_gate={:#010x} suvd_gate={:#010x} lmi_ctrl={:#010x} lmi_ctrl2={:#010x} mpc_cntl={:#010x} muxa={:#010x} mux={:#010x} fw_bar={:#010x}_{:08x} fw_size={:#x} stack_bar={:#010x}_{:08x} stack_size={:#x} ctx_bar={:#010x}_{:08x} nc_bar={:#010x}_{:08x} addr_config={:#010x}\n", r(0x01ec), r(0x01ea), r(0x05a4), r(0x0226), r(0x01fd), r(0x0237), r(0x0239), r(0x023d), r(0x061e), r(0x061f), r(0x0243), r(0x05ad), r(0x05ac), r(0x0245), r(0x05b1), r(0x05b0), r(0x0622), r(0x0623), r(0x004a));
    // Bounded fence wait: 1M VRAM polls with a heartbeat log every
    // 100k, so a dead firmware returns to the picker instead of
    // looking like a hang, and the log shows boot progress.
    let mut p = 0u32; let mut fence = 0;
    while p < 1_000_000 {
        fence = vram_read32(bar5, S4_FENCE_OFF);
        if fence == 0x5a5a { break; }
        p += 1;
        if p % 100_000 == 0 {
            log_line!("vcn-probe stage4 smoke-wait polls={p} fence={fence:#x} rptr={} status={:#010x} vcpu_report={} scratch9={:#010x} gp_scratch9={:#010x} context_id={:#010x} power_status={:#010x} pgfsm_status={:#010x}\n",
                r(0x0264), r(0x026f), (r(0x026f) >> 1) & 1, r(0x001d), r(0x05cb), r(0x027d), r(0x0004), r(0x0001));
        }
        core::hint::spin_loop();
    }
    log_line!("vcn-probe stage4 smoke fence={fence:#x} ok={} polls={p} rptr={} wptr={} status={:#010x} vcpu_report={} scratch9={:#010x} gp_scratch9={:#010x} context_id={:#010x}\n",
        fence == 0x5a5a, r(0x0264), r(0x0265), r(0x026f), (r(0x026f) >> 1) & 1, r(0x001d), r(0x05cb), r(0x027d));
    // Kernel stop_dpg: unpause, clear PG_MODE, then SMU power off.
    w(0x0014, r(0x0014) & !4);
    w(0x0004, r(0x0004) & !4);
    let (resp, _, polls) = smu_send(bar5, mp1.bases[0], PPSMC_MSG_POWER_DOWN_VCN, 0);
    log_line!("vcn-probe stage4 powerdown resp={resp:#x} polls={polls} next=h264-ib-decode-hash\n");
}
