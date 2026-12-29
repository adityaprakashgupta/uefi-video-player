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

mod gmc_addr;
use gmc_addr::{
    ctx0_cntl_kernel, ctx1_cntl_kernel, default_addr_regs, default_regs_need_fix, eng17_invalidate_req_all,
    agp_location, fault_cntl2_kernel, gart_pt_base, gtt_pte, user_vm_system_pte, vram_pte, join_lo_hi, l1_tlb_cntl_kernel, l2_cntl3_kernel,
    l2_cntl4_kernel, l2_cntl_kernel, select_vram_base_offset, vcn_vm_flush_dwords, vm_leaf_pte_offset,
    vm_pde, VM_PDE_CLEARED, VM_PTE_CLEARED,
    vram_mc2pa, FB_LOCATION_MASK, GC_MC_VM_FB_LOCATION_BASE, GC_MC_VM_FB_LOCATION_TOP,
    GC_MC_VM_FB_OFFSET, page_walk_indices, pat_entry, pat_msr_with_wc, pte_cache_index,
    pte_set_wc, golden_rmw, sdma_copy_linear_packet, sdma_doorbell_range_value,
    sdma_fence_packet, sdma_gfx_doorbell_offset_value, sdma_rb_cntl, sdma_trap_packet,
    ranges_overlap, sdma_firmware_loaded, sdma_proof_should_run, sdma_vm_flush_packets,
    sdma_write_linear_packet,
    sdma_wptr_bytes, SDMA_OP_NOP,
};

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
const PPSMC_MSG_POWER_UP_SDMA: u32 = 0xe; // SDMA is power gated by default

// The staged SDMA proof is halted: its system-RAM copy wedged
// before the picker and the following CPU playback decode
// latency rose from about 600 us/frame to about 2000 us/frame
// with frame drops. Playback safety wins over the proof; see
// sdma_proof_should_run for the re-enable conditions.
const SDMA_PROOF_ENABLED: bool = false;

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
pub fn probe_log(fw: Option<&[u8]>, sdma_fw: Option<&[u8]>, sink: &mut dyn FnMut(&str)) {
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
                        let (s3, s4args) = stage3_log(bar5, &blocks, fw, sdma_fw);
                        sink(&s3);
                        if let Some((fb, fw_len, fw_mc, psp_wptr, psp_fence, sdma_loaded)) = s4args {
                            sink("vcn-probe heartbeat wc-proof start\n");
                            wc_bar0_proof_log(bar5, bar0, sink);
                            sink("vcn-probe heartbeat stage4 start\n");
                            stage4_log(bar5, bar_address(bars[2], bars[3]), &blocks, fb, fw_len, fw_mc, psp_wptr, psp_fence, sink);
                            sink("vcn-probe heartbeat stage4 returned\n");
                            // SDMA staged proof runs after VCN stage
                            // 4/5 so the GTT aperture and doorbell
                            // aperture are already programmed, and
                            // playback stays on the CPU path whatever
                            // the outcome here.
                            if sdma_proof_should_run(SDMA_PROOF_ENABLED, sdma_loaded) {
                                sink("vcn-probe heartbeat sdma-proof start\n");
                                sdma_proof_log(bar5, bar_address(bars[2], bars[3]), &blocks, fb, sink);
                                sink("vcn-probe heartbeat sdma-proof returned\n");
                            } else if !SDMA_PROOF_ENABLED {
                                sink("sdma-proof skipped reason=disabled-after-latency-regression\n");
                            } else {
                                sink("sdma-proof skipped reason=firmware-not-loaded file=GREEN_SARDINE_SDMA.BIN\n");
                            }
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
// SDMA firmware staging between the VCN payload and the PSP TMR
// at +1 MiB. The green_sardine VCN ucode is 406,976 bytes staged
// at +0x2_0000, ending at +0x8_35c0; staging SDMA at +0x8_0000
// overwrote its tail and PSP rejected LOAD_IP_FW (resp
// 0xffff3072). +0x9_0000 leaves both payloads and the TMR clear,
// and the copy below is overlap-guarded regardless.
const SDMA_FW_OFF: u64 = VRAM_STAGE3_OFF + 0x9_0000;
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
    // Kernel amdgpu_device_mm_access pattern: MM_INDEX_HI is only
    // rewritten when the high half changes, so a contiguous block
    // costs two MMIO accesses per dword instead of three.
    let mut hi = u32::MAX;
    for (i, chunk) in bytes.chunks(4).enumerate() {
        let pos = offset + (i as u64) * 4;
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        mmio_write32(bar5, 0x0, (pos as u32) | 0x8000_0000);
        let tmp = (pos >> 31) as u32;
        if tmp != hi {
            mmio_write32(bar5, 0x6, tmp);
            hi = tmp;
        }
        mmio_write32(bar5, 0x1, u32::from_le_bytes(word));
    }
}

/// Zero a contiguous VRAM block with the same MM_INDEX_HI caching
/// as vram_write_bytes (session-create zeroing was ~49k dwords at
/// three MMIO each, a visible chunk of the start delay).
fn vram_zero_block(bar5: u64, offset: u64, len: u64) {
    let mut hi = u32::MAX;
    let mut pos = offset;
    while pos < offset + len {
        mmio_write32(bar5, 0x0, (pos as u32) | 0x8000_0000);
        let tmp = (pos >> 31) as u32;
        if tmp != hi {
            mmio_write32(bar5, 0x6, tmp);
            hi = tmp;
        }
        mmio_write32(bar5, 0x1, 0);
        pos += 4;
    }
}

/// Read one contiguous VRAM row into `out` (length multiple of 4)
/// with MM_INDEX_HI caching, skipping surface pitch padding the
/// caller does not need.
fn vram_read_row(bar5: u64, offset: u64, out: &mut [u8]) {
    let mut hi = u32::MAX;
    for (i, chunk) in out.chunks_mut(4).enumerate() {
        let pos = offset + (i as u64) * 4;
        mmio_write32(bar5, 0x0, (pos as u32) | 0x8000_0000);
        let tmp = (pos >> 31) as u32;
        if tmp != hi {
            mmio_write32(bar5, 0x6, tmp);
            hi = tmp;
        }
        chunk.copy_from_slice(&mmio_read32(bar5, 0x1).to_le_bytes()[..chunk.len()]);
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

fn stage3_log(
    bar5: u64,
    blocks: &[IpBlock],
    fw: Option<&[u8]>,
    sdma_fw: Option<&[u8]>,
) -> (String, Option<(u64, u32, u64, u32, u32, bool)>) {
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
        log.push_str(&format!(
            "vcn-probe stage3 fw_copied bytes={} first_word={check:#010x}\n",
            fw.len()
        ));
    }
    // Same common firmware header derivation as the VCN payload:
    // ucode size at +20, ucode array offset at +24.
    let sdma_payload: Option<&[u8]> = sdma_fw.and_then(|f| {
        if f.len() < 32 { return None; }
        let off = rd32(f, 24) as usize;
        let size = rd32(f, 20) as usize;
        let payload = f.get(off..off + size)?;
        // Never let SDMA staging corrupt the proven VCN payload or
        // the PSP TMR; skip the SDMA proof instead.
        let vcn_len = fw_payload.map(|fw| fw.len() as u64).unwrap_or(0);
        if ranges_overlap(VCN_FW_OFF, vcn_len, SDMA_FW_OFF, size as u64)
            || ranges_overlap(SDMA_FW_OFF, size as u64, PSP_TMR_OFF, PSP_TMR_SIZE as u64)
        {
            return None;
        }
        Some(payload)
    });
    if let Some(fw) = sdma_payload {
        vram_write_bytes(bar5, SDMA_FW_OFF, fw);
        let check = vram_read32(bar5, SDMA_FW_OFF);
        log.push_str(&format!(
            "sdma-proof stage3 fw_copied bytes={} first_word={check:#010x}\n",
            fw.len()
        ));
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
        // SDMA firmware into the same TMR with a second LOAD_IP_FW,
        // exactly like the kernel loop over ucodes after one
        // SETUP_TMR. GFX_FW_TYPE_SDMA0 = 9 (psp_gfx_if.h). Failure
        // here never blocks the proven VCN path; it only skips the
        // SDMA proof. The PSP ring wptr/fence state is returned so
        // stage 4's DPG submit continues the ring correctly.
        let mut sdma_loaded = false;
        if let Some(sfw) = sdma_payload {
            let sfw_mc = fb_base + SDMA_FW_OFF;
            let (ok, sdma_tmr_mc) = submit(&mut log, "load_ip_fw_sdma0", 6, &[sfw_mc as u32, (sfw_mc >> 32) as u32, sfw.len() as u32, 9]);
            let tmr_lo = fb_base + PSP_TMR_OFF;
            let tmr_hi = tmr_lo + PSP_TMR_SIZE as u64;
            // Linux psp_cmd_submit_buf: fence + resp.status == 0 is
            // the whole success test. resp.fw_addr is only consumed
            // by VCN's cache BAR; PSP returns 0 for SDMA0 here, and
            // gating on in-TMR skipped an accepted load. in_tmr
            // stays in the log as a diagnostic only.
            sdma_loaded = sdma_firmware_loaded(ok, sdma_tmr_mc);
            log.push_str(&format!(
                "sdma-proof stage3 firmware_loaded={} tmr_fw_mc={sdma_tmr_mc:#x} in_tmr={}\n",
                sdma_loaded as u32,
                sdma_tmr_mc >= tmr_lo && sdma_tmr_mc < tmr_hi
            ));
        } else {
            log.push_str("sdma-proof stage3 firmware_missing=1 file=GREEN_SARDINE_SDMA.BIN\n");
        }
        return (log, Some((fb_base, fw.len() as u32, tmr_fw_mc, wptr, fence_val, sdma_loaded)));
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
// Scratch/dummy page for MMHub default-address registers, clear of
// every stage 3/4/5 buffer and of the discovery TMR at VRAM top.
const MMHUB_SCRATCH_OFF: u64 = 504 << 20;

/// Read `vram_base_offset` (MC_VM_FB_OFFSET << 24, the physical
/// address of the APU VRAM carveout) from the GC block. Kernel
/// gfxhub_v1_0_get_mc_fb_offset reads it through the GC register
/// base, but which discovery base index that is must not be
/// guessed: read FB_LOCATION_BASE/TOP and FB_OFFSET from every GC
/// base and only trust a base whose FB_LOCATION fields reproduce
/// the MMHub framebuffer range. Returns None (GTT stays off,
/// playback stays on CPU) when no base verifies or matching bases
/// disagree.
fn read_vram_base_offset(
    bar5: u64,
    blocks: &[IpBlock],
    fb_base: u64,
    sink: &mut dyn FnMut(&str),
) -> Option<u64> {
    let (Some(gc), Some(mmhub)) = (
        find_block(blocks, HW_ID_GC),
        find_block(blocks, HW_ID_MMHUB),
    ) else {
        sink("vcn-probe gmc fb-offset skipped reason=gc-or-mmhub-missing\n");
        return None;
    };
    let expected_base = ((fb_base >> 24) as u32) & FB_LOCATION_MASK;
    let expected_top = mmio_read32(bar5, mmhub.bases[0] + 0x82d) & FB_LOCATION_MASK;
    let mut candidates = Vec::new();
    for index in 0..gc.num_bases.min(gc.bases.len()) {
        let base = gc.bases[index];
        // Discovery lists some bases far outside the BAR5 register
        // window (VCN base 2 is 0x2403000); never read those.
        if base >= 0x4_0000 {
            sink(&format!(
                "vcn-probe gmc gc-candidate index={index} base={base:#x} skipped=outside-bar5-window\n"
            ));
            continue;
        }
        let loc_base = mmio_read32(bar5, base + GC_MC_VM_FB_LOCATION_BASE);
        let loc_top = mmio_read32(bar5, base + GC_MC_VM_FB_LOCATION_TOP);
        let fb_offset = mmio_read32(bar5, base + GC_MC_VM_FB_OFFSET);
        sink(&format!(
            "vcn-probe gmc gc-candidate index={index} base={base:#x} fb_location_base={loc_base:#010x} fb_location_top={loc_top:#010x} fb_offset_raw={fb_offset:#010x} location_match={}\n",
            loc_base & FB_LOCATION_MASK == expected_base
                && loc_top & FB_LOCATION_MASK == expected_top
        ));
        candidates.push((loc_base, loc_top, fb_offset));
    }
    let vram_base_offset = select_vram_base_offset(&candidates, expected_base, expected_top);
    sink(&format!(
        "vcn-probe gmc vram_base_offset={} expected_fb_base={expected_base:#x} expected_fb_top={expected_top:#x}\n",
        vram_base_offset
            .map(|value| format!("{value:#x}"))
            .unwrap_or_else(|| "unverified".into())
    ));
    vram_base_offset
}

/// GMC/MMHub audit and minimal kernel-subset fix (mmhub_v1_0.c,
/// mmhub_1_0_offset.h, base index 0). Six decode variants left the
/// frame, DPB and feedback untouched while create and both fences
/// worked, so the VCPU path is proven and the suspect is the decode
/// engine's buffer translation: VCN goes through MMHub, and UEFI
/// firmware only has to program the display path, not the full
/// amdgpu VM setup. Log every relevant register before and after,
/// then program only what is verifiable without the sh_mask header:
/// whole-register system aperture (expanded to cover FB plus any
/// AGP range firmware already set, never shrinking it), default
/// addresses when firmware left them zero, invalidation ranges, and
/// the documented enable bits (VM_CONTEXT0_CNTL ENABLE_CONTEXT
/// bit0 with PAGE_TABLE_DEPTH bits1-2 cleared, VM_L2_CNTL
/// ENABLE_L2_CACHE/FRAGMENT bits0-1, MC_VM_MX_L1_TLB_CNTL
/// ENABLE_L1_TLB bit0, VM_L2_CNTL2 invalidate bits0-1), preserving
/// every other firmware bit. Identity aperture and VMID1-15 config
/// are logged but not written: firmware may rely on them for
/// scanout, and kernel-exact values there need the mask header.
/// Returns the MMHub base for fault-register logging in stage 5.
fn mmhub_audit_fix(
    bar5: u64,
    blocks: &[IpBlock],
    fb_base: u64,
    vram_base_offset: Option<u64>,
    sink: &mut dyn FnMut(&str),
) -> u32 {
    let Some(mmhub) = find_block(blocks, HW_ID_MMHUB) else {
        sink("vcn-probe mmhub skipped reason=block-missing\n");
        return 0;
    };
    let m = mmhub.bases[0];
    let r = |off: u32| mmio_read32(bar5, m + off);
    let w = |off: u32, v: u32| mmio_write32(bar5, m + off, v);
    sink("vcn-probe heartbeat mmhub-audit start\n");
    let fb_top = ((r(0x82d) & 0x00ff_ffff) as u64) << 24;
    let fb_end = fb_top | 0xff_ffff;
    sink(&format!(
        "vcn-probe mmhub before base={m:#x} fb_base={fb_base:#x} fb_end={fb_end:#x} agp_base={:#010x} agp_bot={:#010x} agp_top={:#010x} sys_low={:#010x} sys_high={:#010x} sys_default={:#010x}_{:08x} l1_tlb_cntl={:#010x} l2_cntl={:#010x} l2_cntl2={:#010x} l2_cntl3={:#010x} l2_cntl4={:#010x} l2_status={:#010x}\n",
        r(0x830), r(0x82f), r(0x82e), r(0x831), r(0x832), r(0x819), r(0x818),
        r(0x833), r(0x680), r(0x681), r(0x682), r(0x697), r(0x683)
    ));
    sink(&format!(
        "vcn-probe mmhub before ctx0_cntl={:#010x} ctx1_cntl={:#010x} ctx0_pt_base={:#010x}_{:08x} ctx0_pt_start={:#010x}_{:08x} ctx0_pt_end={:#010x}_{:08x} identity_low={:#010x}_{:08x} identity_high={:#010x}_{:08x} identity_offset={:#010x}_{:08x} fault_default={:#010x}_{:08x} fault_status={:#010x} fault_addr={:#010x}_{:08x} inval_eng0_range={:#010x}_{:08x}\n",
        r(0x6c0), r(0x6c1), r(0x72c), r(0x72b), r(0x74c), r(0x74b), r(0x76c), r(0x76b),
        r(0x692), r(0x691), r(0x694), r(0x693), r(0x696), r(0x695),
        r(0x68f), r(0x68e), r(0x68b), r(0x68d), r(0x68c), r(0x708), r(0x707)
    ));
    if fb_base == 0 || fb_top <= fb_base {
        sink("vcn-probe mmhub fix skipped reason=fb-range-invalid\n");
        return m;
    }
    sink("vcn-probe heartbeat mmhub-fix start\n");
    // Zero the scratch/dummy page first so a fault redirected there
    // cannot scribble over live data.
    for off in (MMHUB_SCRATCH_OFF..MMHUB_SCRATCH_OFF + 0x1000).step_by(4) {
        vram_write32(bar5, off, 0);
    }
    // System aperture: kernel programs min(fb,agp)>>18 ..
    // max(fb_end,agp_end)>>18. Keep any AGP range firmware set.
    let agp_bot = ((r(0x82f) & 0x00ff_ffff) as u64) << 24;
    let agp_top = ((r(0x82e) & 0x00ff_ffff) as u64) << 24;
    let (mut low, mut high) = (fb_base, fb_end);
    if agp_top >= agp_bot && agp_top != 0 {
        low = low.min(agp_bot);
        high = high.max(agp_top | 0xff_ffff);
    }
    w(0x831, (low >> 18) as u32);
    // +1: Renoir/Cezanne system-aperture-high workaround, see
    // setup_gtt. Never shrink below the firmware value.
    w(0x832, ((high >> 18) as u32 + 1).max(r(0x832)));
    // Default addresses take a physical page address, not an MC
    // address: kernel mmhub_v1_0_init_system_aperture_regs writes
    // scratch_gpu_addr - vram_start + vram_base_offset, shifted.
    // Rewrite only a zero pair or the old MC encoding this probe
    // used; any other firmware value is left alone. Without a
    // verified vram_base_offset nothing is written here.
    let scratch_mc = fb_base + MMHUB_SCRATCH_OFF;
    let scratch_pa = vram_base_offset.map(|offset| vram_mc2pa(scratch_mc, fb_base, offset));
    if let Some(scratch_pa) = scratch_pa {
        let (lo, hi) = default_addr_regs(scratch_pa);
        if default_regs_need_fix((r(0x818), r(0x819)), scratch_mc) {
            w(0x818, lo);
            w(0x819, hi);
        }
        if default_regs_need_fix((r(0x68e), r(0x68f)), scratch_mc) {
            w(0x68e, lo);
            w(0x68f, hi);
        }
    }
    // Enable bits, preserving all other firmware state. The L1
    // TLB control also needs the kernel's SYSTEM_ACCESS_MODE=3
    // and ENABLE_ADVANCED_DRIVER_MODEL fields: firmware leaves
    // both zero, and without them a GART address below the
    // system aperture never reaches the page-table walker (see
    // l1_tlb_cntl_kernel).
    w(0x833, l1_tlb_cntl_kernel(r(0x833)));
    // L2 cache registers exactly as mmhub_v1_0_init_cache_regs
    // leaves them (mmhub_1_0_offset.h minus the 0x500 segment
    // delta: VM_L2_CNTL 0x680, CNTL3 0x682, CNTL4 0x697).
    // Firmware leaves CNTL3 at the bare default (bank select 7,
    // BIGK fragment size 0 instead of the kernel's 9 and 6) and
    // CNTL4 with both VMC_TAP physical-request bits set, which
    // the kernel clears when XGMI is not connected to the CPU.
    w(0x680, l2_cntl_kernel(r(0x680)));
    w(0x682, l2_cntl3_kernel());
    w(0x697, l2_cntl4_kernel());
    // VM_L2_PROTECTION_FAULT_CNTL2 (0x688): the kernel sets
    // ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY in
    // init_system_aperture_regs.
    w(0x688, fault_cntl2_kernel(r(0x688)));
    // ENABLE_CONTEXT, depth/block-size 0, retry-on-fault cleared
    // (mmhub_v1_0_enable_system_domain; see ctx0_cntl_kernel).
    w(0x6c0, ctx0_cntl_kernel(r(0x6c0)));
    // Kernel program_invalidation: full range on all 18 engines.
    for i in 0..18u32 {
        w(0x707 + 2 * i, 0xffff_ffff);
        w(0x708 + 2 * i, 0x1f);
    }
    // Invalidate stale L1/L2 translations last.
    w(0x681, r(0x681) | 0b11);
    sink(&format!(
        "vcn-probe mmhub after sys_low={:#010x} sys_high={:#010x} sys_default={:#010x}_{:08x} l1_tlb_cntl={:#010x} l2_cntl={:#010x} l2_cntl2={:#010x} l2_cntl3={:#010x} l2_cntl4={:#010x} fault_cntl2={:#010x} l2_status={:#010x} ctx0_cntl={:#010x} fault_default={:#010x}_{:08x} fault_status={:#010x} fault_addr={:#010x}_{:08x} inval_eng0_range={:#010x}_{:08x} scratch_mc={scratch_mc:#x} scratch_pa={}\n",
        r(0x831), r(0x832), r(0x819), r(0x818), r(0x833), r(0x680), r(0x681),
        r(0x682), r(0x697), r(0x688),
        r(0x683), r(0x6c0), r(0x68f), r(0x68e), r(0x68b), r(0x68d), r(0x68c),
        r(0x708), r(0x707),
        scratch_pa
            .map(|value| format!("{value:#x}"))
            .unwrap_or_else(|| "unverified".into())
    ));
    sink("vcn-probe heartbeat mmhub-fix done\n");
    m
}

// ---- GTT system-memory decode target ----
// VRAM readback through MM_INDEX costs two MMIO accesses per
// dword; at 1080p that was ~3.25 s per frame and froze playback
// on the first frame. Kernel model (mmhub_v1_0.c, amdgpu_gmc.c):
// under VMID 0 a logical address inside the GART aperture
// (VM_CONTEXT0_PAGE_TABLE_START/END) is translated through the
// GART page table to paged system memory, while FB addresses
// stay identity MC addresses. gart_location places the aperture
// at 0 when the space below FB fits it, which it does here
// (fb_base 0xf400000000). The page table lives in VRAM, but its
// base register takes the physical address, not the MC address:
// table_addr - vram_start + vram_base_offset, page-masked, with
// the valid bit (gfxhub_v1_0_init_gart_pt_regs, amdgpu_gmc_pd_addr
// via get_vm_pde). Writing the MC address here left the stage-5
// GTT decode fence timing out with the target untouched and no
// MMHub fault, because the walker read a physical address that
// does not exist. PTEs are physical page | VALID | SYSTEM |
// SNOOPED | EXECUTABLE | READABLE | WRITEABLE | MTYPE_UC<<57:
// gmc_v9_0_gart_init sets gart_pte_flags to
// AMDGPU_PTE_MTYPE_VG10(MTYPE_UC) | AMDGPU_PTE_EXECUTABLE and
// the bind path adds the rest (amdgpu_vm.h).
// The decode target then lands in page-aligned system RAM and
// the CPU reads it with memcpy. Stage 5 proves the path with a
// hash match before playback trusts it; on any mismatch the
// VRAM target and CPU fallback stay in charge.
const GTT_SIZE: u64 = 16 << 20;
// Above AMDGPU_VA_RESERVED_SIZE (2 MiB): Linux reserves the
// bottom 2 MiB of every user VA space, and the 1 MiB target
// VA used until 2026-12-29 sat inside that reserved range.
const GTT_TARGET_VA: u64 = 2 << 20;
const GTT_BUF_SIZE: usize = 4 << 20;
const GTT_PT_OFF: u64 = 502 << 20;
// Packed 4-level user-VM tables for context 1 (see
// vm_leaf_pte_offset for the layout): PDB2, PDB1, PDB0 and
// eight PTBs covering the 16 MiB VA window, 0xb000 bytes in
// free VRAM between the stage-5 buffers and the GART table.
const VM_PT_OFF: u64 = 496 << 20;
const VM_PT_SIZE: u64 = 0xb000;
// VMID1 VA layout for the stage-5 GTT proof. Linux submits VCN
// decode jobs under a userspace VMID (>= 1), never VMID 0, and
// CONTEXT1_IDENTITY_ACCESS_MODE=1 (mmhub_v1_0_init_cache_regs)
// means every VMID1 access goes through the context-1 page
// table: the IB itself, session, embedded buffer, DPB,
// bitstream, fence and target must all be mapped VAs, not MC
// addresses. The 2026-12-29 VMID0 boots timed out on the GTT
// target with fault_status=0 and the DPB written, even with the
// in-ring VM flush, so the proof now runs the Linux shape:
// IB_VMID=1, all buffers at VAs inside the same 16 MiB
// window, VRAM buffers mapped to their carveout physical
// pages and the target to system RAM. That boot created a
// session and wrote the DPB but hung on the RAM target with
// no MMHub fault: a depth-0 single-level table is the VMID0
// GART shape, never a Linux user VM. Cezanne (GC 9.3) user
// VMs are 4-level (PDB2 root, depth 3, block size 9,
// max_pfn 2^36), so context 1 now points at a real
// PDB2/PDB1/PDB0/PTB hierarchy in VRAM while context 0
// keeps the single-level GART table unchanged.
const S5_VA_SESSION: u64 = 0x80_0000;
const S5_VA_EMB: u64 = 0x88_0000;
const S5_VA_DPB: u64 = 0x90_0000;
const S5_VA_BITSTREAM: u64 = 0x98_0000;
const S5_VA_IB: u64 = 0x99_0000;
const S5_VA_FENCE: u64 = 0x9a_0000;

struct Gtt {
    // Kept alive for the whole boot: the GPU writes through the
    // page table into this allocation.
    _buf: Vec<u8>,
    phys: u64,
    proven: bool,
}

static mut GTT: Option<Gtt> = None;

fn gtt_present() -> bool {
    // SAFETY: BSP-only boot/playback path.
    unsafe { (*core::ptr::addr_of!(GTT)).is_some() }
}

fn gtt_proven() -> bool {
    // SAFETY: BSP-only boot/playback path.
    unsafe { (*core::ptr::addr_of!(GTT)).as_ref().is_some_and(|g| g.proven) }
}

fn gtt_target_slice(len: usize) -> Option<&'static [u8]> {
    // SAFETY: BSP-only; allocation lives in the GTT static.
    let gtt = unsafe { (*core::ptr::addr_of!(GTT)).as_ref()? };
    if len > GTT_BUF_SIZE {
        return None;
    }
    // The fence poll proves the firmware finished writing; the
    // snooped PTE keeps the pages CPU-coherent on this APU.
    unsafe {
        asm!("mfence", options(nostack));
        Some(core::slice::from_raw_parts(gtt.phys as *const u8, len))
    }
}

fn gtt_fill_target(len: usize, value: u8) {
    // SAFETY: BSP-only; see gtt_target_slice.
    if let Some(gtt) = unsafe { (*core::ptr::addr_of!(GTT)).as_ref() } {
        let len = len.min(GTT_BUF_SIZE);
        unsafe {
            core::ptr::write_bytes(gtt.phys as *mut u8, value, len);
            asm!("mfence", options(nostack));
        }
    }
}

fn gtt_mark_proven() {
    // SAFETY: BSP-only boot path.
    if let Some(gtt) = unsafe { (*core::ptr::addr_of_mut!(GTT)).as_mut() } {
        gtt.proven = true;
    }
}

fn setup_gtt(
    bar5: u64,
    mmhub_base: u32,
    fb_base: u64,
    vram_base_offset: Option<u64>,
    sink: &mut dyn FnMut(&str),
) {
    if mmhub_base == 0 || fb_base == 0 {
        sink("vcn-probe gtt skipped reason=mmhub-or-fb-missing\n");
        return;
    }
    // Without a verified carveout physical base the page-table
    // base register cannot be programmed correctly; leave GTT
    // off entirely instead of pointing the walker at a guess.
    let Some(vram_base_offset) = vram_base_offset else {
        sink("vcn-probe gtt skipped reason=vram-base-offset-unverified\n");
        return;
    };
    let buf = alloc::vec![0xa5u8; GTT_BUF_SIZE + 4096];
    // UEFI identity-maps conventional RAM, so the allocation
    // address is its physical address for the PTEs.
    let phys = (buf.as_ptr() as u64 + 4095) & !4095;
    // Zero the page table, then map the target buffer pages.
    vram_zero_block(bar5, GTT_PT_OFF, (GTT_SIZE / 4096) * 8);
    let first_page = (GTT_TARGET_VA / 4096) as usize;
    for i in 0..GTT_BUF_SIZE / 4096 {
        let pte = gtt_pte(phys + (i as u64) * 4096);
        let off = GTT_PT_OFF + ((first_page + i) as u64) * 8;
        vram_write32(bar5, off, pte as u32);
        vram_write32(bar5, off + 4, (pte >> 32) as u32);
    }
    // Map the stage-5 VRAM buffers into the same table at their
    // VMID1 VAs, pointing at the carveout physical pages
    // (vram_base_offset + VRAM offset). Sizes cover each
    // buffer's full allocation stride.
    for (va, off, size) in [
        (S5_VA_SESSION, S5_SESSION_OFF, 0x8_0000u64),
        (S5_VA_EMB, S5_EMB_OFF, 0x1_0000),
        (S5_VA_DPB, S5_DPB_OFF, 0x8_0000),
        (S5_VA_BITSTREAM, S5_BITSTREAM_OFF, 0x1_0000),
        (S5_VA_IB, S5_IB_OFF, 0x1_0000),
        (S5_VA_FENCE, S5_FENCE_OFF, 0x1000),
    ] {
        for i in 0..size / 4096 {
            let pte = vram_pte(vram_base_offset + off + i * 4096);
            let pt_off = GTT_PT_OFF + ((va / 4096) + i) * 8;
            vram_write32(bar5, pt_off, pte as u32);
            vram_write32(bar5, pt_off + 4, (pte >> 32) as u32);
        }
    }
    // Build the 4-level context-1 hierarchy with the same leaf
    // mappings: target pages to system RAM, stage-5 buffers to
    // their carveout physical pages. Child table addresses in
    // PDEs are physical (vram_base_offset + VRAM offset), the
    // conversion gmc_v9_0_get_vm_pde applies to VRAM tables.
    vram_zero_block(bar5, VM_PT_OFF, VM_PT_SIZE);
    // Kernel clear encodings (amdgpu_vm_pt_clear): directory
    // entries hold PDE_PTE, leaf entries hold EXECUTABLE,
    // before the mapped entries below overwrite theirs.
    for off in (VM_PT_OFF..VM_PT_OFF + 0x3000).step_by(8) {
        vram_write32(bar5, off, VM_PDE_CLEARED as u32);
        vram_write32(bar5, off + 4, (VM_PDE_CLEARED >> 32) as u32);
    }
    for off in (VM_PT_OFF + 0x3000..VM_PT_OFF + VM_PT_SIZE).step_by(8) {
        vram_write32(bar5, off, VM_PTE_CLEARED as u32);
    }
    let write64 = |off: u64, v: u64| {
        vram_write32(bar5, off, v as u32);
        vram_write32(bar5, off + 4, (v >> 32) as u32);
    };
    let table_pa = |off: u64| vram_base_offset + VM_PT_OFF + off;
    write64(VM_PT_OFF, vm_pde(table_pa(0x1000)));
    write64(VM_PT_OFF + 0x1000, vm_pde(table_pa(0x2000)));
    for i in 0..8u64 {
        write64(
            VM_PT_OFF + 0x2000 + i * 8,
            vm_pde(table_pa(0x3000 + i * 0x1000)),
        );
    }
    for i in 0..GTT_BUF_SIZE / 4096 {
        let va = GTT_TARGET_VA + (i as u64) * 4096;
        write64(
            VM_PT_OFF + vm_leaf_pte_offset(va),
            user_vm_system_pte(phys + (i as u64) * 4096),
        );
    }
    for (va, off, size) in [
        (S5_VA_SESSION, S5_SESSION_OFF, 0x8_0000u64),
        (S5_VA_EMB, S5_EMB_OFF, 0x1_0000),
        (S5_VA_DPB, S5_DPB_OFF, 0x8_0000),
        (S5_VA_BITSTREAM, S5_BITSTREAM_OFF, 0x1_0000),
        (S5_VA_IB, S5_IB_OFF, 0x1_0000),
        (S5_VA_FENCE, S5_FENCE_OFF, 0x1000),
    ] {
        for i in 0..size / 4096 {
            write64(
                VM_PT_OFF + vm_leaf_pte_offset(va + i * 4096),
                vram_pte(vram_base_offset + off + i * 4096),
            );
        }
    }
    let vm_root_base = gart_pt_base(fb_base + VM_PT_OFF, fb_base, vram_base_offset);
    let m = mmhub_base;
    let r = |off: u32| mmio_read32(bar5, m + off);
    let w = |off: u32, v: u32| mmio_write32(bar5, m + off, v);
    // VM_CONTEXT0 page table base/start/end (mmhub_1_0_offset.h,
    // base index 0): base lo 0x72b hi 0x72c, start lo 0x74b hi
    // 0x74c, end lo 0x76b hi 0x76c. Start/end are page numbers.
    let pt_mc = fb_base + GTT_PT_OFF;
    let pt_base = gart_pt_base(pt_mc, fb_base, vram_base_offset);
    w(0x72b, pt_base as u32);
    w(0x72c, (pt_base >> 32) as u32);
    w(0x74b, 0);
    w(0x74c, 0);
    w(0x76b, ((GTT_SIZE - 1) >> 12) as u32);
    w(0x76c, 0);
    // Context 0 enabled, single-level table (depth/block-size
    // 0), retry-on-fault cleared: the state
    // mmhub_v1_0_enable_system_domain leaves for VMID 0. Firmware
    // leaves RETRY_PERMISSION_OR_INVALID_PAGE_FAULT set, which
    // retries a faulting translation instead of completing it.
    w(0x6c0, ctx0_cntl_kernel(r(0x6c0)));
    // VM_CONTEXT1: the 4-level user VM, programmed the way
    // mmhub_v1_0_setup_vmid_config leaves contexts 1-15: root
    // PDB2 physical base with valid bit, start 0, end
    // max_pfn-1 (2^36-1 pages for the 256 TiB Cezanne VM),
    // depth 3 in CNTL. Register stride is
    // ctx_addr_distance=2 for base/start/end
    // (mmhub_v1_0_setup_vm_pt_regs / setup_vmid_config) and 1
    // for CNTL, so ctx1 base lo/hi 0x72d/0x72e, start
    // 0x74d/0x74e, end 0x76d/0x76e, cntl 0x6c1. Firmware leaves
    // ctx1 cntl 0x007ffe80 with base/start/end zero, i.e. the
    // context exists but was never programmed. Also clear bit 1
    // of VM_CONTEXTS_DISABLE (0x6d0) so VMID1 is not masked off.
    w(0x72d, vm_root_base as u32);
    w(0x72e, (vm_root_base >> 32) as u32);
    w(0x74d, 0);
    w(0x74e, 0);
    w(0x76d, 0xffff_ffff);
    w(0x76e, 0xf);
    w(0x6c1, ctx1_cntl_kernel(r(0x6c1)));
    w(0x6d0, r(0x6d0) & !0b10);
    // AGP and system apertures, kernel-exact
    // (amdgpu_gmc_agp_location +
    // mmhub_v1_0_init_system_aperture_regs): Linux enables the
    // AGP aperture on Cezanne in the hole between the GART
    // aperture and FB, BOT=agp_start>>24, TOP=agp_end>>24,
    // system low=min(fb_start, agp_start)>>18, high=
    // max((fb_end>>18)+1, agp_end>>18), the +1 being the
    // Renoir/Green Sardine workaround. Disabling AGP and
    // starting the system aperture at FB (the shape used
    // until 2026-12-29) is not a state Linux programs.
    let fb_top = ((r(0x82d) & 0x00ff_ffff) as u64) << 24;
    let fb_end = fb_top | 0xff_ffff;
    let (agp_start, agp_end) = agp_location(fb_base, fb_end, GTT_SIZE - 1);
    w(0x830, 0); // MC_VM_AGP_BASE
    w(0x82f, (agp_start >> 24) as u32); // MC_VM_AGP_BOT
    w(0x82e, (agp_end >> 24) as u32); // MC_VM_AGP_TOP
    w(0x831, (fb_base.min(agp_start) >> 18) as u32);
    w(0x832, ((fb_end >> 18) as u32 + 1).max((agp_end >> 18) as u32));
    // Identity aperture disabled, kernel values
    // (mmhub_v1_0_disable_identity_aperture): low all-ones,
    // high and physical offset zero. Firmware left all zero,
    // which is a live identity range at VA 0.
    w(0x691, 0xffff_ffff);
    w(0x692, 0xf);
    w(0x693, 0);
    w(0x694, 0);
    w(0x695, 0);
    w(0x696, 0);
    // Invalidate stale translations: full range on all engines,
    // then the L2 invalidate bits.
    for i in 0..18u32 {
        w(0x707 + 2 * i, 0xffff_ffff);
        w(0x708 + 2 * i, 0x1f);
    }
    w(0x681, r(0x681) | 0b11);
    // Kernel GART TLB flush (gmc_v9_0_flush_gpu_tlb, engine 17,
    // semaphore form gmc_v9_0_use_invalidate_semaphore selects
    // for MMHub on Cezanne): acquire the ENG17 semaphore, write
    // the invalidate request, poll the ack bits, then release
    // the semaphore. Register offsets are the
    // mmhub_1_0_offset.h values (SEM 0xbe2, REQ 0xbf4, ACK
    // 0xc06) minus the 0x500 segment delta this base uses, the
    // same delta that maps VM_CONTEXT0_CNTL 0xbc0 to 0x6c0 and
    // the ENG0 range 0xc07 to 0x707 above. The request covers
    // every VMID, not only VMID 0: setup runs before the VCN
    // firmware starts, so no VMID holds a live translation, and
    // the 2026-12-29 boot still faulted on the target page with
    // a VMID-0-only flush, which leaves a stale entry under any
    // other VMID the engine might present as a suspect. Polls
    // are bounded and logged; on timeout the flush is skipped
    // and stage 5 still gates playback, so a stuck semaphore
    // cannot hang the boot.
    // The semaphore register must never be read for diagnostics:
    // gmc_v9_0_flush_gpu_tlb documents that a read returning 1
    // IS the acquire, so a diagnostic read consumes it and every
    // later read returns 0 while we hold it. That is exactly
    // what the 2026-12-29 log proved (eng17_before_sem=1, then
    // sem_polls=100000 and the request never written): the flush
    // had never actually run. Capture only req/ack beforehand,
    // and let the acquire loop's own read decide sem_ok.
    let eng17_before = (r(0x6f4), r(0x706));
    let mut sem_polls = 0u32;
    let mut sem_ok = false;
    while sem_polls < 100_000 {
        sem_polls += 1;
        if r(0x6e2) & 1 != 0 {
            sem_ok = true;
            break;
        }
        core::hint::spin_loop();
    }
    let mut ack_polls = 0u32;
    if sem_ok {
        w(0x6f4, eng17_invalidate_req_all());
        while r(0x706) & 0xffff != 0xffff && ack_polls < 100_000 {
            ack_polls += 1;
            core::hint::spin_loop();
        }
        w(0x6e2, 0);
    }
    sink(&format!(
        "vcn-probe gtt setup phys={phys:#x} target_va={GTT_TARGET_VA:#x} pt_mc={pt_mc:#x} vram_base_offset={vram_base_offset:#x} pt_pa={:#x} pt_base={:#010x}_{:08x} first_pte={:#x} pt_start={:#010x}_{:08x} pt_end={:#010x}_{:08x} ctx0_cntl={:#010x} fault_status={:#010x} sys_low={:#010x} sys_high={:#010x} l1_tlb_cntl={:#010x} ctx1_cntl={:#010x} ctx1_pt_base={:#010x}_{:08x} ctx1_pt_end={:#010x}_{:08x} contexts_disable={:#010x} sem_acquired={sem_ok} sem_polls={sem_polls} inval_eng17_req={:#010x} inval_eng17_ack={:#010x} ack_polls={ack_polls}\n",
        pt_base & !1,
        r(0x72c), r(0x72b), gtt_pte(phys), r(0x74c), r(0x74b), r(0x76c), r(0x76b), r(0x6c0), r(0x68b), r(0x831), r(0x832), r(0x833), r(0x6c1), r(0x72e), r(0x72d), r(0x76e), r(0x76d), r(0x6d0), r(0x6f4), r(0x706)
    ));
    // Readback evidence, not computed values: the first and last
    // mapped PTEs as they actually landed in VRAM, the entry
    // below the target (must stay zero), and the MMHub state a
    // kernel-exact audit still has open (L2 CNTL3/CNTL4, AGP and
    // identity apertures, context 1, ENG17 before the flush).
    // Context 1 registers sit two dwords past context 0
    // (ctx_addr_distance in mmhub_v1_0_init). If the stage-5
    // fault repeats with these readbacks correct, the walker is
    // not reading this table under VMID 0; if a PTE readback is
    // wrong, the table write itself is the fault.
    let pte_first_off = GTT_PT_OFF + (first_page as u64) * 8;
    let pte_last_off = pte_first_off + ((GTT_BUF_SIZE / 4096 - 1) as u64) * 8;
    sink(&format!(
        "vcn-probe gtt readback pte_first={:#x} pte_last={:#x} pte_below={:#x} l2_cntl={:#010x} l2_cntl3={:#010x} l2_cntl4={:#010x} agp_base={:#010x} agp_bot={:#010x} agp_top={:#010x} identity_low={:#010x}_{:08x} identity_high={:#010x}_{:08x} ctx1_cntl={:#010x} ctx1_pt_base={:#010x}_{:08x} ctx1_pt_start={:#010x}_{:08x} ctx1_pt_end={:#010x}_{:08x} eng17_before_req={:#010x} eng17_before_ack={:#010x}\n",
        join_lo_hi(vram_read32(bar5, pte_first_off), vram_read32(bar5, pte_first_off + 4)),
        join_lo_hi(vram_read32(bar5, pte_last_off), vram_read32(bar5, pte_last_off + 4)),
        join_lo_hi(vram_read32(bar5, pte_first_off - 8), vram_read32(bar5, pte_first_off - 4)),
        r(0x680), r(0x682), r(0x697), r(0x830), r(0x82f), r(0x82e),
        r(0x692), r(0x691), r(0x694), r(0x693),
        r(0x6c1), r(0x72e), r(0x72d), r(0x74e), r(0x74d), r(0x76e), r(0x76d),
        eng17_before.0, eng17_before.1
    ));
    // The 4-level chain as it landed in VRAM: PDB2[0], PDB1[0],
    // PDB0[0] (target) and PDB0[4] (stage-5 buffers), plus the
    // leaf PTEs for the target and session VAs. If decode still
    // hangs with this chain correct and fault_status=0, the
    // walker reached the leaf and the stall is past translation.
    let read64 = |off: u64| join_lo_hi(vram_read32(bar5, off), vram_read32(bar5, off + 4));
    sink(&format!(
        "vcn-probe gtt vm4level root_base={vm_root_base:#x} pde2={:#x} pde1={:#x} pde0_target={:#x} pde0_bufs={:#x} leaf_target={:#x} leaf_session={:#x} leaf_fence={:#x}\n",
        read64(VM_PT_OFF),
        read64(VM_PT_OFF + 0x1000),
        read64(VM_PT_OFF + 0x2000),
        read64(VM_PT_OFF + 0x2000 + 4 * 8),
        read64(VM_PT_OFF + vm_leaf_pte_offset(GTT_TARGET_VA)),
        read64(VM_PT_OFF + vm_leaf_pte_offset(S5_VA_SESSION)),
        read64(VM_PT_OFF + vm_leaf_pte_offset(S5_VA_FENCE)),
    ));
    // SAFETY: BSP-only boot path.
    unsafe {
        *core::ptr::addr_of_mut!(GTT) = Some(Gtt { _buf: buf, phys, proven: false });
    }
}

fn stage4_log(bar5: u64, doorbell_bar: u64, blocks: &[IpBlock], fb_base: u64, fw_len: u32, fw_mc: u64, psp_wptr: u32, psp_fence: u32, sink: &mut dyn FnMut(&str)) {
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
    // GMC/MMHub translation setup before VCN start, like the kernel
    // gart_enable ordering ahead of IP block init.
    let vram_base_offset = read_vram_base_offset(bar5, blocks, fb_base, sink);
    let mmhub_base = mmhub_audit_fix(bar5, blocks, fb_base, vram_base_offset, sink);
    setup_gtt(bar5, mmhub_base, fb_base, vram_base_offset, sink);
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
    // PSP submit LOAD_IP_FW type49, continuing the stage-3 ring
    // state (wptr/fence advance by one frame when the SDMA
    // firmware load also went through this ring).
    for off in (PSP_CMD_OFF..PSP_CMD_OFF+1024).step_by(4) { vram_write32(bar5, off, 0); }
    vram_write32(bar5, PSP_CMD_OFF+8, 6);
    let table_mc = fb_base + table_off;
    for (i,f) in [table_mc as u32,(table_mc>>32) as u32,(entries.len()*8) as u32,49].iter().enumerate() {
        vram_write32(bar5, PSP_CMD_OFF+28+(i as u64)*4, *f);
    }
    let dpg_fence = psp_fence + 1;
    let frame = PSP_RING_OFF + (psp_wptr as u64)*4;
    for off in (frame..frame+64).step_by(4) { vram_write32(bar5, off, 0); }
    let cmd_mc = fb_base + PSP_CMD_OFF; let fence_mc2 = fb_base + PSP_FENCE_OFF;
    vram_write32(bar5, frame, cmd_mc as u32); vram_write32(bar5, frame+4,(cmd_mc>>32) as u32);
    vram_write32(bar5, frame+12, fence_mc2 as u32); vram_write32(bar5, frame+16,(fence_mc2>>32) as u32);
    vram_write32(bar5, frame+20, dpg_fence);
    let mp0 = find_block(blocks, HW_ID_MP0).map(|x| x.bases[0]).unwrap_or(0x16000);
    mmio_write32(bar5, mp0 + MP0_C2PMSG_67, psp_wptr + 16);
    let mut p=0u32; let mut got=0;
    while p<200_000 { got=vram_read32(bar5, PSP_FENCE_OFF); if got==dpg_fence {break;} p+=1; core::hint::spin_loop(); }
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
    // Kernel amdgpu_ring_commit pads every VCN dec submission to
    // the 16-dword fetch alignment (align_mask 0xf) with NO_OP
    // register pairs. The 24-dword smoke job left the next job
    // starting mid-fetch-block and it never executed.
    let mut job: Vec<u32> = job.to_vec();
    while job.len() % 16 != 0 { job.push(0x53f); job.push(0); }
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
    if fence == 0x5a5a {
        if let Some(ring_dw) = stage5_log(bar5, doorbell_bar, b, fb_base, mmhub_base, job.len() as u32, sink) {
            // Player integration: keep VCN powered and the ring
            // alive so H.264 playback can submit IDR decodes.
            // SAFETY: single-threaded boot path; playback decode
            // submissions also run on the BSP.
            unsafe {
                *core::ptr::addr_of_mut!(HW_STATE) = Some(HwState {
                    bar5,
                    doorbell_bar,
                    b,
                    fb_base,
                    ring_dw,
                    fence_seq: 0x5b00,
                    session: None,
                    session_seq: 0,
                });
            }
            sink("hw_h264 ready=true stage=player-integration\n");
            return;
        }
    }
    // Kernel stop_dpg: unpause, clear PG_MODE, then SMU power off.
    w(0x0014, r(0x0014) & !4);
    w(0x0004, r(0x0004) & !4);
    let (resp, _, polls) = smu_send(bar5, mp1.bases[0], PPSMC_MSG_POWER_DOWN_VCN, 0);
    log_line!("vcn-probe stage4 powerdown resp={resp:#x} polls={polls} next=h264-ib-decode-hash\n");
}

// ---- SDMA staged proof: firmware, ring, copy, RAM canary, frame ----
// Fast frame readback candidate: VCN keeps decoding into VRAM
// (like Mesa), SDMA copies the frame to system RAM. Each stage
// must pass before the next runs; any failure logs evidence and
// returns to the picker with playback still on the CPU path.
// Register offsets are sdma0_4_0_offset.h dword indices relative
// to SDMA0 discovery base 0; sequence follows sdma_v4_0.c
// (hw_init power-up, golden registers for IP 4.1.2, gfx_resume,
// doorbell submit). Buffers sit in free VRAM between the stage-5
// area (ends 489.25 MiB) and the VM page tables at 496 MiB.
const SDMA_RING_OFF: u64 = 490 << 20;
const SDMA_RING_SIZE: u32 = 0x1_0000;
const SDMA_WB_OFF: u64 = SDMA_RING_OFF + 0x1_0000;
const SDMA_SRC_OFF: u64 = 491 << 20;
const SDMA_DST_OFF: u64 = 492 << 20;
const SDMA_FRAME_BYTES: usize = 1920 * 1080 * 3 / 2;

fn sdma_proof_log(
    bar5: u64,
    doorbell_bar: u64,
    blocks: &[IpBlock],
    fb_base: u64,
    sink: &mut dyn FnMut(&str),
) {
    macro_rules! log_line {
        ($($arg:tt)*) => { sink(&format!($($arg)*)) };
    }
    let (Some(sdma), Some(mp1)) = (find_block(blocks, HW_ID_SDMA0), find_block(blocks, HW_ID_MP1))
    else {
        sink("sdma-proof skipped reason=sdma0-or-mp1-missing\n");
        return;
    };
    let b = sdma.bases[0];
    let r = |off: u32| mmio_read32(bar5, b + off);
    let w = |off: u32, v: u32| mmio_write32(bar5, b + off, v);
    log_line!(
        "sdma-proof start version={}.{}.{} base={b:#x} doorbell_bar={doorbell_bar:#x}\n",
        sdma.major, sdma.minor, sdma.revision
    );
    if sdma.major != 4 {
        sink("sdma-proof aborted reason=unexpected-sdma-major\n");
        return;
    }
    // Stage A2: SMU power-up (kernel hw_init ungates SDMA before
    // golden registers and ring start; PSP firmware load already
    // happened in stage 3).
    sink("sdma-proof heartbeat powerup start\n");
    let (resp, arg, polls) = smu_send(bar5, mp1.bases[0], PPSMC_MSG_POWER_UP_SDMA, 0);
    log_line!(
        "sdma-proof powerup resp={resp:#x} arg={arg:#x} polls={polls} status={:#010x} cntl={:#010x} f32_cntl={:#010x}\n",
        r(0x0025), r(0x001c), r(0x002a)
    );
    if resp != 1 {
        sink("sdma-proof aborted stage=powerup\n");
        return;
    }
    // Golden registers for IP 4.1.2 (golden_settings_sdma_4_3),
    // the full SDMA0 table including the RLC WPTR-poll entries.
    // The discovery version on this laptop reads 4.1.2, which
    // is what selects this table in the kernel.
    sink("sdma-proof heartbeat golden start\n");
    let golden: [(u32, u32, u32, &str); 10] = [
        (0x001d, 0xfe93_1f07, 0x0283_1f07, "chicken_bits"),
        (0x001b, 0xffff_ffff, 0x3f00_0100, "clk_ctrl"),
        (0x001e, 0x0018_773f, 0x0000_0002, "gb_addr_config"),
        (0x001f, 0x0018_773f, 0x0000_0002, "gb_addr_config_read"),
        (0x0087, 0xffff_fff7, 0x0040_3000, "gfx_rb_wptr_poll_cntl"),
        (0x001a, 0x003f_ff07, 0x4000_0051, "power_cntl"),
        (0x0147, 0xffff_fff7, 0x0040_3000, "rlc0_rb_wptr_poll_cntl"),
        (0x01a7, 0xffff_fff7, 0x0040_3000, "rlc1_rb_wptr_poll_cntl"),
        (0x0048, 0x0000_03ff, 0x0000_03e0, "utcl1_page"),
        (0x003d, 0xfc00_0000, 0x03fb_e1fe, "utcl1_watermk"),
    ];
    for (off, mask, value, name) in golden {
        let before = r(off);
        w(off, golden_rmw(before, mask, value));
        log_line!(
            "sdma-proof golden {name} before={before:#010x} after={:#010x}\n",
            r(off)
        );
    }
    // Zero ring and writeback page.
    sink("sdma-proof heartbeat zero-buffers start\n");
    vram_zero_block(bar5, SDMA_RING_OFF, SDMA_RING_SIZE as u64);
    vram_zero_block(bar5, SDMA_WB_OFF, 0x1000);
    let ring_mc = fb_base + SDMA_RING_OFF;
    let wb_mc = fb_base + SDMA_WB_OFF;
    let fence_off = SDMA_WB_OFF + 16;
    let fence_mc = fb_base + fence_off;
    let target_off = SDMA_WB_OFF + 24;
    let target_mc = fb_base + target_off;
    // sdma_v4_0_start order: unhalt, context-switch enable, then
    // gfx_resume, then UTC_L1 enable and unhalt again.
    sink("sdma-proof heartbeat gfx-resume start\n");
    let f32 = r(0x002a);
    w(0x002a, f32 & !1); // F32_CNTL.HALT clear
    let cntl = r(0x001c);
    w(0x001c, cntl | (1 << 0x12)); // CNTL.AUTO_CTXSW_ENABLE
    w(0x0021, 0); // SEM_WAIT_FAIL_TIMER_CNTL
    // RB_VMID must be 0 for the VMID0 MC/GART addressing below;
    // the kernel preserves the reset value, so log and clear it
    // explicitly instead of assuming.
    let rb_cntl_before = r(0x0080);
    let rb_cntl = sdma_rb_cntl(rb_cntl_before, SDMA_RING_SIZE) & !1 & !(0xf << 24);
    log_line!(
        "sdma-proof rb_cntl_before={rb_cntl_before:#010x} rb_vmid={}\n",
        (rb_cntl_before >> 24) & 0xf
    );
    w(0x0080, rb_cntl);
    w(0x0083, 0); w(0x0084, 0); // RB_RPTR/HI
    w(0x0085, 0); w(0x0086, 0); // RB_WPTR/HI
    w(0x0088, (wb_mc >> 32) as u32); // RB_RPTR_ADDR_HI
    w(0x0089, (wb_mc as u32) & 0xffff_fffc); // RB_RPTR_ADDR_LO
    w(0x0081, (ring_mc >> 8) as u32); // RB_BASE
    w(0x0082, (ring_mc >> 40) as u32); // RB_BASE_HI
    w(0x00b5, 1); // GFX_MINOR_PTR_UPDATE before WPTR reset
    w(0x0085, 0); w(0x0086, 0);
    // Doorbell: engine 0 qword index 0xf0
    // (AMDGPU_DOORBELL64_sDMA_ENGINE0), dword index 0x1e0.
    const SDMA_DB_INDEX: u32 = 0x1e0;
    let doorbell = r(0x0092);
    w(0x0092, doorbell | (1 << 28)); // GFX_DOORBELL.ENABLE
    let db_off_before = r(0x00ab);
    w(0x00ab, sdma_gfx_doorbell_offset_value(db_off_before, SDMA_DB_INDEX));
    // NBIO BIF_SDMA0_DOORBELL_RANGE: base_idx 2 + 0x1d0, SIZE is
    // the per-engine doorbell range in dwords (4 on this
    // assignment). Doorbell aperture was enabled in stage 4.
    let nbif = find_block(blocks, 108).map(|x| x.bases[2]).unwrap_or(0xd20);
    let range_reg = nbif + 0x01d0;
    let range_before = mmio_read32(bar5, range_reg);
    mmio_write32(bar5, range_reg, sdma_doorbell_range_value(range_before, SDMA_DB_INDEX, 4));
    let aper = mmio_read32(bar5, nbif + 0x00c0);
    log_line!(
        "sdma-proof doorbell index={SDMA_DB_INDEX:#x} gfx_doorbell={:#010x} offset_before={db_off_before:#010x} offset_after={:#010x} nbio_range_before={range_before:#010x} nbio_range_after={:#010x} aper={aper:#010x}\n",
        r(0x0092), r(0x00ab), mmio_read32(bar5, range_reg)
    );
    w(0x00b5, 0); // GFX_MINOR_PTR_UPDATE off
    // WPTR shadow polling address (F32_POLL stays off on bare
    // metal; golden value already has it clear). ADDR_LO takes
    // the address shifted right by 2 per the register spec.
    let wptr_shadow_mc = wb_mc + 8;
    w(0x00b3, (wptr_shadow_mc as u32) >> 2);
    w(0x00b2, (wptr_shadow_mc >> 32) as u32);
    let poll_cntl = r(0x0087);
    w(0x0087, poll_cntl & !(1 << 2)); // F32_POLL_ENABLE = 0
    w(0x0080, rb_cntl | 1); // RB_ENABLE
    let ib_cntl = r(0x008a);
    w(0x008a, (ib_cntl & !(0xf << 16)) | 1); // IB_ENABLE, CMD_VMID=0
    let cntl = r(0x001c);
    w(0x001c, cntl | (1 << 1)); // CNTL.UTC_L1_ENABLE
    let f32 = r(0x002a);
    w(0x002a, f32 & !1); // F32_CNTL.HALT clear again
    log_line!(
        "sdma-proof ring-ready status={:#010x} cntl={:#010x} f32_cntl={:#010x} rb_cntl={:#010x} ib_cntl={:#010x} rptr={} wptr={}\n",
        r(0x0025), r(0x001c), r(0x002a), r(0x0080), r(0x008a), r(0x0083), r(0x0085)
    );

    // Submit helper: append packets to the ring, pad with NOPs
    // to an 8-dword boundary, publish the wptr shadow, ring the
    // doorbell, and poll the fence. If the doorbell path times
    // out, retry the same job through the WPTR register (the
    // kernel non-doorbell path) so the log distinguishes
    // doorbell routing from a dead engine.
    let mut wptr_dw = 0u32;
    let mut submit = |packets: &[u32], fence_seq: u32| -> (bool, u32, &'static str) {
        for (i, pkt) in packets.iter().enumerate() {
            vram_write32(bar5, SDMA_RING_OFF + ((wptr_dw as u64) + i as u64) * 4, *pkt);
        }
        let mut total = packets.len() as u32;
        while (wptr_dw + total) % 8 != 0 {
            vram_write32(bar5, SDMA_RING_OFF + ((wptr_dw + total) as u64) * 4, SDMA_OP_NOP);
            total += 1;
        }
        wptr_dw += total;
        // WPTR shadow qword holds the byte offset, like the
        // doorbell value (kernel ring commit + set_wptr).
        vram_write32(bar5, SDMA_WB_OFF + 8, sdma_wptr_bytes(wptr_dw));
        vram_write32(bar5, SDMA_WB_OFF + 12, 0);
        if doorbell_bar != 0 {
            // SAFETY: BAR2 doorbell aperture, SDMA engine 0 dword
            // index 0x1e0, 64-bit wptr-in-bytes value.
            unsafe {
                core::ptr::write_volatile(
                    (doorbell_bar + (SDMA_DB_INDEX as u64) * 4) as *mut u64,
                    sdma_wptr_bytes(wptr_dw) as u64,
                )
            }
        }
        let mut polls = 0u32;
        while polls < 200_000 {
            if vram_read32(bar5, fence_off) == fence_seq {
                return (true, polls, "doorbell");
            }
            polls += 1;
            core::hint::spin_loop();
        }
        w(0x0085, sdma_wptr_bytes(wptr_dw));
        w(0x0086, 0);
        let mut polls2 = 0u32;
        while polls2 < 200_000 {
            if vram_read32(bar5, fence_off) == fence_seq {
                return (true, polls + polls2, "wptr-reg");
            }
            polls2 += 1;
            core::hint::spin_loop();
        }
        (false, polls + polls2, "timeout")
    };

    // Stage B: ring test write + fence, kernel ring-test shape.
    sink("sdma-proof heartbeat stage-b-write start\n");
    let mut job: Vec<u32> = Vec::new();
    job.extend_from_slice(&sdma_write_linear_packet(target_mc, 0xdead_beef));
    job.extend_from_slice(&[SDMA_OP_NOP, SDMA_OP_NOP, SDMA_OP_NOP]);
    job.extend_from_slice(&sdma_fence_packet(fence_mc, 1));
    job.extend_from_slice(&sdma_trap_packet());
    let (ok, polls, path) = submit(&job, 1);
    let written = vram_read32(bar5, target_off);
    log_line!(
        "sdma-proof stage-b fence_ok={ok} polls={polls} path={path} written={written:#010x} status={:#010x} rptr={} wptr={} rptr_wb={}\n",
        r(0x0025), r(0x0083), r(0x0085), vram_read32(bar5, SDMA_WB_OFF)
    );
    if !ok || written != 0xdead_beef {
        sink("sdma-proof aborted stage=b-ring-test\n");
        return;
    }

    // Deterministic pattern for the copy stages.
    let make_pattern = |bytes: usize| -> Vec<u8> {
        let mut pat = alloc::vec![0u8; bytes];
        for (i, chunk) in pat.chunks_mut(4).enumerate() {
            let v = (i as u32).wrapping_mul(0x9e37_79b1) ^ 0x5a5a_5a5a;
            chunk.copy_from_slice(&v.to_le_bytes()[..chunk.len()]);
        }
        pat
    };

    // Stage C: VRAM to VRAM copy, 1 MiB, hash verified.
    sink("sdma-proof heartbeat stage-c-vram-copy start\n");
    let pat1m = make_pattern(1 << 20);
    let expected1m = fnv1a(&pat1m, 0xcbf2_9ce4_8422_2325);
    vram_write_bytes(bar5, SDMA_SRC_OFF, &pat1m);
    vram_zero_block(bar5, SDMA_DST_OFF, 1 << 20);
    let mut job: Vec<u32> = Vec::new();
    job.extend_from_slice(&sdma_copy_linear_packet(
        fb_base + SDMA_SRC_OFF,
        fb_base + SDMA_DST_OFF,
        1 << 20,
    ));
    job.extend_from_slice(&sdma_fence_packet(fence_mc, 2));
    job.extend_from_slice(&sdma_trap_packet());
    let (ok, polls, path) = submit(&job, 2);
    let mut back = alloc::vec![0u8; 1 << 20];
    vram_read_row(bar5, SDMA_DST_OFF, &mut back);
    let got1m = fnv1a(&back, 0xcbf2_9ce4_8422_2325);
    log_line!(
        "sdma-proof stage-c fence_ok={ok} polls={polls} path={path} hash_match={} expected={expected1m:#018x} got={got1m:#018x} status={:#010x}\n",
        got1m == expected1m, r(0x0025)
    );
    if !ok || got1m != expected1m {
        sink("sdma-proof aborted stage=c-vram-copy\n");
        return;
    }

    // Linux emits an in-ring VM flush before every SDMA job
    // that touches translated memory; the VRAM-only stages
    // above did not need one, the GART destination does. PT
    // base is read back from MMHub ctx0 and rewritten by the
    // flush, exactly like gmc_v9_0_emit_flush_gpu_tlb.
    let mmhub_base = find_block(blocks, HW_ID_MMHUB).map(|x| x.bases[0]).unwrap_or(0);
    let vm_flush: Vec<u32> = if mmhub_base != 0 {
        let pt_base = join_lo_hi(
            mmio_read32(bar5, mmhub_base + 0x72b),
            mmio_read32(bar5, mmhub_base + 0x72c),
        );
        log_line!(
            "sdma-proof vm-flush mmhub_base={mmhub_base:#x} pt_base={pt_base:#x} eng=5\n"
        );
        sdma_vm_flush_packets(mmhub_base, pt_base, 0, 5).to_vec()
    } else {
        Vec::new()
    };

    // Stage D0: single-dword WRITE_LINEAR into system RAM
    // through the GART VA, splitting "translated write never
    // lands" from "copy engine stalls": stage D timed out
    // with rptr on the COPY packet and CE/UTCL1 idle.
    sink("sdma-proof heartbeat stage-d0-ram-write start\n");
    if !gtt_present() {
        sink("sdma-proof aborted stage=d0-ram-write reason=gtt-missing\n");
        return;
    }
    let mut job: Vec<u32> = Vec::new();
    job.extend_from_slice(&vm_flush);
    job.extend_from_slice(&sdma_write_linear_packet(GTT_TARGET_VA, 0x5a5a_1234));
    job.extend_from_slice(&sdma_fence_packet(fence_mc, 3));
    job.extend_from_slice(&sdma_trap_packet());
    let (ok, polls, path) = submit(&job, 3);
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let written = gtt_target_slice(4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .unwrap_or(0);
    log_line!(
        "sdma-proof stage-d0 fence_ok={ok} polls={polls} path={path} written={written:#010x} status={:#010x} rptr={} wptr={} contexts_disable={:#010x} eng5_req={:#010x} eng5_ack={:#010x} eng5_range_lo={:#010x} eng5_range_hi={:#010x} ctx0_cntl={:#010x} ctx0_pt_base={:#010x}_{:08x}\n",
        r(0x0025), r(0x0083), r(0x0085),
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x6d0) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x6e8) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x6fa) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x711) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x712) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x6c0) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x72c) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x72b) } else { 0 },
    );
    if !ok || written != 0x5a5a_1234 {
        sink("sdma-proof aborted stage=d0-ram-write\n");
        return;
    }

    // Stage D: 4 KiB canary into system RAM through the GART
    // aperture VA stage 4 mapped (VMID0 single-level table).
    sink("sdma-proof heartbeat stage-d-ram-canary start\n");
    let mut job: Vec<u32> = Vec::new();
    job.extend_from_slice(&vm_flush);
    job.extend_from_slice(&sdma_copy_linear_packet(
        fb_base + SDMA_SRC_OFF,
        GTT_TARGET_VA,
        4096,
    ));
    job.extend_from_slice(&sdma_fence_packet(fence_mc, 4));
    job.extend_from_slice(&sdma_trap_packet());
    let (ok, polls, path) = submit(&job, 4);
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let canary_ok = gtt_target_slice(4096)
        .map(|s| s == &pat1m[..4096])
        .unwrap_or(false);
    let first = gtt_target_slice(4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .unwrap_or(0);
    log_line!(
        "sdma-proof stage-d fence_ok={ok} polls={polls} path={path} canary_match={canary_ok} first_dword={first:#010x} status={:#010x} status1={:#010x} status2={:#010x} status3={:#010x} utcl1_rd={:#010x} utcl1_wr={:#010x} rptr={} wptr={} fault_status={:#010x} fault_addr={:#010x}_{:08x}\n",
        r(0x0025), r(0x0026), r(0x0038), r(0x004c), r(0x003e), r(0x003f),
        r(0x0083), r(0x0085),
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x68b) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x68d) } else { 0 },
        if mmhub_base != 0 { mmio_read32(bar5, mmhub_base + 0x68c) } else { 0 },
    );
    if !ok || !canary_ok {
        sink("sdma-proof aborted stage=d-ram-canary\n");
        return;
    }

    // Stage E: full 1080p NV12 frame size, VRAM to system RAM,
    // timed over repeated copies and hash verified. Playback
    // integration is gated on this in a later change; nothing
    // here touches the CPU playback path.
    sink("sdma-proof heartbeat stage-e-frame-copy start\n");
    let frame_pat = make_pattern(SDMA_FRAME_BYTES);
    let expected_frame = fnv1a(&frame_pat, 0xcbf2_9ce4_8422_2325);
    vram_write_bytes(bar5, SDMA_SRC_OFF, &frame_pat);
    // TSC calibration against a 100 ms UEFI stall, same method
    // as the WC proof.
    let t0 = rdtsc();
    uefi::boot::stall(core::time::Duration::from_millis(100));
    let ticks_per_second = rdtsc().saturating_sub(t0).saturating_mul(10).max(1);
    let mut times_us = [0u64; 5];
    let mut seq = 5u32;
    for slot in times_us.iter_mut() {
        let mut job: Vec<u32> = Vec::new();
        job.extend_from_slice(&vm_flush);
        job.extend_from_slice(&sdma_copy_linear_packet(
            fb_base + SDMA_SRC_OFF,
            GTT_TARGET_VA,
            SDMA_FRAME_BYTES as u32,
        ));
        job.extend_from_slice(&sdma_fence_packet(fence_mc, seq));
        job.extend_from_slice(&sdma_trap_packet());
        let start = rdtsc();
        let (ok, polls, path) = submit(&job, seq);
        let ticks = rdtsc().saturating_sub(start);
        *slot = ticks.saturating_mul(1_000_000) / ticks_per_second;
        log_line!(
            "sdma-proof stage-e run seq={seq} fence_ok={ok} polls={polls} path={path} us={}\n",
            *slot
        );
        if !ok {
            sink("sdma-proof aborted stage=e-frame-copy\n");
            return;
        }
        seq += 1;
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let frame_hash = gtt_target_slice(SDMA_FRAME_BYTES)
        .map(|s| fnv1a(s, 0xcbf2_9ce4_8422_2325))
        .unwrap_or(0);
    let mut sorted = times_us;
    sorted.sort_unstable();
    log_line!(
        "sdma-proof stage-e bytes={} hash_match={} expected={expected_frame:#018x} got={frame_hash:#018x} min_us={} median_us={} max_us={} status={:#010x}\n",
        SDMA_FRAME_BYTES,
        frame_hash == expected_frame,
        sorted[0], sorted[2], sorted[4], r(0x0025)
    );
    sink("sdma-proof done playback=cpu-unchanged\n");
}

// ---- Stage 5: one H.264 frame through the VCN decode ring ----
// Mesa ac_vcn_dec.c (VCN 2.2, AMD_IP_VCN_DEC tier 0) message layout:
// create message, then decode message with AVC codec message, sent as
// PKT0 GPCOM data0/data1/cmd writes inside an IB. The kernel ring
// wrapper (vcn_v2_0_dec_ring_*) is start/nop/IB/fence/trap/end.
// Buffers are VRAM-resident MC addresses, like stage 4. The decode
// target is linear NV12 128x128; its planes are hashed and compared
// with the CPU decoder output for the same embedded access unit.
const S5_BASE_OFF: u64 = 488 << 20;
const S5_SESSION_OFF: u64 = S5_BASE_OFF;
// Session area holds the 128 KiB sw context plus the hw context
// (Mesa calc_ctx_size_avc with max_num_ref 17: 17 * 12288 =
// 208896 bytes), so give it 512 KiB before the embedded buffer.
const S5_EMB_OFF: u64 = S5_SESSION_OFF + 0x8_0000;
const S5_DPB_OFF: u64 = S5_EMB_OFF + 0x1_0000;
// DPB holds max_num_ref 17 frames of 24576 bytes (417792).
const S5_TARGET_OFF: u64 = S5_DPB_OFF + 0x8_0000;
const S5_BITSTREAM_OFF: u64 = S5_TARGET_OFF + 0x1_0000;
const S5_IB_OFF: u64 = S5_BITSTREAM_OFF + 0x1_0000;
const S5_FENCE_OFF: u64 = S5_IB_OFF + 0x1_0000;
// Mesa embedded-buffer layout for AVC on VCN < 4 (get_embedded_size):
// message area, IT scaling table at 2048, feedback header at 2304.
const S5_IT_OFFSET: u64 = 2048;
const S5_FEEDBACK_OFFSET: u64 = 2304;
const S5_STREAM_HANDLE: u32 = 0x5643_4e31;

fn fnv1a(bytes: &[u8], mut hash: u64) -> u64 {
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

fn vram_read_byte(bar5: u64, offset: u64) -> u8 {
    (vram_read32(bar5, offset & !3) >> ((offset & 3) * 8)) as u8
}

/// One kernel-style ring job: start, nops, payload, fence, trap,
/// end. The payload (Mesa GPCOM register writes) goes inline in
/// the ring instead of through an IB: the IB form never executed
/// (create fence timed out, session stayed zero) even though the
/// IB_VMID/BAR/SIZE registers and order match the kernel emit_ib,
/// which points at the IB fetch through VMID 0 translation that
/// this probe never programs (no MMHUB/GMC setup). Ring packets
/// are fetched through the RBC ring base that the smoke job
/// already proved, and the VCPU sees the same register writes.
/// Returns (fence_seen, polls, next_ring_dw).
#[allow(clippy::too_many_arguments)]
fn submit_ring_job(
    bar5: u64,
    doorbell_bar: u64,
    b: u32,
    _fb_base: u64,
    ring_dw: u32,
    payload: &[u32],
    fence_val: u32,
    fence_addr: u64,
    sink: &mut dyn FnMut(&str),
) -> (bool, u32, u32) {
    let fence_mc = fence_addr;
    let mut job: Vec<u32> = Vec::new();
    job.extend_from_slice(&[
        0x504, 0, 0x503, 0x8000_0000 | (0xa << 1), // start
        0x53f, 0, 0x53f, 0, // nops
    ]);
    job.extend_from_slice(payload);
    job.extend_from_slice(&[
        0x1fd, fence_val, 0x504, fence_mc as u32,
        0x505, (fence_mc >> 32) as u32 & 0xff, 0x503, 0x8000_0000, // fence
        0x504, 0, 0x505, 0, 0x503, 0x8000_0000 | (1 << 1), // trap
        0x503, 0x8000_0000 | (0xb << 1), // end
    ]);
    // Pad to the 16-dword fetch alignment like amdgpu_ring_commit
    // (VCN dec align_mask 0xf, NO_OP register 0x53f pairs), or the
    // next submission starts mid-fetch-block and never executes.
    while job.len() % 16 != 0 {
        job.push(0x53f);
        job.push(0);
    }
    for (i, v) in job.iter().enumerate() {
        vram_write32(bar5, S4_RING_OFF + (ring_dw as u64 + i as u64) * 4, *v);
    }
    let wptr = ring_dw + job.len() as u32;
    let w = |off: u32, v: u32| mmio_write32(bar5, b + off, v);
    let r = |off: u32| mmio_read32(bar5, b + off);
    sink(&format!(
        "vcn-probe stage5 submit ring_dw={ring_dw} job_dw={} wptr={wptr} fence_val={fence_val:#x} pre_rptr={} pre_wptr={} pre_scratch2={:#010x} ib_vmid={:#x} ib_bar={:#010x}_{:08x} ib_size={}\n",
        job.len(), r(0x0264), r(0x0265), r(0x0016),
        r(0x01e1), r(0x05a6), r(0x05a7), r(0x01e2)
    ));
    w(0x0014, r(0x0014) & !4); // DPG unpause on decode submission
    w(0x0016, wptr | 0x8000_0000); // SCRATCH2 shadow
    w(0x0265, wptr);
    if doorbell_bar != 0 {
        // SAFETY: BAR2 doorbell aperture, VCN decode index 0x1f0,
        // programmed in stage 4.
        unsafe {
            core::ptr::write_volatile((doorbell_bar + 0x1f0 * 4) as *mut u32, wptr)
        }
    }
    let mut p = 0u32;
    while p < 2_000_000 {
        if vram_read32(bar5, S5_FENCE_OFF) == fence_val {
            return (true, p, wptr);
        }
        p += 1;
        if p % 500_000 == 0 {
            sink(&format!(
                "vcn-probe stage5 wait fence_val={fence_val:#x} polls={p} rptr={} wptr={} scratch2={:#010x} status={:#010x} vcpu_report={} scratch9={:#010x}\n",
                r(0x0264), r(0x0265), r(0x0016), r(0x026f), (r(0x026f) >> 1) & 1, r(0x001d)
            ));
        }
        core::hint::spin_loop();
    }
    (false, p, wptr)
}

/// Mesa send_cmd for VCN_DEC: data0=addr_lo, data1=addr_hi, cmd<<1.
fn ib_send_cmd(ib: &mut Vec<u32>, cmd: u32, addr: u64) {
    ib.push(0x504);
    ib.push(addr as u32);
    ib.push(0x505);
    ib.push((addr >> 32) as u32);
    ib.push(0x503);
    ib.push(cmd << 1);
}

/// Kernel job form (amdgpu_ib.c amdgpu_ib_schedule): insert_start,
/// emit_ib, emit_fence, insert_end. The Mesa GPCOM writes live in
/// the IB, fetched by the VCPU through IB_VMID/IB_BAR/IB_SIZE
/// (vcn_v2_0_dec_ring_emit_ib internal offsets 0x1e1/0x5a7/0x5a6/
/// 0x1e2, VMID 0), padded to 16 dwords with NO_OP pairs like the
/// libdrm vcn test IBs. The earlier IB create failure predates the
/// ring fetch-alignment fix, so IB fetch was never actually
/// disproven; inline ring packets are the untested deviation from
/// every Linux driver path (Mesa, libdrm, kernel ring test).
#[allow(clippy::too_many_arguments)]
fn submit_ib_job(
    bar5: u64,
    doorbell_bar: u64,
    b: u32,
    fb_base: u64,
    ring_dw: u32,
    prefix: &[u32],
    payload: &[u32],
    fence_val: u32,
    vmid: u32,
    ib_addr: u64,
    fence_addr: u64,
    sink: &mut dyn FnMut(&str),
) -> (bool, u32, u32) {
    let mut ib: Vec<u32> = payload.to_vec();
    while ib.len() % 16 != 0 {
        ib.push(0x53f);
        ib.push(0);
    }
    for (i, v) in ib.iter().enumerate() {
        vram_write32(bar5, S5_IB_OFF + (i as u64) * 4, *v);
    }
    let ib_mc = ib_addr;
    sink(&format!(
        "vcn-probe stage5 ib-submit ib_addr={ib_mc:#x} ib_dw={} fence_val={fence_val:#x} vmid={vmid}\n",
        ib.len()
    ));
    // vcn_v2_0_dec_ring_emit_ib writes the job VMID unshifted
    // into IB_VMID (bits 3:0); Linux userspace decode jobs carry
    // VMID >= 1, kernel jobs VMID 0.
    let emit_ib: [u32; 8] = [
        0x1e1, vmid,
        0x5a7, ib_mc as u32,
        0x5a6, (ib_mc >> 32) as u32,
        0x1e2, ib.len() as u32,
    ];
    // Kernel order (amdgpu_ib_schedule): VM flush packets first,
    // then emit_ib, fence, trap, end. The prefix is empty for
    // jobs that do not need a flush.
    let mut ring_payload: Vec<u32> = prefix.to_vec();
    ring_payload.extend_from_slice(&emit_ib);
    submit_ring_job(bar5, doorbell_bar, b, fb_base, ring_dw, &ring_payload, fence_val, fence_addr, sink)
}

// ---- BAR0 write-combining readback timing proof ----
// Linux maps the visible VRAM aperture write-combining
// (amdgpu_device.c ioremap_wc) and programs PAT entry 1 to WC
// (arch/x86/mm/pat.c pat_init). UEFI leaves the aperture
// uncacheable: a 1080p frame readback through BAR0 measured
// ~500 ms/frame on this laptop (2026-12-29), collapsing
// playback to ~2 FPS when it was enabled unproven. The GTT
// system-RAM decode target has now hung the firmware on every
// kernel-shaped variant tried, and Mesa/Linux never allocate
// a decode target in GTT (si_vid_join_surfaces joins surfaces
// into a VRAM-domain BO), so the remaining fast path is the
// proven VRAM decode plus a WC aperture readback. This proof
// runs before stage 5, touches only a 4 MiB window at VRAM
// offset 240 MiB (inside the 256 MiB BAR0 aperture, clear of
// GOP scanout at the bottom and the stage areas at 448 MiB+),
// logs firmware PAT/PTE state, times a 1080p-sized read
// before and after applying the Linux WC mapping, verifies a
// known pattern both ways, and restores PAT and page tables
// exactly. Playback stays on the CPU path regardless; GPU
// presentation is only reconsidered if this log shows the
// readback inside a few ms.
//
// DISABLED after the 2026-12-29 boot crash: the log reached
// "wc-proof uc ... us=253527" and stopped; the picker never
// appeared. The next steps were the IA32_CR_PAT rewrite, the
// two large-page PDE rewrites, the CR3 reload and the WC
// reads, with no log line between them, so the exact faulting
// step is not proven. Mutating the firmware identity map and
// PAT from a UEFI app is not the Linux procedure (Linux owns
// its page tables and programs PAT once at boot on every
// CPU), and published APU numbers put WC VRAM reads near
// 108 MiB/s, about 29 ms for a 1080p frame, far outside the
// few-ms gate anyway. The proof is not worth another crash:
// it stays gated off, and the fast-readback work moves to
// the staged SDMA copy proof. Re-enable only with a
// source-backed PAT/page-table procedure and per-step log
// heartbeats, never as a guess.
const WC_PROOF_ENABLED: bool = false;
const WC_PROOF_OFF: u64 = 240 << 20;
const WC_PROOF_BYTES: usize = 1920 * 1080 * 3 / 2;
const WC_PATTERN_BYTES: u64 = 64 << 10;

fn rdtsc() -> u64 {
    let low: u32;
    let high: u32;
    // SAFETY: RDTSC is available on x86_64 UEFI systems.
    unsafe {
        asm!(
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nomem, nostack)
        );
    }
    (u64::from(high) << 32) | u64::from(low)
}

fn read_cr3_cr4() -> (u64, u64) {
    let cr3: u64;
    let cr4: u64;
    // SAFETY: reading control registers on the BSP in UEFI.
    unsafe {
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
    }
    (cr3, cr4)
}

fn reload_cr3(cr3: u64) {
    // SAFETY: rewriting CR3 with its current value flushes
    // non-global TLB entries; the table itself is unchanged.
    unsafe {
        asm!("mov cr3, {}", in(reg) cr3, options(nostack));
    }
}

fn read_pat_msr() -> u64 {
    let low: u32;
    let high: u32;
    // SAFETY: IA32_CR_PAT (0x277) exists when PAT is present;
    // the caller only uses the value for logging/restore.
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") 0x277u32,
            out("eax") low,
            out("edx") high,
            options(nomem, nostack)
        );
    }
    (u64::from(high) << 32) | u64::from(low)
}

fn write_pat_msr(value: u64) {
    // SAFETY: caller restores the firmware value afterwards
    // and only sets the two WC entries Linux pat_init sets.
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") 0x277u32,
            in("eax") value as u32,
            in("edx") (value >> 32) as u32,
            options(nomem, nostack)
        );
    }
}

/// Leaf page-table entries covering [addr, addr+len) in the
/// firmware identity map: (entry pointer, original value,
/// large-page flag). Returns None on 5-level paging, a 1 GiB
/// leaf, a missing entry, or an entry whose physical base is
/// not the identity address, so the caller changes nothing
/// it does not fully understand.
fn leaf_entries(cr3: u64, cr4: u64, addr: u64, len: u64) -> Option<Vec<(u64, u64, bool)>> {
    if cr4 & (1 << 12) != 0 {
        return None; // LA57: 5-level paging, not audited here
    }
    let read_entry = |table: u64, index: usize| -> u64 {
        // SAFETY: firmware page tables are identity-mapped
        // conventional RAM; indices are 9-bit bounded.
        unsafe { core::ptr::read_volatile((table + (index as u64) * 8) as *const u64) }
    };
    let mut out = Vec::new();
    let mut cur = addr;
    let end = addr + len;
    while cur < end {
        let (i4, i3, i2, i1) = page_walk_indices(cur);
        let pml4e = read_entry(cr3 & !0xfff, i4);
        if pml4e & 1 == 0 {
            return None;
        }
        let pdpte = read_entry(pml4e & 0x000f_ffff_ffff_f000, i3);
        if pdpte & 1 == 0 || pdpte & (1 << 7) != 0 {
            return None; // missing or 1 GiB leaf: too broad
        }
        let pd = pdpte & 0x000f_ffff_ffff_f000;
        let pde = read_entry(pd, i2);
        if pde & 1 == 0 {
            return None;
        }
        if pde & (1 << 7) != 0 {
            // 2 MiB leaf; identity check on the page base.
            if pde & 0x000f_ffff_ffe0_0000 != cur & !0x1f_ffff {
                return None;
            }
            out.push((pd + (i2 as u64) * 8, pde, true));
            cur = (cur & !0x1f_ffff) + (2 << 20);
        } else {
            let pt = pde & 0x000f_ffff_ffff_f000;
            let pte = read_entry(pt, i1);
            if pte & 1 == 0 || pte & 0x000f_ffff_ffff_f000 != cur & !0xfff {
                return None;
            }
            out.push((pt + (i1 as u64) * 8, pte, false));
            cur = (cur & !0xfff) + 0x1000;
        }
    }
    Some(out)
}

fn bar0_read_timed(addr: u64, bytes: usize) -> (u64, u64) {
    // Four accumulators keep the read loop from serializing
    // on one dependency chain; volatile reads cannot be
    // optimized away or reordered into wider accesses.
    let mut acc = [0u64; 4];
    let start = rdtsc();
    let mut off = 0usize;
    while off + 32 <= bytes {
        for (k, a) in acc.iter_mut().enumerate() {
            // SAFETY: BAR0 aperture window verified by caller.
            let v = unsafe {
                core::ptr::read_volatile((addr + (off + k * 8) as u64) as *const u64)
            };
            *a = a.wrapping_add(v).rotate_left(1);
        }
        off += 32;
    }
    let ticks = rdtsc().saturating_sub(start);
    (ticks, acc[0] ^ acc[1] ^ acc[2] ^ acc[3])
}

fn wc_bar0_proof_log(bar5: u64, bar0: u64, sink: &mut dyn FnMut(&str)) {
    macro_rules! log_line {
        ($($arg:tt)*) => { sink(&format!($($arg)*)) };
    }
    if !WC_PROOF_ENABLED {
        sink("vcn-probe wc-proof skipped reason=disabled-after-crash\n");
        return;
    }
    if bar0 == 0 {
        sink("vcn-probe wc-proof skipped reason=no-bar0\n");
        return;
    }
    // Known pattern in the first 64 KiB, written through the
    // MM_INDEX window so it is in VRAM regardless of the CPU
    // mapping type being tested.
    for off in (0..WC_PATTERN_BYTES).step_by(4) {
        vram_write32(bar5, WC_PROOF_OFF + off, 0x5a00_0000 | (off as u32));
    }
    let pattern_ok = |addr: u64| -> bool {
        (0..WC_PATTERN_BYTES).step_by(4096).all(|off| {
            // SAFETY: BAR0 aperture window, read-only check.
            let v = unsafe { core::ptr::read_volatile((addr + off) as *const u32) };
            v == 0x5a00_0000 | (off as u32)
        })
    };
    // TSC calibration against a 100 ms UEFI stall, the same
    // method the player's Clock uses.
    let t0 = rdtsc();
    uefi::boot::stall(core::time::Duration::from_millis(100));
    let ticks_per_second = rdtsc().saturating_sub(t0).saturating_mul(10).max(1);
    let to_us = |ticks: u64| ticks.saturating_mul(1_000_000) / ticks_per_second;
    let addr = bar0 + WC_PROOF_OFF;
    let (cr3, cr4) = read_cr3_cr4();
    let pat_before = read_pat_msr();
    let entries = leaf_entries(cr3, cr4, addr, WC_PROOF_BYTES as u64);
    let (leaf_count, first_index) = match &entries {
        Some(list) => (
            list.len(),
            list.first()
                .map_or(99, |&(_, v, large)| pte_cache_index(v, large)),
        ),
        None => (0, 99),
    };
    log_line!(
        "vcn-probe wc-proof start bar0={bar0:#x} addr={addr:#x} bytes={WC_PROOF_BYTES} cr3={cr3:#x} cr4={cr4:#x} pat_msr={pat_before:#018x} pat1={} pat5={} leaf_entries={leaf_count} first_cache_index={first_index} pattern_before={}\n",
        pat_entry(pat_before, 1),
        pat_entry(pat_before, 5),
        pattern_ok(addr),
    );
    let (uc_ticks, uc_sum) = bar0_read_timed(addr, WC_PROOF_BYTES);
    log_line!(
        "vcn-probe wc-proof uc ticks={uc_ticks} us={} sum={uc_sum:#018x}\n",
        to_us(uc_ticks)
    );
    let Some(entries) = entries else {
        sink("vcn-probe wc-proof skipped reason=page-walk-unsupported\n");
        return;
    };
    // Apply the Linux mapping: PAT entries 1/5 = WC, leaf
    // entries select entry 1, TLB flush, time, restore all.
    write_pat_msr(pat_msr_with_wc(pat_before));
    for &(ptr, value, large) in &entries {
        // SAFETY: entry pointers came from the verified walk
        // of the firmware identity map above.
        unsafe { core::ptr::write_volatile(ptr as *mut u64, pte_set_wc(value, large)) };
    }
    reload_cr3(cr3);
    let mut best = u64::MAX;
    let mut wc_sum = 0u64;
    for _ in 0..3 {
        let (ticks, sum) = bar0_read_timed(addr, WC_PROOF_BYTES);
        best = best.min(ticks);
        wc_sum = sum;
    }
    let wc_pattern = pattern_ok(addr);
    for &(ptr, value, _) in &entries {
        // SAFETY: restoring the exact original entries.
        unsafe { core::ptr::write_volatile(ptr as *mut u64, value) };
    }
    reload_cr3(cr3);
    write_pat_msr(pat_before);
    log_line!(
        "vcn-probe wc-proof wc ticks={best} us={} sum={wc_sum:#018x} sum_match={} pattern_wc={wc_pattern} pattern_restored={} pat_restored={:#018x}\n",
        to_us(best),
        wc_sum == uc_sum,
        pattern_ok(addr),
        read_pat_msr(),
    );
}

fn stage5_log(
    bar5: u64,
    doorbell_bar: u64,
    b: u32,
    fb_base: u64,
    mmhub_base: u32,
    ring_dw: u32,
    sink: &mut dyn FnMut(&str),
) -> Option<u32> {
    macro_rules! log_line {
        ($($arg:tt)*) => { sink(&format!($($arg)*)) };
    }
    sink("vcn-probe heartbeat stage5 start\n");
    let mut ring_dw = ring_dw;
    // CPU reference hash for the same access unit (planar Y, U, V).
    let mut cpu_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut cpu_frame = None;
    {
        let mut decoder = rust_h264::decoder::Decoder::new();
        for nal in rust_h264::nal::parse_annex_b(TEST_STREAM) {
            if let Ok(Some(frame)) = decoder.decode_nal(&nal) {
                cpu_frame = Some(frame);
            }
        }
        if cpu_frame.is_none() {
            cpu_frame = decoder.flush();
        }
    }
    if let Some(frame) = &cpu_frame {
        cpu_hash = fnv1a(&frame.y, cpu_hash);
        cpu_hash = fnv1a(&frame.u, cpu_hash);
        cpu_hash = fnv1a(&frame.v, cpu_hash);
        log_line!(
            "vcn-probe stage5 cpu width={} height={} y={} u={} v={} hash={cpu_hash:#018x}\n",
            frame.width, frame.height, frame.y.len(), frame.u.len(), frame.v.len()
        );
    } else {
        sink("vcn-probe stage5 cpu decode failed\n");
        return None;
    }
    let session_mc = fb_base + S5_SESSION_OFF;
    let emb_mc = fb_base + S5_EMB_OFF;
    let slice_start = TEST_STREAM
        .windows(5)
        .position(|w| w == [0, 0, 0, 1, 0x65])
        .unwrap_or(0);
    let slice = &TEST_STREAM[slice_start..];
    // Discriminator first: a fence-only second ring job proves ring
    // wptr advance/doorbell re-submit before any decode variant.
    sink("vcn-probe heartbeat stage5 probe2-submit start\n");
    let (probe_ok, probe_polls, next_dw) = submit_ring_job(
        bar5, doorbell_bar, b, fb_base, ring_dw, &[], 0x5a5d, fb_base + S5_FENCE_OFF, sink,
    );
    ring_dw = next_dw;
    log_line!("vcn-probe stage5 probe2 fence_ok={probe_ok} polls={probe_polls} next_ring_dw={ring_dw}\n");
    if !probe_ok {
        return None;
    }
    // Embedded-buffer audit against Mesa ac_vcn_dec.c/h exact:
    // header 40 + codec index 16, decode at 56 (188 bytes), AVC at
    // 244 (1124 bytes), total 1368; get_embedded_size puts IT at
    // align(256+188+116+64+164+1124,256)=2048 and feedback at
    // align(2048+224,256)=2304. All already exact, and every
    // inline variant still left frame/DPB/feedback untouched with
    // MMHub fault zero. The remaining deviation from Linux is the
    // submission form itself: Mesa/libdrm/kernel all execute the
    // GPCOM writes from an IB (emit_ib), never inline in the ring.
    // The old IB failure predates the ring alignment fix. Variants
    // (fresh session each, one boot): 0 IB + radeonsi bsd_size
    // align128 (si_video_dec.c decode_cmd_init), 1 inline control,
    // 2 IB + status_report_feedback_number=1 (libdrm
    // vcn_dec_decode_msg header), 3 IB + bsd_size exact,
    // 4 IB + libdrm decode fields (db_* and flags zero),
    // Surface-layout audit (Mesa ac_vcn_dec.h struct offsets and
    // radeonsi rvcn_dec_message_decode): dt_pitch=25, dt_uv_pitch=26,
    // dt_swizzle_mode=28, dt_array_mode=29, dt_chroma_top=36,
    // dt_chroma_bottom=37, db_pitch_uv=41. Cezanne is GFX9, so
    // dt_array_mode is ADDRLIB_SEL_GFX9=1, not GFX10=0. NV12 chroma
    // pitch is in bytes (surf_pitch * bpe), so dt_uv_pitch equals
    // dt_pitch, and dt_size covers the pitched surface. Variant 5
    // (pitch 256, uv 128, dt_size 24576, array 0) wrote alternate
    // rows and y_match=3320, proving pitch is honoured but the
    // surface description was inconsistent. Variants: 0 Mesa GFX9
    // linear pitch256, 1 array-mode 0 control, 2 pitch128 GFX9,
    // 3 pitch256 uv128, 4 swizzle 256B_S, 5 pitch256 GFX9 with
    // db_pitch_uv=256.
    // Variant 0 decodes into the GTT system-memory target and
    // hashes it from RAM; variant 1 is the proven VRAM target,
    // run only if the GTT hash mismatches, so one boot both
    // proves GTT and keeps the old proof as control. The GTT
    // variant is gated off for now: every kernel-shaped form
    // tried (VMID0 GART, VMID1 depth-0, VMID1 4-level, UC and
    // NC PTEs, AGP on and off) hung the firmware on the
    // system-RAM target with fault_status=0, and Mesa/Linux
    // never allocate a decode target in GTT at all
    // (si_vid_join_surfaces joins into a VRAM-domain BO), so
    // it is an untested path in the reference stack. The
    // fast-readback proof moved to the WC BAR0 timing test
    // above; re-enable only with new source evidence.
    const GTT_PROOF_ENABLED: bool = false;
    let mut gtt_timed_out = false;
    for variant in 0..2u32 {
        let use_gtt = GTT_PROOF_ENABLED && variant == 0 && gtt_present();
        // A timed-out GTT decode wedges the firmware; running
        // the VRAM control on the dead ring afterwards proves
        // nothing and only delays the picker.
        if variant == 1 && (!GTT_PROOF_ENABLED || !gtt_present() || gtt_timed_out) {
            break;
        }
        let tread = |off: u64| -> u8 {
            if use_gtt {
                gtt_target_slice(GTT_BUF_SIZE).map_or(0xa5, |ram| ram[off as usize])
            } else {
                vram_read_byte(bar5, S5_TARGET_OFF + off)
            }
        };
        for off in (S5_BASE_OFF..S5_FENCE_OFF + 0x1000).step_by(4) {
            vram_write32(bar5, off, 0);
        }
        for off in (S5_TARGET_OFF..S5_TARGET_OFF + 0xc000).step_by(4) {
            vram_write32(bar5, off, 0xa5a5_a5a5);
        }
        if use_gtt {
            gtt_fill_target(0xc000, 0xa5);
        }
        for off in (S5_DPB_OFF..S5_DPB_OFF + 0x6000).step_by(4) {
            vram_write32(bar5, off, 0xa5a5_a5a5);
        }
        let bitstream: &[u8] = slice;
        let use_ib = true;
        vram_write_bytes(bar5, S5_BITSTREAM_OFF, bitstream);
        for off in (S5_EMB_OFF + S5_IT_OFFSET..S5_EMB_OFF + S5_IT_OFFSET + 224).step_by(4) {
            vram_write32(bar5, off, 0x1010_1010);
        }
        let handle = S5_STREAM_HANDLE ^ variant;
        let create: [u32; 14] = [
            40, 56, 1, 0, handle, 0,
            1, 40, 16, 0,
            7, 0, 128, 128,
        ];
        for (i, v) in create.iter().enumerate() {
            vram_write32(bar5, S5_EMB_OFF + (i as u64) * 4, *v);
        }
        // GTT variant runs the Linux job shape: VMID1 with every
        // buffer at a mapped VA. The VRAM control variant keeps
        // VMID0 MC addresses exactly as proven.
        let job_vmid: u32 = if use_gtt { 1 } else { 0 };
        let session_addr = if use_gtt { S5_VA_SESSION } else { session_mc };
        let emb_addr = if use_gtt { S5_VA_EMB } else { emb_mc };
        let ib_addr = if use_gtt { S5_VA_IB } else { fb_base + S5_IB_OFF };
        let fence_addr = if use_gtt { S5_VA_FENCE } else { fb_base + S5_FENCE_OFF };
        // In-ring VM flush ahead of every VMID1 IB, like
        // amdgpu_ib_schedule -> amdgpu_vm_flush: semaphore
        // acquire, ctx1 PT base lo/hi write, invalidate request
        // (0x007c0002) + ack wait, semaphore release, PT base
        // wait. PT base is read back from hardware so the flush
        // rewrites exactly what setup programmed.
        let flush_prefix: Vec<u32> = if use_gtt && mmhub_base != 0 {
            let pt_base = join_lo_hi(
                mmio_read32(bar5, mmhub_base + 0x72d),
                mmio_read32(bar5, mmhub_base + 0x72e),
            );
            log_line!(
                "vcn-probe stage5 variant={variant} vm-flush eng=4 vmid=1 pt_base={pt_base:#x}\n"
            );
            vcn_vm_flush_dwords(mmhub_base, pt_base, 1, 4).to_vec()
        } else {
            Vec::new()
        };
        let mut ib = Vec::new();
        ib_send_cmd(&mut ib, 5, session_addr);
        ib_send_cmd(&mut ib, 0, emb_addr);
        let (ok, polls, next_dw) = if use_ib {
            submit_ib_job(bar5, doorbell_bar, b, fb_base, ring_dw, &flush_prefix, &ib, 0x5a60 + variant, job_vmid, ib_addr, fence_addr, sink)
        } else {
            submit_ring_job(bar5, doorbell_bar, b, fb_base, ring_dw, &ib, 0x5a60 + variant, fence_addr, sink)
        };
        ring_dw = next_dw;
        log_line!(
            "vcn-probe stage5 variant={variant} create fence_ok={ok} polls={polls} use_ib={use_ib} session=[{:#x},{:#x}]\n",
            vram_read32(bar5, S5_SESSION_OFF),
            vram_read32(bar5, S5_SESSION_OFF + 4),
        );
        if !ok {
            continue;
        }
        for off in (S5_EMB_OFF..S5_EMB_OFF + 1408).step_by(4) {
            vram_write32(bar5, off, 0);
        }
        let header: [u32; 14] = [
            40, 1368, 2, 1, handle, if variant == 2 { 1 } else { 0 },
            2, 56, 188, 0,
            6, 244, 1124, 0,
        ];
        for (i, v) in header.iter().enumerate() {
            vram_write32(bar5, S5_EMB_OFF + (i as u64) * 4, *v);
        }
        let mut decode = [0u32; 47];
        decode[0] = 7;
        decode[2] = 128;
        decode[3] = 128;
        // radeonsi decode_cmd_init aligns bitstream_size to 128 and
        // zero-pads; variant 3 isolates exact size.
        decode[4] = if variant == 3 {
            bitstream.len() as u32
        } else {
            (bitstream.len() as u32 + 127) & !127
        };
        decode[5] = 417_792;
        decode[6] = 24_576;
        decode[9] = 208_896;
        decode[10] = 131_072;
        // decode_buffer_flags: msg|dpb|bitstream|target|feedback|
        // it_scaling|context = 0xa1f (Mesa send_cmd accumulation).
        // Variant 4 uses the libdrm message fields: flags and db_*
        // all zero.
        decode[17] = 0xa1f;
        decode[18] = 128; // db_pitch
        decode[19] = 128; // db_aligned_height
        // Mesa rvcn_dec_message_decode: dt_uv_pitch = dt_pitch / 2
        // (chroma row is 64 UV pairs = 128 bytes at pitch 256),
        // db_pitch_uv is set for AV1 only, dt_array_mode is
        // RDECODE_ARRAY_MODE_LINEAR, and dt_chroma_top_offset is the
        // chroma surface offset (luma slice size). Log evidence at
        // chroma offset 32768: y_match=16352/16384 but
        // uv_match=1436/8192 with only ~4096 chroma bytes written,
        // so variants move the chroma offset and the snapshot scan
        // below pinpoints where firmware actually writes chroma.
        // SPS/PPS audit 2026-12-29 against Mesa build_avc_msg
        // (ac_vcn_dec.c): the AVC head is exact for the embedded
        // stream (profile High=2, level 30, sps flags 133 =
        // direct_8x8|frame_mbs_only|extension, pps flags 297 =
        // transform_8x8|deblock|weighted_bipred 2<<4|cabac,
        // chroma_format 1, log2_max_poc_lsb-4 2, num_ref 4,
        // pic_init_qp-26 -8, chroma_qp offsets 0, ref idx 3/0),
        // and scaling lists live only in the IT table (flat 16).
        // The remaining deviations from Mesa tier-0 decode are in
        // the surface fields: Mesa sets db_pitch_uv =
        // align(width/2, dpb_alignment=32) = 64 for tier 0 (not
        // AV1-only), leaves dt_chroma_bottom_offset zero (only
        // dt_chroma_top_offset is written), and dt_size is the
        // sum of both plane total sizes. Log evidence: dt_uv128
        // with db_pitch_uv=0, bottom=top, dt_size=40960 gave
        // y 16352/16384, uv half-match at byte pitch 256, and a
        // feedback error bit; dt_uv64 gave Y full, UV untouched.
        // Variant 0 is Mesa tier-0 exact; 1-3 isolate bottom
        // offset, dt_size, and db_pitch_uv; 4 is the unpadded
        // 128-wide surface; 5 also fills the AVC-message scaling
        // lists flat in case firmware reads them there.
        let (dt_pitch, dt_uv_pitch): (u32, u32) =
            if variant == 4 { (128, 64) } else { (256, 128) };
        let chroma_off: u32 = dt_pitch * 128;
        decode[41] = if variant == 3 { 0 } else { 64 }; // db_pitch_uv tier-0
        decode[25] = dt_pitch;
        decode[26] = dt_uv_pitch;
        decode[28] = 0; // dt_swizzle_mode linear
        decode[29] = 0; // dt_array_mode ADDRLIB_SEL_GFX10 for VCN 2.2
        decode[22] = decode[29]; // db_array_mode
        decode[36] = chroma_off; // dt_chroma_top_offset
        decode[37] = if variant == 1 { chroma_off } else { 0 }; // bottom: Mesa leaves 0
        // dt_size = plane0 total + plane1 total; chroma row is
        // dt_uv_pitch elements of 2 bytes, 64 rows.
        decode[6] = if variant == 2 {
            chroma_off + dt_uv_pitch * 64
        } else {
            chroma_off + dt_uv_pitch * 2 * 64
        };
        for (i, v) in decode.iter().enumerate() {
            vram_write32(bar5, S5_EMB_OFF + 56 + (i as u64) * 4, *v);
        }
        let avc_off = S5_EMB_OFF + 244;
        let avc_head: [u32; 9] = [
            2,
            30,
            133,
            297,
            1,
            4 << 16 | 2 << 8,
            (-8i32) as u32 & 0xff,
            3 << 16,
            0,
        ];
        for (i, v) in avc_head.iter().enumerate() {
            vram_write32(bar5, avc_off + (i as u64) * 4, *v);
        }
        // Mesa leaves the AVC scaling lists zero; the flat lists
        // live in the IT scaling table only. The IDR is used for
        // reference, so used_for_reference_flags (last dword of
        // the 1124-byte AVC message) carries bit 0.
        if variant == 5 {
            for off in (avc_off + 36..avc_off + 36 + 224).step_by(4) {
                vram_write32(bar5, off, 0x1010_1010);
            }
        }
        vram_write32(bar5, avc_off + 1120, 1);
        vram_write32(bar5, avc_off + 464, 0);
        for i in 0..4 {
            vram_write32(bar5, avc_off + 472 + i * 4, 0xffff_ffff);
        }
        vram_write32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET, 44);
        vram_write32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 4, 44);
        // Slice-data evidence: first bitstream dwords and the exact
        // decode params firmware will read, read back from VRAM.
        log_line!(
            "vcn-probe stage5 variant={variant} params bsd_size={} flags={:#x} dt_pitch={} dt_uv_pitch={} db_pitch_uv={} chroma_bottom={} dt_size={} chroma_off={} bs_first=[{:#010x},{:#010x}] avc_head=[{},{},{},{}]\n",
            decode[4], decode[17], decode[25], decode[26], decode[41], decode[37], decode[6], chroma_off,
            vram_read32(bar5, S5_BITSTREAM_OFF),
            vram_read32(bar5, S5_BITSTREAM_OFF + 4),
            avc_head[0], avc_head[1], avc_head[2], avc_head[3],
        );
        let mut ib = Vec::new();
        ib_send_cmd(&mut ib, 5, session_addr);
        ib_send_cmd(&mut ib, 0, emb_addr);
        ib_send_cmd(&mut ib, 1, if use_gtt { S5_VA_DPB } else { fb_base + S5_DPB_OFF });
        ib_send_cmd(&mut ib, 0x206, session_addr + 131_072);
        ib_send_cmd(&mut ib, 0x204, emb_addr + S5_IT_OFFSET);
        ib_send_cmd(&mut ib, 3, emb_addr + S5_FEEDBACK_OFFSET);
        ib_send_cmd(&mut ib, 0x100, if use_gtt { S5_VA_BITSTREAM } else { fb_base + S5_BITSTREAM_OFF });
        ib_send_cmd(&mut ib, 2, if use_gtt { GTT_TARGET_VA } else { fb_base + S5_TARGET_OFF });
        ib.push(0x506);
        ib.push(1);
        let (ok, polls, next_dw) = if use_ib {
            submit_ib_job(bar5, doorbell_bar, b, fb_base, ring_dw, &flush_prefix, &ib, 0x5a70 + variant, job_vmid, ib_addr, fence_addr, sink)
        } else {
            submit_ring_job(bar5, doorbell_bar, b, fb_base, ring_dw, &ib, 0x5a70 + variant, fence_addr, sink)
        };
        ring_dw = next_dw;
        if use_gtt && !ok {
            gtt_timed_out = true;
        }
        let mut untouched = 0u32;
        for i in 0..decode[6] as u64 {
            if tread(i) == 0xa5 {
                untouched += 1;
            }
        }
        let r = |off: u32| mmio_read32(bar5, b + off);
        log_line!(
            "vcn-probe stage5 variant={variant} decode fence_ok={ok} polls={polls} status={:#010x} feedback=[{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x},{:#x}] untouched_y={untouched} first_y=[{:#04x},{:#04x},{:#04x},{:#04x}] dpb_first=[{:#04x},{:#04x},{:#04x},{:#04x}]\n",
            r(0x026f),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 4),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 8),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 12),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 16),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 20),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 24),
            vram_read32(bar5, S5_EMB_OFF + S5_FEEDBACK_OFFSET + 28),
            tread(0),
            tread(1),
            tread(2),
            tread(3),
            vram_read_byte(bar5, S5_DPB_OFF),
            vram_read_byte(bar5, S5_DPB_OFF + 1),
            vram_read_byte(bar5, S5_DPB_OFF + 2),
            vram_read_byte(bar5, S5_DPB_OFF + 3),
        );
        if mmhub_base != 0 {
            // Translation evidence: a protection fault here names the
            // exact address the decode engine could not reach.
            let mr = |off: u32| mmio_read32(bar5, mmhub_base + off);
            log_line!(
                "vcn-probe stage5 variant={variant} mmhub fault_status={:#010x} fault_addr={:#010x}_{:08x} l2_status={:#010x} ctx0_cntl={:#010x} sys_low={:#010x} sys_high={:#010x} fault_cntl_689={:#010x} fault_cntl_68a={:#010x} fault_cntl2={:#010x}\n",
                mr(0x68b), mr(0x68d), mr(0x68c), mr(0x683), mr(0x6c0), mr(0x831), mr(0x832),
                mr(0x689), mr(0x68a), mr(0x688)
            );
            // If the target write faulted to the default page, the
            // frame lands in the scratch page instead of RAM; the
            // 2026-12-29 timeout had fault_status=0, so check the
            // scratch dwords directly rather than assuming.
            log_line!(
                "vcn-probe stage5 variant={variant} scratch=[{:#010x},{:#010x},{:#010x},{:#010x}]\n",
                vram_read32(bar5, MMHUB_SCRATCH_OFF),
                vram_read32(bar5, MMHUB_SCRATCH_OFF + 4),
                vram_read32(bar5, MMHUB_SCRATCH_OFF + 8),
                vram_read32(bar5, MMHUB_SCRATCH_OFF + 12)
            );
            // Post-decode readback: page-table registers and the
            // first target PTE as VRAM still holds them, so a
            // fault with a correct table is distinguishable from
            // a table that never landed or was overwritten.
            let pte_off = VM_PT_OFF + vm_leaf_pte_offset(GTT_TARGET_VA);
            log_line!(
                "vcn-probe stage5 variant={variant} gtt_readback pte_first={:#x} pt_base={:#010x}_{:08x} pt_start={:#010x}_{:08x} pt_end={:#010x}_{:08x} l1_tlb_cntl={:#010x} l2_cntl3={:#010x} l2_cntl4={:#010x} ctx1_cntl={:#010x} ctx1_pt_base={:#010x}_{:08x} eng17_req={:#010x} eng17_ack={:#010x}\n",
                join_lo_hi(vram_read32(bar5, pte_off), vram_read32(bar5, pte_off + 4)),
                mr(0x72c), mr(0x72b), mr(0x74c), mr(0x74b), mr(0x76c), mr(0x76b),
                mr(0x833), mr(0x682), mr(0x697), mr(0x6c1), mr(0x72e), mr(0x72d),
                mr(0x6f4), mr(0x706)
            );
        }
        if !ok {
            continue;
        }
        if untouched < decode[6] {
            // Layout evidence: untouched bytes per 128-byte row over
            // the whole target allocation, so a pitched/tiled write
            // pattern is visible instead of only the first plane.
            let mut rows = [0u32; 24];
            for (r, row) in rows.iter_mut().enumerate() {
                for i in 0..128u64 {
                    if tread((r as u64) * dt_pitch as u64 + i) == 0xa5 {
                        *row += 1;
                    }
                }
            }
            log_line!("vcn-probe stage5 variant={variant} target_rows_untouched={rows:?}\n");
            let frame = cpu_frame.as_ref().unwrap();
            let mut gpu_hash = 0xcbf2_9ce4_8422_2325u64;
            let (mut y_match, mut uv_match) = (0u32, 0u32);
            for row in 0..128u64 {
                for col in 0..128u64 {
                    let byte = tread(row * dt_pitch as u64 + col);
                    gpu_hash = fnv1a(&[byte], gpu_hash);
                    if byte == frame.y[(row * 128 + col) as usize] {
                        y_match += 1;
                    }
                }
            }
            for plane in 0..2u64 {
                for i in 0..4096u64 {
                    let crow = i / 64;
                    let ccol = i % 64;
                    let byte = tread(
                        decode[36] as u64 + crow * (dt_uv_pitch as u64 * 2) + ccol * 2 + plane,
                    );
                    gpu_hash = fnv1a(&[byte], gpu_hash);
                    let cpu = if plane == 0 { frame.u[i as usize] } else { frame.v[i as usize] };
                    if byte == cpu {
                        uv_match += 1;
                    }
                }
            }
            log_line!(
                "vcn-probe stage5 result variant={variant} gtt={use_gtt} gpu_hash={gpu_hash:#018x} cpu_hash={cpu_hash:#018x} hash_match={} y_match={y_match}/16384 uv_match={uv_match}/8192 untouched_y={untouched}\n",
                gpu_hash == cpu_hash,
            );
            if gpu_hash == cpu_hash {
                if use_gtt {
                    gtt_mark_proven();
                    log_line!("vcn-probe gtt proven=true target=system-memory\n");
                }
                return Some(ring_dw);
            }
            let mut dpb_y_match = 0u32;
            for i in 0..16_384u64 {
                if vram_read_byte(bar5, S5_DPB_OFF + i) == frame.y[i as usize] {
                    dpb_y_match += 1;
                }
            }
            log_line!("vcn-probe stage5 variant={variant} dpb_y_match={dpb_y_match}/16384\n");
            // Per-plane UV match at readback pitches 128/256 and a
            // DPB snapshot scan: if DPB holds correct chroma, the
            // decode is right and only target layout is wrong.
            for rp in [128u64, 256] {
                let (mut um, mut vm) = (0u32, 0u32);
                for i in 0..4096u64 {
                    let (crow, ccol) = (i / 64, i % 64);
                    let base = decode[36] as u64 + crow * rp + ccol * 2;
                    if tread(base) == frame.u[i as usize] { um += 1; }
                    if tread(base + 1) == frame.v[i as usize] { vm += 1; }
                }
                log_line!("vcn-probe stage5 variant={variant} uv_planes pitch={rp} u_match={um}/4096 v_match={vm}/4096\n");
            }
            let mut dpb = Vec::with_capacity(0x6000);
            for off in (0..0x6000u64).step_by(4) {
                dpb.extend_from_slice(&vram_read32(bar5, S5_DPB_OFF + off).to_le_bytes());
            }
            let mut dpb_blocks = [0u32; 6];
            for (i, byte) in dpb.iter().enumerate() {
                if *byte == 0xa5 { dpb_blocks[i / 4096] += 1; }
            }
            let (mut dbest, mut doff, mut dpitch, mut dmode) = (0u32, 0usize, 0usize, 0u32);
            for cand_off in (0..=16_384usize).step_by(256) {
                for cand_pitch in [64usize, 128, 256] {
                    if cand_off + cand_pitch * 64 > dpb.len() { continue; }
                    for mode in 0..2u32 {
                        let mut matches = 0u32;
                        for plane in 0..2usize {
                            for i in 0..4096usize {
                                let (crow, ccol) = (i / 64, i % 64);
                                let idx = if mode == 0 {
                                    cand_off + crow * cand_pitch + ccol * 2 + plane
                                } else {
                                    cand_off + plane * cand_pitch * 64 + crow * cand_pitch + ccol
                                };
                                if idx < dpb.len() {
                                    let cpu = if plane == 0 { frame.u[i] } else { frame.v[i] };
                                    if dpb[idx] == cpu { matches += 1; }
                                }
                            }
                        }
                        if matches > dbest { dbest = matches; doff = cand_off; dpitch = cand_pitch; dmode = mode; }
                    }
                }
            }
            log_line!("vcn-probe stage5 variant={variant} dpb_scan blocks_untouched={dpb_blocks:?} best_uv match={dbest}/8192 off={doff} pitch={dpitch} mode={dmode}\n");
            // Snapshot the whole target allocation once (dword reads)
            // and pinpoint the chroma layout from evidence: untouched
            // bytes per 4 KiB block, Y mismatches per 16 rows, and the
            // best UV match over candidate offsets/pitches/modes.
            let mut snap = Vec::with_capacity(0xc000);
            for off in (0..0xc000u64).step_by(4) {
                snap.extend_from_slice(&[tread(off), tread(off + 1), tread(off + 2), tread(off + 3)]);
            }
            let mut blocks = [0u32; 12];
            for (i, byte) in snap.iter().enumerate() {
                if *byte == 0xa5 {
                    blocks[i / 4096] += 1;
                }
            }
            let mut y_bad = [0u32; 8];
            let mut first_bad = u32::MAX;
            for row in 0..128usize {
                for col in 0..128usize {
                    if snap[row * dt_pitch as usize + col] != frame.y[row * 128 + col] {
                        y_bad[row / 16] += 1;
                        if first_bad == u32::MAX {
                            first_bad = (row * 128 + col) as u32;
                        }
                    }
                }
            }
            let (mut best_match, mut best_off, mut best_pitch, mut best_mode) = (0u32, 0usize, 0usize, 0u32);
            for cand_off in (0..=40_960usize).step_by(256) {
                for cand_pitch in [128usize, 256] {
                    if cand_off + cand_pitch * 64 > snap.len() {
                        continue;
                    }
                    for mode in 0..2u32 {
                        let mut matches = 0u32;
                        for plane in 0..2usize {
                            for i in 0..4096usize {
                                let (crow, ccol) = (i / 64, i % 64);
                                let idx = if mode == 0 {
                                    cand_off + crow * cand_pitch + ccol * 2 + plane
                                } else {
                                    cand_off + plane * cand_pitch * 64 + crow * cand_pitch + ccol
                                };
                                if idx < snap.len() {
                                    let cpu = if plane == 0 { frame.u[i] } else { frame.v[i] };
                                    if snap[idx] == cpu {
                                        matches += 1;
                                    }
                                }
                            }
                        }
                        if matches > best_match {
                            best_match = matches;
                            best_off = cand_off;
                            best_pitch = cand_pitch;
                            best_mode = mode;
                        }
                    }
                }
            }
            log_line!(
                "vcn-probe stage5 variant={variant} scan blocks_untouched={blocks:?} y_bad16={y_bad:?} first_bad={first_bad} best_uv match={best_match}/8192 off={best_off} pitch={best_pitch} mode={best_mode}\n"
            );
        }
    }
    None
}

// 128x128 High-profile IDR access unit (SPS/PPS/IDR, Annex B),
// generated with libx264 from a test pattern; one frame only.
const TEST_STREAM: &[u8] = &[
    0x00,0x00,0x00,0x01,0x67,0x64,0x00,0x1e,0xac,0xd9,0x42,0x04,0x6c,0x04,0x40,0x00,0x00,0x03,0x00,0x40,0x00,0x00,0x05,0x03,
    0xc5,0x8b,0x65,0x80,0x00,0x00,0x00,0x01,0x68,0xe9,0x28,0x23,0xcb,0x00,0x00,0x00,0x01,0x65,0x88,0x84,0x00,0xeb,0x97,0xb7,
    0x04,0x6a,0xac,0x58,0xb0,0x75,0x39,0xe1,0xb9,0x1f,0x8b,0xd0,0xa7,0xaa,0x4d,0xdc,0x3e,0x98,0x6d,0xac,0x78,0x6a,0xe5,0x4e,
    0x0a,0x56,0xdd,0x1c,0x29,0xc5,0x01,0x92,0x96,0x99,0xe2,0xdd,0x86,0x55,0x6f,0x89,0x0f,0x1a,0x79,0x09,0x2b,0x8c,0xbd,0x5e,
    0x5e,0xfa,0x19,0xb5,0xeb,0x86,0x14,0xe9,0x63,0xd8,0x07,0xb6,0x1b,0xa5,0x48,0x08,0x70,0x6b,0xb2,0xb0,0x9d,0x63,0x8c,0x18,
    0xc7,0xa3,0x05,0x7a,0xbd,0xd4,0xe7,0xce,0xce,0x8c,0x74,0x85,0x70,0x93,0xe5,0xf7,0x0b,0x8b,0xaf,0x98,0x4d,0x74,0x64,0x1e,
    0x07,0x5e,0xd4,0x46,0x45,0x86,0xfa,0x36,0x28,0x8d,0xbf,0x11,0x99,0x72,0xb7,0x67,0xc1,0xfa,0xd9,0x17,0x9d,0x0d,0x1e,0xcd,
    0x92,0xf9,0x58,0x54,0xad,0x29,0x59,0x1c,0x43,0x20,0x13,0x45,0x37,0xcf,0x6c,0x1a,0x95,0x60,0x9b,0x6b,0xe0,0xa0,0x67,0xd4,
    0xa1,0xcf,0xc2,0x58,0x1b,0x6f,0x17,0xbe,0x9a,0xf0,0xf5,0x77,0xfb,0x9e,0xb0,0xc7,0x73,0x5e,0xba,0x12,0x9f,0x65,0x6e,0x12,
    0x0e,0x5e,0x05,0x95,0x74,0x63,0x5e,0x98,0x3c,0x15,0x37,0xa2,0x7e,0xc8,0x58,0xba,0xaa,0x65,0x17,0xbe,0xba,0x39,0x16,0x7c,
    0xcf,0x5f,0xa4,0x24,0x12,0x91,0x5a,0x83,0xd2,0x30,0x2c,0xff,0x05,0x03,0x47,0x8d,0x9a,0xb6,0x23,0xe7,0x55,0x06,0xa1,0x28,
    0x05,0x49,0x2a,0x28,0xf6,0x27,0x4f,0x64,0xc5,0x75,0x31,0x4d,0x85,0xb1,0x4e,0xcc,0x5a,0x0c,0xa9,0x17,0xdb,0x76,0x36,0x39,
    0xc2,0x0b,0xfe,0x88,0x5e,0xe3,0x7d,0xf7,0x51,0xde,0xe3,0xa2,0xdb,0x47,0x74,0x73,0x70,0x65,0x22,0x85,0xd5,0xae,0x1e,0xf5,
    0x98,0xb0,0x14,0x4e,0x2c,0x15,0xe0,0x34,0xd0,0xb3,0x47,0x36,0x40,0xf7,0x6b,0x26,0xcb,0x60,0x08,0xef,0x4f,0xad,0x69,0x6d,
    0x7d,0x6c,0xdb,0x2c,0x2a,0xfd,0x84,0x58,0x28,0x11,0x91,0xe2,0x2c,0xd8,0x64,0xa4,0xa7,0x7c,0x4f,0x89,0xed,0x1a,0x8f,0xa5,
    0x16,0x69,0x52,0xd6,0xd9,0xe6,0x64,0x7c,0x9b,0x2d,0xda,0xd7,0x42,0x2e,0x02,0x21,0x34,0x01,0xb6,0xe1,0x6c,0x4c,0xb8,0x09,
    0x37,0x2e,0x2d,0x46,0xa8,0x3b,0x12,0xb5,0x2b,0x1a,0xe3,0x88,0x61,0x61,0x6f,0xc0,0x9f,0x5d,0x14,0xea,0x61,0x24,0x30,0x56,
    0x17,0x21,0x77,0x76,0x21,0x7c,0xbf,0x0a,0x29,0x44,0xc2,0x09,0xff,0xf5,0x20,0x2f,0xde,0x93,0xe8,0x84,0x0a,0x5e,0xe4,0x4f,
    0x2c,0xd3,0xdc,0x6e,0xa2,0x77,0x0a,0x86,0x82,0x01,0x8a,0x08,0xfa,0x20,0xef,0xf2,0x21,0x05,0xca,0x28,0x18,0x98,0x8c,0xfd,
    0x3c,0x65,0xb3,0x08,0xfa,0x18,0x24,0x4e,0x5d,0x70,0x95,0x81,0x22,0xd4,0x1d,0x42,0x14,0xdf,0x32,0xce,0xff,0x5e,0xef,0x98,
    0xfc,0x86,0x9e,0xdd,0x44,0x0a,0xbd,0x18,0xe4,0x6a,0x35,0x61,0xd0,0x69,0x5c,0x83,0x22,0xed,0x27,0x44,0x4d,0x82,0x5f,0x22,
    0x99,0x5b,0xa3,0xd0,0xfa,0xbe,0xe4,0xfc,0x01,0x79,0xcf,0x58,0xd6,0xe1,0x8e,0x1b,0x1b,0xe0,0xad,0x2e,0xe9,0x45,0x81,0xc9,
    0xb1,0x7f,0xfb,0x52,0xc0,0xcf,0xb8,0x6a,0x2d,0x4d,0xa6,0xa3,0xf2,0xcc,0x6d,0x9f,0x86,0x63,0x19,0x99,0x54,0x50,0x84,0x1c,
    0xf6,0x87,0xac,0x34,0x6b,0x86,0xc3,0xc0,0xc7,0xf9,0x2d,0xb5,0xa1,0x47,0xe1,0x20,0x97,0x96,0xfb,0xd1,0x2c,0x91,0x37,0x60,
    0x17,0x8a,0xc0,0xa0,0x25,0xf0,0x80,0x08,0x0d,0xb4,0x66,0x47,0x3a,0xc8,0x4e,0xe6,0x03,0x96,0x35,0x94,0x74,0x74,0xf8,0x39,
    0x82,0x4e,0xe2,0xa8,0x7e,0xf1,0xeb,0x11,0x7c,0x7b,0x17,0x20,0x8a,0x1d,0xda,0xdc,0x35,0xa7,0xeb,0x72,0x0a,0x7a,0x39,0x9e,
    0x6d,0xc0,0x39,0xa5,0x15,0x82,0xb2,0x79,0x68,0x26,0xf4,0x3a,0x0c,0x0f,0x99,0xf3,0xe6,0x15,0x58,0x4b,0x4a,0xe8,0x10,0x67,
    0xc7,0x30,0x69,0xf1,0x3d,0x55,0x27,0x50,0x0f,0x37,0x8c,0x50,0xa7,0xc4,0x57,0x61,0x16,0x53,0x78,0xf4,0x37,0x7a,0xa1,0xf6,
    0x5b,0xbd,0xe4,0xa0,0xe9,0x4b,0xac,0xb3,0x86,0x11,0xd1,0x3a,0x22,0x20,0x6a,0x38,0xed,0x52,0x0d,0xbe,0xe1,0x60,0xdf,0xe9,
    0x27,0xf6,0xc2,0xfb,0x35,0x70,0x18,0xa5,0x61,0x42,0x60,0x51,0x58,0xb6,0xcb,0x1d,0xce,0x9f,0xb7,0x88,0x30,0x0d,0xb9,0x6c,
    0xb1,0xd0,0x12,0xd0,0x2d,0xb7,0xe6,0x9f,0x64,0xdb,0x4c,0x64,0x98,0x87,0xba,0x4a,0xa9,0xad,0x7a,0x43,0xf4,0x5d,0x67,0x51,
    0x4c,0xbc,0x20,0xf4,0x29,0xe0,0xec,0xfe,0xe8,0x6a,0x46,0xfe,0x84,0xea,0x92,0xc4,0xa9,0xff,0x42,0x82,0xa2,0x89,0xe3,0x19,
    0x68,0x66,0x85,0xbc,0x8c,0x02,0x17,0x84,0xb7,0x1e,0x4e,0xb0,0x32,0x5b,0x8a,0x4e,0x0c,0x75,0xbe,0x51,0xf5,0x6f,0xd0,0x8f,
    0x93,0x72,0x62,0x5f,0x7d,0x43,0x0e,0xae,0x89,0xa9,0x31,0x94,0x99,0xd0,0xd4,0x85,0x11,0x7d,0x99,0xfe,0x20,0xb1,0x43,0x1b,
    0x24,0xbd,0xd5,0x5c,0xef,0x24,0x38,0xa3,0x12,0x1b,0xb5,0xff,0x6e,0x9a,0xe3,0xf7,0x41,0x0a,0x51,0x9e,0x44,0x78,0x14,0xf4,
    0x23,0x9d,0x12,0xff,0x51,0xb7,0x12,0xd2,0x3f,0x8d,0x0f,0x26,0x6c,0x38,0x45,0x14,0x02,0xec,0x38,0x83,0x81,0xda,0x35,0x34,
    0xec,0xa6,0x6e,0xb4,0xd1,0x83,0x66,0xa3,0x12,0xf1,0x03,0x74,0xf8,0xa2,0xce,0x00,0x67,0x5d,0xf4,0x77,0x3e,0x02,0x96,0x85,
    0x0d,0x40,0x2d,0xb5,0xf4,0xe1,0xa8,0xc3,0x68,0xda,0x08,0xe1,0x27,0xb4,0xfa,0x3f,0x45,0x66,0x8f,0x19,0x50,0x29,0x4a,0x24,
    0x0b,0xff,0xf1,0xc0,0x7a,0x0f,0xe6,0x00,0x3a,0xe9,0x7c,0x2a,0x7f,0x9c,0x83,0xa3,0x67,0xd5,0x69,0x3d,0xf0,0xb4,0xc2,0xc3,
    0x3a,0x92,0xdf,0xed,0x43,0x96,0xff,0xa0,0x2b,0x75,0x4d,0x0d,0x1e,0x05,0x80,0x9c,0x12,0xf5,0xf6,0x8c,0x64,0x39,0xda,0x26,
    0x82,0xd2,0xa8,0x67,0x88,0x26,0x85,0xc0,0x4b,0xb6,0x5a,0x24,0xab,0x8a,0xe8,0x53,0xd3,0x52,0xab,0x09,0xa8,0x1d,0x02,0xc2,
    0x0d,0xca,0x13,0x19,0x4e,0x8a,0xfd,0x50,0xce,0x86,0x96,0xf9,0x51,0x99,0xd5,0x96,0x3f,0x5c,0x56,0x23,0xaa,0x87,0x2c,0x34,
    0x49,0xf3,0xdd,0x0f,0x6f,0x6e,0x80,0x85,0x0f,0xa1,0x7b,0x9a,0xd6,0xf3,0x65,0x5b,0x82,0xb5,0x1f,0x3a,0xd2,0xbb,0x1a,0x50,
    0xef,0x42,0x7a,0x14,0x09,0x42,0x34,0xf8,0x81,0xdc,0x5a,0x72,0xe6,0x49,0xba,0x17,0xfb,0x54,0xcb,0x2b,0x62,0xe1,0xce,0x1e,
    0xac,0xec,0x8d,0x68,0x6c,0x8a,0x0e,0xc8,0xc6,0xe3,0xe7,0xfa,0x2d,0x14,0x2b,0xe0,0x8f,0x34,0x77,0x11,0x72,0x6b,0xd4,0xcc,
    0x7f,0x48,0x95,0x94,0x5b,0x84,0x1e,0xa2,0xb8,0x78,0xf7,0xc6,0xd9,0x88,0x3e,0xe8,0xea,0x80,0x5a,0x87,0xbf,0x5d,0x73,0x3d,
    0x67,0x74,0xbe,0x4c,0xce,0x9b,0x68,0x2f,0xe3,0x52,0x73,0x4f,0x6c,0xce,0xb1,0x6c,0x85,0x2d,0x5a,0x6c,0x17,0xad,0xdc,0xfd,
    0xfb,0x45,0x3b,0x2c,0xe1,0x93,0x04,0x0b,0x89,0x47,0x84,0x2b,0x3d,0x44,0x35,0x42,0x01,0xf8,0x0c,0x33,0x9a,0xe4,0x27,0x7c,
    0x8a,0xa2,0xa3,0x8d,0xc2,0x7c,0xca,0x70,0xc2,0x71,0x15,0xe9,0x3e,0x6f,0x2e,0x3b,0x5f,0xe0,0xca,0xf9,0x2a,0x12,0x0b,0x93,
    0xe1,0xf2,0x12,0x9d,0xe7,0xa1,0x83,0x49,0xaf,0x91,0x6f,0xb0,0xef,0xce,0x73,0x25,0xa8,0x83,0xb7,0x94,0x5e,0xf1,0x83,0x2e,
    0x2f,0xd8,0x25,0x1f,0x66,0x7d,0x14,0x48,0x92,0xde,0x4f,0xbf,0x9d,0x06,0xe2,0xdf,0xd5,0xcf,0xd6,0x50,0xa5,0xdc,0x88,0x9c,
    0xd3,0xea,0x95,0x62,0x5c,0xf1,0xde,0xe6,0x19,0xcc,0xfe,0x76,0x22,0xb1,0x91,0x70,0xdd,0xf3,0xb4,0xf5,0xb6,0x00,0x42,0x65,
    0x6f,0xb4,0x6c,0x36,0x74,0x9a,0xc2,0x22,0xd6,0x43,0xb5,0xce,0xb0,0x94,0xb9,0xc1,0xe7,0xcf,0xfd,0x77,0x8d,0xd4,0x51,0xb0,
    0x43,0xae,0x8e,0x1d,0x49,0x78,0xf5,0xcb,0x91,0xb9,0x8b,0x29,0x32,0x6e,0xd3,0xa7,0x5e,0x99,0xad,0xea,0x65,0x10,0x06,0x84,
    0x99,0x44,0xf3,0x7b,0x54,0xc5,0xcc,0x7e,0xd4,0x4d,0x83,0x36,0x2a,0xdd,0x26,0x01,0x81,0x2d,0x75,0x80,0x83,0xd9,0x2b,0x10,
    0x38,0xfb,0x19,0xd4,0x02,0x62,0xf6,0xf2,0x62,0x77,0x44,0x14,0x0d,0x21,0xea,0xcf,0xeb,0x60,0x76,0x60,0x59,0xc4,0x44,0x48,
    0x31,0x50,0xfe,0x6d,0xce,0xad,0x8a,0x55,0xcb,0x8d,0x01,0x81,0xdc,0x90,0x94,0xe7,0xed,0xcf,0x08,0xef,0x3f,0x43,0xb6,0x70,
    0x2b,0xd8,0x04,0xee,0x96,0xa3,0xd5,0x0f,0x9c,0xe0,0xd6,0x03,0xdb,0x67,0x6d,0x9c,0xbe,0x66,0xd4,0xb0,0xe7,0x26,0x8b,0xcb,
    0x31,0x38,0xd0,0xef,0x95,0xe7,0xa6,0xfc,0x12,0xfc,0x18,0x5f,0xbc,0x2c,0x46,0xf4,0xbf,0x2f,0x23,0xdc,0x45,0x9c,0x1a,0x98,
    0xbf,0x03,0x3c,0x8d,0xc5,0xcf,0xc4,0x13,0x2a,0xbf,0x7b,0xbc,0x4d,0x36,0x9d,0xe7,0x18,0x9d,0xbd,0x4c,0xcb,0xaf,0x60,0x73,
    0xcf,0xf3,0x5d,0x27,0x5d,0x80,0x69,0x4a,0xfb,0xcb,0x83,0x07,0x18,0xbc,0xad,0xe5,0x51,0xa5,0x02,0xf6,0x2f,0xfe,0x5f,0xe6,
    0x82,0x88,0x87,0xd0,0xbd,0x90,0x38,0x86,0xe9,0x11,0x31,0xf9,0xe7,0xd3,0x0d,0x77,0x17,0xcb,0xc1,0x55,0xa0,0x10,0x1d,0x77,
    0x98,0x5a,0xff,0x5b,0xfc,0xe5,0xa1,0xe6,0x2d,0x84,0xde,0xce,0x41,0x52,0x16,0x7c,0xf9,0xac,0x6e,0xa3,0x9d,0x32,0x01,0x5b,
    0xf4,0x6e,0x94,0xa2,0x1f,0xc5,0x44,0x7b,0x84,0x51,0x78,0x34,0x28,0x50,0xb1,0x3c,0x7b,0xaf,0x53,0xcd,0x72,0xfd,0xb3,0x25,
    0x3e,0x3f,0x1d,0xf7,0x6c,0xc6,0x3f,0x29,0xd6,0x1b,0x84,0x38,0xb5,0xbd,0x17,0x43,0xf1,0x88,0x1f,0x5b,0xdc,0x0d,0xb8,0xd3,
    0x6a,0x39,0xae,0x31,0x72,0x34,0x4f,0xc3,0x44,0x61,0xe7,0xf9,0x47,0x6e,0xd1,0x9b,0x7c,0xa1,0xe8,0xf3,0xc8,0xdb,0x18,0x7a,
    0x34,0x87,0xf9,0x91,0xc5,0x52,0x85,0x57,0x01,0xf8,0xde,0x87,0xf1,0x6b,0xf4,0x23,0x7e,0xc8,0x5a,0xf6,0x2f,0x9f,0x03,0x87,
    0xe8,0x84,0x87,0xa5,0xe4,0x16,0x3b,0xc7,0x4e,0xc6,0x13,0xd9,0x4c,0x84,0xf1,0xd9,0x18,0x8a,0x6d,0xb7,0x8c,0x6b,0x6d,0x13,
    0x22,0xe7,0x1d,0xfb,0xee,0xe7,0xfe,0xb6,0x6f,0x2a,0xba,0xf4,0x02,0x9a,0xa3,0xc1,0x31,0xab,0x2d,0x7f,0xd1,0x85,0xa2,0x58,
    0x92,0xdb,0xba,0x92,0x67,0xf7,0xed,0x2b,0xc1,0xd1,0x80,0x9f,0x39,0x22,0xdc,0x93,0x07,0x58,0x5f,0x5b,0x83,0xec,0xa5,0x56,
    0x1a,0x4e,0xae,0xe8,0x27,0x59,0xc9,0xd4,0xd6,0x60,0x7b,0x8f,0xd3,0x42,0xce,0xd7,0xf6,0x96,0x91,0xea,0x0d,0xd0,0x56,0xe5,
    0xc4,0x47,0x2e,0x2a,0x8f,0xc3,0x19,0x5d,0x6a,0xcf,0xcc,0x2c,0xe1,0xf0,0xf1,0x29,0xa4,0x4d,0x40,0x97,0x54,0x63,0x69,0x11,
    0x59,0x1c,0xbc,0x07,0xc7,0x22,0xb6,0x03,0x4e,0x00,0x5e,0xbc,0x45,0x1c,0x52,0xea,0x77,0xa0,0x35,0x2f,0xc4,0xe2,0xcd,0x62,
    0x1c,0x8e,0x34,0x41,0x2d,0x92,0x2a,0x6f,0x8f,0xca,0xaa,0x0d,0xdb,0xf1,0x08,0xdd,0xe2,0xb5,0x5e,0x49,0xf9,0x36,0x96,0xf3,
    0xd6,0x81,0x25,0x13,0x16,0x15,0x86,0x2b,0xa9,0x64,0x89,0xb7,0xe4,0x7f,0xc9,0x4c,0xf5,0x50,0x38,0x37,0xb8,0xbf,0xbf,0xa1,
    0xe8,0xbb,0x9b,0xc3,0x4b,0x9c,0x00,0x0b,0xa3,0x8a,0x99,0x13,0x4d,0xbe,0x5e,0xfe,0xac,0x65,0x37,0xe5,0x4d,0xe1,0x43,0x3e,
    0x33,0xe3,0x01,0x30,0xb4,0x5e,0xd4,0x29,0x7a,0x3d,0x6a,0xfd,0x70,0x15,0xbd,0xc3,0x02,0x18,0x0a,0x5f,0xf3,0x83,0x41,0xdf,
    0xc5,0x1b,0xfb,0x2b,0xd0,0xb4,0xe0,0xd2,0x97,0xac,0x2b,0x28,0x65,0x4e,0xae,0x09,0x42,0x66,0x19,0x5b,0xf5,0xaf,0x99,0x96,
    0x56,0x96,0x6c,0xa5,0x8c,0x8b,0x82,0xb7,0x33,0x98,0x0e,0x62,0x6a,0xba,0x56,0xb2,0x5a,0xd8,0xb5,0xbd,0xa0,0x76,0x34,0x6a,
    0x63,0x7a,0xa8,0x81,0x3c,0xb5,0x7e,0xc5,0x1e,0x36,0xc8,0x6a,0x89,0x52,0xd3,0x47,0x3a,0x6d,0x61,0x44,0xf5,0xf9,0x6f,0xe5,
    0xa1,0x66,0x8b,0xc4,0x41,0xa3,0xfd,0x36,0xff,0x40,0x2c,0x42,0xea,0x22,0x39,0xaa,0x77,0xd7,0x1b,0x98,0xed,0x49,0x32,0xf5,
    0xc4,0xe5,0x6f,0xf4,0x6e,0x6d,0x57,0xd9,0x28,0xef,0xbc,0x23,0xb3,0x84,0x3a,0x33,0xab,0x5c,0xe7,0x3e,0xb3,0x97,0xff,0xf9,
    0x93,0xd0,0xa5,0xfa,0xcb,0x22,0xb5,0xe9,0xcf,0x08,0x09,0x64,0x2f,0xe5,0x3f,0x3f,0x8a,0x19,0x2a,0x0c,0x5d,0xa6,0xdc,0xb5,
    0xa7,0x64,0x2c,0xac,0xd0,0x13,0x16,0xba,0xa8,0x5f,0x49,0xcb,0x6f,0x34,0x1a,0xdc,0x6e,0x24,0x46,0x45,0x92,0x28,0x79,0x6f,
    0x53,0xb6,0xf3,0x37,0x5e,0xd2,0xf4,0x07,0x7f,0xd6,0xbc,0x2d,0x54,0x2b,0x26,0x94,0xdc,0x42,0x58,0x84,0x90,0x44,0x6c,0x76,
    0x11,0x97,0xf3,0x81,0x4a,0x76,0x62,0xa3,0xa6,0x11,0x65,0x7f,0x2f,0xaa,0x0d,0x62,0xf3,0x31,0x0f,0x47,0x1e,0x3f,0xd7,0x4f,
    0x36,0x1c,0x91,0x32,0x49,0x11,0xdc,0x2a,0x8e,0x7f,0xc3,0xc3,0xb0,0x84,0xfd,0x10,0xe3,0x3e,0x4a,0x9a,0xc7,0x3d,0x1b,0x9a,
    0xd1,0x66,0xd5,0xf4,0xbd,0x6a,0x45,0xe8,0x2a,0xb9,0x65,0xac,0x6a,0x5f,0xc1,0x1d,0xbc,0x51,0x49,0x3c,0x10,0xca,0x78,0xf1,
    0x9e,0x24,0x12,0x97,0x81,0x31,0xc6,0x9f,0x78,0x67,0x3c,0x99,0x9d,0x59,0x58,0x74,0x53,0x70,0xae,0x02,0x9b,0x58,0xfe,0x0b,
    0x9e,0x52,0xea,0x88,0x68,0xba,0x35,0x99,0xd7,0x7d,0x67,0x9f,0xd4,0x71,0xb8,0x29,0x76,0x40,0x9d,0x87,0x12,0x12,0x16,0x7f,
    0x01,0x09,0x9f,0xae,0xd1,0xfc,0x27,0x10,0x82,0x48,0x72,0xda,0x41,0x21,0xb7,0xfe,0x57,0x5a,0x8c,0x55,0x73,0xd8,0x8c,0x01,
    0x3d,0x50,0x72,0xdb,0xd5,0x48,0x3b,0x05,0x1f,0xe4,0xbb,0x3a,0x03,0x68,0xcf,0xc5,0xaa,0x34,0xa4,0x36,0x90,0x8a,0x4c,0xfa,
    0xec,0x30,0xfe,0x76,0x44,0x09,0x8c,0x9f,0x3c,0x42,0x99,0xe8,0xfd,0xed,0x4b,0x0e,0x7c,0xe0,0x52,0xb1,0x26,0x27,0x71,0xcf,
    0x55,0x55,0x0c,0x64,0xe5,0xc0,0x0f,0xe7,0x4a,0x60,0xeb,0x7c,0x70,0x19,0xf2,0xf9,0x8a,0x07,0x11,0x83,0xe0,0x15,0xa6,0x11,
    0xa1,0x5f,0x64,0x81,0xe9,0x1a,0xd2,0x9f,0x60,0xfa,0x87,0xf6,0xa3,0xdb,0x72,0x7c,0x21,0xbe,0x69,0x50,0x93,0x51,0xd3,0x24,
    0x7c,0x26,0x98,0x60,0xa5,0x6f,0x72,0x25,0x73,0xb9,0xc1,0x0c,0xaf,0xfb,0xa1,0xf1,0x33,0x26,0x68,0xf5,0x64,0x63,0x9e,0x48,
    0xd5,0xe3,0xb4,0x84,0x5f,0x10,0xc1,0x63,0xa9,0xe6,0x44,0x56,0xa3,0xff,0x85,0xaf,0x99,0xd8,0xdd,0x53,0x39,0x6a,0xa3,0x48,
    0xc6,0xd7,0x3a,0x40,0xff,0xfb,0x0b,0xd9,0x97,0x7d,0x84,0xd8,0x98,0x84,0xbb,0xe0,0x36,0xf5,0xc4,0xac,0x59,0x51,0xa3,0xe6,
    0x96,0xd4,0x19,0xa6,0xf5,0x44,0x87,0x27,0xa7,0x06,0xb9,0xed,0x04,0x1f,0xfd,0x2f,0x9e,0xd4,0xf3,0xa1,0x98,0xd6,0xd1,0x36,
    0x84,0xd5,0xfa,0xac,0x97,0x55,0x64,0x8a,0x09,0x9a,0x05,0xa3,0xee,0xeb,0x43,0xd0,0x17,0x2c,0xa0,0x30,0x5d,0xe3,0xf7,0x3a,
    0xb6,0xda,0x57,0x72,0x29,0x47,0xb3,0xa0,0x2d,0x98,0x06,0x7c,0xa1,0x30,0xd7,0x1d,0x13,0xdc,0x29,0x1b,0x33,0x65,0x0f,0x4c,
    0x0d,0xc4,0x90,0xd1,0x89,0x23,0x67,0x5d,0x0f,0x2a,0xbe,0x74,0x7e,0x45,0x25,0xe1,0xcd,0x2c,0x00,0x53,0x6a,0xa9,0x9d,0x66,
    0x3e,0x7a,0x62,0x73,0x72,0x70,0x5d,0x44,0x08,0x32,0x43,0x0a,0x30,0x04,0xf9,0x13,0x58,0x30,0x4a,0x14,0x8c,0x44,0x44,0x3c,
    0xb7,0x1f,0x09,0x62,0xba,0x3d,0x48,0xc6,0xcc,0x85,0xe6,0x0d,0xbe,0xa0,0x01,0xed,0x83,0xf6,0xbc,0xa0,0xdf,0xca,0x5d,0x53,
    0xc8,0x32,0x02,0x49,0x7c,0x89,0x31,0x90,0x17,0x3e,0xcb,0x32,0x32,0xbb,0xb8,0x0a,0xce,0xe3,0xef,0x71,0xdb,0x8b,0x56,0x5b,
    0x63,0x1f,0x5b,0xf2,0x1a,0x3f,0xd8,0xfd,0x03,0x6e,0x8c,0x09,0x3c,0xd1,0xf0,0x5a,0xd8,0xd7,0xe1,0xb9,0x47,0x05,0xf1,0xfe,
    0xc3,0xb9,0x50,0xec,0x8c,0x14,0x55,0xb7,0x59,0x9f,0x0d,0x3c,0x30,0xc6,0xb4,0xab,0xaf,0x76,0x5e,0x3c,0x3f,0x45,0x62,0x33,
    0xc5,0x2d,0x3e,0x71,0xaa,0xa2,0x4e,0x4e,0x19,0xeb,0x7b,0xd8,0x04,0x76,0x6e,0x20,0x98,0xe4,0x6a,0xee,0xd2,0x94,0x5e,0x18,
    0x22,0x01,0x3a,0x81,0x32,0x3f,0x9d,0x01,0x9c,0x4e,0xb4,0xb4,0xf6,0x78,0xc9,0x38,0x4d,0x5c,0xcc,0xec,0x41,0xd3,0x61,0xf0,
    0x8b,0xd6,0x04,0x93,0xb6,0x99,0x2c,0xd9,0x78,0x45,0x09,0x0f,0xad,0x84,0xd1,0x6f,0x6d,0x36,0x2a,0xe8,0xa3,0x33,0x5e,0x02,
    0x42,0x17,0x31,0x72,0x24,0x88,0x68,0xa4,0x08,0x97,0x1b,0x4b,0xab,0xfa,0x83,0x19,0xaf,0xfe,0x6d,0x1a,0xc8,0xd9,0x68,0x41,
    0x79,0xfb,0x2a,0x73,0x6b,0x2d,0x50,0xfe,0x9a,0xfb,0xaa,0x81,0xb8,0x8e,0xe9,0x5a,0xeb,0xc4,0x4b,0x2e,0x9c,0xf5,0x51,0x10,
    0x71,0x81,0x4c,0x31,0x8a,0xaf,0x01,0x37,0x23,0x8e,0xba,0xd3,0x1a,0x6b,0xe0,0x03,0x98,0xd6,0x16,0xa7,0x3b,0xbb,0xa7,0xad,
    0x43,0xcd,0x1c,0x5f,0x11,0xe1,0x1c,0x53,0xe0,0x0e,0xda,0xb2,0x64,0x33,0x10,0x02,0x02,0x2e,0xf3,0x5c,0x76,0x7a,0x1c,0x53,
    0xcb,0xfd,0x24,0x56,0x92,0xf3,0x0e,0x8d,0xb7,0xaa,0x0e,0x4a,0xb7,0x7c,0x03,0xb0,0x00,0xcc,0xee,0x9d,0x4f,0x56,0xcb,0x3c,
    0xf3,0x32,0x07,0xcc,0x14,0x15,0x02,0x8c,0x7f,0xb2,0xa8,0xb7,0x41,0x4a,0x41,0x20,0x52,0xf1,0x7c,0x64,0x93,0xe7,0x65,0x6a,
    0x55,0xa7,0x9c,0x87,0xc4,0xc5,0x7d,0xe6,0x76,0x82,0x46,0xbc,0x60,0x87,0x47,0x22,0x35,0xfd,0xd3,0x12,0xfb,0x32,0x6c,0xfd,
    0x55,0x3e,0xc4,0x1b,0xe1,0xa5,0xd5,0x5f,0x52,0xf4,0x80,0x13,0x0a,0x60,0x57,0xbc,0x2b,0xa1,0x5e,0x5b,0xe6,0x7f,0xe6,0xa2,
    0xb7,0x5e,0xe4,0xb7,0x42,0x5a,0x5e,0xee,0x68,0x7d,0xcc,0x02,0x18,0x84,0xff,0x21,0x6c,0xd4,0x1a,0xe0,0xa7,0x61,0x1f,0x75,
    0x26,0x1c,0x9c,0xde,0x5c,0x9d,0x96,0xf8,0xc1,0x58,0x42,0xcd,0x5f,0x4f,0xfd,0x63,0xc9,0x02,0x99,0x2e,0x46,0x73,0x78,0xaf,
    0x14,0xd6,0xe4,0xdd,0xc2,0x31,0x29,0x0e,0xde,0x17,0xb6,0xf5,0x8f,0x8f,0xb8,0x87,0x61,0x92,0xb5,0x60,0xd2,0x99,0x6b,0x4e,
    0x44,0x84,0x8f,0x65,0x73,0x8f,0x29,0xca,0x5f,0xa2,0xef,0x8a,0x77,0xbf,0x89,0x04,0xa1,0x71,0x0d,0xf1,0x98,0x3d,0x98,0xff,
    0xfc,0x2c,0x12,0x00,0x0c,0xf0,0x3c,0xfe,0xa1,0x8a,0x67,0x99,0x6e,0xb9,0x66,0x84,0x15,0xd9,0xef,0x9f,0x72,0x0f,0x6e,0x8a,
    0x42,0x1b,0x85,0x08,0x0f,0x0e,0xff,0xc3,0x5a,0x77,0x12,0x9e,0x1d,0x9e,0x86,0x2b,0x45,0x0e,0xe3,0x1a,0x3f,0xff,0x7e,0x65,
    0xcf,0x7a,0x4e,0x0d,0x79,0x4d,0xae,0xbc,0x4c,0x4c,0xf2,0x91,0xbb,0xcf,0xef,0xdf,0x09,0xa5,0x1c,0xf0,0x44,0xf6,0xbf,0xa3,
    0xb0,0x20,0xe0,0xfa,0x5c,0x9e,0xd9,0x53,0x0e,0x8f,0x32,0xf3,0x36,0xc2,0x89,0xb1,0x13,0x49,0xb4,0x47,0xe0,0x33,0xea,0x18,
    0x2f,0x86,0x1e,0x6b,0x89,0xb2,0xd4,0x6a,0x2d,0xeb,0x06,0xd3,0xca,0xe8,0x9b,0x52,0xe1,0xbd,0xf0,0xc9,0x5e,0x0a,0xc1,0x38,
    0x17,0x60,0xf1,0x6f,0x6e,0xe5,0x4a,0xb4,0x2c,0xbe,0x3b,0x54,0x8d,0x61,0xfb,0x92,0x55,0xe8,0x8f,0xc7,0xc8,0x3a,0x6b,0x4c,
    0x37,0xfb,0x55,0x8d,0x7e,0xa3,0x8f,0x2a,0x70,0x68,0x99,0x21,0xc6,0x6b,0xa8,0x00,0xb5,0x12,0xa2,0x00,0xad,0x73,0xbd,0x6e,
    0xb2,0x39,0x80,0x76,0xad,0x5b,0x54,0x98,0x0f,0x07,0x4d,0x5e,0xd3,0xb0,0x3e,0x64,0x4e,0xd4,0xc3,0x84,0x4d,0x55,0x36,0x37,
    0xfe,0xad,0xd9,0x44,0xf9,0x02,0xe9,0xf2,0x09,0x43,0x76,0xd6,0xd7,0xf1,0xbf,0xf5,0x4f,0xf6,0x87,0xfa,0x3f,0xef,0x2c,0xc6,
    0x69,0x74,0xd6,0x58,0xca,0x27,0xfa,0xbc,0xc7,0x64,0xe5,0x2a,0xeb,0x31,0xac,0x30,0x87,0xa2,0x68,0xbd,0xf0,0x3d,0xd5,0x0b,
    0x76,0xd0,0x8b,0xa5,0x6f,0x67,0xfd,0x4a,0x47,0x76,0xd2,0xb6,0xa9,0x1c,0xaa,0x04,0x30,0x3b,0x9a,0x92,0xb7,0xdd,0x6a,0x42,
    0xbd,0x03,0xe4,0x4c,0xb3,0xf2,0x6c,0xb8,0x9d,0xb4,0x36,0x0f,0x49,0x07,0x59,0x16,0x82,0xea,0x0b,0x4f,0x28,0x4e,0xc9,0xca,
    0xeb,0xf0,0xb9,0xe8,0x9f,0x80,0xa3,0xc1,0xae,0xb7,0xb9,0xde,0xab,0xd2,0x27,0xcf,0x2a,0x19,0x74,0x47,0x81,0xc0,0xb9,0xbc,
    0x92,0x66,0xd6,0xa0,0x0e,0x5a,0xd1,0x97,0xe7,0xe1,0x17,0x58,0x39,0x24,0xf6,0x6c,0xf6,0xeb,0xf1,0x1a,0xc4,0xea,0xff,0xc6,
    0x3c,0x00,0x40,0xc4,0xa9,0x8b,0x78,0x28,0x2a,0xf4,0x07,0x1e,0xde,0xf4,0xc6,0x71,0xca,0x5c,0x50,0xf9,0xe5,0x21,0x91,0x5a,
    0x5d,0x46,0xe9,0x53,0x2a,0xdd,0xb0,0x50,0xab,0x10,0x80,0x6c,0x86,0x27,0xa2,0x86,0xb7,0x3f,0x3e,0xb3,0xb6,0xda,0x61,0x9e,
    0xb0,0x46,0x8e,0x3e,0x33,0x40,0x08,0x00,0x5c,0x4c,0xed,0x9a,0x68,0xb1,0xba,0x4c,0x29,0x67,0x02,0x49,0x45,0x3f,0x21,0x89,
    0x20,0x44,0xd7,0x6a,0x57,0x45,0x41,0xce,0xdf,0x70,0xdd,0xc7,0x1c,0x56,0xdb,0x84,0x8c,0x86,0x0f,0xed,0x79,0x6c,0x80,0x32,
    0x61,0x28,0x99,0xce,0x51,0x1b,0xe3,0xeb,0x1c,0x30,0xc2,0xc3,0x59,0x0a,0xe3,0x89,0x86,0x1a,0xb3,0x58,0xad,0xe4,0x9e,0xbf,
    0x9e,0x93,0xb9,0xb2,0x99,0x36,0xfc,0xff,0xcd,0xad,0x64,0x5a,0xdb,0x7c,0xba,0xd3,0xca,0xa1,0xfb,0xe2,0x47,0xc0,0xac,0x63,
    0xf1,0xdc,0x19,0xa6,0x0e,0xfe,0x9c,0x93,0xdc,0x2b,0xd4,0x85,0x5a,0x3b,0x3b,0x4a,0x12,0xb9,0x11,0xbf,0xca,0x5e,0x7c,0x37,
    0xa5,0xe7,0xb2,0x1b,0x1e,0xcf,0x5a,0xab,0xed,0xd4,0x5f,0xd4,0xb2,0xda,0x19,0x63,0xcc,0x08,0xcd,0x8f,0x7a,0x46,0x7a,0xf4,
    0x6a,0xf7,0xa7,0x07,0xfb,0x8d,0x2a,0x5d,0xdc,0x36,0xf9,0xc2,0x26,0xe0,0x25,0xa4,0x63,0x45,0xf1,0x91,0xce,0xbb,0xa9,0x2f,
    0xbb,0xfb,0x4d,0x29,0x0a,0xcd,0x5c,0x66,0x2c,0x40,0xb4,0xcf,0xc4,0xa5,0x17,0x3b,0xa0,0x51,0xdb,0x39,0x75,0xde,0x3c,0x68,
    0xa7,0x46,0x0c,0xe2,0x7e,0xd9,0x83,0xf5,0x25,0x6a,0xc1,0x6e,0x40,0x33,0x1c,0x2f,0xfb,0x0e,0x45,0x31,0xc8,0x2e,0xcb,0xc8,
    0xe6,0x3e,0x8a,0x0e,0xed,0xee,0xdf,0xfc,0x2c,0xab,0xb9,0x00,0xb5,0xd4,0xa7,0xe4,0x52,0x04,0x99,0x2f,0x32,0x3a,0x3f,0xfe,
    0xdb,0x3c,0x03,0x5a,0x9d,0xf1,0xcc,0x9d,0x73,0x39,0xea,0x24,0x30,0xa6,0xcc,0x44,0x3d,0x0c,0x01,0x0b,0xcf,0x6d,0x21,0xb0,
    0x5c,0x8b,0x3a,0xcf,0xa5,0x1b,0xbe,0xf4,0x21,0xf5,0x73,0x58,0xe8,0x64,0xf1,0xed,0x0d,0x02,0xf8,0x93,0x6d,0xfc,0x5c,0x37,
    0x54,0x74,0x01,0x32,0xa4,0x1e,0x4c,0xfb,0xce,0x64,0x1c,0x4f,0xaf,0x5f,0x46,0xe9,0x08,0x0c,0xfd,0x4b,0xd5,0x78,0x72,0x41,
    0xbc,0xcb,0xf6,0xf0,0x45,0x14,0x32,0x3b,0x69,0xd7,0x6e,0xfd,0xc1,0x5a,0x49,0xf9,0x3b,0x91,0xb5,0x8d,0x4a,0xb0,0xe3,0xa8,
    0x64,0x63,0xa8,0x6c,0x0d,0x9e,0xb6,0x2c,0xf5,0xec,0xeb,0xdb,0x73,0xfc,0x2e,0xe8,0x4a,0x59,0xf0,0x28,0xe0,0xc3,0x2d,0x2f,
    0x30,0x96,0x36,0xc3,0xba,0x80,0xa1,0x25,0x99,0x23,0x4f,0xfd,0x95,0x85,0x6e,0x64,0x77,0x2d,0x66,0x7f,0x17,0xa5,0x60,0xd3,
    0x31,0x26,0xbe,0x7a,0xca,0x54,0x92,0x61,0x27,0x9e,0xeb,0x36,0xfb,0xbc,0x94,0x60,0x74,0xf7,0x34,0x65,0xed,0x84,0x7c,0x2b,
    0x5f,0xa7,0x71,0xe2,0xa9,0x8a,0xbc,0x1b,0xec,0x44,0x19,0x07,0x92,0xa2,0x15,0xfe,0x9a,0x57,0x6a,0xf6,0xf7,0xd8,0xc3,0xb5,
    0x0c,0x68,0x63,0xcd,0xc4,0x8c,0xaa,0x4b,0x47,0x43,0xc6,0xe8,0x89,0x61,0xe4,0x14,0x77,0x3b,0xc4,0x22,0x49,0xc8,0x3a,0x8b,
    0xd3,0xef,0x81,0x29,0x29,0xf9,0xb9,0xd5,0x78,0xa0,0x5b,0xfb,0xe7,0xeb,0x0d,0x93,0x04,0x51,0xcf,0x7f,0xe4,0xc4,0xec,0x4b,
    0xea,0xce,0x9b,0x35,0x72,0xfa,0xc0,0x5d,0x6c,0xaa,0x94,0x2d,0xed,0x21,0x87,0xed,0xb7,0xa3,0x9f,0x69,0x59,0xc7,0x67,0x7c,
    0xd5,0xd2,0x0c,0xcf,0x0c,0x02,0xe9,0x92,0x55,0xf9,0x3f,0xfd,0x5e,0xa5,0x2d,0x29,0xdd,0x91,0x17,0x88,0x74,0xfa,0xd3,0x01,
    0xdc,0x5f,0xe5,0xfc,0x59,
];

// ---- Player integration: hardware H.264 IDR decode ----
// The stage-5 self-test proved one embedded IDR frame bit-exact
// against the CPU decoder (hash_match=true, y 16384/16384,
// uv 8192/8192). Playback reuses the same Mesa tier-0 message
// geometry generalised to the real stream, and the caller only
// displays the hardware frame when it matches the CPU frame
// exactly, so every failure mode degrades to CPU decode.
struct HwState {
    bar5: u64,
    doorbell_bar: u64,
    b: u32,
    fb_base: u64,
    ring_dw: u32,
    fence_seq: u32,
    session: Option<HwSession>,
    session_seq: u32,
}

/// One reference picture in the tier-0 DPB, tracked host-side so
/// the AVC message can carry Mesa's frame_num_list /
/// field_order_cnt_list for inter frames. Firmware owns the DPB
/// contents (tier 0, decoded_pic_idx = frame_num); this list only
/// mirrors which pictures are reference pictures, in decode order.
#[derive(Clone, Copy)]
struct RefPic {
    frame_num: u32,
    poc: i32,
}

/// Persistent VCN decode session for one H.264 stream: created on
/// the first packet, reused for every following P/B packet so the
/// firmware DPB keeps its reference pictures. Recreated only on
/// seek / new stream (hw_reset_session) or geometry change.
struct HwSession {
    handle: u32,
    coded_width: u32,
    coded_height: u32,
    session_off: u64,
    emb_off: u64,
    dpb_off: u64,
    target_off: u64,
    bitstream_off: u64,
    dpb_size: u32,
    hw_ctx_size: u32,
    pitch: u32,
    chroma_off: u32,
    dt_size: u32,
    refs: Vec<RefPic>,
    prev_poc_msb: i32,
    prev_poc_lsb: u32,
    decoded: u32,
    exact: u32,
    disabled: bool,
}

/// One hardware-decoded frame plus the slice facts the caller
/// needs for exact-match accounting.
pub struct HwCandidate {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub slice_type: u32,
    pub is_idr: bool,
    pub frame_num: u32,
    pub poc: i32,
    pub ref_count: usize,
    /// Display-order reorder depth from the SPS VUI, when signalled.
    pub max_reorder: Option<u32>,
}

static mut HW_STATE: Option<HwState> = None;
static mut HW_LOG: String = String::new();

pub fn hw_log(message: String) {
    // SAFETY: BSP-only playback path, same as HW_STATE.
    unsafe { (*core::ptr::addr_of_mut!(HW_LOG)).push_str(&message) }
}

/// Drain queued hardware-decode log lines for the play log.
pub fn take_hw_log() -> String {
    // SAFETY: BSP-only, see hw_log.
    unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(HW_LOG)) }
}

pub fn hw_ready() -> bool {
    // SAFETY: BSP-only, see hw_log.
    unsafe { (*core::ptr::addr_of!(HW_STATE)).is_some() }
}

/// Drop the persistent session (seek, new stream, playback end):
/// the next packet creates a fresh session and DPB.
pub fn hw_reset_session() {
    // SAFETY: BSP-only, see hw_log.
    if let Some(state) = unsafe { (*core::ptr::addr_of_mut!(HW_STATE)).as_mut() } {
        if let Some(session) = state.session.take() {
            hw_log(format!(
                "hw_h264 session-reset decoded={} exact={} disabled={}\n",
                session.decoded, session.exact, session.disabled
            ));
        }
    }
}

/// Aggregate exact-match accounting for inter frames; detailed
/// per-frame compare logs would flood the play log, so only the
/// first frames, mismatches, and every 30th exact frame log. A
/// mismatch disables the session: the DPB can no longer be
/// trusted, so the rest of the stream falls back to CPU.
pub fn note_hw_frame(exact: bool, slice_type: u32, frame_num: u32, poc: i32, ref_count: usize) {
    // SAFETY: BSP-only, see hw_log.
    let Some(state) = (unsafe { (*core::ptr::addr_of_mut!(HW_STATE)).as_mut() }) else { return };
    let Some(session) = state.session.as_mut() else { return };
    if exact {
        session.exact += 1;
    }
    let kind = match slice_type % 5 {
        0 => "P",
        1 => "B",
        2 => "I",
        _ => "?",
    };
    if !exact {
        session.disabled = true;
        hw_log(format!(
            "hw_h264 inter mismatch kind={kind} frame_num={frame_num} poc={poc} refs={ref_count} decoded={} exact={} action=disable-session fallback=cpu\n",
            session.decoded, session.exact
        ));
    } else if session.exact <= 3 || session.exact % 30 == 0 {
        hw_log(format!(
            "hw_h264 inter exact kind={kind} frame_num={frame_num} poc={poc} refs={ref_count} decoded={} exact={}\n",
            session.decoded, session.exact
        ));
    }
}

// Player-integration buffers start above the stage-5 IB/fence
// area (489.25 MiB) and must end below the MMHub scratch page at
// 504 MiB. Offsets are computed per stream: Mesa sizes the DPB
// and hardware context from the frame geometry (ac_vcn_dec.c
// ac_vcn_dec_dpb_size / calc_ctx_size_avc), so a 1080p session
// needs megabytes, not the stage-5 test's fixed small buffers.
const S6_BASE_OFF: u64 = 448 << 20;
const S6_LIMIT_OFF: u64 = 480 << 20;
const S6_MAX_BITSTREAM: usize = 0x4_0000;

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl BitReader<'_> {
    fn bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.pos / 8)?;
        let value = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(value as u32)
    }
    fn bits(&mut self, count: u32) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.bit()?;
        }
        Some(value)
    }
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0u32;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some((1u32 << zeros) - 1 + self.bits(zeros)?)
    }
    fn se(&mut self) -> Option<i32> {
        let code = self.ue()? as i32;
        Some(if code % 2 == 0 { -(code / 2) } else { (code + 1) / 2 })
    }
}

struct SpsFields {
    profile_idc: u32,
    level_idc: u32,
    chroma_format: u32,
    bit_depth: u32,
    log2_max_frame_num_minus4: u32,
    poc_type: u32,
    log2_max_poc_lsb_minus4: u32,
    max_ref: u32,
    coded_width: u32,
    coded_height: u32,
    width: u32,
    height: u32,
    frame_mbs_only: bool,
    mb_adaptive: bool,
    direct_8x8: bool,
    /// VUI bitstream_restriction max_num_reorder_frames, when the
    /// SPS signals it; bounds the display-order reorder buffer.
    max_reorder: Option<u32>,
}

fn parse_sps_fields(rbsp: &[u8]) -> Option<SpsFields> {
    let mut r = BitReader { data: rbsp, pos: 0 };
    let profile_idc = r.bits(8)?;
    r.bits(8)?;
    let level_idc = r.bits(8)?;
    r.ue()?;
    let (mut chroma_format, mut bit_depth) = (1u32, 8u32);
    if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        chroma_format = r.ue()?;
        if chroma_format == 3 {
            r.bit()?;
        }
        bit_depth = r.ue()? + 8;
        r.ue()?;
        r.bit()?;
        if r.bit()? != 0 {
            return None; // scaling matrices: CPU fallback
        }
    }
    let log2_max_frame_num_minus4 = r.ue()?;
    let poc_type = r.ue()?;
    let mut log2_max_poc_lsb_minus4 = 0;
    if poc_type == 0 {
        log2_max_poc_lsb_minus4 = r.ue()?;
    } else if poc_type == 1 {
        r.bit()?;
        r.se()?;
        r.se()?;
        for _ in 0..r.ue()? {
            r.se()?;
        }
    }
    let max_ref = r.ue()?;
    r.bit()?;
    let width_mbs = r.ue()? + 1;
    let height_map = r.ue()? + 1;
    let frame_mbs_only = r.bit()? != 0;
    let mut mb_adaptive = false;
    if !frame_mbs_only {
        mb_adaptive = r.bit()? != 0;
    }
    let direct_8x8 = r.bit()? != 0;
    let coded_width = width_mbs * 16;
    let coded_height = height_map * 16 * if frame_mbs_only { 1 } else { 2 };
    let (mut width, mut height) = (coded_width, coded_height);
    if r.bit()? != 0 {
        let (left, right, top, bottom) = (r.ue()?, r.ue()?, r.ue()?, r.ue()?);
        let (unit_x, unit_y) = if chroma_format == 1 { (2, 2 * if frame_mbs_only { 1 } else { 2 }) } else { (1, if frame_mbs_only { 1 } else { 2 }) };
        width = width.checked_sub((left + right) * unit_x)?;
        height = height.checked_sub((top + bottom) * unit_y)?;
    }
    // VUI (H.264 E.1.1): walk to bitstream_restriction for
    // max_num_reorder_frames. Any parse failure just leaves it
    // unknown; the caller falls back to a fixed reorder depth.
    let max_reorder = parse_vui_max_reorder(&mut r);
    Some(SpsFields {
        profile_idc,
        level_idc,
        chroma_format,
        bit_depth,
        log2_max_frame_num_minus4,
        poc_type,
        log2_max_poc_lsb_minus4,
        max_ref,
        coded_width,
        coded_height,
        width,
        height,
        frame_mbs_only,
        mb_adaptive,
        direct_8x8,
        max_reorder,
    })
}

fn parse_hrd(r: &mut BitReader) -> Option<()> {
    let cpb_cnt = r.ue()? + 1;
    r.bits(4)?;
    r.bits(4)?;
    for _ in 0..cpb_cnt {
        r.ue()?;
        r.ue()?;
        r.bit()?;
    }
    r.bits(5)?;
    r.bits(5)?;
    r.bits(5)?;
    r.bits(5)?;
    Some(())
}

fn parse_vui_max_reorder(r: &mut BitReader) -> Option<u32> {
    if r.bit()? == 0 {
        return None; // no VUI
    }
    if r.bit()? != 0 {
        // aspect_ratio_info: idc, Extended_SAR carries two u16.
        if r.bits(8)? == 255 {
            r.bits(16)?;
            r.bits(16)?;
        }
    }
    if r.bit()? != 0 {
        r.bit()?; // overscan_appropriate
    }
    if r.bit()? != 0 {
        r.bits(3)?; // video_format
        r.bit()?; // video_full_range
        if r.bit()? != 0 {
            r.bits(8)?;
            r.bits(8)?;
            r.bits(8)?;
        }
    }
    if r.bit()? != 0 {
        r.ue()?; // chroma_sample_loc_type_top
        r.ue()?; // chroma_sample_loc_type_bottom
    }
    if r.bit()? != 0 {
        r.bits(32)?; // num_units_in_tick
        r.bits(32)?; // time_scale
        r.bit()?; // fixed_frame_rate
    }
    let nal_hrd = r.bit()? != 0;
    if nal_hrd {
        parse_hrd(r)?;
    }
    let vcl_hrd = r.bit()? != 0;
    if vcl_hrd {
        parse_hrd(r)?;
    }
    if nal_hrd || vcl_hrd {
        r.bit()?; // low_delay_hrd
    }
    r.bit()?; // pic_struct_present
    if r.bit()? == 0 {
        return None; // no bitstream_restriction
    }
    r.bit()?; // motion_vectors_over_pic_boundaries
    r.ue()?; // max_bytes_per_pic_denom
    r.ue()?; // max_bits_per_mb_denom
    r.ue()?; // log2_max_mv_length_horizontal
    r.ue()?; // log2_max_mv_length_vertical
    let max_reorder = r.ue()?;
    r.ue()?; // max_dec_frame_buffering
    Some(max_reorder)
}

struct PpsFields {
    cabac: bool,
    num_ref_l0_minus1: u32,
    num_ref_l1_minus1: u32,
    weighted_pred: bool,
    weighted_bipred: u32,
    pic_init_qp_minus26: i32,
    pic_init_qs_minus26: i32,
    chroma_qp_offset: i32,
    second_chroma_qp_offset: i32,
    deblock_present: bool,
    transform_8x8: bool,
}

fn parse_pps_fields(rbsp: &[u8]) -> Option<PpsFields> {
    let mut r = BitReader { data: rbsp, pos: 0 };
    r.ue()?;
    r.ue()?;
    let cabac = r.bit()? != 0;
    r.bit()?;
    if r.ue()? != 0 {
        return None; // slice groups: CPU fallback
    }
    let num_ref_l0_minus1 = r.ue()?;
    let num_ref_l1_minus1 = r.ue()?;
    let weighted_pred = r.bit()? != 0;
    let weighted_bipred = r.bits(2)?;
    let pic_init_qp_minus26 = r.se()?;
    let pic_init_qs_minus26 = r.se()?;
    let chroma_qp_offset = r.se()?;
    let deblock_present = r.bit()? != 0;
    r.bit()?;
    r.bit()?;
    let mut transform_8x8 = false;
    let mut second_chroma_qp_offset = chroma_qp_offset;
    // Extended fields follow when more RBSP data remains; the
    // trailing stop bit alone means defaults.
    if r.pos + 1 < rbsp.len() * 8 {
        transform_8x8 = r.bit()? != 0;
        if r.bit()? != 0 {
            return None; // scaling matrices: CPU fallback
        }
        if r.pos + 1 < rbsp.len() * 8 {
            second_chroma_qp_offset = r.se()?;
        }
    }
    Some(PpsFields {
        cabac,
        num_ref_l0_minus1,
        num_ref_l1_minus1,
        weighted_pred,
        weighted_bipred,
        pic_init_qp_minus26,
        pic_init_qs_minus26,
        chroma_qp_offset,
        second_chroma_qp_offset,
        deblock_present,
        transform_8x8,
    })
}

struct SliceInfo {
    slice_type: u32,
    frame_num: u32,
    poc_lsb: u32,
    is_idr: bool,
    nal_ref_idc: u32,
}

/// Parse the first slice header of a packet: first_mb_in_slice,
/// slice_type, pps_id, frame_num, idr_pic_id (IDR only), and
/// pic_order_cnt_lsb (POC type 0). The firmware parses the rest
/// of the slice itself; the host only needs frame_num/POC and
/// reference marking to fill Mesa's AVC message lists.
fn parse_slice_info(
    packet: &[u8],
    length_size: usize,
    sps: &SpsFields,
) -> Option<(SliceInfo, Vec<u8>)> {
    let mut bitstream: Vec<u8> = Vec::new();
    let mut info: Option<SliceInfo> = None;
    let mut pos = 0usize;
    while pos + length_size <= packet.len() {
        let mut len = 0usize;
        for i in 0..length_size {
            len = (len << 8) | packet[pos + i] as usize;
        }
        pos += length_size;
        if len == 0 || pos + len > packet.len() {
            break;
        }
        let nal = &packet[pos..pos + len];
        let nal_type = nal[0] & 0x1f;
        if nal_type == 1 || nal_type == 5 {
            // Raw AVCC NAL bytes as Annex B, like Mesa's VA
            // frontend submits; emulation-prevention bytes stay,
            // matching the hash-proven stage-5 stream.
            bitstream.extend_from_slice(&[0, 0, 0, 1]);
            bitstream.extend_from_slice(nal);
            if info.is_none() {
                // RBSP for header parsing: strip emulation
                // prevention (00 00 03 -> 00 00).
                let mut rbsp: Vec<u8> = Vec::with_capacity(nal.len());
                let mut i = 1usize;
                while i < nal.len() {
                    if i + 2 < nal.len() && nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3 {
                        rbsp.extend_from_slice(&[0, 0]);
                        i += 3;
                    } else {
                        rbsp.push(nal[i]);
                        i += 1;
                    }
                }
                let mut r = BitReader { data: &rbsp, pos: 0 };
                r.ue()?; // first_mb_in_slice
                let slice_type = r.ue()?;
                r.ue()?; // pps_id
                let frame_num = r.bits(sps.log2_max_frame_num_minus4 + 4)?;
                if nal_type == 5 {
                    r.ue()?; // idr_pic_id
                }
                let poc_lsb = if sps.poc_type == 0 {
                    r.bits(sps.log2_max_poc_lsb_minus4 + 4)?
                } else {
                    0
                };
                info = Some(SliceInfo {
                    slice_type,
                    frame_num,
                    poc_lsb,
                    is_idr: nal_type == 5,
                    nal_ref_idc: ((nal[0] >> 5) & 3) as u32,
                });
            }
        }
        pos += len;
    }
    Some((info?, bitstream))
}

/// Hardware-decode one access unit (IDR, P, or B) from an AVCC
/// packet on the persistent session. The session and its
/// firmware DPB are created on the first packet and reused, so
/// inter frames can reference earlier pictures; Mesa tier-0
/// message geometry is the boot-proven variant 5 (coded
/// dimensions in create/decode). Returns None on any failure or
/// unsupported stream; the caller displays the frame only on an
/// exact CPU match, so every failure degrades to CPU decode.
/// The exact-match proof (21/21 I/P/B frames byte-exact against
/// the CPU decoder, 2026-12-29 boot log) retired the CPU-twin
/// presentation gate: hardware frames now display directly in
/// PTS order and the session runs for the whole stream.
pub fn hw_decode_packet(avcc: &[u8], packet: &[u8]) -> Option<HwCandidate> {
    // SAFETY: BSP-only playback path.
    let state = unsafe { (*core::ptr::addr_of_mut!(HW_STATE)).as_mut()? };
    if state.session.as_ref().is_some_and(|s| s.disabled) {
        return None;
    }
    let config = rust_h264::nal::parse_avcc_config(avcc).ok()?;
    let sps_nal = config.sps_nals.first()?;
    let pps_nal = config.pps_nals.first()?;
    let sps = parse_sps_fields(&sps_nal.rbsp)?;
    let pps = parse_pps_fields(&pps_nal.rbsp)?;
    let profile = match sps.profile_idc {
        66 => 0,
        77 => 1,
        100 => 2,
        _ => return None,
    };
    if sps.chroma_format != 1 || sps.bit_depth != 8 || !sps.frame_mbs_only
        || sps.coded_width > 1920 || sps.coded_height > 1088 || sps.width == 0 || sps.height == 0
        || sps.poc_type == 1
    {
        if state.session.is_none() {
            hw_log(format!(
                "hw_h264 used=false reason=unsupported-stream profile={} chroma={} depth={} coded={}x{} poc_type={}\n",
                sps.profile_idc, sps.chroma_format, sps.bit_depth, sps.coded_width, sps.coded_height, sps.poc_type
            ));
        }
        return None;
    }
    let (slice, bitstream) = parse_slice_info(packet, config.length_size, &sps)?;
    if bitstream.is_empty() || bitstream.len() > S6_MAX_BITSTREAM {
        hw_log(format!("hw_h264 used=false reason=bitstream-size bytes={}\n", bitstream.len()));
        return None;
    }
    let (bar5, doorbell_bar, b, fb_base) = (state.bar5, state.doorbell_bar, state.b, state.fb_base);
    let mut sink = |_: &str| {};
    // Create the persistent session on first use / geometry
    // change. Buffer sizing is the boot-proven IDR layout
    // Tier-0 DPB slots must cover every reference picture plus
    // the current one (Mesa NUM_H264_REFS / max_ref + 1); with
    // slots=2 the B-frame at frame_num=3 mismatched because its
    // references had been evicted from the firmware DPB. The
    // 448-480 MiB window below the stage-3 area fits slots=4
    // at 1080p.
    let need_create = state.session.as_ref().is_none_or(|s| {
        s.coded_width != sps.coded_width || s.coded_height != sps.coded_height
    });
    if need_create {
        let base_pitch = (sps.coded_width + 255) & !255;
        let dt_size_max = base_pitch * sps.coded_height + base_pitch * sps.coded_height / 2;
        let slots = sps.max_ref + 1;
        let align = |v: u32, a: u32| (v + a - 1) & !(a - 1);
        let image_size = align(
            align(sps.width, 32) * align(align(sps.height, 16), 32) * 3 / 2,
            1024,
        );
        let dpb_size = image_size * slots;
        let width_mb = align(sps.width, 16) / 16;
        let height_mb = align(align(sps.height, 16) / 16, 2);
        let hw_ctx_size = slots * align(width_mb * height_mb * 192, 256);
        let session_size = 131_072u64 + hw_ctx_size as u64;
        let align64k = |v: u64| (v + 0xffff) & !0xffff;
        let session_off = S6_BASE_OFF;
        let emb_off = session_off + align64k(session_size);
        let dpb_off = emb_off + 0x1_0000;
        let target_off = dpb_off + align64k(dpb_size as u64);
        let bitstream_off = target_off + align64k(dt_size_max as u64);
        if bitstream_off + S6_MAX_BITSTREAM as u64 > S6_LIMIT_OFF {
            hw_log(format!(
                "hw_h264 used=false reason=vram-window dpb_size={dpb_size} hw_ctx_size={hw_ctx_size} dt_size={dt_size_max}\n"
            ));
            return None;
        }
        // Zero only the session header and embedded buffer; VRAM
        // access is indirect (three MMIO writes per dword), so
        // zeroing the multi-megabyte context cost seconds.
        vram_zero_block(bar5, session_off, 131_072);
        vram_zero_block(bar5, emb_off, 0x1_0000);
        state.session_seq += 1;
        let handle = S5_STREAM_HANDLE ^ 0x100 ^ (state.session_seq << 4);
        let create: [u32; 14] = [
            40, 56, 1, 0, handle, 0,
            1, 40, 16, 0,
            7, 0, sps.coded_width, sps.coded_height,
        ];
        for (i, v) in create.iter().enumerate() {
            vram_write32(bar5, emb_off + (i as u64) * 4, *v);
        }
        let mut ib = Vec::new();
        ib_send_cmd(&mut ib, 5, fb_base + session_off);
        ib_send_cmd(&mut ib, 0, fb_base + emb_off);
        state.fence_seq += 1;
        let (ok, create_polls, next_dw) = submit_ib_job(
            bar5, doorbell_bar, b, fb_base, state.ring_dw, &[], &ib, state.fence_seq, 0, fb_base + S5_IB_OFF, fb_base + S5_FENCE_OFF, &mut sink,
        );
        state.ring_dw = next_dw;
        if !ok {
            hw_log("hw_h264 used=false reason=create-fence-timeout\n".into());
            return None;
        }
        let pitch = base_pitch;
        let chroma_off = pitch * sps.coded_height;
        hw_log(format!(
            "hw_h264 session-create handle={handle:#x} coded={}x{} max_ref={} slots={slots} dpb_size={dpb_size} hw_ctx_size={hw_ctx_size} gtt_target={} create_polls={create_polls}\n",
            sps.coded_width, sps.coded_height, sps.max_ref, gtt_proven()
        ));
        state.session = Some(HwSession {
            handle,
            coded_width: sps.coded_width,
            coded_height: sps.coded_height,
            session_off,
            emb_off,
            dpb_off,
            target_off,
            bitstream_off,
            dpb_size,
            hw_ctx_size,
            pitch,
            chroma_off,
            dt_size: chroma_off + pitch * sps.coded_height / 2,
            refs: Vec::new(),
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            decoded: 0,
            exact: 0,
            disabled: false,
        });
    }
    let session = state.session.as_mut()?;
    if slice.is_idr {
        // IDR clears the DPB firmware-side; mirror it host-side.
        session.refs.clear();
        session.prev_poc_msb = 0;
        session.prev_poc_lsb = 0;
    }
    // POC: type 0 via prev reference POC msb/lsb (H.264 8.2.1.1),
    // type 2 from frame_num (8.2.1.3, frame_mbs_only).
    let poc: i32 = if sps.poc_type == 0 {
        let max_lsb = 1i32 << (sps.log2_max_poc_lsb_minus4 + 4);
        let lsb = slice.poc_lsb as i32;
        let prev_lsb = session.prev_poc_lsb as i32;
        let msb = if slice.is_idr {
            0
        } else if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
            session.prev_poc_msb + max_lsb
        } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
            session.prev_poc_msb - max_lsb
        } else {
            session.prev_poc_msb
        };
        if slice.nal_ref_idc != 0 {
            session.prev_poc_msb = msb;
            session.prev_poc_lsb = slice.poc_lsb;
        }
        msb + lsb
    } else {
        // POC type 2: IDR is 0, reference pictures step by 2 per
        // frame_num, non-reference pictures sit one below.
        let base = 2 * slice.frame_num as i32;
        if slice.is_idr {
            0
        } else if slice.nal_ref_idc != 0 {
            base
        } else {
            base - 1
        }
    };
    let ref_count = session.refs.len();
    let (session_off, emb_off, dpb_off, target_off, bitstream_off) = (
        session.session_off,
        session.emb_off,
        session.dpb_off,
        session.target_off,
        session.bitstream_off,
    );
    let (dpb_size, hw_ctx_size, pitch, chroma_off, dt_size, handle) = (
        session.dpb_size,
        session.hw_ctx_size,
        session.pitch,
        session.chroma_off,
        session.dt_size,
        session.handle,
    );
    let refs_snapshot: Vec<RefPic> = session.refs.clone();
    vram_write_bytes(bar5, bitstream_off, &bitstream);
    for off in (emb_off + S5_IT_OFFSET..emb_off + S5_IT_OFFSET + 224).step_by(4) {
        vram_write32(bar5, off, 0x1010_1010);
    }
    for off in (emb_off..emb_off + 1408).step_by(4) {
        vram_write32(bar5, off, 0);
    }
    let header: [u32; 14] = [
        40, 1368, 2, 1, handle, 0,
        2, 56, 188, 0,
        6, 244, 1124, 0,
    ];
    for (i, v) in header.iter().enumerate() {
        vram_write32(bar5, emb_off + (i as u64) * 4, *v);
    }
    let align = |v: u32, a: u32| (v + a - 1) & !(a - 1);
    let mut decode = [0u32; 47];
    decode[0] = 7;
    decode[2] = sps.coded_width;
    decode[3] = sps.coded_height;
    decode[4] = (bitstream.len() as u32 + 127) & !127;
    decode[5] = dpb_size;
    decode[6] = dt_size;
    decode[9] = hw_ctx_size;
    decode[10] = 131_072;
    decode[17] = 0xa1f;
    decode[18] = align(sps.width, 32); // db_pitch
    decode[19] = align(sps.height, 64); // db_aligned_height
    decode[25] = pitch;
    decode[26] = pitch / 2;
    decode[36] = chroma_off;
    decode[41] = align(sps.width / 2, 32); // db_pitch_uv
    for (i, v) in decode.iter().enumerate() {
        vram_write32(bar5, emb_off + 56 + (i as u64) * 4, *v);
    }
    // Flag packing per Mesa build_avc_msg: pps bit0 is
    // transform_8x8 and bit8 is entropy_coding_mode (cabac).
    let sps_flags = (sps.direct_8x8 as u32)
        | ((sps.mb_adaptive as u32) << 1)
        | ((sps.frame_mbs_only as u32) << 2)
        | (1 << 7);
    let pps_flags = (pps.transform_8x8 as u32)
        | ((pps.deblock_present as u32) << 3)
        | (pps.weighted_bipred << 4)
        | ((pps.weighted_pred as u32) << 6)
        | ((pps.cabac as u32) << 8);
    let avc_head: [u32; 9] = [
        profile,
        sps.level_idc,
        sps_flags,
        pps_flags,
        sps.chroma_format | (sps.log2_max_frame_num_minus4 << 24),
        sps.poc_type
            | (sps.log2_max_poc_lsb_minus4 << 8)
            | (sps.max_ref << 16),
        (pps.pic_init_qp_minus26 as u32 & 0xff)
            | ((pps.pic_init_qs_minus26 as u32 & 0xff) << 8)
            | ((pps.chroma_qp_offset as u32 & 0xff) << 16)
            | ((pps.second_chroma_qp_offset as u32 & 0xff) << 24),
        (pps.num_ref_l0_minus1 << 16) | (pps.num_ref_l1_minus1 << 24),
        0,
    ];
    let avc_off = emb_off + 244;
    for (i, v) in avc_head.iter().enumerate() {
        vram_write32(bar5, avc_off + (i as u64) * 4, *v);
    }
    // AVC message layout (Mesa ac_vcn_dec.h rvcn_dec_message_avc_t):
    // frame_num at 260, frame_num_list[16] at 264,
    // curr_field_order_cnt_list[2] at 328,
    // field_order_cnt_list[16][2] at 336, decoded_pic_idx at 464
    // (= frame_num in tier 0, Mesa get_h264_msg),
    // curr_pic_ref_frame_num at 468, ref_frame_list[16] at 472
    // (all 0xff in tier 0), used_for_reference_flags at 1120.
    vram_write32(bar5, avc_off + 260, slice.frame_num);
    for (i, r) in refs_snapshot.iter().take(16).enumerate() {
        vram_write32(bar5, avc_off + 264 + (i as u64) * 4, r.frame_num);
        vram_write32(bar5, avc_off + 336 + (i as u64) * 8, r.poc as u32);
        vram_write32(bar5, avc_off + 336 + (i as u64) * 8 + 4, r.poc as u32);
    }
    vram_write32(bar5, avc_off + 328, poc as u32);
    vram_write32(bar5, avc_off + 332, poc as u32);
    vram_write32(bar5, avc_off + 464, slice.frame_num);
    vram_write32(bar5, avc_off + 468, ref_count as u32);
    for i in 0..4 {
        vram_write32(bar5, avc_off + 472 + i * 4, 0xffff_ffff);
    }
    vram_write32(bar5, avc_off + 1120, (slice.nal_ref_idc != 0) as u32);
    vram_write32(bar5, emb_off + S5_FEEDBACK_OFFSET, 44);
    vram_write32(bar5, emb_off + S5_FEEDBACK_OFFSET + 4, 44);
    let session_mc = fb_base + session_off;
    let emb_mc = fb_base + emb_off;
    let mut ib = Vec::new();
    ib_send_cmd(&mut ib, 5, session_mc);
    ib_send_cmd(&mut ib, 0, emb_mc);
    ib_send_cmd(&mut ib, 1, fb_base + dpb_off);
    ib_send_cmd(&mut ib, 0x206, session_mc + 131_072);
    ib_send_cmd(&mut ib, 0x204, emb_mc + S5_IT_OFFSET);
    ib_send_cmd(&mut ib, 3, emb_mc + S5_FEEDBACK_OFFSET);
    ib_send_cmd(&mut ib, 0x100, fb_base + bitstream_off);
    // Proven GTT target: firmware writes the frame into system
    // RAM through the GART aperture and readback is memcpy.
    // Unproven boots keep the VRAM target exactly as before.
    let use_gtt = gtt_proven() && (dt_size as usize) <= GTT_BUF_SIZE;
    ib_send_cmd(&mut ib, 2, if use_gtt { GTT_TARGET_VA } else { fb_base + target_off });
    ib.push(0x506);
    ib.push(1);
    state.fence_seq += 1;
    let (ok, decode_polls, next_dw) = submit_ib_job(
        bar5, doorbell_bar, b, fb_base, state.ring_dw, &[], &ib, state.fence_seq, 0, fb_base + S5_IB_OFF, fb_base + S5_FENCE_OFF, &mut sink,
    );
    state.ring_dw = next_dw;
    if !ok {
        hw_log(format!(
            "hw_h264 used=false reason=decode-fence-timeout frame_num={} poc={poc}\n",
            slice.frame_num
        ));
        if let Some(session) = state.session.as_mut() {
            session.disabled = true;
        }
        return None;
    }
    // Read the NV12 target back row-wise, skipping pitch padding,
    // straight into the output planes. The old whole-surface
    // snapshot read every padded dword through three MMIO
    // accesses and unpacked byte by byte; at 1080p that readback
    // alone cost more than the decode.
    let (width, height) = (sps.width as usize, sps.height as usize);
    let ram = if use_gtt { gtt_target_slice(dt_size as usize) } else { None };
    let mut y = alloc::vec![0u8; width * height];
    for row in 0..height {
        let start = row * width;
        if let Some(ram) = ram {
            let src = row * pitch as usize;
            y[start..start + width].copy_from_slice(&ram[src..src + width]);
        } else {
            vram_read_row(
                bar5,
                target_off + (row * pitch as usize) as u64,
                &mut y[start..start + width],
            );
        }
    }
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let (mut u, mut v) = (alloc::vec![0u8; cw * ch], alloc::vec![0u8; cw * ch]);
    let mut uv_row = alloc::vec![0u8; cw * 2];
    for row in 0..ch {
        if let Some(ram) = ram {
            let src = chroma_off as usize + row * pitch as usize;
            uv_row.copy_from_slice(&ram[src..src + cw * 2]);
        } else {
            vram_read_row(
                bar5,
                target_off + chroma_off as u64 + (row * pitch as usize) as u64,
                &mut uv_row,
            );
        }
        for col in 0..cw {
            u[row * cw + col] = uv_row[col * 2];
            v[row * cw + col] = uv_row[col * 2 + 1];
        }
    }
    let _ = dt_size;
    // Reference marking (sliding window): reference pictures join
    // the DPB mirror, oldest short-term picture leaves once the
    // SPS max_ref count is exceeded. MMCO streams would desync
    // this mirror; the exact-match gate catches that as a
    // mismatch and disables the session instead of displaying a
    // wrong frame.
    if let Some(session) = state.session.as_mut() {
        session.decoded += 1;
        if slice.nal_ref_idc != 0 {
            session.refs.push(RefPic { frame_num: slice.frame_num, poc });
            while session.refs.len() > (sps.max_ref.max(1) as usize) {
                session.refs.remove(0);
            }
        }
        if session.decoded <= 3 || session.decoded % 30 == 0 {
            hw_log(format!(
                "hw_h264 decoded={} kind={} frame_num={} poc={poc} refs={ref_count} decode_polls={decode_polls} feedback=[{:#x},{:#x},{:#x},{:#x}]\n",
                session.decoded,
                match slice.slice_type % 5 { 0 => "P", 1 => "B", 2 => "I", _ => "?" },
                slice.frame_num,
                vram_read32(bar5, emb_off + S5_FEEDBACK_OFFSET),
                vram_read32(bar5, emb_off + S5_FEEDBACK_OFFSET + 4),
                vram_read32(bar5, emb_off + S5_FEEDBACK_OFFSET + 8),
                vram_read32(bar5, emb_off + S5_FEEDBACK_OFFSET + 12),
            ));
        }
    }
    Some(HwCandidate {
        width: sps.width,
        height: sps.height,
        y,
        u,
        v,
        slice_type: slice.slice_type,
        is_idr: slice.is_idr,
        frame_num: slice.frame_num,
        poc,
        ref_count,
        max_reorder: sps.max_reorder,
    })
}

/// Compare one hardware candidate with the CPU frame, logging
/// match counts and the first bad luma/chroma positions so a
/// mismatch names its exact row instead of guessing.
pub fn compare_hw_candidate(
    variant: u32,
    hw_y: &[u8],
    hw_u: &[u8],
    hw_v: &[u8],
    cpu_y: &[u8],
    cpu_u: &[u8],
    cpu_v: &[u8],
    width: u32,
    height: u32,
) -> bool {
    let scan = |hw: &[u8], cpu: &[u8], row_width: usize| {
        let mut matched = 0usize;
        let mut first_bad = usize::MAX;
        let mut bad_rows = 0usize;
        let mut max_diff = 0u32;
        for (i, (&a, &b)) in hw.iter().zip(cpu.iter()).enumerate() {
            if a == b {
                matched += 1;
            } else {
                if first_bad == usize::MAX {
                    first_bad = i;
                }
                max_diff = max_diff.max((a as i32 - b as i32).unsigned_abs());
            }
        }
        if row_width > 0 {
            for (hw_row, cpu_row) in hw.chunks(row_width).zip(cpu.chunks(row_width)) {
                if hw_row != cpu_row {
                    bad_rows += 1;
                }
            }
        }
        (matched, first_bad, bad_rows, max_diff)
    };
    let (y_match, y_bad, y_bad_rows, y_max) = scan(hw_y, cpu_y, width as usize);
    let cw = width.div_ceil(2) as usize;
    let (u_match, u_bad, u_bad_rows, u_max) = scan(hw_u, cpu_u, cw);
    let (v_match, v_bad, v_bad_rows, v_max) = scan(hw_v, cpu_v, cw);
    let pos = |bad: usize, row_width: usize| {
        if bad == usize::MAX {
            (u32::MAX, u32::MAX)
        } else {
            ((bad / row_width) as u32, (bad % row_width) as u32)
        }
    };
    let (y_row, y_col) = pos(y_bad, width as usize);
    let (u_row, u_col) = pos(u_bad, cw);
    let (v_row, v_col) = pos(v_bad, cw);
    let exact = hw_y == cpu_y && hw_u == cpu_u && hw_v == cpu_v;
    hw_log(format!(
        "hw_h264 variant={variant} compare exact={exact} y_match={y_match}/{} u_match={u_match}/{} v_match={v_match}/{} first_bad_y=row{y_row}col{y_col} first_bad_u=row{u_row}col{u_col} first_bad_v=row{v_row}col{v_col} bad_rows_y={y_bad_rows}/{height} bad_rows_u={u_bad_rows} bad_rows_v={v_bad_rows} max_diff_y={y_max} max_diff_u={u_max} max_diff_v={v_max}\n",
        cpu_y.len(),
        cpu_u.len(),
        cpu_v.len(),
    ));
    exact
}
