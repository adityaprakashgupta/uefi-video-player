//! Read-only AMD GPU probe for the VCN hardware-decode proof of concept.
//!
//! Safety contract for this first step: PCI configuration reads and, only
//! when firmware already enabled memory decode, volatile MMIO reads of a
//! small set of documented bootstrap registers. No PCI writes, no BAR
//! sizing writes, no mailbox commands, no firmware load, and no reset.
//! The log therefore tells us what firmware left behind without changing
//! GPU, PSP, or SMU state.

use alloc::{format, string::String};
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
pub fn probe_log() -> String {
    let mut log = String::from(
        "vcn-probe start mode=read-only pci_writes=0 mailbox_commands=0 firmware_load=0\n",
    );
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
                // The SMU (MP1) mailbox base is IP-specific and must come
                // from the discovery table / Renoir register-base data.
                // Guessing it in a probe would make the log misleading, so
                // record that explicitly instead of reading a wrong block.
                log.push_str(
                    "vcn-probe smu status=base-not-yet-known source=ip-discovery-required mailbox_commands=0\n",
                );
            }
        }
    }
    log.push_str(&format!("vcn-probe done amd_display_functions={found}\n"));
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
