use alloc::vec::Vec;
use core::arch::asm;
use core::ptr::NonNull;
use core::sync::atomic::{compiler_fence, Ordering};
use core::time::Duration;

use uefi::boot::{self, AllocateType};
use uefi::mem::memory_map::MemoryType;

const DESCRIPTOR_COUNT: usize = 32;
const FRAMES_PER_DESCRIPTOR: usize = 4096;
const SAMPLES_PER_DESCRIPTOR: usize = FRAMES_PER_DESCRIPTOR * 2;
const BUFFER_BYTES: usize = SAMPLES_PER_DESCRIPTOR * 2;
const DMA_OFFSET: usize = 4096;
const DMA_BYTES: usize = DMA_OFFSET + DESCRIPTOR_COUNT * BUFFER_BYTES;
const DMA_PAGES: usize = DMA_BYTES.div_ceil(4096);

/// Minimal polled AC97 PCM-output driver.
///
/// UEFI has no standard audio-output protocol. VirtualBox's ICH AC97
/// controller is therefore driven directly through PCI I/O BARs and a
/// bus-master buffer-descriptor ring. Set VirtualBox Audio Controller to
/// "ICH AC97" for sound; video still plays if this device is absent.
pub struct Ac97 {
    nam_base: u16,
    nabm_base: u16,
    dma: NonNull<u8>,
    pcm: Vec<i16>,
    next_frame: usize,
    next_descriptor: usize,
    started: bool,
    volume: u32,
    paused: bool,
}

impl Ac97 {
    pub fn new(pcm: Vec<i16>) -> Option<Self> {
        if pcm.is_empty() {
            return None;
        }
        let (nam_base, nabm_base) = find_ac97()?;
        let dma = boot::allocate_pages(
            AllocateType::MaxAddress(0xffff_ffff),
            MemoryType::LOADER_DATA,
            DMA_PAGES,
        )
        .ok()?;
        if dma.as_ptr() as u64 > 0xffff_ffff {
            // SAFETY: dma came from allocate_pages with DMA_PAGES pages.
            unsafe {
                let _ = boot::free_pages(dma, DMA_PAGES);
            }
            return None;
        }
        // SAFETY: the allocation is DMA_PAGES * 4096 bytes, at least DMA_BYTES.
        unsafe { core::ptr::write_bytes(dma.as_ptr(), 0, DMA_BYTES) };

        let mut device = Self {
            nam_base,
            nabm_base,
            dma,
            pcm,
            next_frame: 0,
            next_descriptor: 0,
            started: false,
            volume: 100,
            paused: false,
        };
        device.initialize();
        Some(device)
    }

    pub fn start(&mut self) {
        for descriptor in 0..DESCRIPTOR_COUNT {
            self.fill_descriptor(descriptor);
        }
        self.next_descriptor = 0;
        compiler_fence(Ordering::SeqCst);
        self.nabm_write8(0x15, (DESCRIPTOR_COUNT - 1) as u8); // LVI
        self.nabm_write8(0x1b, 0x01); // PCM-out run
        self.started = true;
    }

    /// Refill descriptors the hardware has finished. Call this while
    /// decoding/rendering and while waiting for the next video frame.
    pub fn pump(&mut self) {
        if !self.started {
            return;
        }
        let current = usize::from(self.nabm_read8(0x14) & 0x1f); // CIV
        while self.next_descriptor != current {
            let descriptor = self.next_descriptor;
            self.fill_descriptor(descriptor);
            compiler_fence(Ordering::SeqCst);
            self.nabm_write8(0x15, descriptor as u8); // LVI
            self.next_descriptor = (descriptor + 1) % DESCRIPTOR_COUNT;
        }
    }

    pub fn stop(&mut self) {
        if self.started {
            self.nabm_write8(0x1b, 0x00);
            self.started = false;
        }
    }

    pub fn set_paused(&mut self, pause: bool) {
        self.paused = pause;
        if pause {
            self.next_frame = self
                .next_frame
                .saturating_sub(DESCRIPTOR_COUNT * FRAMES_PER_DESCRIPTOR);
            self.stop();
        } else {
            self.start();
        }
    }

    pub fn seek_to_us(&mut self, target_us: u64) {
        self.next_frame = (target_us.saturating_mul(48_000) / 1_000_000) as usize;
        if !self.paused && self.started {
            self.stop();
            self.start();
        }
    }

    pub fn set_volume(&mut self, percent: u32) {
        self.volume = percent.min(100);
    }

    fn initialize(&mut self) {
        // NABM global control/status.
        self.nabm_write32(0x2c, 0x0000_0002); // cold reset
        boot::stall(Duration::from_millis(10));
        self.nabm_write32(0x2c, 0x0000_0000);
        for _ in 0..100 {
            if self.nabm_read32(0x30) & (1 << 8) != 0 {
                break;
            }
            boot::stall(Duration::from_millis(1));
        }

        // NAM mixer/codec registers.
        self.nam_write16(0x00, 0); // reset
        boot::stall(Duration::from_millis(10));
        self.nam_write16(0x02, 0x0000); // master volume, unmuted
        self.nam_write16(0x04, 0x0000); // auxiliary volume
        self.nam_write16(0x06, 0x0000); // mono volume
        self.nam_write16(0x18, 0x0000); // PCM output volume

        // Variable-rate audio, when the codec advertises it.
        let extended_id = self.nam_read16(0x28);
        if extended_id & 0x0001 != 0 {
            let extended_control = self.nam_read16(0x2a);
            self.nam_write16(0x2a, extended_control | 0x0001);
            self.nam_write16(0x2c, 48_000); // front DAC rate
            self.nam_write16(0x2e, 48_000); // surround DAC rate
        }

        // Reset PCM-out engine and point it at the descriptor list.
        self.nabm_write8(0x1b, 0x02);
        for _ in 0..100 {
            if self.nabm_read8(0x1b) & 0x02 == 0 {
                break;
            }
            boot::stall(Duration::from_millis(1));
        }
        self.nabm_write32(0x10, self.dma.as_ptr() as u32); // BDBAR
        self.nabm_write8(0x15, 0); // LVI
        self.nabm_write16(0x16, 0xffff); // clear PCM-out status bits
    }

    fn fill_descriptor(&mut self, descriptor: usize) {
        let buffer_offset = DMA_OFFSET + descriptor * BUFFER_BYTES;
        // SAFETY: buffer_offset + BUFFER_BYTES is inside the DMA allocation.
        let buffer = unsafe {
            core::slice::from_raw_parts_mut(
                self.dma.as_ptr().add(buffer_offset).cast::<i16>(),
                SAMPLES_PER_DESCRIPTOR,
            )
        };
        for frame in 0..FRAMES_PER_DESCRIPTOR {
            let source_frame = self.next_frame + frame;
            let (left, right) = if source_frame * 2 + 1 < self.pcm.len() {
                (
                    self.pcm[source_frame * 2],
                    self.pcm[source_frame * 2 + 1],
                )
            } else {
                (0, 0)
            };
            let volume = self.volume.min(100) as i32;
            buffer[frame * 2] = (i32::from(left) * volume / 100) as i16;
            buffer[frame * 2 + 1] = (i32::from(right) * volume / 100) as i16;
        }
        self.next_frame += FRAMES_PER_DESCRIPTOR;

        let descriptor_offset = descriptor * 8;
        let buffer_address = self.dma.as_ptr() as u32 + buffer_offset as u32;
        // SAFETY: descriptor_offset + 8 is inside the first DMA page.
        unsafe {
            self.dma
                .as_ptr()
                .add(descriptor_offset)
                .cast::<u32>()
                .write_volatile(buffer_address);
            self.dma
                .as_ptr()
                .add(descriptor_offset + 4)
                .cast::<u32>()
                .write_volatile(0x4000_0000 | SAMPLES_PER_DESCRIPTOR as u32);
        }
    }

    fn nam_read16(&self, register: u16) -> u16 {
        // SAFETY: nam_base came from the AC97 PCI I/O BAR.
        unsafe { in16(self.nam_base + register) }
    }

    fn nam_write16(&self, register: u16, value: u16) {
        // SAFETY: nam_base came from the AC97 PCI I/O BAR.
        unsafe { out16(self.nam_base + register, value) }
    }

    fn nabm_read8(&self, register: u16) -> u8 {
        // SAFETY: nabm_base came from the AC97 PCI I/O BAR.
        unsafe { in8(self.nabm_base + register) }
    }

    fn nabm_write8(&self, register: u16, value: u8) {
        // SAFETY: nabm_base came from the AC97 PCI I/O BAR.
        unsafe { out8(self.nabm_base + register, value) }
    }

    fn nabm_write16(&self, register: u16, value: u16) {
        // SAFETY: nabm_base came from the AC97 PCI I/O BAR.
        unsafe { out16(self.nabm_base + register, value) }
    }

    fn nabm_read32(&self, register: u16) -> u32 {
        // SAFETY: nabm_base came from the AC97 PCI I/O BAR.
        unsafe { in32(self.nabm_base + register) }
    }

    fn nabm_write32(&self, register: u16, value: u32) {
        // SAFETY: nabm_base came from the AC97 PCI I/O BAR.
        unsafe { out32(self.nabm_base + register, value) }
    }
}

impl Drop for Ac97 {
    fn drop(&mut self) {
        self.stop();
        // SAFETY: dma came from allocate_pages with DMA_PAGES pages and the
        // audio engine has been stopped above.
        unsafe {
            let _ = boot::free_pages(self.dma, DMA_PAGES);
        }
    }
}

fn find_ac97() -> Option<(u16, u16)> {
    for bus in 0..=255u8 {
        for device in 0..32u8 {
            for function in 0..8u8 {
                let vendor_device = pci_read32(bus, device, function, 0x00);
                if vendor_device == 0xffff_ffff {
                    if function == 0 {
                        break;
                    }
                    continue;
                }
                let class = pci_read32(bus, device, function, 0x08) >> 8;
                let is_ac97 = vendor_device == 0x2415_8086 || class == 0x04_01_00;
                if !is_ac97 {
                    continue;
                }
                let bar0 = pci_read32(bus, device, function, 0x10);
                let bar1 = pci_read32(bus, device, function, 0x14);
                if bar0 & 1 == 0 || bar1 & 1 == 0 {
                    continue;
                }
                let command_status = pci_read32(bus, device, function, 0x04);
                pci_write32(
                    bus,
                    device,
                    function,
                    0x04,
                    command_status | 0x0000_0005, // I/O space + bus master
                );
                return Some(((bar0 & !3) as u16, (bar1 & !3) as u16));
            }
        }
    }
    None
}

fn pci_address(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    0x8000_0000
        | (u32::from(bus) << 16)
        | (u32::from(device) << 11)
        | (u32::from(function) << 8)
        | u32::from(offset & 0xfc)
}

fn pci_read32(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    // SAFETY: 0xcf8/0xcfc are the standard PCI configuration ports.
    unsafe {
        out32(0x0cf8, pci_address(bus, device, function, offset));
        in32(0x0cfc)
    }
}

fn pci_write32(bus: u8, device: u8, function: u8, offset: u8, value: u32) {
    // SAFETY: 0xcf8/0xcfc are the standard PCI configuration ports.
    unsafe {
        out32(0x0cf8, pci_address(bus, device, function, offset));
        out32(0x0cfc, value);
    }
}

unsafe fn in8(port: u16) -> u8 {
    let value: u8;
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") value, options(nomem, nostack));
    }
    value
}

unsafe fn in16(port: u16) -> u16 {
    let value: u16;
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("in ax, dx", in("dx") port, out("ax") value, options(nomem, nostack));
    }
    value
}

unsafe fn in32(port: u16) -> u32 {
    let value: u32;
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") value, options(nomem, nostack));
    }
    value
}

unsafe fn out8(port: u16, value: u8) {
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack));
    }
}

unsafe fn out16(port: u16, value: u16) {
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("out dx, ax", in("dx") port, in("ax") value, options(nomem, nostack));
    }
}

unsafe fn out32(port: u16, value: u32) {
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") value, options(nomem, nostack));
    }
}
