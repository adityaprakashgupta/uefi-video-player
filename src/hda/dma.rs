//! DMA common buffer for a single PCI function. Keep the firmware mapping live
//! until the stream, position buffer, CORB and RIRB have all stopped.
use alloc::{format, string::String};
use core::{
    ffi::c_void,
    ptr::{self, NonNull},
};
use uefi::boot::{self, AllocateType, OpenProtocolAttributes, OpenProtocolParams, ScopedProtocol};
use uefi::mem::memory_map::MemoryType;
use uefi::proto::unsafe_protocol;
use uefi::Status;

use super::{ControllerInfo, DMA_PAGES};

// EFI_PCI_IO_PROTOCOL through GetLocation (UEFI 2.11, chapter 14).
// The uefi crate currently exposes only the root bridge. Mapping on that
// bridge alone would lose the identity of the device requesting DMA.
#[repr(C)]
#[unsafe_protocol("4cf5b200-68b8-4ca5-9eec-b23e3f50029a")]
struct PciIo {
    // PollMem, PollIo, Mem[2], Io[2], Pci[2], CopyMem.
    unused: [usize; 9],
    map: unsafe extern "efiapi" fn(
        *const Self,
        u32,
        *mut u8,
        *mut usize,
        *mut u64,
        *mut *mut c_void,
    ) -> Status,
    unmap: unsafe extern "efiapi" fn(*const Self, *mut c_void) -> Status,
    allocate:
        unsafe extern "efiapi" fn(*const Self, u32, MemoryType, usize, *mut *mut u8, u64) -> Status,
    free: unsafe extern "efiapi" fn(*const Self, usize, *mut u8) -> Status,
    flush: usize,
    location: unsafe extern "efiapi" fn(
        *const Self,
        *mut usize,
        *mut usize,
        *mut usize,
        *mut usize,
    ) -> Status,
}

const _: () = assert!(core::mem::offset_of!(PciIo, location) == 14 * size_of::<usize>());

fn pci_io(controller: &ControllerInfo) -> Option<ScopedProtocol<PciIo>> {
    for handle in boot::find_handles::<PciIo>().ok()? {
        let params = OpenProtocolParams {
            handle,
            agent: boot::image_handle(),
            controller: None,
        };
        // SAFETY: GET_PROTOCOL does not detach other drivers. Only use the
        // stable PCI bus protocol during boot services, with no reconnects.
        let Ok(io) =
            (unsafe { boot::open_protocol::<PciIo>(params, OpenProtocolAttributes::GetProtocol) })
        else {
            continue;
        };
        let Some(p) = io.get() else { continue };
        let (mut seg, mut bus, mut dev, mut func) = (0, 0, 0, 0);
        // SAFETY: all four UINTN outputs are live for this call.
        let status = unsafe { (p.location)(p, &mut seg, &mut bus, &mut dev, &mut func) };
        if status == Status::SUCCESS
            && (seg, bus, dev, func)
                == (
                    0,
                    controller.bus as usize,
                    controller.device as usize,
                    controller.function as usize,
                )
        {
            return Some(io);
        }
    }
    None
}

pub(super) struct Dma {
    cpu: NonNull<u8>,
    pub bus: u64,
    mapping: Option<(ScopedProtocol<PciIo>, *mut c_void)>,
}

impl Dma {
    pub fn new(controller: &ControllerInfo) -> Result<Self, String> {
        let Some(io) = pci_io(controller) else {
            // Older firmware without per-function PCI I/O. Never fall back to
            // identity addressing if an available firmware mapping failed.
            let cpu = boot::allocate_pages(
                AllocateType::MaxAddress(u32::MAX as u64),
                MemoryType::LOADER_DATA,
                DMA_PAGES,
            )
            .map_err(|e| format!("HDA pages: {e:?}"))?;
            return Ok(Self {
                cpu,
                bus: cpu.as_ptr() as u64,
                mapping: None,
            });
        };
        let p = &*io;
        let mut host = ptr::null_mut();
        // SAFETY: AllocateAnyPages, 32-bit capable common buffer, no DAC flag.
        let status = unsafe {
            (p.allocate)(
                p,
                0,
                MemoryType::BOOT_SERVICES_DATA,
                DMA_PAGES,
                &mut host,
                0,
            )
        };
        if status != Status::SUCCESS {
            return Err(format!("HDA PCI AllocateBuffer: {status:?}"));
        }
        let cpu = NonNull::new(host).ok_or("HDA PCI returned a null buffer")?;
        let mut bus = 0;
        let mut mapping = ptr::null_mut();
        let mut bytes = DMA_PAGES * 4096;
        // SAFETY: 2 = EfiPciIoOperationBusMasterCommonBuffer, bidirectional.
        let status = unsafe { (p.map)(p, 2, host, &mut bytes, &mut bus, &mut mapping) };
        if status != Status::SUCCESS
            || bytes != DMA_PAGES * 4096
            || bus & 127 != 0
            || bus > (1u64 << 32) - (DMA_PAGES * 4096) as u64
        {
            // SAFETY: the allocation has not been published to the controller.
            unsafe {
                if status != Status::SUCCESS || (p.unmap)(p, mapping) == Status::SUCCESS {
                    let _ = (p.free)(p, DMA_PAGES, host);
                }
            }
            return Err(format!(
                "HDA PCI Map: {status:?}, bytes={bytes} bus={bus:#x}"
            ));
        }
        Ok(Self {
            cpu,
            bus,
            mapping: Some((io, mapping)),
        })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.cpu.as_ptr()
    }

    pub fn mode(&self) -> &'static str {
        if self.mapping.is_some() {
            "PCI_MAP"
        } else {
            "legacy"
        }
    }

    /// Safety: called exactly once after all DMA engines have stopped.
    pub unsafe fn release(&mut self) {
        if let Some((io, token)) = self.mapping.take() {
            let p = &*io;
            unsafe {
                if (p.unmap)(p, token) == Status::SUCCESS {
                    let _ = (p.free)(p, DMA_PAGES, self.cpu.as_ptr());
                }
            }
        } else {
            unsafe {
                let _ = boot::free_pages(self.cpu, DMA_PAGES);
            }
        }
    }
}
