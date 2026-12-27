//! Thread-safe arena allocator.
//!
//! The uefi crate global allocator calls Boot Services AllocatePool on
//! every allocation. AP cores must not call Boot Services, and frame
//! threading allocates on APs, so all allocations are served from RAM
//! chunks obtained on the BSP. A spinlock serializes the free lists;
//! chunk refill (the only Boot Services call) happens under that lock
//! and chunks are pre-warmed at startup so refill is rare.

use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, Ordering};

use uefi::boot::{self, AllocateType, MemoryType};

const CHUNK_BYTES: usize = 64 * 1024 * 1024;
const BUCKETS: usize = 40; // size classes 16 .. 2^43
/// Allocations at or above this go straight to UEFI pages on the BSP.
/// The arena chunk is 64 MiB, so a 110 MiB file buffer (128 MiB size
/// class) previously overflowed the chunk and corrupted memory.
const LARGE_THRESHOLD: usize = 32 * 1024 * 1024;
const RESERVE_SLOTS: usize = 40; // 40 x 64 MiB = 2.5 GiB max reserve

struct State {
    bump: usize,
    bump_end: usize,
    free: [usize; BUCKETS],
    reserve: [usize; RESERVE_SLOTS],
    reserve_count: usize,
    bsp_apic: u32,
}

static LOCK: AtomicBool = AtomicBool::new(false);
static mut STATE: State = State { bump: 0, bump_end: 0, free: [0; BUCKETS], reserve: [0; RESERVE_SLOTS], reserve_count: 0, bsp_apic: u32::MAX };

fn lock() {
    while LOCK.swap(true, Ordering::AcqRel) {
        core::hint::spin_loop();
    }
}
fn unlock() {
    LOCK.store(false, Ordering::Release);
}

fn bucket(size: usize) -> usize {
    // size is a power of two >= 16
    (usize::BITS - size.leading_zeros() - 1) as usize - 4
}

fn class_size(layout: &Layout) -> usize {
    let need = layout.size().max(layout.align()).max(16);
    need.next_power_of_two()
}

/// Log snapshot. The picker-era reserve/coalesce/reclaim machinery
/// was reverted after audit: it froze seeks on the first or second
/// seek (cap reclaim freed chunks mid-play while AP allocations
/// lived in them). This is the pre-picker allocator, which passed
/// every boot test, plus exact-page large allocations below.
pub struct Snapshot {
    pub reserve_chunks: usize,
    pub reserve_bytes: usize,
    pub bump_remaining: usize,
    pub bootstrap_used: bool,
    pub alloc_failures: usize,
    pub live_chunks: usize,
}

pub fn snapshot() -> Snapshot {
    lock();
    // SAFETY: lock held.
    let bump_remaining = unsafe { STATE.bump_end - STATE.bump };
    let reserve_chunks = unsafe { STATE.reserve_count };
    unlock();
    Snapshot {
        reserve_chunks,
        reserve_bytes: reserve_chunks * CHUNK_BYTES,
        bump_remaining,
        bootstrap_used: false,
        alloc_failures: 0,
        live_chunks: 0,
    }
}

pub struct Reset {
    pub reclaimed_chunks: usize,
    pub reclaimed_bytes: usize,
    pub live_chunks: usize,
    pub reserve_bytes: usize,
    pub alloc_failures: usize,
}

/// No-op: chunks are held for the session and free lists are reused
/// across plays, exactly as the pre-picker build behaved within its
/// single play. Reclaiming chunks between plays corrupted state.
pub fn reset_between_plays() -> Reset {
    Reset {
        reclaimed_chunks: 0,
        reclaimed_bytes: 0,
        live_chunks: 0,
        reserve_bytes: 0,
        alloc_failures: 0,
    }
}

fn apic_id() -> u32 {
    // SAFETY: CPUID leaf 1 is available on every x86_64.
    core::arch::x86_64::__cpuid(1).ebx >> 24
}

/// Record the BSP and fill the chunk reserve. Must run on the BSP
/// before AP workers start. The old prewarm only refilled the bump
/// chunk, so the reserve never existed: when the bump ran out
/// during AV1 prefill, whichever core held the arena lock called
/// Boot Services allocate_pages. On an AP that hangs the machine
/// on a blank screen. Refill now pops a reserve chunk and never
/// calls Boot Services off the BSP.
pub fn prewarm(chunks: usize) {
    lock();
    // SAFETY: lock held, STATE only touched under lock.
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    state.bsp_apic = apic_id();
    while state.reserve_count < chunks.min(RESERVE_SLOTS) {
        match boot::allocate_pages(AllocateType::AnyPages, MemoryType::LOADER_DATA, CHUNK_BYTES / 4096) {
            Ok(ptr) => {
                state.reserve[state.reserve_count] = ptr.as_ptr() as usize;
                state.reserve_count += 1;
            }
            Err(_) => break,
        }
    }
    if state.bump_end - state.bump < CHUNK_BYTES / 2 {
        refill(state);
    }
    unlock();
}

fn refill(state: &mut State) -> bool {
    if state.reserve_count > 0 {
        state.reserve_count -= 1;
        state.bump = state.reserve[state.reserve_count];
        state.bump_end = state.bump + CHUNK_BYTES;
        return true;
    }
    // Reserve empty: only the BSP may call Boot Services.
    if apic_id() != state.bsp_apic {
        return false;
    }
    match boot::allocate_pages(AllocateType::AnyPages, MemoryType::LOADER_DATA, CHUNK_BYTES / 4096) {
        Ok(ptr) => {
            state.bump = ptr.as_ptr() as usize;
            state.bump_end = state.bump + CHUNK_BYTES;
            true
        }
        Err(_) => false,
    }
}

pub struct ArenaAllocator;

unsafe impl GlobalAlloc for ArenaAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = class_size(&layout);
        if size >= LARGE_THRESHOLD {
            // Large buffers (video file, PCM, packet store) are allocated
            // and freed on the BSP, so Boot Services pages are safe here.
            // AP decode allocations stay below this threshold.
            // Exact pages, not the power-of-two class: a 110 MiB file
            // buffer must not demand 128 MiB contiguous, which
            // fragmented firmware memory cannot supply on a later play.
            return match boot::allocate_pages(
                AllocateType::AnyPages,
                MemoryType::LOADER_DATA,
                layout.size().div_ceil(4096),
            ) {
                Ok(ptr) => ptr.as_ptr(),
                Err(_) => null_mut(),
            };
        }
        let index = bucket(size);
        if index >= BUCKETS {
            return null_mut();
        }
        lock();
        // SAFETY: lock held.
        let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
        // Exact bucket first, then split a larger free block: after
        // many picker plays the free lists hold blocks of other
        // codecs' size classes, and without splitting every 1080p
        // plane burns fresh bump until the reserve drains to zero
        // and an AP allocation fails (log 2026-12-28: reserve
        // 832 MiB -> 0 in six seconds, then freeze).
        let mut split_from = None;
        if state.free[index] == 0 {
            for bigger in index + 1..BUCKETS {
                if state.free[bigger] != 0 {
                    split_from = Some(bigger);
                    break;
                }
            }
        }
        let ptr = if state.free[index] != 0 {
            let ptr = state.free[index];
            state.free[index] = unsafe { *(ptr as *const usize) };
            ptr
        } else if let Some(mut bigger) = split_from {
            let ptr = state.free[bigger];
            state.free[bigger] = unsafe { *(ptr as *const usize) };
            while bigger > index {
                bigger -= 1;
                let half = 16usize << bigger;
                let remainder = ptr + half;
                unsafe { *(remainder as *mut usize) = state.free[bigger] };
                state.free[bigger] = remainder;
            }
            ptr
        } else {
            let align = layout.align().min(4096).max(size.min(4096));
            let aligned = (state.bump + align - 1) & !(align - 1);
            if state.bump_end < aligned || state.bump_end - aligned < size {
                if !refill(state) {
                    unlock();
                    return null_mut();
                }
            }
            let ptr = (state.bump + align - 1) & !(align - 1);
            state.bump = ptr + size;
            ptr
        };
        unlock();
        ptr as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let size = class_size(&layout);
        if size >= LARGE_THRESHOLD {
            if let Some(ptr) = core::ptr::NonNull::new(ptr) {
                // SAFETY: large allocations come from allocate_pages above
                // with exactly layout.size().div_ceil(4096) pages.
                let _ = unsafe { boot::free_pages(ptr, layout.size().div_ceil(4096)) };
            }
            return;
        }
        let index = bucket(size);
        if index >= BUCKETS {
            return;
        }
        lock();
        // SAFETY: lock held; block is at least 16 bytes, holds next pointer.
        let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
        unsafe { *(ptr as *mut usize) = state.free[index] };
        state.free[index] = ptr as usize;
        unlock();
    }
}

#[global_allocator]
static ALLOCATOR: ArenaAllocator = ArenaAllocator;
