//! Thread-safe arena allocator.
//!
//! The uefi crate global allocator calls Boot Services AllocatePool on
//! every allocation. AP cores must not call Boot Services, and frame
//! threading allocates on APs, so allocations are served from RAM
//! chunks obtained on the BSP. A spinlock serializes the free lists.
//!
//! Three layers keep a small allocation from ever returning null just
//! because the reserve ran dry (the boot panic after the picker: the
//! picker allocated before any prewarm, the reserve was empty, and a
//! 64-byte allocation failed):
//! 1. prewarm() tops up a reserve of chunks on the BSP, early in main
//!    and before every play.
//! 2. On the BSP, refill falls back to allocate_pages directly, the
//!    pre-picker behaviour. The BSP is identified by the APIC id
//!    recorded in init_bsp(); before that runs only the BSP executes,
//!    so an unrecorded id also means BSP.
//! 3. On an AP with an empty reserve, a static bootstrap buffer in
//!    BSS serves allocations instead of calling Boot Services or
//!    returning null. It is only touched in that emergency, so its
//!    size is a safety net, not working memory.

use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use uefi::boot::{self, AllocateType, MemoryType};

const CHUNK_BYTES: usize = 64 * 1024 * 1024;
/// Smaller chunks tried when a full chunk allocation fails, so a
/// fragmented memory map degrades the reserve instead of emptying it.
const CHUNK_FALLBACKS: [usize; 3] = [CHUNK_BYTES, 16 * 1024 * 1024, 4 * 1024 * 1024];
const BOOTSTRAP_BYTES: usize = 8 * 1024 * 1024;
const BUCKETS: usize = 40; // size classes 16 .. 2^43
/// Allocations at or above this go straight to UEFI pages on the BSP.
/// The arena chunk is 64 MiB, so a 110 MiB file buffer (128 MiB size
/// class) previously overflowed the chunk and corrupted memory.
/// 8 MiB, not 4: a 1080p luma plane is ~2 MiB, a 4 MiB size class, and
/// frame buffers are allocated on AP decode workers, which must never
/// call Boot Services. They belong in the arena.
const LARGE_THRESHOLD: usize = 8 * 1024 * 1024;

struct State {
    bump: usize,
    bump_end: usize,
    free: [usize; BUCKETS],
    /// Chunks obtained on the BSP by prewarm(), waiting to become the
    /// bump chunk, with their sizes (fallback chunks are smaller).
    reserve: [(usize, usize); 16],
    reserve_count: usize,
    bootstrap_used: bool,
    alloc_failures: usize,
}

static LOCK: AtomicBool = AtomicBool::new(false);
static mut STATE: State = State {
    bump: 0,
    bump_end: 0,
    free: [0; BUCKETS],
    reserve: [(0, 0); 16],
    reserve_count: 0,
    bootstrap_used: false,
    alloc_failures: 0,
};

/// Emergency buffer for AP allocations with an empty reserve. In BSS,
/// so it costs no file size and needs no Boot Services call.
#[repr(align(4096))]
struct Bootstrap([u8; BOOTSTRAP_BYTES]);
static mut BOOTSTRAP: Bootstrap = Bootstrap([0; BOOTSTRAP_BYTES]);

/// APIC id of the BSP, recorded by init_bsp(). u32::MAX = not yet
/// recorded; only the BSP runs before main records it, so allocations
/// in that window are on the BSP by construction.
static BSP_APIC_ID: AtomicU32 = AtomicU32::new(u32::MAX);

fn current_apic_id() -> u32 {
    // Initial APIC id from CPUID leaf 1. Enough to tell the BSP from
    // APs on this class of machine (ids fit in a byte below 256
    // threads); a collision would only send an AP down the BSP
    // fallback, which prewarm sizing makes unreachable in practice.
    unsafe { core::arch::x86_64::__cpuid(1).ebx >> 24 }
}

fn on_bsp() -> bool {
    let bsp = BSP_APIC_ID.load(Ordering::Acquire);
    bsp == u32::MAX || bsp == current_apic_id()
}

/// Record the BSP identity and prewarm the reserve. Call first thing
/// in main, before the picker or any other allocation-heavy work.
pub fn init_bsp() -> Stats {
    BSP_APIC_ID.store(current_apic_id(), Ordering::Release);
    // Two chunks only. Reserving 512 MiB at boot, before the video
    // file itself is loaded, pressured/fragmented firmware memory;
    // Renderer tops the reserve up to four chunks per play, after
    // the file and PCM are already in RAM (pre-picker sizing).
    prewarm(2)
}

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

fn allocate_chunk() -> Option<(usize, usize)> {
    for bytes in CHUNK_FALLBACKS {
        if let Ok(ptr) = boot::allocate_pages(
            AllocateType::AnyPages,
            MemoryType::LOADER_DATA,
            bytes / 4096,
        ) {
            return Some((ptr.as_ptr() as usize, bytes));
        }
    }
    None
}

/// Reserve accounting for the log, so chunk/reserve arithmetic is
/// visible instead of guessed after a failure.
pub struct Stats {
    pub reserve_chunks: usize,
    pub reserve_bytes: usize,
    pub bump_remaining: usize,
    pub bootstrap_used: bool,
    pub alloc_failures: usize,
}

fn stats(state: &State) -> Stats {
    Stats {
        reserve_chunks: state.reserve_count,
        reserve_bytes: state.reserve[..state.reserve_count]
            .iter()
            .map(|&(_, bytes)| bytes)
            .sum(),
        bump_remaining: state.bump_end.saturating_sub(state.bump),
        bootstrap_used: state.bootstrap_used,
        alloc_failures: state.alloc_failures,
    }
}

/// Current reserve accounting, for the log.
pub fn snapshot() -> Stats {
    lock();
    // SAFETY: lock held.
    let state = unsafe { &*core::ptr::addr_of!(STATE) };
    let out = stats(state);
    unlock();
    out
}

/// Top up the chunk reserve on the BSP. Called early in main and
/// before every picker play: decoding (plus a decoder recreation per
/// seek) drains the bump chunk, and without fresh reserve chunks the
/// next play's AP allocations had nowhere to go. Topping up only
/// allocates the missing chunks, so repeated calls do not leak.
pub fn prewarm(chunks: usize) -> Stats {
    loop {
        lock();
        // SAFETY: lock held, STATE only touched under lock.
        let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
        if state.reserve_count >= chunks.min(state.reserve.len()) {
            let out = stats(state);
            unlock();
            return out;
        }
        // Allocate under the lock on the BSP, before workers decode;
        // AP allocations spin briefly instead of racing the count.
        match allocate_chunk() {
            Some(chunk) => {
                state.reserve[state.reserve_count] = chunk;
                state.reserve_count += 1;
                unlock();
            }
            None => {
                let out = stats(state);
                unlock();
                return out;
            }
        }
    }
}

/// Make a fresh chunk the bump chunk. Reserve first (no Boot Services
/// call, safe on APs). With an empty reserve the BSP allocates a
/// chunk directly, restoring the pre-picker behaviour that let boot
/// and picker allocations succeed; an AP falls back to the static
/// bootstrap buffer rather than calling Boot Services (which hung
/// the machine) or returning null (which panicked at boot).
fn refill(state: &mut State) -> bool {
    if state.reserve_count > 0 {
        state.reserve_count -= 1;
        let (base, bytes) = state.reserve[state.reserve_count];
        // The old chunk remainder is abandoned (bounded waste); its
        // freed blocks stay reachable through the free lists.
        state.bump = base;
        state.bump_end = base + bytes;
        return true;
    }
    if on_bsp() {
        if let Some((base, bytes)) = allocate_chunk() {
            state.bump = base;
            state.bump_end = base + bytes;
            return true;
        }
    }
    if !state.bootstrap_used {
        state.bootstrap_used = true;
        let base = core::ptr::addr_of_mut!(BOOTSTRAP) as usize;
        state.bump = base;
        state.bump_end = base + BOOTSTRAP_BYTES;
        return true;
    }
    false
}

pub struct ArenaAllocator;

unsafe impl GlobalAlloc for ArenaAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = class_size(&layout);
        if size >= LARGE_THRESHOLD {
            // Large buffers (video file, PCM, packet store) are allocated
            // and freed on the BSP, so Boot Services pages are safe here.
            // AP decode allocations stay below this threshold.
            return match boot::allocate_pages(
                AllocateType::AnyPages,
                MemoryType::LOADER_DATA,
                size / 4096,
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
        // Exact size class first, then split a larger free block
        // (buddy-style halving, remainders go back on their free
        // lists). Without splitting, freed blocks of the wrong class
        // are unusable and the bump chunk drains until AP allocations
        // fail: a 1080p luma plane is a 4 MiB class block, and the
        // prefill peak (frame queue + reorder buffer + in-flight
        // pictures + DPB + per-slice backup clones) holds dozens of
        // them at once. An AP allocation failure panics that core in
        // hlt, its picture rows never publish, every dependent
        // picture waits forever, and the BSP hangs in decode-fill
        // with the first frame frozen and audio still pumping.
        let split = if state.free[index] == 0 {
            let mut found = 0usize;
            for larger in index + 1..BUCKETS {
                if state.free[larger] != 0 {
                    let block = state.free[larger];
                    state.free[larger] = unsafe { *(block as *const usize) };
                    let mut block_size = 16usize << larger;
                    while block_size > size {
                        block_size /= 2;
                        let rest = block + block_size;
                        let rest_index = bucket(block_size);
                        unsafe { *(rest as *mut usize) = state.free[rest_index] };
                        state.free[rest_index] = rest;
                    }
                    found = block;
                    break;
                }
            }
            found
        } else {
            0
        };
        let ptr = if state.free[index] != 0 {
            let ptr = state.free[index];
            state.free[index] = unsafe { *(ptr as *const usize) };
            ptr
        } else if split != 0 {
            split
        } else {
            if state.bump_end - state.bump < size && !refill(state) {
                state.alloc_failures += 1;
                unlock();
                return null_mut();
            }
            if state.bump_end - state.bump < size {
                // Refill gave a chunk smaller than the request (only
                // possible from the bootstrap buffer near exhaustion).
                state.alloc_failures += 1;
                unlock();
                return null_mut();
            }
            let ptr = state.bump;
            state.bump += size;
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
                // with exactly size/4096 pages, freed on the BSP.
                let _ = unsafe { boot::free_pages(ptr, size / 4096) };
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
