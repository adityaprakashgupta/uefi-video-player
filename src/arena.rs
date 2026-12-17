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
/// 8 MiB, not 4: a 1080p luma plane is ~2 MiB, a 4 MiB size class, and
/// frame buffers are allocated on AP decode workers, which must never
/// call Boot Services. They belong in the arena.
const LARGE_THRESHOLD: usize = 8 * 1024 * 1024;

struct State {
    bump: usize,
    bump_end: usize,
    free: [usize; BUCKETS],
    /// Chunks obtained on the BSP by prewarm(), waiting to become the
    /// bump chunk. refill() only pops from here, so an allocation on
    /// an AP core never calls Boot Services.
    reserve: [usize; 16],
    reserve_count: usize,
}

static LOCK: AtomicBool = AtomicBool::new(false);
static mut STATE: State = State {
    bump: 0,
    bump_end: 0,
    free: [0; BUCKETS],
    reserve: [0; 16],
    reserve_count: 0,
};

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

/// Top up the chunk reserve on the BSP before playback. Called on
/// every picker play: the first play's decoding (plus a decoder
/// recreation per seek) drains the bump chunk, and without fresh
/// reserve chunks the next play's AP allocations had nowhere to go.
/// Topping up only allocates the missing chunks, so repeated calls
/// do not leak.
pub fn prewarm(chunks: usize) {
    loop {
        lock();
        // SAFETY: lock held, STATE only touched under lock.
        let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
        if state.reserve_count >= chunks.min(state.reserve.len()) {
            unlock();
            return;
        }
        // Allocate outside the lock would race other allocators on the
        // reserve count; allocate_pages on the BSP under the lock is
        // what the old refill did, but now it only happens here, on
        // the BSP, before workers decode.
        match boot::allocate_pages(
            AllocateType::AnyPages,
            MemoryType::LOADER_DATA,
            CHUNK_BYTES / 4096,
        ) {
            Ok(ptr) => {
                state.reserve[state.reserve_count] = ptr.as_ptr() as usize;
                state.reserve_count += 1;
                unlock();
            }
            Err(_) => {
                unlock();
                return;
            }
        }
    }
}

/// Make a reserve chunk the bump chunk. No Boot Services call: this
/// runs on whichever core allocates, including AP decode workers.
/// The old refill called allocate_pages here; when the bump chunk ran
/// out mid-decode on an AP (second picker play, after seeks), that
/// Boot Services call from an AP hung the machine: video frozen,
/// audio pump AP still running, keys dead.
fn refill(state: &mut State) -> bool {
    if state.reserve_count == 0 {
        return false;
    }
    state.reserve_count -= 1;
    // The old chunk remainder is abandoned (bounded waste); its freed
    // blocks stay reachable through the free lists.
    state.bump = state.reserve[state.reserve_count];
    state.bump_end = state.bump + CHUNK_BYTES;
    true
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
        let ptr = if state.free[index] != 0 {
            let ptr = state.free[index];
            state.free[index] = unsafe { *(ptr as *const usize) };
            ptr
        } else {
            if state.bump_end - state.bump < size && !refill(state) {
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
