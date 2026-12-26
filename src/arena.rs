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

const CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Smaller chunks tried when a full chunk allocation fails, so a
/// fragmented memory map degrades the reserve instead of emptying it.
const CHUNK_FALLBACKS: [usize; 3] = [CHUNK_BYTES, 4 * 1024 * 1024, 1024 * 1024];
const BOOTSTRAP_BYTES: usize = 8 * 1024 * 1024;
const BUCKETS: usize = 40; // size classes 16 .. 2^43
/// Allocations larger than this go straight to UEFI pages on the BSP,
/// at their exact page count. The old power-of-two classes rounded
/// a 110 MiB file up to 128 MiB and a 33 MiB PCM buffer up to
/// 64 MiB of contiguous firmware pages; after a first play had
/// allocated and freed a 640 MiB arena reserve, fragmented memory
/// could not supply that on the second play and the player
/// panicked in audio decode with the picker still on screen
/// (VP9 12-bit finished, reset reclaimed 768 MiB, then the 720p
/// file froze at "audio decode start"). Frame planes allocated on
/// AP decode workers stay at or below 4 MiB class, so only BSP
/// buffers (file, PCM) take this path.
const LARGE_THRESHOLD: usize = 4 * 1024 * 1024;
/// Buddy coalescing merges freed blocks back up to this size. A
/// low-resolution play splits the 4 MiB-class blocks a 1080p play
/// freed into 1 MiB and smaller pieces; without coalescing the next
/// 1080p play finds no intact 4 MiB block, drains the reserve chunk
/// by chunk, and an AP allocation failure hangs the picture pipeline
/// (log sequence 1080p ok, 720p ok, 360p ok, 1080p freeze at 5 s).
/// Capped at the bootstrap buffer size so buddy arithmetic stays
/// inside one aligned region.
const COALESCE_MAX: usize = 4 * 1024 * 1024;
/// Hard cap on arena chunks held from firmware at once. prewarm()
/// used to top the reserve back to 160 MiB on every playback-loop
/// iteration with no bound on total held memory: each seek's decoder
/// recreation burned fresh bump chunks, prewarm allocated more, and
/// after 17 seeks in the 720p file over a gigabyte of chunks was
/// held, firmware allocation failed, the reserve stayed empty, and
/// an AP allocation failure froze playback at the last seek
/// (target 162.7 s, alloc_failures still 0 in the final log line).
/// With the cap, prewarm reclaims empty chunks and reuses free
/// blocks instead of growing without bound.
const MAX_HELD_BYTES: usize = 448 * 1024 * 1024;

struct State {
    bump: usize,
    bump_end: usize,
    free: [usize; BUCKETS],
    /// Every chunk ever obtained from firmware, (base, bytes, live
    /// allocations). This registry is what makes a between-plays
    /// reset safe: a chunk may be returned to firmware only when its
    /// live count is zero, so long-lived picker allocations that
    /// share the heap with play allocations are never reclaimed
    /// from under their owners.
    chunks: [(usize, usize, usize); 1024],
    chunk_count: usize,
    chunk_hint: usize,
    bootstrap_live: usize,
    /// Chunks obtained on the BSP by prewarm(), waiting to become the
    /// bump chunk, with their sizes (fallback chunks are smaller).
    reserve: [(usize, usize); 64],
    reserve_count: usize,
    bootstrap_used: bool,
    alloc_failures: usize,
}

static LOCK: AtomicBool = AtomicBool::new(false);
static mut STATE: State = State {
    bump: 0,
    bump_end: 0,
    free: [0; BUCKETS],
    chunks: [(0, 0, 0); 1024],
    chunk_count: 0,
    chunk_hint: 0,
    bootstrap_live: 0,
    reserve: [(0, 0); 64],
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

fn register_chunk(state: &mut State, base: usize, bytes: usize) {
    if state.chunk_count < state.chunks.len() {
        state.chunks[state.chunk_count] = (base, bytes, 0);
        state.chunk_count += 1;
    }
    // Registry full: the chunk stays untracked and is simply never
    // reclaimed, which is the pre-reset behaviour, not corruption.
}

fn chunk_index(state: &mut State, ptr: usize) -> Option<usize> {
    // Hint first: decode allocations cluster in the current bump
    // chunk, and this runs under the lock on AP workers.
    let hint = state.chunk_hint;
    if hint < state.chunk_count {
        let (base, bytes, _) = state.chunks[hint];
        if (base..base + bytes).contains(&ptr) {
            return Some(hint);
        }
    }
    let found = state.chunks[..state.chunk_count]
        .iter()
        .position(|&(base, bytes, _)| (base..base + bytes).contains(&ptr));
    if let Some(index) = found {
        state.chunk_hint = index;
    }
    found
}

fn note_alloc(state: &mut State, ptr: usize) {
    let bootstrap_base = core::ptr::addr_of_mut!(BOOTSTRAP) as usize;
    if (bootstrap_base..bootstrap_base + BOOTSTRAP_BYTES).contains(&ptr) {
        state.bootstrap_live += 1;
    } else if let Some(index) = chunk_index(state, ptr) {
        state.chunks[index].2 += 1;
    }
}

fn note_free(state: &mut State, ptr: usize) {
    let bootstrap_base = core::ptr::addr_of_mut!(BOOTSTRAP) as usize;
    if (bootstrap_base..bootstrap_base + BOOTSTRAP_BYTES).contains(&ptr) {
        state.bootstrap_live = state.bootstrap_live.saturating_sub(1);
    } else if let Some(index) = chunk_index(state, ptr) {
        state.chunks[index].2 = state.chunks[index].2.saturating_sub(1);
    }
}

/// Reserve accounting for the log, so chunk/reserve arithmetic is
/// visible instead of guessed after a failure.
pub struct Stats {
    pub reserve_chunks: usize,
    pub reserve_bytes: usize,
    pub bump_remaining: usize,
    pub bootstrap_used: bool,
    pub alloc_failures: usize,
    pub reclaimed_chunks: usize,
    pub reclaimed_bytes: usize,
    pub live_chunks: usize,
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
        reclaimed_chunks: 0,
        reclaimed_bytes: 0,
        live_chunks: state.chunk_count,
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
    // Target is bytes, not chunk count: when a full chunk allocation
    // fails, allocate_chunk falls back to smaller chunks, and a
    // count-based target then reports a full reserve that holds a
    // fraction of the expected memory. The target used to be
    // chunks * 64 MiB from when chunks were 64 MiB; after chunks
    // shrank to 16 MiB that silently quadrupled the reserve to
    // 640 MiB, whose allocation and later freeing fragmented
    // firmware memory until the next play's large allocation failed.
    let target_bytes = chunks * CHUNK_BYTES;
    loop {
        // First return empty non-reserve chunks to firmware. During a
        // long play with many seeks, bump chunks whose allocations
        // have all been freed otherwise stay held forever (reset only
        // ran between plays), so total held memory grew seek by seek
        // until firmware allocation failed and the reserve could not
        // be refilled. A chunk with live count zero under the lock
        // has no live allocation by construction, and its free blocks
        // are dropped in the same critical section, so reclaiming it
        // mid-play cannot hand out reclaimed pages.
        let mut reclaim = [(0usize, 0usize); 64];
        let mut reclaim_count = 0usize;
        lock();
        // SAFETY: lock held, STATE only touched under lock.
        let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
        let reserve_bytes: usize = state.reserve[..state.reserve_count]
            .iter()
            .map(|&(_, bytes)| bytes)
            .sum();
        if reserve_bytes >= target_bytes || state.reserve_count >= state.reserve.len() {
            let out = stats(state);
            unlock();
            return out;
        }
        let held_bytes: usize = state.chunks[..state.chunk_count]
            .iter()
            .map(|&(_, bytes, _)| bytes)
            .sum();
        if held_bytes >= MAX_HELD_BYTES {
            // Reclaim empty chunks (not in reserve, not the bump
            // chunk) before giving up on the top-up.
            let mut kept = 0usize;
            for index in 0..state.chunk_count {
                let (base, bytes, live) = state.chunks[index];
                let in_reserve = state.reserve[..state.reserve_count]
                    .iter()
                    .any(|&(rbase, _)| rbase == base);
                let is_bump = (base..base + bytes).contains(&state.bump);
                if live == 0 && !in_reserve && !is_bump && reclaim_count < reclaim.len() {
                    reclaim[reclaim_count] = (base, bytes);
                    reclaim_count += 1;
                } else {
                    state.chunks[kept] = (base, bytes, live);
                    kept += 1;
                }
            }
            if reclaim_count > 0 {
                state.chunk_count = kept;
                state.chunk_hint = 0;
                let in_reclaimed = |ptr: usize| {
                    reclaim[..reclaim_count]
                        .iter()
                        .any(|&(base, bytes)| (base..base + bytes).contains(&ptr))
                };
                for bucket in state.free.iter_mut() {
                    let mut link = bucket;
                    while *link != 0 {
                        // SAFETY: free block holds its next pointer.
                        let next = unsafe { *(*link as *const usize) };
                        if in_reclaimed(*link) {
                            *link = next;
                        } else {
                            // SAFETY: free block holds its next pointer.
                            link = unsafe { &mut *(*link as *mut usize) };
                        }
                    }
                }
            }
            if reclaim_count == 0 {
                // At the cap with nothing reclaimable: reuse of free
                // blocks must serve AP allocations. Allocating more
                // firmware chunks is what exhausted memory before.
                let out = stats(state);
                unlock();
                return out;
            }
            unlock();
            for &(base, bytes) in &reclaim[..reclaim_count] {
                if let Some(ptr) = core::ptr::NonNull::new(base as *mut u8) {
                    // SAFETY: chunk from allocate_pages, live count
                    // zero, removed from allocator structures above.
                    let _ = unsafe { boot::free_pages(ptr, bytes / 4096) };
                }
            }
            continue;
        }
        // Allocate under the lock on the BSP, before workers decode;
        // AP allocations spin briefly instead of racing the count.
        match allocate_chunk() {
            Some(chunk) => {
                register_chunk(state, chunk.0, chunk.1);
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
            register_chunk(state, base, bytes);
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

/// Reset the arena between picker plays. Call only on the BSP after
/// the workers have stopped and the play's allocations are dropped.
///
/// Multi-play state was the root of the picker-era freezes: the
/// reserve (640 MiB after a play) stayed held while the next file
/// and its PCM tried to allocate large contiguous firmware pages,
/// and fragmented free lists from a low-resolution play starved the
/// next 1080p play. Reclaiming every chunk with no live allocations
/// returns that memory to firmware and drops the free blocks that
/// pointed into it, so the next play starts like the first. Chunks
/// holding live allocations (the picker file list) are kept, with
/// their free blocks, exactly as they are.
pub fn reset_between_plays() -> Stats {
    let mut reclaim = [(0usize, 0usize); 1024];
    let mut reclaim_count = 0usize;
    let bootstrap_base = core::ptr::addr_of_mut!(BOOTSTRAP) as usize;
    lock();
    // SAFETY: lock held.
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    let mut kept = 0usize;
    for index in 0..state.chunk_count {
        let (base, bytes, live) = state.chunks[index];
        if live == 0 {
            reclaim[reclaim_count] = (base, bytes);
            reclaim_count += 1;
        } else {
            state.chunks[kept] = (base, bytes, live);
            kept += 1;
        }
    }
    state.chunk_count = kept;
    state.chunk_hint = 0;
    let in_reclaimed = |ptr: usize| {
        reclaim[..reclaim_count]
            .iter()
            .any(|&(base, bytes)| (base..base + bytes).contains(&ptr))
    };
    // Reserve chunks are all live-free by construction; drop the
    // reclaimed ones from the reserve list.
    let mut reserve_kept = 0usize;
    for index in 0..state.reserve_count {
        let chunk = state.reserve[index];
        if !in_reclaimed(chunk.0) {
            state.reserve[reserve_kept] = chunk;
            reserve_kept += 1;
        }
    }
    state.reserve_count = reserve_kept;
    // Bootstrap buffer resets only when nothing live sits in it.
    let reset_bootstrap = state.bootstrap_live == 0;
    if reset_bootstrap {
        state.bootstrap_used = false;
    }
    let in_reset_bootstrap = |ptr: usize| {
        reset_bootstrap
            && (bootstrap_base..bootstrap_base + BOOTSTRAP_BYTES).contains(&ptr)
    };
    if in_reclaimed(state.bump) || in_reset_bootstrap(state.bump) {
        state.bump = 0;
        state.bump_end = 0;
    }
    // Drop free blocks pointing into reclaimed memory; keeping one
    // would hand out firmware pages that no longer belong to us.
    for bucket in state.free.iter_mut() {
        let mut link = bucket;
        while *link != 0 {
            // SAFETY: free block holds its next pointer.
            let next = unsafe { *(*link as *const usize) };
            if in_reclaimed(*link) || in_reset_bootstrap(*link) {
                *link = next;
            } else {
                // SAFETY: free block holds its next pointer.
                link = unsafe { &mut *(*link as *mut usize) };
            }
        }
    }
    let mut out = stats(state);
    out.reclaimed_chunks = reclaim_count;
    out.reclaimed_bytes = reclaim[..reclaim_count].iter().map(|&(_, b)| b).sum();
    unlock();
    // Return pages outside the lock; the chunks are already removed
    // from every allocator structure, so nothing can reuse them.
    for &(base, bytes) in &reclaim[..reclaim_count] {
        if let Some(ptr) = core::ptr::NonNull::new(base as *mut u8) {
            // SAFETY: chunk came from allocate_pages with bytes/4096
            // pages and has no live allocations.
            let _ = unsafe { boot::free_pages(ptr, bytes / 4096) };
        }
    }
    out
}

pub struct ArenaAllocator;

unsafe impl GlobalAlloc for ArenaAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = class_size(&layout);
        if layout.size() > LARGE_THRESHOLD {
            // Large buffers (video file, PCM, pixels) are allocated
            // and freed on the BSP, so Boot Services pages are safe
            // here. Exact page count, not the power-of-two class:
            // rounding 110 MiB up to 128 MiB of contiguous pages is
            // what fragmented firmware memory refused on play two.
            // AP decode allocations stay below this threshold; an AP
            // reaching here gets null rather than a Boot Services
            // call that hangs the machine.
            if !on_bsp() {
                return null_mut();
            }
            let extra = if layout.align() > 4096 { layout.align() / 4096 } else { 0 };
            let pages = layout.size().div_ceil(4096) + extra;
            return match boot::allocate_pages(
                AllocateType::AnyPages,
                MemoryType::LOADER_DATA,
                pages,
            ) {
                Ok(ptr) => {
                    let base = ptr.as_ptr() as usize;
                    if extra == 0 {
                        base as *mut u8
                    } else {
                        // Align up inside the extra pages and stash
                        // the base just before the returned pointer
                        // so dealloc can free the whole allocation.
                        let aligned = (base + 8 + layout.align() - 1) & !(layout.align() - 1);
                        unsafe { *((aligned - 8) as *mut usize) = base };
                        aligned as *mut u8
                    }
                }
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
            // Bump blocks are page-aligned at most. Aligning to the
            // full size class wasted up to a whole class per block
            // whenever small allocations interleaved with frame
            // planes (720p luma is a 1 MiB class): a 16 MiB chunk
            // burned in a handful of frames, every seek drained the
            // reserve, and prewarm kept allocating fresh firmware
            // chunks until memory ran out. Buddy coalescing now
            // checks size alignment explicitly before merging, so
            // packed bump blocks simply do not coalesce; exact-class
            // free-list reuse is the main recycling path.
            let align = size.min(4096);
            let mut aligned = (state.bump + align - 1) & !(align - 1);
            // A fallback chunk (16/4 MiB, page-aligned base) may be
            // too small once alignment is applied; keep refilling
            // while reserve chunks remain instead of failing.
            let mut refills = 0;
            while aligned + size > state.bump_end {
                if refills > 64 || !refill(state) {
                    state.alloc_failures += 1;
                    unlock();
                    return null_mut();
                }
                refills += 1;
                aligned = (state.bump + align - 1) & !(align - 1);
            }
            state.bump = aligned + size;
            aligned
        };
        note_alloc(state, ptr);
        unlock();
        ptr as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let size = class_size(&layout);
        if layout.size() > LARGE_THRESHOLD {
            let extra = if layout.align() > 4096 { layout.align() / 4096 } else { 0 };
            let base = if extra == 0 {
                ptr
            } else {
                // SAFETY: alloc stashed the page base before ptr.
                unsafe { *((ptr as usize - 8) as *const usize) as *mut u8 }
            };
            if let Some(ptr) = core::ptr::NonNull::new(base) {
                // SAFETY: large allocations come from allocate_pages
                // above with exactly this page count, freed on BSP.
                let _ = unsafe {
                    boot::free_pages(ptr, layout.size().div_ceil(4096) + extra)
                };
            }
            return;
        }
        let mut index = bucket(size);
        if index >= BUCKETS {
            return;
        }
        lock();
        // SAFETY: lock held; block is at least 16 bytes, holds next pointer.
        let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
        // Buddy coalescing: if the pair block is free, merge and
        // retry one class up. This is what restores intact 4 MiB
        // blocks after a low-resolution play split them into small
        // pieces; splitting without coalescing is one-way, so every
        // low -> high resolution transition drained fresh reserve
        // chunks until an AP allocation failed and hung playback.
        // Blocks are size-class aligned (see bump allocation), so
        // the buddy address is ptr ^ size. Only blocks at least
        // 4 KiB coalesce; smaller lists are long and the scan runs
        // under the lock on APs.
        note_free(state, ptr as usize);
        let mut block = ptr as usize;
        let mut block_size = size;
        // Bootstrap buffer is only page-aligned, so its blocks are
        // not buddy pairs; never coalesce them.
        let bootstrap_base = core::ptr::addr_of_mut!(BOOTSTRAP) as usize;
        let in_bootstrap = (bootstrap_base..bootstrap_base + BOOTSTRAP_BYTES).contains(&block);
        while !in_bootstrap && block_size >= 4096 && block_size < COALESCE_MAX && block % block_size == 0 {
            let buddy = block ^ block_size;
            // Never merge across a chunk boundary: reset_between_plays
            // reclaims whole chunks, and a merged block spanning two
            // chunks would point into reclaimed firmware pages.
            if chunk_index(state, block) != chunk_index(state, buddy) {
                break;
            }
            let mut link = &mut state.free[index];
            let mut found = false;
            while *link != 0 {
                if *link == buddy {
                    // SAFETY: free block holds its next pointer.
                    *link = unsafe { *(buddy as *const usize) };
                    found = true;
                    break;
                }
                // SAFETY: free block holds its next pointer.
                link = unsafe { &mut *(*link as *mut usize) };
            }
            if !found {
                break;
            }
            block = block.min(buddy);
            block_size *= 2;
            index += 1;
        }
        unsafe { *(block as *mut usize) = state.free[index] };
        state.free[index] = block;
        unlock();
    }
}

#[global_allocator]
static ALLOCATOR: ArenaAllocator = ArenaAllocator;
