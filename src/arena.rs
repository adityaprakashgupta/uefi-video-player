//! OS-style physical memory pool and epoch allocator.
//!
//! At entry the player reads the UEFI memory map, claims most
//! conventional RAM (8-12 GiB on a typical 16 GiB laptop, always
//! leaving firmware a reserve), and thereafter serves every Rust
//! allocation itself. Application processors therefore never call
//! Boot Services to allocate or free memory.
//!
//! The pool has two regions:
//!
//! * a permanent bump region for the file picker and other
//!   session-long data; it is never reset;
//! * an epoch region for playback. Free lists recycle blocks
//!   within a play, and the whole epoch is reset between plays so
//!   fragmentation from one codec cannot starve the next.
//!
//! Reset is survivor-aware. Every live allocation is tracked, and
//! allocations still live at reset (picker data allocated outside
//! the permanent region, codec lookup tables in `OnceLock`s, the
//! job-queue capacity, an error string being handed back to the
//! picker) have their ranges reserved in the next epoch instead of
//! being reused underneath their owners. Once a survivor is freed,
//! its range becomes ordinary epoch memory at the following reset.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_os = "uefi")]
use uefi::boot::{self, AllocateType, MemoryType};
#[cfg(target_os = "uefi")]
use uefi::mem::memory_map::MemoryMap as _;

const PAGE_BYTES: usize = 4096;
const BOOTSTRAP_BYTES: usize = 512 * 1024;
const SEGMENT_BYTES: usize = 1024 * 1024;
const MAX_EXTENTS: usize = 256;
const MAX_RESERVED: usize = 16_384;
const BUCKETS: usize = 40; // size classes 16 ..= 2^43

#[repr(C, align(4096))]
struct Bootstrap([u8; BOOTSTRAP_BYTES]);

static mut BOOTSTRAP: Bootstrap = Bootstrap([0; BOOTSTRAP_BYTES]);

#[derive(Clone, Copy)]
struct Extent {
    start: usize,
    end: usize,
    cursor: usize,
    reserved_index: usize,
    segment_offset: usize,
}

impl Extent {
    const EMPTY: Self = Self {
        start: 0,
        end: 0,
        cursor: 0,
        reserved_index: 0,
        segment_offset: 0,
    };
}

struct State {
    initialized: bool,
    permanent_mode: bool,
    bootstrap_cursor: usize,
    permanent_start: usize,
    permanent_end: usize,
    permanent_cursor: usize,
    extents: [Extent; MAX_EXTENTS],
    extent_count: usize,
    // Original firmware allocations behind the extents, kept so
    // release_pool can hand every page back on exit. The extents
    // themselves cannot be freed directly: the permanent region
    // is carved out of the largest one, shifting its start off
    // the allocation boundary.
    allocations: [(usize, usize); MAX_EXTENTS],
    allocation_count: usize,
    current_extent: usize,
    free: [usize; BUCKETS],
    reserved: [(usize, usize); MAX_RESERVED],
    reserved_count: usize,
    segment_counts: usize,
    segment_count: usize,
    live_count: usize,
    pool_bytes: usize,
    conventional_bytes: usize,
    firmware_reserve_bytes: usize,
    alloc_failures: usize,
    epoch: u64,
    resets: u64,
    survivor_bytes: usize,
    bsp_apic: u32,
}

impl State {
    const fn new() -> Self {
        Self {
            initialized: false,
            permanent_mode: false,
            bootstrap_cursor: 0,
            permanent_start: 0,
            permanent_end: 0,
            permanent_cursor: 0,
            extents: [Extent::EMPTY; MAX_EXTENTS],
            extent_count: 0,
            allocations: [(0, 0); MAX_EXTENTS],
            allocation_count: 0,
            current_extent: 0,
            free: [0; BUCKETS],
            reserved: [(0, 0); MAX_RESERVED],
            reserved_count: 0,
            segment_counts: 0,
            segment_count: 0,
            live_count: 0,
            pool_bytes: 0,
            conventional_bytes: 0,
            firmware_reserve_bytes: 0,
            alloc_failures: 0,
            epoch: 0,
            resets: 0,
            survivor_bytes: 0,
            bsp_apic: u32::MAX,
        }
    }
}

static LOCK: AtomicBool = AtomicBool::new(false);
static mut STATE: State = State::new();

fn lock() {
    while LOCK.swap(true, Ordering::AcqRel) {
        core::hint::spin_loop();
    }
}

fn unlock() {
    LOCK.store(false, Ordering::Release);
}

fn state() -> &'static mut State {
    // SAFETY: every caller holds LOCK, or is in single-threaded init
    // before AP workers exist. STATE is only touched under LOCK.
    unsafe { &mut *core::ptr::addr_of_mut!(STATE) }
}

fn bucket(size: usize) -> usize {
    // size is a power of two >= 16.
    (usize::BITS - size.leading_zeros() - 1) as usize - 4
}

fn class_size(layout: &Layout) -> Option<usize> {
    let need = layout.size().max(layout.align()).max(16);
    let size = need.checked_next_power_of_two()?;
    if bucket(size) >= BUCKETS {
        None
    } else {
        Some(size)
    }
}

fn align_up(value: usize, align: usize) -> Option<usize> {
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

fn segment_add(state: &mut State, ptr: usize, size: usize, delta: i32) {
    if state.segment_counts == 0 || size == 0 {
        return;
    }
    for extent in &state.extents[..state.extent_count] {
        if ptr < extent.start || ptr >= extent.end {
            continue;
        }
        let first = (ptr - extent.start) / SEGMENT_BYTES;
        let last = (ptr + size - 1 - extent.start) / SEGMENT_BYTES;
        for segment in first..=last {
            let index = extent.segment_offset + segment;
            if index >= state.segment_count {
                break;
            }
            // SAFETY: segment_counts points to segment_count u32s
            // carved from the permanent region at install time, and
            // every access happens under LOCK.
            let count = unsafe { &mut *(state.segment_counts as *mut u32).add(index) };
            if delta > 0 {
                *count = count.saturating_add(1);
            } else {
                *count = count.saturating_sub(1);
            }
        }
        return;
    }
}

fn bootstrap_alloc(state: &mut State, layout: &Layout, size: usize) -> usize {
    let base = core::ptr::addr_of_mut!(BOOTSTRAP) as usize;
    let align = layout.align().max(16);
    let Some(pos) = align_up(base + state.bootstrap_cursor, align) else {
        return 0;
    };
    let offset = pos - base;
    if offset > BOOTSTRAP_BYTES || BOOTSTRAP_BYTES - offset < size {
        return 0;
    }
    state.bootstrap_cursor = offset + size;
    pos
}

fn permanent_alloc(state: &mut State, layout: &Layout, size: usize) -> usize {
    if state.permanent_start == 0 {
        return 0;
    }
    // Align small blocks to their size class (capped at a page) so
    // later reuse keeps useful alignment, as in the epoch region.
    let align = layout.align().max(size.min(PAGE_BYTES)).max(16);
    let Some(pos) = align_up(state.permanent_cursor, align) else {
        return 0;
    };
    if pos > state.permanent_end || state.permanent_end - pos < size {
        return 0;
    }
    state.permanent_cursor = pos + size;
    pos
}

fn bump_alloc(state: &mut State, layout: &Layout, size: usize) -> usize {
    let align = layout.align().max(size.min(PAGE_BYTES)).max(16);
    // Start at the current extent, then wrap once: a large block may
    // still fit an earlier extent's unused tail.
    for step in 0..state.extent_count {
        let index = (state.current_extent + step) % state.extent_count;
        let extent = &mut state.extents[index];
        let mut pos = match align_up(extent.cursor.max(extent.start), align) {
            Some(pos) => pos,
            None => continue,
        };
        // Skip survivor ranges reserved by the last reset. The
        // reserved index only moves forward within an epoch because
        // the cursor only moves forward.
        while extent.reserved_index < state.reserved_count {
            let (reserved_start, reserved_end) = state.reserved[extent.reserved_index];
            if reserved_end <= pos {
                extent.reserved_index += 1;
                continue;
            }
            if reserved_start >= pos.saturating_add(size) {
                break;
            }
            match align_up(reserved_end, align) {
                Some(next) => pos = next,
                None => break,
            }
        }
        if pos <= extent.end && extent.end - pos >= size {
            extent.cursor = pos + size;
            state.current_extent = index;
            return pos;
        }
    }
    0
}

fn free_alloc(state: &mut State, layout: &Layout, size: usize) -> usize {
    let align = layout.align().max(16);
    let index = bucket(size);
    // Exact size class first, searching a bounded prefix for a block
    // with the requested alignment.
    let mut previous = 0usize;
    let mut current = state.free[index];
    for _ in 0..64 {
        if current == 0 {
            break;
        }
        let next = unsafe { *(current as *const usize) };
        if current % align == 0 {
            if previous == 0 {
                state.free[index] = next;
            } else {
                unsafe { *(previous as *mut usize) = next };
            }
            return current;
        }
        previous = current;
        current = next;
    }
    // Split a larger free block. After many seeks the free lists
    // hold other codecs' size classes; without splitting every
    // 1080p plane burns fresh bump memory.
    for bigger in index + 1..BUCKETS {
        let mut previous = 0usize;
        let mut current = state.free[bigger];
        for _ in 0..64 {
            if current == 0 {
                break;
            }
            let next = unsafe { *(current as *const usize) };
            if current % align == 0 {
                if previous == 0 {
                    state.free[bigger] = next;
                } else {
                    unsafe { *(previous as *mut usize) = next };
                }
                let mut level = bigger;
                while level > index {
                    level -= 1;
                    let half = 16usize << level;
                    let remainder = current + half;
                    unsafe { *(remainder as *mut usize) = state.free[level] };
                    state.free[level] = remainder;
                }
                return current;
            }
            previous = current;
            current = next;
        }
    }
    0
}

fn alloc_locked(state: &mut State, layout: &Layout) -> usize {
    let Some(size) = class_size(layout) else {
        state.alloc_failures += 1;
        return 0;
    };
    let ptr = if !state.initialized {
        bootstrap_alloc(state, layout, size)
    } else if state.permanent_mode {
        // Permanent first; epoch memory is the fallback and will be
        // survivor-reserved at reset if still live.
        let ptr = permanent_alloc(state, layout, size);
        if ptr != 0 {
            ptr
        } else {
            let ptr = free_alloc(state, layout, size);
            if ptr != 0 {
                ptr
            } else {
                bump_alloc(state, layout, size)
            }
        }
    } else {
        let ptr = free_alloc(state, layout, size);
        if ptr != 0 {
            ptr
        } else {
            bump_alloc(state, layout, size)
        }
    };
    if ptr == 0 {
        state.alloc_failures += 1;
        return 0;
    }
    // Segment-level survivor tracking: bounded by pool size, not
    // by allocation count, so a long file's hundreds of thousands
    // of packet allocations cannot exhaust the tracker.
    segment_add(state, ptr, size, 1);
    state.live_count += 1;
    ptr
}

fn in_epoch(state: &State, ptr: usize) -> bool {
    state.extents[..state.extent_count]
        .iter()
        .any(|extent| ptr >= extent.start && ptr < extent.end)
}

fn dealloc_locked(state: &mut State, ptr: usize, layout: &Layout) {
    let size = class_size(layout);
    if state.initialized {
        if let Some(size) = size {
            segment_add(state, ptr, size, -1);
        }
        state.live_count = state.live_count.saturating_sub(1);
    }
    if !state.initialized || !in_epoch(state, ptr) {
        // Bootstrap and permanent allocations are bump-only.
        return;
    }
    if let Some(size) = size {
        if size >= 16 && size.is_power_of_two() && bucket(size) < BUCKETS {
            let index = bucket(size);
            unsafe { *(ptr as *mut usize) = state.free[index] };
            state.free[index] = ptr;
        }
    }
}

pub struct Snapshot {
    pub pool_bytes: usize,
    pub conventional_bytes: usize,
    pub firmware_reserve_bytes: usize,
    pub permanent_bytes: usize,
    pub permanent_used: usize,
    pub epoch_cursor_bytes: usize,
    pub live_allocations: usize,
    pub survivor_bytes: usize,
    pub alloc_failures: usize,
    pub epoch: u64,
    pub resets: u64,
    // Compatibility names for existing log lines.
    pub reserve_chunks: usize,
    pub reserve_bytes: usize,
    pub bump_remaining: usize,
    pub bootstrap_used: bool,
    pub live_chunks: usize,
}

pub fn snapshot() -> Snapshot {
    lock();
    let state = state();
    let epoch_cursor_bytes = state.extents[..state.extent_count]
        .iter()
        .map(|extent| extent.cursor.saturating_sub(extent.start))
        .sum();
    let snap = Snapshot {
        pool_bytes: state.pool_bytes,
        conventional_bytes: state.conventional_bytes,
        firmware_reserve_bytes: state.firmware_reserve_bytes,
        permanent_bytes: state.permanent_end.saturating_sub(state.permanent_start),
        permanent_used: state.permanent_cursor.saturating_sub(state.permanent_start),
        epoch_cursor_bytes,
        live_allocations: state.live_count,
        survivor_bytes: state.survivor_bytes,
        alloc_failures: state.alloc_failures,
        epoch: state.epoch,
        resets: state.resets,
        reserve_chunks: state.extent_count,
        reserve_bytes: state.pool_bytes,
        bump_remaining: state.pool_bytes.saturating_sub(epoch_cursor_bytes),
        bootstrap_used: state.bootstrap_cursor > 0,
        live_chunks: state.extent_count,
    };
    unlock();
    snap
}

pub struct Reset {
    pub reclaimed_chunks: usize,
    pub reclaimed_bytes: usize,
    pub live_chunks: usize,
    pub reserve_bytes: usize,
    pub alloc_failures: usize,
    pub survivor_segments: usize,
    pub survivor_bytes: usize,
    pub skipped: bool,
}

/// Reset the playback epoch. Must only be called when no AP worker,
/// audio pump or decoder can still touch playback memory; the
/// caller stops and waits for all of them first.
pub fn reset_between_plays() -> Reset {
    lock();
    let state = state();
    if !state.initialized {
        unlock();
        return Reset {
            reclaimed_chunks: 0,
            reclaimed_bytes: 0,
            live_chunks: 0,
            reserve_bytes: 0,
            alloc_failures: 0,
            survivor_segments: 0,
            survivor_bytes: 0,
            skipped: true,
        };
    }
    // Collect epoch segments with live allocations: these survive
    // the reset at 1 MiB granularity.
    let mut count = 0usize;
    for extent in &state.extents[..state.extent_count] {
        let segments = (extent.end - extent.start).div_ceil(SEGMENT_BYTES);
        for segment in 0..segments {
            let index = extent.segment_offset + segment;
            // SAFETY: see segment_add.
            let live = state.segment_counts != 0
                && unsafe { *(state.segment_counts as *const u32).add(index) } > 0;
            if live {
                if count >= MAX_RESERVED {
                    let result = Reset {
                        reclaimed_chunks: 0,
                        reclaimed_bytes: 0,
                        live_chunks: state.extent_count,
                        reserve_bytes: state.pool_bytes,
                        alloc_failures: state.alloc_failures,
                        survivor_segments: count,
                        survivor_bytes: state.survivor_bytes,
                        skipped: true,
                    };
                    unlock();
                    return result;
                }
                let start = extent.start + segment * SEGMENT_BYTES;
                let end = (start + SEGMENT_BYTES).min(extent.end);
                state.reserved[count] = (start, end);
                count += 1;
            }
        }
    }
    state.reserved[..count].sort_unstable_by_key(|range| range.0);
    // Merge overlapping and adjacent ranges in place.
    let mut merged = 0usize;
    for index in 0..count {
        let range = state.reserved[index];
        if merged > 0 && range.0 <= state.reserved[merged - 1].1 {
            if range.1 > state.reserved[merged - 1].1 {
                state.reserved[merged - 1].1 = range.1;
            }
        } else {
            state.reserved[merged] = range;
            merged += 1;
        }
    }
    state.reserved_count = merged;
    state.survivor_bytes = state.reserved[..merged]
        .iter()
        .map(|range| range.1 - range.0)
        .sum();
    state.free = [0; BUCKETS];
    for extent in &mut state.extents[..state.extent_count] {
        extent.cursor = extent.start;
        extent.reserved_index = 0;
    }
    state.current_extent = 0;
    state.epoch += 1;
    state.resets += 1;
    let result = Reset {
        reclaimed_chunks: state.extent_count,
        reclaimed_bytes: state.pool_bytes,
        live_chunks: state.extent_count,
        reserve_bytes: state.pool_bytes,
        alloc_failures: state.alloc_failures,
        survivor_segments: count,
        survivor_bytes: state.survivor_bytes,
        skipped: false,
    };
    unlock();
    result
}

/// Report a reset the caller skipped because workers had not
/// drained; the epoch is left untouched.
pub fn reset_skipped() -> Reset {
    let snap = snapshot();
    Reset {
        reclaimed_chunks: 0,
        reclaimed_bytes: 0,
        live_chunks: snap.live_chunks,
        reserve_bytes: snap.pool_bytes,
        alloc_failures: snap.alloc_failures,
        survivor_segments: snap.live_allocations,
        survivor_bytes: snap.survivor_bytes,
        skipped: true,
    }
}

/// Route subsequent allocations to the permanent region (picker
/// file list, session notices) or back to the playback epoch.
/// Only toggle on the BSP while workers are stopped.
pub fn set_permanent_mode(permanent: bool) {
    lock();
    state().permanent_mode = permanent;
    unlock();
}

fn install_extents(
    state: &mut State,
    extents: &[(usize, usize)],
    permanent_bytes: usize,
    conventional_bytes: usize,
    firmware_reserve_bytes: usize,
) -> bool {
    if state.initialized || extents.is_empty() {
        return state.initialized;
    }
    let mut count = 0usize;
    let mut pool_bytes = 0usize;
    for &(start, end) in extents {
        if count >= MAX_EXTENTS {
            break;
        }
        if end <= start {
            continue;
        }
        // Merge with the previous extent when contiguous.
        if count > 0 && state.extents[count - 1].end == start {
            state.extents[count - 1].end = end;
        } else {
            state.extents[count] = Extent {
                start,
                end,
                cursor: start,
                reserved_index: 0,
                segment_offset: 0,
            };
            count += 1;
        }
        pool_bytes += end - start;
    }
    if count == 0 || pool_bytes == 0 {
        return false;
    }
    state.allocation_count = extents.len().min(MAX_EXTENTS);
    state.allocations[..state.allocation_count]
        .copy_from_slice(&extents[..state.allocation_count]);
    state.extent_count = count;
    state.pool_bytes = pool_bytes;
    state.conventional_bytes = conventional_bytes;
    state.firmware_reserve_bytes = firmware_reserve_bytes;
    // Carve the permanent region out of the largest extent.
    let permanent_bytes = permanent_bytes.min(pool_bytes / 4).max(16);
    let largest = (0..count)
        .max_by_key(|&index| state.extents[index].end - state.extents[index].start)
        .unwrap_or(0);
    let extent = &mut state.extents[largest];
    if extent.end - extent.start > permanent_bytes {
        state.permanent_start = extent.start;
        state.permanent_end = extent.start + permanent_bytes;
        state.permanent_cursor = state.permanent_start;
        extent.start += permanent_bytes;
        extent.cursor = extent.start;
    }
    // Segment survivor counts live in the permanent region, sized
    // by the pool (1 MiB segments), never by allocation count.
    let mut segment_count = 0usize;
    for index in 0..count {
        state.extents[index].segment_offset = segment_count;
        segment_count +=
            (state.extents[index].end - state.extents[index].start).div_ceil(SEGMENT_BYTES);
    }
    let metadata_layout = Layout::from_size_align(segment_count * 4, 4).unwrap();
    let metadata = permanent_alloc(state, &metadata_layout, segment_count * 4);
    if metadata == 0 {
        return false;
    }
    // SAFETY: metadata is segment_count * 4 fresh permanent bytes.
    unsafe { core::ptr::write_bytes(metadata as *mut u8, 0, segment_count * 4) };
    state.segment_counts = metadata;
    state.segment_count = segment_count;
    state.initialized = true;
    true
}

/// Install a pool over caller-owned memory. Used by the host
/// simulation; firmware uses `init_pool`.
pub fn init_with_extents(extents: &[(usize, usize)], permanent_bytes: usize) -> bool {
    lock();
    let ok = install_extents(state(), extents, permanent_bytes, 0, 0);
    unlock();
    ok
}

#[cfg(target_os = "uefi")]
fn apic_id() -> u32 {
    // SAFETY: CPUID leaf 1 is available on every x86_64.
    unsafe { core::arch::x86_64::__cpuid(1).ebx >> 24 }
}

/// Claim the memory pool from the firmware memory map. Runs once
/// on the BSP at entry, before the picker, file loads or AP
/// workers. Afterwards no allocation path calls Boot Services.
#[cfg(target_os = "uefi")]
pub fn init_pool() {
    const GIB: usize = 1024 * 1024 * 1024;
    lock();
    if state().initialized {
        unlock();
        return;
    }
    state().bsp_apic = apic_id();
    unlock();

    // Conventional regions above low memory. Low memory stays with
    // firmware for legacy/DMA-adjacent uses.
    let mut candidates = [(0u64, 0u64); 512];
    let mut candidate_count = 0usize;
    let mut conventional_bytes = 0usize;
    if let Ok(map) = boot::memory_map(MemoryType::LOADER_DATA) {
        for entry in map.entries() {
            if entry.ty != MemoryType::CONVENTIONAL {
                continue;
            }
            let start = entry.phys_start.max(16 * 1024 * 1024);
            let end = entry
                .phys_start
                .saturating_add(entry.page_count.saturating_mul(PAGE_BYTES as u64));
            if end <= start {
                continue;
            }
            conventional_bytes += (end - start) as usize;
            if candidate_count < candidates.len() {
                candidates[candidate_count] = (start, end);
                candidate_count += 1;
            }
        }
    }
    candidates[..candidate_count]
        .sort_unstable_by_key(|range| core::cmp::Reverse(range.1 - range.0));

    // 8-12 GiB when available, always leaving firmware a reserve
    // for file-system, GOP, MP Services, DMA and stack allocations.
    let target = if conventional_bytes >= 9 * GIB {
        (conventional_bytes.saturating_sub(2 * GIB))
            .clamp(8 * GIB, 12 * GIB)
            .min(conventional_bytes.saturating_sub(GIB))
    } else {
        conventional_bytes / 4 * 3
    };

    let mut extents = [(0usize, 0usize); MAX_EXTENTS];
    let mut extent_count = 0usize;
    let mut claimed = 0usize;
    for &(candidate_start, candidate_end) in &candidates[..candidate_count] {
        let mut start = candidate_start;
        while claimed < target && start < candidate_end && extent_count < MAX_EXTENTS {
            let want = (candidate_end - start)
                .min((target - claimed) as u64)
                .min(GIB as u64);
            let mut chunk = want & !(PAGE_BYTES as u64 - 1);
            let mut allocated = false;
            while chunk >= 16 * 1024 * 1024 {
                if boot::allocate_pages(
                    AllocateType::Address(start),
                    MemoryType::LOADER_DATA,
                    (chunk / PAGE_BYTES as u64) as usize,
                )
                .is_ok()
                {
                    extents[extent_count] = (start as usize, (start + chunk) as usize);
                    extent_count += 1;
                    claimed += chunk as usize;
                    start += chunk;
                    allocated = true;
                    break;
                }
                chunk /= 2;
            }
            if !allocated {
                break;
            }
        }
        if claimed >= target {
            break;
        }
    }
    // Fallback for firmware whose memory map could not be read or
    // whose conventional regions refuse exact allocation: claim
    // ordinary pages in large chunks, still upfront on the BSP.
    while claimed < target.min(2 * GIB) && extent_count < MAX_EXTENTS {
        match boot::allocate_pages(
            AllocateType::AnyPages,
            MemoryType::LOADER_DATA,
            64 * 1024 * 1024 / PAGE_BYTES,
        ) {
            Ok(ptr) => {
                let start = ptr.as_ptr() as usize;
                extents[extent_count] = (start, start + 64 * 1024 * 1024);
                extent_count += 1;
                claimed += 64 * 1024 * 1024;
            }
            Err(_) => break,
        }
    }

    let permanent_bytes = (claimed / 16).clamp(32 * 1024 * 1024, 512 * 1024 * 1024);
    lock();
    install_extents(
        state(),
        &extents[..extent_count],
        permanent_bytes,
        conventional_bytes,
        conventional_bytes.saturating_sub(claimed),
    );
    unlock();
}

#[cfg(not(target_os = "uefi"))]
pub fn init_pool() {}

/// Backwards-compatible name: the pool is claimed once at entry,
/// there is no per-play prewarm any more.
pub fn prewarm(_chunks: usize) {
    init_pool();
}

/// Hand every pool page back to the firmware. Called once on the
/// way out, after the player has returned and the large stack is
/// freed. The pool is 8-12 GiB of LOADER_DATA; returning to the
/// boot manager with it still allocated left the firmware almost
/// no conventional memory and Esc from the picker froze instead
/// of showing the boot menu (log: workers 15/15 exited, rav1d
/// claimed=0, watchdog off, heartbeats running, then nothing).
///
/// After this call the allocator falls back to the bootstrap
/// region, and deallocating a pool pointer is a no-op, so the
/// few values still alive in the caller cannot touch freed
/// memory. No allocation-heavy work may follow it.
#[cfg(target_os = "uefi")]
pub fn release_pool() {
    let mut ranges = [(0usize, 0usize); MAX_EXTENTS];
    let count;
    lock();
    let state = state();
    count = state.allocation_count;
    ranges[..count].copy_from_slice(&state.allocations[..count]);
    state.allocation_count = 0;
    state.extent_count = 0;
    state.initialized = false;
    state.permanent_start = 0;
    state.permanent_end = 0;
    state.permanent_cursor = 0;
    state.segment_counts = 0;
    state.segment_count = 0;
    state.free = [0; BUCKETS];
    state.pool_bytes = 0;
    unlock();
    for &(start, end) in &ranges[..count] {
        if end > start {
            // SAFETY: start/end are exactly the ranges
            // init_pool allocated with allocate_pages, page
            // aligned, and nothing may use them after release.
            let _ = unsafe {
                boot::free_pages(
                    core::ptr::NonNull::new(start as *mut u8).unwrap(),
                    (end - start) / PAGE_BYTES,
                )
            };
        }
    }
}

#[cfg(not(target_os = "uefi"))]
pub fn release_pool() {}

pub struct ArenaAllocator;

unsafe impl GlobalAlloc for ArenaAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        lock();
        let ptr = alloc_locked(state(), &layout);
        unlock();
        ptr as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        lock();
        dealloc_locked(state(), ptr as usize, &layout);
        unlock();
    }
}

#[cfg(target_os = "uefi")]
#[global_allocator]
static ALLOCATOR: ArenaAllocator = ArenaAllocator;
