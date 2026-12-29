//! Persistent AP worker pool via EFI_MP_SERVICES_PROTOCOL.
//!
//! Workers are started once and spin on an atomic generation counter.
//! The generation counter publishes present-copy jobs only: the BSP
//! converts each frame itself, then publishes the backbuffer copy,
//! helps copy chunks itself, and waits for the chunks (not the APs).
//! AP code touches only atomics and raw pixel pointers: no Boot Services,
//! no allocator, no logging.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use uefi::boot::{self, EventType, OpenProtocolAttributes, OpenProtocolParams, Tpl};
use uefi::proto::pi::mp::MpServices;

static GENERATION: AtomicU32 = AtomicU32::new(0);
static STOP: AtomicBool = AtomicBool::new(false);
static NEXT_ROW: AtomicUsize = AtomicUsize::new(0);
static STARTED: AtomicUsize = AtomicUsize::new(0);
static EXITED: AtomicUsize = AtomicUsize::new(0);
// Dedicated audio pump: one AP claims this role and only refills the HDA
// DMA ring, so a saturated BSP can never starve audio into looping.
static AUDIO_CTX: AtomicUsize = AtomicUsize::new(0);
static AUDIO_FN: AtomicUsize = AtomicUsize::new(0);
static AUDIO_ACTIVE: AtomicBool = AtomicBool::new(false);
static AUDIO_CLAIMED: AtomicBool = AtomicBool::new(false);
pub fn set_audio_pump(ctx: usize, func: usize) {
    AUDIO_CTX.store(ctx, Ordering::Release);
    AUDIO_FN.store(func, Ordering::Release);
    // Do not reset AUDIO_CLAIMED: the previous play's audio AP may
    // still hold the role, and resetting let a second AP claim it too,
    // so two pumps raced the HDA ring. The role holder clears the
    // claim itself when the pump goes inactive.
    AUDIO_ACTIVE.store(true, Ordering::Release);
}
pub fn clear_audio_pump() {
    AUDIO_ACTIVE.store(false, Ordering::Release);
}
pub fn audio_pump_active() -> bool { AUDIO_ACTIVE.load(Ordering::Acquire) }

// General job queue for decode picture jobs submitted by the coordinator.
// FIFO is essential: picture jobs wait on reference rows from earlier
// pictures, so LIFO could starve the reference job behind its dependents
// and deadlock every worker (rapid-seek freeze). Jobs carry a generation;
// quiesce_jobs() bumps it so queued jobs from a dropped decoder are
// cancelled instead of running against freed state.
struct JobQueue { lock: AtomicBool, jobs: UnsafeCell<Vec<(u32, Box<dyn FnOnce() + Send>)>> }
unsafe impl Sync for JobQueue {}
static JOB_QUEUE: JobQueue = JobQueue { lock: AtomicBool::new(false), jobs: UnsafeCell::new(Vec::new()) };
static JOB_GENERATION: AtomicU32 = AtomicU32::new(0);
static JOB_ACTIVE: AtomicUsize = AtomicUsize::new(0);
pub fn submit(job: Box<dyn FnOnce() + Send>) {
    let generation = JOB_GENERATION.load(Ordering::Acquire);
    while JOB_QUEUE.lock.swap(true, Ordering::AcqRel) { core::hint::spin_loop(); }
    unsafe { (*JOB_QUEUE.jobs.get()).push((generation, job)); }
    JOB_QUEUE.lock.store(false, Ordering::Release);
}
fn pop_job() -> Option<Box<dyn FnOnce() + Send>> {
    loop {
        if JOB_QUEUE.lock.load(Ordering::Acquire) { return None; }
        if JOB_QUEUE.lock.swap(true, Ordering::AcqRel) { return None; }
        let entry = unsafe {
            let jobs = &mut *JOB_QUEUE.jobs.get();
            if jobs.is_empty() { None } else { Some(jobs.remove(0)) }
        };
        JOB_QUEUE.lock.store(false, Ordering::Release);
        match entry {
            None => return None,
            Some((generation, job)) => {
                if generation == JOB_GENERATION.load(Ordering::Acquire) {
                    JOB_ACTIVE.fetch_add(1, Ordering::AcqRel);
                    return Some(job);
                }
                // Stale job from before a seek: drop without running.
                drop(job);
            }
        }
    }
}

// Dedicated long-lived worker slots for rav1d tile threads. These
// closures run until the decoder tells them to die, so they must
// never go through the FIFO job queue: quiesce_jobs() would wait on
// them forever at a seek, and a generation bump could drop a queued
// worker. Like the audio pump, an AP claims a slot role and returns
// to the normal worker loop when the closure exits.
const RAV1D_SLOTS: usize = 8;
struct Rav1dSlot {
    // 0 = free, 1 = being filled, 2 = ready, 3 = claimed/running
    state: AtomicUsize,
    job: UnsafeCell<Option<Box<dyn FnOnce() + Send>>>,
    // Firmware AP stacks are small (tens of KiB); rav1d's worker
    // call depth overflows them, which hung prefill with a blank
    // screen. Each slot carries an 8 MiB stack allocated on the
    // BSP at submit time; the claiming AP switches to it.
    stack: UnsafeCell<Option<alloc::vec::Vec<u8>>>,
}
unsafe impl Sync for Rav1dSlot {}
static RAV1D_SLOT_LIST: [Rav1dSlot; RAV1D_SLOTS] = [const {
    Rav1dSlot {
        state: AtomicUsize::new(0),
        job: UnsafeCell::new(None),
        stack: UnsafeCell::new(None),
    }
}; RAV1D_SLOTS];

/// Hand a long-lived rav1d worker closure to a free AP slot.
/// Returns false when every slot is taken; the caller must then
/// keep the decoder single-threaded rather than run it inline.
pub fn submit_rav1d(job: Box<dyn FnOnce() + Send>) -> bool {
    for slot in &RAV1D_SLOT_LIST {
        if slot
            .state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            // SAFETY: state 1 is exclusively ours until we publish 2.
            unsafe {
                *slot.job.get() = Some(job);
                *slot.stack.get() = Some(alloc::vec![0u8; 8 * 1024 * 1024]);
            }
            slot.state.store(2, Ordering::Release);
            return true;
        }
    }
    false
}

fn claim_rav1d_slot() -> Option<(usize, Box<dyn FnOnce() + Send>, alloc::vec::Vec<u8>)> {
    for (index, slot) in RAV1D_SLOT_LIST.iter().enumerate() {
        if slot
            .state
            .compare_exchange(2, 3, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            // SAFETY: state 3 is exclusively ours; the submitter
            // published the job before storing state 2.
            let job = unsafe { (*slot.job.get()).take() };
            let stack = unsafe { (*slot.stack.get()).take() };
            if let (Some(job), Some(stack)) = (job, stack) {
                return Some((index, job, stack));
            }
            return None;
        }
    }
    None
}

extern "C" fn run_rav1d_job(job: *mut core::ffi::c_void) {
    // SAFETY: job is a leaked Box<Box<dyn FnOnce() + Send>>.
    let job = unsafe { Box::from_raw(job.cast::<Box<dyn FnOnce() + Send>>()) };
    (*job)();
}

/// Run `job` on the slot's own 8 MiB stack, then switch back.
/// The stack Vec stays alive in this frame (on the firmware
/// stack) until the job returns.
fn run_on_slot_stack(job: Box<dyn FnOnce() + Send>, stack: alloc::vec::Vec<u8>) {
    let job = Box::into_raw(Box::new(job)).cast::<core::ffi::c_void>();
    // 16-byte aligned top, with a red-zone-free margin below it.
    let top = (stack.as_ptr() as usize + stack.len()) & !0xf;
    let saved: usize;
    // SAFETY: top is inside the live stack allocation; run_rav1d_job
    // returns normally, after which the firmware stack is restored
    // before anything touches it again. The UEFI target uses the
    // Microsoft x64 ABI: the first argument goes in rcx (not SysV
    // rdi, which handed the worker a garbage job pointer and hung
    // prefill on a blank screen), the caller reserves 32 bytes of
    // shadow space, and rax/rdx/r8-r11 are caller-saved.
    unsafe {
        core::arch::asm!(
            "mov {saved}, rsp",
            "mov rsp, {top}",
            "sub rsp, 32",
            "call {func}",
            "mov rsp, {saved}",
            saved = out(reg) saved,
            top = in(reg) top,
            func = in(reg) run_rav1d_job as usize,
            in("rcx") job,
            lateout("rax") _,
            lateout("rdx") _,
            lateout("r8") _,
            lateout("r9") _,
            lateout("r10") _,
            lateout("r11") _,
        );
    }
    let _ = saved;
    drop(stack);
}

/// How many rav1d slots are currently claimed by an AP. Logged by
/// the BSP after decoder creation so a worker-claim hang is visible
/// in the log instead of a silent blank screen.
pub fn rav1d_claimed_count() -> usize {
    RAV1D_SLOT_LIST
        .iter()
        .filter(|slot| slot.state.load(Ordering::Acquire) == 3)
        .count()
}

fn release_rav1d_slot(index: usize) {
    RAV1D_SLOT_LIST[index].state.store(0, Ordering::Release);
}

fn finish_job() { JOB_ACTIVE.fetch_sub(1, Ordering::AcqRel); }
pub fn active_jobs() -> usize { JOB_ACTIVE.load(Ordering::Acquire) }
pub fn workers_started() -> usize { STARTED.load(Ordering::Acquire) }
pub fn workers_exited() -> usize { EXITED.load(Ordering::Acquire) }
/// Cancel queued decode jobs and wait for in-flight ones to finish.
/// Must be called before dropping/recreating the decoder on seek, so no
/// AP job touches the old decoder's pictures afterwards. Returns how many
/// queued jobs were cancelled.
pub fn quiesce_jobs() -> usize {
    JOB_GENERATION.fetch_add(1, Ordering::AcqRel);
    while JOB_QUEUE.lock.swap(true, Ordering::AcqRel) { core::hint::spin_loop(); }
    let cancelled = unsafe {
        let jobs = &mut *JOB_QUEUE.jobs.get();
        let count = jobs.len();
        jobs.clear();
        count
    };
    JOB_QUEUE.lock.store(false, Ordering::Release);
    while JOB_ACTIVE.load(Ordering::Acquire) > 0 { core::hint::spin_loop(); }
    cancelled
}

// Job parameters, published by the BSP before bumping GENERATION.
static JOB_Y: AtomicUsize = AtomicUsize::new(0);
static JOB_U: AtomicUsize = AtomicUsize::new(0);
static JOB_V: AtomicUsize = AtomicUsize::new(0);
static JOB_COLUMNS: AtomicUsize = AtomicUsize::new(0);
static JOB_PIXELS: AtomicUsize = AtomicUsize::new(0);
static JOB_SOURCE_W: AtomicUsize = AtomicUsize::new(0);
static JOB_SOURCE_H: AtomicUsize = AtomicUsize::new(0);
static JOB_CHROMA_W: AtomicUsize = AtomicUsize::new(0);
static JOB_CHROMA_H: AtomicUsize = AtomicUsize::new(0);
static JOB_TARGET_W: AtomicUsize = AtomicUsize::new(0);
static JOB_TARGET_H: AtomicUsize = AtomicUsize::new(0);
static JOB_CHROMA_SUB_X: AtomicBool = AtomicBool::new(true);
static JOB_CHROMA_SUB_Y: AtomicBool = AtomicBool::new(true);
static JOB_BIT_DEPTH: AtomicUsize = AtomicUsize::new(8);
static JOB_MATRIX: AtomicUsize = AtomicUsize::new(0);
static JOB_FULL_RANGE: AtomicBool = AtomicBool::new(false);
static JOB_DEST_STRIDE: AtomicUsize = AtomicUsize::new(0);
static JOB_BGR: AtomicBool = AtomicBool::new(true);
static JOB_STREAM_DEST: AtomicBool = AtomicBool::new(false);
static JOB_CHUNK_ROWS: AtomicUsize = AtomicUsize::new(16);
// Present-copy job (RAM backbuffer -> framebuffer). This is
// the only job published through GENERATION: conversion runs
// on the BSP only (run_local), so a worker that wakes for a
// generation change must never join a conversion. The chunk
// protocol below originally let it do exactly that through a
// shared NEXT_ROW, which hung playback after the first frame
// on 2026-12-29 (see present_copy).
static COPY_SRC: AtomicUsize = AtomicUsize::new(0);
static COPY_DST: AtomicUsize = AtomicUsize::new(0);
static COPY_SRC_STRIDE: AtomicUsize = AtomicUsize::new(0);
static COPY_DST_STRIDE: AtomicUsize = AtomicUsize::new(0);
static COPY_WIDTH: AtomicUsize = AtomicUsize::new(0);
static COPY_HEIGHT: AtomicUsize = AtomicUsize::new(0);
static COPY_CHUNK_ROWS: AtomicUsize = AtomicUsize::new(64);
// Present-copy completion is tracked per chunk, not per AP.
// The BSP must not wait for every AP to report DONE: an AP
// busy in a long decode picture job cannot see the new
// generation until that job ends, so waiting for its DONE
// made present take 29.5ms/frame in the 2026-12-29 boot log
// (present_ms=28605 over 969 rendered) even though the copy
// itself measured 8.5ms/frame when the APs were free. The
// BSP now waits only until every copy chunk is done; APs
// join whenever they free up and claim remaining chunks.
// COPY_SEQ (even = published, odd = closed/republishing)
// plus COPY_REFS keep a late AP from reading torn parameters
// or claiming a chunk of a job that is being replaced, and
// present_copy closes the job and drains COPY_REFS before
// returning, so no AP can still be copying (or claim rows
// from the next conversion) once the BSP moves on. The copy
// claim counter is separate from the conversion NEXT_ROW for
// the same reason. COPY_SEQ starts odd: no job published.
static COPY_SEQ: AtomicU32 = AtomicU32::new(1);
static COPY_REFS: AtomicUsize = AtomicUsize::new(0);
static COPY_NEXT_ROW: AtomicUsize = AtomicUsize::new(0);
static COPY_CHUNKS_DONE: AtomicUsize = AtomicUsize::new(0);

pub struct Job {
    pub y: *const u8,
    pub u: *const u8,
    pub v: *const u8,
    pub columns: *const usize,
    pub pixels: *mut u32,
    pub dest_stride: usize,
    pub bgr: bool,
    /// Destination is the GOP framebuffer: write with
    /// non-temporal streaming stores and SFENCE at the end.
    pub stream_dest: bool,
    /// Rows claimed per atomic grab. Large bands keep each
    /// writer on a contiguous stretch of the destination
    /// instead of interleaving every writer across the whole
    /// framebuffer every 16 rows.
    pub chunk_rows: usize,
    pub source_w: usize,
    pub source_h: usize,
    pub chroma_w: usize,
    pub chroma_h: usize,
    pub target_w: usize,
    pub target_h: usize,
    pub chroma_sub_x: bool,
    pub chroma_sub_y: bool,
    pub bit_depth: u8,
    pub color_matrix: crate::presentation::ColorMatrix,
    pub full_range: bool,
}

fn process_rows() {
    let y = JOB_Y.load(Ordering::Acquire) as *const u8;
    let u = JOB_U.load(Ordering::Acquire) as *const u8;
    let v = JOB_V.load(Ordering::Acquire) as *const u8;
    let columns = JOB_COLUMNS.load(Ordering::Acquire) as *const usize;
    let pixels = JOB_PIXELS.load(Ordering::Acquire) as *mut u32;
    let source_w = JOB_SOURCE_W.load(Ordering::Acquire);
    let source_h = JOB_SOURCE_H.load(Ordering::Acquire);
    let chroma_w = JOB_CHROMA_W.load(Ordering::Acquire);
    let chroma_h = JOB_CHROMA_H.load(Ordering::Acquire);
    let target_w = JOB_TARGET_W.load(Ordering::Acquire);
    let target_h = JOB_TARGET_H.load(Ordering::Acquire);
    let chroma_sub_x = JOB_CHROMA_SUB_X.load(Ordering::Acquire);
    let chroma_sub_y = JOB_CHROMA_SUB_Y.load(Ordering::Acquire);
    let bit_depth = JOB_BIT_DEPTH.load(Ordering::Acquire) as u8;
    let matrix = match JOB_MATRIX.load(Ordering::Acquire) {
        1 => crate::presentation::ColorMatrix::Bt709,
        2 => crate::presentation::ColorMatrix::Bt2020,
        3 => crate::presentation::ColorMatrix::Smpte240,
        4 => crate::presentation::ColorMatrix::Rgb,
        _ => crate::presentation::ColorMatrix::Bt601,
    };
    let converter = crate::presentation::ColorConverter::new(
        bit_depth,
        matrix,
        JOB_FULL_RANGE.load(Ordering::Acquire),
    );
    let bytes_per_sample = if bit_depth > 8 { 2 } else { 1 };
    let dest_stride = JOB_DEST_STRIDE.load(Ordering::Acquire);
    let bgr = JOB_BGR.load(Ordering::Acquire);
    let stream_dest = JOB_STREAM_DEST.load(Ordering::Acquire);
    let chunk_rows = JOB_CHUNK_ROWS.load(Ordering::Acquire).max(1);
    if target_w == 0 || target_h == 0 {
        return;
    }
    // Native-resolution 8-bit 4:2:0 fast path: row conversion with
    // SSSE3/SSE4.1 lanes, no column table or per-pixel bounds work.
    // Bit-identical to the generic path below at this geometry.
    if bit_depth == 8
        && chroma_sub_x
        && chroma_sub_y
        && target_w == source_w
        && target_h == source_h
        && chroma_w == source_w.div_ceil(2)
    {
        loop {
            // Band chunks (see Job::chunk_rows): contiguous
            // stretches per writer, one atomic claim per band.
            let start = NEXT_ROW.fetch_add(chunk_rows, Ordering::AcqRel);
            if start >= target_h {
                break;
            }
            let end = (start + chunk_rows).min(target_h);
            for row in start..end {
                // SAFETY: same published-buffer contract as below.
                unsafe {
                    let y_row = core::slice::from_raw_parts(y.add(row * source_w), source_w);
                    let u_row =
                        core::slice::from_raw_parts(u.add((row / 2) * chroma_w), chroma_w);
                    let v_row =
                        core::slice::from_raw_parts(v.add((row / 2) * chroma_w), chroma_w);
                    let out = core::slice::from_raw_parts_mut(
                        pixels.add(row * dest_stride),
                        target_w,
                    );
                    if stream_dest {
                        crate::presentation::convert_row_420_8bit_stream(
                            &converter, y_row, u_row, v_row, out, bgr,
                        );
                    } else {
                        crate::presentation::convert_row_420_8bit(
                            &converter, y_row, u_row, v_row, out, bgr,
                        );
                    }
                }
            }
        }
        fence_stream_dest(stream_dest);
        return;
    }
    loop {
        let start = NEXT_ROW.fetch_add(chunk_rows, Ordering::AcqRel);
        if start >= target_h {
            break;
        }
        let end = (start + chunk_rows).min(target_h);
        for row in start..end {
            let sy = row * source_h / target_h;
            let chroma_y = if chroma_sub_y {
                (sy / 2).min(chroma_h.saturating_sub(1))
            } else {
                sy.min(chroma_h.saturating_sub(1))
            };
            // SAFETY: conversion runs on the BSP only (run_local),
            // so the published frame/column/pixel buffers are only
            // touched by this core. Rows are claimed exactly once
            // through NEXT_ROW, so writes never overlap.
            unsafe {
                let out = pixels.add(row * dest_stride);
                let mut prev_sx = usize::MAX;
                let mut prev_pixel = 0u32;
                for x in 0..target_w {
                    let sx = *columns.add(x);
                    if sx == prev_sx {
                        *out.add(x) = prev_pixel;
                        continue;
                    }
                    prev_sx = sx;
                    let chroma_x = if chroma_sub_x {
                        (sx / 2).min(chroma_w.saturating_sub(1))
                    } else {
                        sx.min(chroma_w.saturating_sub(1))
                    };
                    // Samples are bytes at 8 bits, little-endian u16
                    // at 10/12 bits, tightly packed with no padding.
                    let sample = |plane: *const u8, index: usize| -> i32 {
                        if bytes_per_sample == 2 {
                            i32::from(u16::from_le_bytes([
                                *plane.add(index * 2),
                                *plane.add(index * 2 + 1),
                            ]))
                        } else {
                            i32::from(*plane.add(index))
                        }
                    };
                    let yy = sample(y, sy * source_w + sx);
                    let uu = sample(u, chroma_y * chroma_w + chroma_x);
                    let vv = sample(v, chroma_y * chroma_w + chroma_x);
                    let (red, green, blue) = converter.convert(yy, uu, vv);
                    prev_pixel = if bgr {
                        u32::from(blue) | u32::from(green) << 8 | u32::from(red) << 16
                    } else {
                        u32::from(red) | u32::from(green) << 8 | u32::from(blue) << 16
                    };
                    *out.add(x) = prev_pixel;
                }
            }
        }
    }
    fence_stream_dest(stream_dest);
}

/// Copy the composited backbuffer to the framebuffer in
/// 16-row chunks claimed through COPY_NEXT_ROW (never the
/// conversion NEXT_ROW: a copy AP still looping after the
/// BSP returns must not steal conversion rows, and a
/// conversion must not steal copy chunks). Small chunks let
/// APs that free up mid-present (decode picture jobs end
/// staggered) join and take remaining work instead of the
/// BSP copying whole 135-row bands alone while they finish.
fn process_copy_rows() {
    let src = COPY_SRC.load(Ordering::Acquire) as *const u32;
    let dst = COPY_DST.load(Ordering::Acquire) as *mut u32;
    let src_stride = COPY_SRC_STRIDE.load(Ordering::Acquire);
    let dst_stride = COPY_DST_STRIDE.load(Ordering::Acquire);
    let width = COPY_WIDTH.load(Ordering::Acquire);
    let height = COPY_HEIGHT.load(Ordering::Acquire);
    let chunk_rows = COPY_CHUNK_ROWS.load(Ordering::Acquire).max(1);
    if width == 0 || height == 0 {
        return;
    }
    loop {
        let start = COPY_NEXT_ROW.fetch_add(chunk_rows, Ordering::AcqRel);
        if start >= height {
            break;
        }
        let end = (start + chunk_rows).min(height);
        for row in start..end {
            // SAFETY: BSP published valid backbuffer/framebuffer
            // rectangles and closes the job and drains COPY_REFS
            // before touching them again. Chunks are claimed
            // exactly once through COPY_NEXT_ROW, so writes
            // never overlap.
            unsafe {
                let s = core::slice::from_raw_parts(src.add(row * src_stride), width);
                let d = core::slice::from_raw_parts_mut(dst.add(row * dst_stride), width);
                crate::presentation::copy_row_pixels(s, d);
            }
        }
        COPY_CHUNKS_DONE.fetch_add(1, Ordering::AcqRel);
    }
}

/// Join the currently published present-copy job from an AP.
/// Returns without touching the job if it is closed (odd
/// COPY_SEQ: between presents, or the BSP is republishing);
/// the generation bump that publishes the next job wakes
/// this AP again. An AP that was busy in a decode picture
/// job through a whole present therefore joins nothing when
/// it finally wakes: the job it missed is already closed.
fn join_copy_job() {
    let seq = COPY_SEQ.load(Ordering::Acquire);
    if seq % 2 != 0 {
        return;
    }
    COPY_REFS.fetch_add(1, Ordering::AcqRel);
    if COPY_SEQ.load(Ordering::Acquire) != seq {
        COPY_REFS.fetch_sub(1, Ordering::AcqRel);
        return;
    }
    process_copy_rows();
    COPY_REFS.fetch_sub(1, Ordering::AcqRel);
}

/// Streaming stores are weakly ordered: SFENCE makes this
/// core's framebuffer writes globally visible before it
/// reports the conversion job done.
fn fence_stream_dest(stream_dest: bool) {
    if stream_dest {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SFENCE is available wherever SSE streaming
        // stores are, and is a no-op ordering hint otherwise.
        unsafe {
            core::arch::x86_64::_mm_sfence();
        }
    }
}

extern "efiapi" fn worker(_arg: *mut c_void) {
    worker_loop();
    EXITED.fetch_add(1, Ordering::AcqRel);
}

fn worker_loop() {
    crate::enable_sse_avx();
    STARTED.fetch_add(1, Ordering::AcqRel);
    // Start from the current generation. GENERATION is not reset between
    // picker plays, so seen=0 made restarted workers immediately run
    // process_rows() on the previous file's stale frame/pixel pointers,
    // corrupting memory and panicking during the next playback.
    let mut seen = GENERATION.load(Ordering::Acquire);
    let mut idle = 0u32;
    let mut audio_role = false;
    loop {
        if AUDIO_ACTIVE.load(Ordering::Acquire)
            && (audio_role || !AUDIO_CLAIMED.swap(true, Ordering::AcqRel))
        {
            audio_role = true;
            let func = AUDIO_FN.load(Ordering::Acquire);
            if func != 0 {
                let pump: extern "C" fn(usize) = unsafe { core::mem::transmute(func) };
                pump(AUDIO_CTX.load(Ordering::Acquire));
            }
            if STOP.load(Ordering::Acquire) { return; }
            core::hint::spin_loop();
            continue;
        }
        if audio_role && !AUDIO_ACTIVE.load(Ordering::Acquire) {
            audio_role = false;
            AUDIO_CLAIMED.store(false, Ordering::Release);
        }
        let generation = GENERATION.load(Ordering::Acquire);
        if generation == seen {
            if STOP.load(Ordering::Acquire) {
                return;
            }
            // Back off: checking the job lock every spin from 15 APs
            // contends with the BSP. Poll it every 256 pauses.
            idle = idle.wrapping_add(1);
            if idle % 256 == 0 {
                if let Some((slot, job, stack)) = claim_rav1d_slot() {
                    idle = 0;
                    run_on_slot_stack(job, stack);
                    release_rav1d_slot(slot);
                    continue;
                }
                if let Some(job) = pop_job() {
                    idle = 0;
                    job();
                    finish_job();
                    continue;
                }
            }
            core::hint::spin_loop();
            continue;
        }
        idle = 0;
        seen = generation;
        if STOP.load(Ordering::Acquire) {
            return;
        }
        // GENERATION only ever publishes present-copy jobs.
        // Conversion is BSP-only (run_local) and must never
        // be joined here: an AP that was busy decoding
        // through a present wakes to find the conversion
        // parameters published, and joining it claimed rows
        // from the shared NEXT_ROW -- first stealing
        // conversion rows, then, once the BSP published the
        // next present and reset NEXT_ROW, stealing present
        // chunks without counting them in COPY_CHUNKS_DONE.
        // The BSP then spun in present_copy forever: frozen
        // frame, dead controls, audio pump still running
        // (2026-12-29 boot log, rendered=1 then silence).
        join_copy_job();
    }
}

pub struct Workers {
    pub count: usize,
    pub total_cores: usize,
    pub status: String,
    stopped: core::cell::Cell<bool>,
}

impl Workers {
    pub fn start() -> Self {
        let fallback = |status: String| Self { count: 0, total_cores: 1, status, stopped: core::cell::Cell::new(true) };
        let handle = match boot::get_handle_for_protocol::<MpServices>() {
            Ok(handle) => handle,
            Err(error) => return fallback(format!("get_handle failed: {error:?}")),
        };
        // GetProtocol, not Exclusive: firmware drivers already hold MP
        // Services open, exclusive open returns ACCESS_DENIED (v25 bug:
        // cores=1 workers=0, every failure was silent).
        // SAFETY: protocol stays installed for the whole boot session and
        // we leak the ScopedProtocol below.
        let mp = match unsafe {
            boot::open_protocol::<MpServices>(
                OpenProtocolParams { handle, agent: boot::image_handle(), controller: None },
                OpenProtocolAttributes::GetProtocol,
            )
        } {
            Ok(mp) => mp,
            Err(error) => return fallback(format!("open GetProtocol failed: {error:?}")),
        };
        let count = match mp.get_number_of_processors() {
            Ok(count) => count,
            Err(error) => return fallback(format!("get_number_of_processors failed: {error:?}")),
        };
        if count.enabled <= 1 {
            return Self {
                count: 0,
                total_cores: count.enabled.max(1),
                status: format!("only {} enabled processor(s)", count.enabled),
                stopped: core::cell::Cell::new(true),
            };
        }
        // Non-blocking StartupAllAPs: WaitEvent is signalled when every AP
        // returns, i.e. after stop(). Blocking mode would wait forever on
        // persistent spin workers.
        let event = match unsafe {
            boot::create_event(EventType::empty(), Tpl::APPLICATION, None, None)
        } {
            Ok(event) => event,
            Err(error) => return fallback(format!("create_event failed: {error:?}")),
        };
        STOP.store(false, Ordering::Release);
        STARTED.store(0, Ordering::Release);
        EXITED.store(0, Ordering::Release);
        match mp.startup_all_aps(false, worker, core::ptr::null_mut(), Some(event), None) {
            Ok(()) => {
                core::mem::forget(mp);
                // Verify APs actually entered the worker loop.
                for _ in 0..200 {
                    if STARTED.load(Ordering::Acquire) >= count.enabled - 1 {
                        break;
                    }
                    boot::stall(core::time::Duration::from_millis(10));
                }
                let started = STARTED.load(Ordering::Acquire);
                Self {
                    count: started,
                    total_cores: count.enabled,
                    status: format!("startup_all_aps ok, {started}/{} APs entered worker loop", count.enabled - 1),
                    stopped: core::cell::Cell::new(false),
                }
            }
            Err(error) => fallback(format!("startup_all_aps failed: {error:?}")),
        }
    }

    fn publish(job: &Job) {
        JOB_CHUNK_ROWS.store(job.chunk_rows.max(1), Ordering::Release);
        JOB_Y.store(job.y as usize, Ordering::Release);
        JOB_U.store(job.u as usize, Ordering::Release);
        JOB_V.store(job.v as usize, Ordering::Release);
        JOB_COLUMNS.store(job.columns as usize, Ordering::Release);
        JOB_PIXELS.store(job.pixels as usize, Ordering::Release);
        JOB_SOURCE_W.store(job.source_w, Ordering::Release);
        JOB_SOURCE_H.store(job.source_h, Ordering::Release);
        JOB_CHROMA_W.store(job.chroma_w, Ordering::Release);
        JOB_CHROMA_H.store(job.chroma_h, Ordering::Release);
        JOB_TARGET_W.store(job.target_w, Ordering::Release);
        JOB_TARGET_H.store(job.target_h, Ordering::Release);
        JOB_CHROMA_SUB_X.store(job.chroma_sub_x, Ordering::Release);
        JOB_CHROMA_SUB_Y.store(job.chroma_sub_y, Ordering::Release);
        JOB_BIT_DEPTH.store(usize::from(job.bit_depth), Ordering::Release);
        JOB_MATRIX.store(
            match job.color_matrix {
                crate::presentation::ColorMatrix::Bt601 => 0,
                crate::presentation::ColorMatrix::Bt709 => 1,
                crate::presentation::ColorMatrix::Bt2020 => 2,
                crate::presentation::ColorMatrix::Smpte240 => 3,
                crate::presentation::ColorMatrix::Rgb => 4,
            },
            Ordering::Release,
        );
        JOB_FULL_RANGE.store(job.full_range, Ordering::Release);
        JOB_DEST_STRIDE.store(job.dest_stride, Ordering::Release);
        JOB_BGR.store(job.bgr, Ordering::Release);
        JOB_STREAM_DEST.store(job.stream_dest, Ordering::Release);
        NEXT_ROW.store(0, Ordering::Release);
    }

    /// Present the RAM backbuffer to the framebuffer: publish
    /// a copy job, help copy chunks on the BSP, and wait only
    /// until every chunk is done. APs busy in decode picture
    /// jobs join when they free up; they never gate present
    /// (waiting for every AP to report done cost ~21ms/frame
    /// on top of the 8.5ms copy in the 2026-12-29 boot log).
    /// Before returning, the job is closed (odd COPY_SEQ) and
    /// the APs still inside it are drained: an AP that joined
    /// late is then guaranteed out of the copy loop before
    /// the BSP converts the next frame into the backbuffer,
    /// and an AP that was busy through the whole present
    /// finds the job closed when it wakes and joins nothing.
    /// The drain cannot hang: every chunk is already done, so
    /// a late joiner's first claim is past the last row and
    /// it drops its ref immediately. The OSD is already
    /// composited into the backbuffer, so the framebuffer
    /// only ever receives complete frames and the overlay
    /// cannot flicker between convert and draw.
    pub fn present_copy(
        &self,
        src: *const u32,
        dst: *mut u32,
        src_stride: usize,
        dst_stride: usize,
        width: usize,
        height: usize,
    ) {
        // Invariant on entry: COPY_SEQ is odd (closed) and
        // COPY_REFS is 0, from the close at the end of the
        // previous call (or the initial state).
        let chunk_rows = 16usize;
        let total_chunks = height.div_ceil(chunk_rows);
        COPY_SRC.store(src as usize, Ordering::Release);
        COPY_DST.store(dst as usize, Ordering::Release);
        COPY_SRC_STRIDE.store(src_stride, Ordering::Release);
        COPY_DST_STRIDE.store(dst_stride, Ordering::Release);
        COPY_WIDTH.store(width, Ordering::Release);
        COPY_HEIGHT.store(height, Ordering::Release);
        COPY_CHUNK_ROWS.store(chunk_rows, Ordering::Release);
        COPY_CHUNKS_DONE.store(0, Ordering::Release);
        COPY_NEXT_ROW.store(0, Ordering::Release);
        // Publish (even sequence), then wake the APs.
        COPY_SEQ.fetch_add(1, Ordering::AcqRel);
        GENERATION.fetch_add(1, Ordering::AcqRel);
        process_copy_rows();
        while COPY_CHUNKS_DONE.load(Ordering::Acquire) < total_chunks {
            core::hint::spin_loop();
        }
        // Close the job and drain late joiners (see above).
        COPY_SEQ.fetch_add(1, Ordering::AcqRel);
        while COPY_REFS.load(Ordering::Acquire) > 0 {
            core::hint::spin_loop();
        }
    }

    /// Convert on the BSP only. Parallel conversion to a RAM
    /// buffer measured slower in v28 (9.4ms vs 6ms/frame) and
    /// 28.0ms vs 4.0ms/frame at 1080p60 on 2026-12-29: APs
    /// spinning on the generation/done atomics thrash the
    /// shared cache line and memory bandwidth. The present
    /// copy to the framebuffer is the parallel step that
    /// pays (8.5ms vs 20.1ms firmware Blt).
    pub fn run_local(&self, job: &Job) {
        Self::publish(job);
        process_rows();
    }

    pub fn stop(&self) {
        // Pre-picker behaviour: workers stop at end of every play and
        // restart fresh for the next file. The persistent-pool change
        // is reverted; replay safety comes from workers starting at
        // the current GENERATION (see worker_loop) and from waiting
        // here until every AP has actually exited before returning,
        // so a restart can never race the previous play's workers.
        if self.count == 0 || self.stopped.replace(true) {
            return;
        }
        quiesce_jobs();
        clear_audio_pump();
        STOP.store(true, Ordering::Release);
        GENERATION.fetch_add(1, Ordering::AcqRel);
        for _ in 0..200 {
            if EXITED.load(Ordering::Acquire) >= self.count {
                break;
            }
            boot::stall(core::time::Duration::from_millis(10));
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        // Early error returns from play_video must not leave APs
        // spinning into the next play or the epoch reset.
        self.stop();
    }
}
