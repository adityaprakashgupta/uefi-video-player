//! Persistent AP worker pool via EFI_MP_SERVICES_PROTOCOL.
//!
//! Workers are started once and spin on an atomic generation counter.
//! The BSP publishes one frame-conversion job per rendered frame, helps
//! process rows itself, and waits for every worker to report done.
//! AP code touches only atomics and raw pixel pointers: no Boot Services,
//! no allocator, no logging.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use uefi::boot::{self, EventType, Tpl};
use uefi::proto::console::gop::BltPixel;
use uefi::proto::pi::mp::MpServices;

static GENERATION: AtomicU32 = AtomicU32::new(0);
static DONE: AtomicU32 = AtomicU32::new(0);
static STOP: AtomicBool = AtomicBool::new(false);
static NEXT_ROW: AtomicUsize = AtomicUsize::new(0);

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
static JOB_YUV422: AtomicBool = AtomicBool::new(false);

pub struct Job {
    pub y: *const u8,
    pub u: *const u8,
    pub v: *const u8,
    pub columns: *const usize,
    pub pixels: *mut BltPixel,
    pub source_w: usize,
    pub source_h: usize,
    pub chroma_w: usize,
    pub chroma_h: usize,
    pub target_w: usize,
    pub target_h: usize,
    pub yuv422: bool,
}

fn process_rows() {
    let y = JOB_Y.load(Ordering::Acquire) as *const u8;
    let u = JOB_U.load(Ordering::Acquire) as *const u8;
    let v = JOB_V.load(Ordering::Acquire) as *const u8;
    let columns = JOB_COLUMNS.load(Ordering::Acquire) as *const usize;
    let pixels = JOB_PIXELS.load(Ordering::Acquire) as *mut BltPixel;
    let source_w = JOB_SOURCE_W.load(Ordering::Acquire);
    let source_h = JOB_SOURCE_H.load(Ordering::Acquire);
    let chroma_w = JOB_CHROMA_W.load(Ordering::Acquire);
    let chroma_h = JOB_CHROMA_H.load(Ordering::Acquire);
    let target_w = JOB_TARGET_W.load(Ordering::Acquire);
    let target_h = JOB_TARGET_H.load(Ordering::Acquire);
    let yuv422 = JOB_YUV422.load(Ordering::Acquire);
    if target_w == 0 || target_h == 0 {
        return;
    }
    loop {
        let start = NEXT_ROW.fetch_add(8, Ordering::AcqRel);
        if start >= target_h {
            break;
        }
        let end = (start + 8).min(target_h);
        for row in start..end {
            let sy = row * source_h / target_h;
            let chroma_y = if yuv422 {
                sy.min(chroma_h.saturating_sub(1))
            } else {
                (sy / 2).min(chroma_h.saturating_sub(1))
            };
            // SAFETY: BSP published valid frame/column/pixel buffers and
            // waits for DONE before touching them again. Rows are claimed
            // exactly once through NEXT_ROW, so writes never overlap.
            unsafe {
                let out = pixels.add(row * target_w);
                let mut prev_sx = usize::MAX;
                let mut prev_pixel = BltPixel::new(0, 0, 0);
                for x in 0..target_w {
                    let sx = *columns.add(x);
                    if sx == prev_sx {
                        *out.add(x) = prev_pixel;
                        continue;
                    }
                    prev_sx = sx;
                    let chroma_x = (sx / 2).min(chroma_w.saturating_sub(1));
                    let yy = i32::from(*y.add(sy * source_w + sx));
                    let uu = i32::from(*u.add(chroma_y * chroma_w + chroma_x));
                    let vv = i32::from(*v.add(chroma_y * chroma_w + chroma_x));
                    let c = yy - 16;
                    let d = uu - 128;
                    let e = vv - 128;
                    let red = ((298 * c + 409 * e + 128) >> 8).clamp(0, 255) as u8;
                    let green = ((298 * c - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
                    let blue = ((298 * c + 516 * d + 128) >> 8).clamp(0, 255) as u8;
                    prev_pixel = BltPixel::new(red, green, blue);
                    *out.add(x) = prev_pixel;
                }
            }
        }
    }
}

extern "efiapi" fn worker(_arg: *mut c_void) {
    crate::enable_sse_avx();
    let mut seen = 0u32;
    loop {
        let generation = GENERATION.load(Ordering::Acquire);
        if generation == seen {
            if STOP.load(Ordering::Acquire) {
                return;
            }
            core::hint::spin_loop();
            continue;
        }
        seen = generation;
        if STOP.load(Ordering::Acquire) {
            return;
        }
        process_rows();
        DONE.fetch_add(1, Ordering::AcqRel);
    }
}

pub struct Workers {
    pub count: usize,
    pub total_cores: usize,
}

impl Workers {
    pub fn start() -> Self {
        let fallback = Self {
            count: 0,
            total_cores: 1,
        };
        let Ok(handle) = boot::get_handle_for_protocol::<MpServices>() else {
            return fallback;
        };
        let Ok(mp) = boot::open_protocol_exclusive::<MpServices>(handle) else {
            return fallback;
        };
        let Ok(count) = mp.get_number_of_processors() else {
            return fallback;
        };
        if count.enabled <= 1 {
            return Self {
                count: 0,
                total_cores: count.enabled.max(1),
            };
        }
        // Event is signalled when every AP returns, i.e. after stop().
        // Leak it deliberately: firmware owns it while workers run.
        let Ok(event) = (unsafe {
            boot::create_event(EventType::NOTIFY_WAIT, Tpl::CALLBACK, None, None)
        }) else {
            return fallback;
        };
        STOP.store(false, Ordering::Release);
        match mp.startup_all_aps(false, worker, core::ptr::null_mut(), Some(event), None) {
            Ok(()) => {
                core::mem::forget(mp);
                Self {
                    count: count.enabled - 1,
                    total_cores: count.enabled,
                }
            }
            Err(_) => fallback,
        }
    }

    /// Publish a conversion job, help process it on the BSP, wait for APs.
    pub fn run(&self, job: &Job) {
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
        JOB_YUV422.store(job.yuv422, Ordering::Release);
        NEXT_ROW.store(0, Ordering::Release);
        DONE.store(0, Ordering::Release);
        GENERATION.fetch_add(1, Ordering::AcqRel);
        process_rows();
        while (DONE.load(Ordering::Acquire) as usize) < self.count {
            core::hint::spin_loop();
        }
    }

    pub fn stop(&self) {
        if self.count == 0 {
            return;
        }
        STOP.store(true, Ordering::Release);
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}
