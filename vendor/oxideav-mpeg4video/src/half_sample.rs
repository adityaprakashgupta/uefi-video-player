//! §7.6.2.1 Half-sample mode bilinear interpolation (Figure 7-29).
//!
//! In half-sample motion-compensation mode (`quarter_sample == 0`),
//! sub-integer reference samples are computed by bilinear interpolation
//! of the four integer-pel neighbours. With the integer-pel grid
//! labelled
//!
//! ```text
//!       A   B
//!         a b
//!       C   D
//!         c d
//! ```
//!
//! ISO/IEC 14496-2:2004 (3rd edition) §7.6.2.1 Figure 7-29 defines:
//!
//! ```text
//!   a = A,
//!   b = (A + B + 1 - rounding_control) / 2,
//!   c = (A + C + 1 - rounding_control) / 2,
//!   d = (A + B + C + D + 2 - rounding_control) / 4
//! ```
//!
//! where the divisions are integer (`/` per the spec's §3.4 division
//! convention, which for non-negative integer operands matches
//! `floor`), and `rounding_control ∈ {0, 1}` is supplied by the VOP
//! header field `vop_rounding_type` (§6.3.5; defaults to `0` when
//! absent — i.e. for I-VOPs and B-VOPs the header doesn't carry the
//! bit and the value is `0`).
//!
//! ## Per-pixel positions
//!
//! Every reference sample requested by a motion-compensated block fetch
//! lands on one of four sub-pel positions per integer cell, indexed by
//! the half-pel fraction of the motion vector:
//!
//! * `(half_x, half_y) == (0, 0)` — `a`, the integer-pel sample `A`.
//! * `(1, 0)` — `b`, horizontal half-pel.
//! * `(0, 1)` — `c`, vertical half-pel.
//! * `(1, 1)` — `d`, diagonal half-pel.
//!
//! The §7.6.2 motion-vector representation is "half-sample units" —
//! one MV component value `mv_h` decomposes into integer part
//! `mv_h >> 1` and half-pel fraction `mv_h & 1`. A negative MV uses
//! Rust's arithmetic shift to keep the integer part rounded toward
//! `-∞` (the spec's `floor` convention) while the fractional bit is
//! taken from the two's-complement low bit, exactly matching the
//! §3.4 division. (See [`split_half_pel`].)
//!
//! ## §7.6.4 unrestricted-MC edge clamping
//!
//! When a reference-sample fetch lands outside the decoded VOP area,
//! §7.6.4 dictates that the last full pel inside the area is used
//! ("edge sample"). `fetch_clamped` applies this rule against a
//! caller-supplied `ReferenceVop` rectangle: any integer sample
//! coordinate `(x, y)` is clipped to `[0, width-1] × [0, height-1]`
//! before the fetch. The clipping is performed *per component*
//! (Figure 7-33), which matches the natural `x.clamp() / y.clamp()`
//! behaviour. Short-video-header streams forbid out-of-area motion
//! vectors per §7.6.4, but the clamp is unconditional — it's a no-op
//! when the MV stays inside, and there's no §7.6.4-conformant way for
//! the half-sample stage to observe a short-video-header violation
//! anyway.
//!
//! ## Out of scope (this round)
//!
//! * §7.6.2.2 quarter-sample mode — the 8-tap FIR filter with
//!   `C = [160, -48, 24, -8]` and the §7.6.2.2.2 quarter-pel bilinear
//!   step. Quarter-sample mode is a deeper round on its own.
//! * §7.6.1 reference-VOP padding — the caller hands us a fully
//!   reconstructed and padded reference plane. Padding is an upstream
//!   reconstruction-pipeline concern.
//! * §7.6.3 motion-vector decoding and §7.6.5 predictor — already
//!   landed in `motion.rs`. This module assumes a finalised
//!   `MotionVector` in half-pel units.
//! * Interlaced field-based motion compensation. §7.6.2's prose notes
//!   "for interlaced video, the half and quarter sample values are
//!   vertically interpolated between two successive lines of the same
//!   field" — that needs a field-aware sample fetcher, deferred.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::sample::Sample;

/// Split a half-pel motion-vector component into the integer-pel
/// offset and the half-pel fractional bit.
///
/// `mv` is in §7.6.3 half-sample units (so `mv = 1` means a half-pel
/// motion). The integer part is `mv >> 1` (arithmetic shift, rounds
/// toward `-∞`); the half-pel fraction is the bit `mv & 1` viewed as
/// a boolean. The split satisfies `mv == (integer << 1) | fraction`
/// for non-negative MVs and `mv == (integer << 1) + fraction`
/// generally (with the integer adjusted to keep the fraction in
/// `{0, 1}`).
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::half_sample::split_half_pel;
/// assert_eq!(split_half_pel(0), (0, false));
/// assert_eq!(split_half_pel(1), (0, true));
/// assert_eq!(split_half_pel(2), (1, false));
/// assert_eq!(split_half_pel(-1), (-1, true));
/// assert_eq!(split_half_pel(-2), (-1, false));
/// ```
#[inline]
pub const fn split_half_pel(mv: i32) -> (i32, bool) {
    // Arithmetic shift right: -1 >> 1 == -1, -2 >> 1 == -1, etc.
    // The fractional bit is the LSB viewed as two's complement:
    // -1 = 0xFFFFFFFF → LSB = 1 → fraction true.
    let integer = mv >> 1;
    let fraction = (mv & 1) != 0;
    (integer, fraction)
}

/// Evaluate the §7.6.2.1 / Figure 7-29 half-sample interpolation for
/// one pixel given the four integer-pel neighbours `A`, `B`, `C`, `D`
/// (top-left, top-right, bottom-left, bottom-right respectively), the
/// half-pel selection `(half_x, half_y)`, and `rounding_control`.
///
/// `rounding_control` is the VOP-header `vop_rounding_type` bit
/// (§6.3.5; `0` or `1` only). Any other value is masked to its low bit.
///
/// The four cases:
///
/// | `(half_x, half_y)` | Returns | Spec equation                                        |
/// | ------------------ | ------- | ---------------------------------------------------- |
/// | `(false, false)`   | `A`     | `a = A`                                              |
/// | `(true,  false)`   | `b`     | `(A + B + 1 - rc) / 2`                               |
/// | `(false, true)`    | `c`     | `(A + C + 1 - rc) / 2`                               |
/// | `(true,  true)`    | `d`     | `(A + B + C + D + 2 - rc) / 4`                       |
///
/// All arithmetic fits in `u32` for the legal `[0, 255]` sample range:
/// `255 * 4 + 2 = 1022 < 2^11`. The integer divisions are exact —
/// `floor`-equivalent for non-negative operands — and the returned
/// value is in `[0, 255]` (bounded by max neighbour, never exceeds it).
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::half_sample::interpolate_pixel;
/// // Flat reference — all four samples = 100 — reproduces 100 at
/// // every sub-pel position, regardless of rounding_control.
/// for &rc in &[0u8, 1] {
///     for &hx in &[false, true] {
///         for &hy in &[false, true] {
///             assert_eq!(interpolate_pixel(100, 100, 100, 100, hx, hy, rc), 100);
///         }
///     }
/// }
/// // Horizontal half-pel between 100 and 102 — averages to 101 (no
/// // rounding tie).
/// assert_eq!(interpolate_pixel(100, 102, 0, 0, true, false, 0), 101);
/// assert_eq!(interpolate_pixel(100, 102, 0, 0, true, false, 1), 101);
/// // Tie between 100 and 101 — rc=0 rounds up to 101, rc=1 rounds
/// // down to 100 (the §7.6.2.1 rounding-control rule).
/// assert_eq!(interpolate_pixel(100, 101, 0, 0, true, false, 0), 101);
/// assert_eq!(interpolate_pixel(100, 101, 0, 0, true, false, 1), 100);
/// ```
#[inline]
pub fn interpolate_pixel(
    a: u8,
    b: u8,
    c: u8,
    d: u8,
    half_x: bool,
    half_y: bool,
    rounding_control: u8,
) -> u8 {
    let rc = (rounding_control & 1) as u32;
    let a = a as u32;
    let b = b as u32;
    let c = c as u32;
    let d = d as u32;
    let value = match (half_x, half_y) {
        (false, false) => a,
        (true, false) => (a + b + 1 - rc) / 2,
        (false, true) => (a + c + 1 - rc) / 2,
        (true, true) => (a + b + c + d + 2 - rc) / 4,
    };
    // Sample values fit in `[0, 255]` by construction (max of four
    // u8 values plus a +2 / -1 adjustment, divided by 4 / 2). The
    // upper bound: (255 * 4 + 2) / 4 == 255. The lower bound: rc=1
    // takes the (-1) from a +0 sum but `(0 - 1) / 2` in our u32 land
    // would wrap; the smallest legal sum is therefore `b + 0 ≥ 0`
    // and we have `1 - rc ∈ {0, 1}` always non-negative.
    debug_assert!(value <= 255);
    value as u8
}

/// A rectangular reference-VOP plane viewed as a clamped sample
/// fetcher.
///
/// The plane is in raster order, `width * height` `u8` samples, with
/// the stride matching `width` (callers with a row-padded buffer can
/// use [`ReferenceVop::with_stride`]). All sample reads via
/// [`ReferenceVop::fetch_clamped`] apply the §7.6.4 last-full-pel
/// clamp: integer coordinates outside the rectangle are clipped to
/// the nearest in-rectangle coordinate per component, matching
/// Figure 7-33.
///
/// `width` and `height` must be `>= 1` and small enough that the
/// product fits in `samples.len()` with the stride taken into account.
/// [`ReferenceVop::new`] checks the invariant.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceVop<'a, S: Sample = u8> {
    samples: &'a [S],
    width: i32,
    height: i32,
    stride: i32,
}

impl<'a, S: Sample> ReferenceVop<'a, S> {
    /// Create a reference plane with stride equal to width.
    ///
    /// Returns `None` if `width == 0`, `height == 0`, or
    /// `samples.len() < width * height`.
    pub fn new(samples: &'a [S], width: usize, height: usize) -> Option<Self> {
        Self::with_stride(samples, width, height, width)
    }

    /// Create a reference plane with an explicit row stride. The
    /// stride must be `>= width` and the buffer must contain at least
    /// `(height - 1) * stride + width` samples.
    ///
    /// Returns `None` on any invariant violation.
    pub fn with_stride(
        samples: &'a [S],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Option<Self> {
        if width == 0 || height == 0 || stride < width {
            return None;
        }
        // Bounds: last byte read is `(height-1)*stride + (width-1)`.
        let last = height.checked_sub(1)?.checked_mul(stride)?;
        let last = last.checked_add(width.checked_sub(1)?)?;
        if last >= samples.len() {
            return None;
        }
        // Bound the cast to i32 — the half-sample arithmetic uses i32
        // to permit negative MVs. We disallow planes larger than
        // `i32::MAX / 4` to keep the clamp arithmetic comfortably
        // away from overflow (in practice MPEG-4 Part 2 maxes at
        // 4096 × 4096 — well under).
        if width > (i32::MAX as usize) / 4
            || height > (i32::MAX as usize) / 4
            || stride > (i32::MAX as usize) / 4
        {
            return None;
        }
        Some(Self {
            samples,
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
        })
    }

    /// Plane width in samples.
    #[inline]
    pub const fn width(&self) -> usize {
        self.width as usize
    }

    /// Plane height in samples.
    #[inline]
    pub const fn height(&self) -> usize {
        self.height as usize
    }

    /// Read one integer-pel sample at `(x, y)` with §7.6.4 last-full-
    /// pel clamping. `x` and `y` are signed so callers can pass MV
    /// components directly.
    #[inline]
    pub fn fetch_clamped(&self, x: i32, y: i32) -> S {
        let cx = x.clamp(0, self.width - 1);
        let cy = y.clamp(0, self.height - 1);
        let idx = (cy as usize) * (self.stride as usize) + (cx as usize);
        self.samples[idx]
    }

    /// The `len` samples of row `y` starting at column `x`, when the
    /// whole run lies inside the plane (no §7.6.4 clamp involved);
    /// `None` otherwise.
    #[inline]
    pub(crate) fn row_run(&self, x: i32, y: i32, len: usize) -> Option<&'a [S]> {
        if x < 0 || y < 0 || y >= self.height || (x as usize) + len > self.width as usize {
            return None;
        }
        let start = (y as usize) * (self.stride as usize) + (x as usize);
        self.samples.get(start..start + len)
    }

    /// `true` when the `w × h` rectangle at `(x, y)` lies entirely
    /// inside the plane.
    #[inline]
    pub(crate) fn contains_rect(&self, x: i32, y: i32, w: usize, h: usize) -> bool {
        x >= 0
            && y >= 0
            && (x as usize) + w <= self.width as usize
            && (y as usize) + h <= self.height as usize
    }
}

/// Interpolate one sub-pel sample at `(int_x + half_x/2, int_y +
/// half_y/2)` from a reference plane with §7.6.4 edge clamping.
///
/// `int_x` and `int_y` are the integer-pel position of the `A`
/// neighbour (top-left); `half_x` and `half_y` are the half-pel
/// fraction bits (typically obtained from [`split_half_pel`]).
/// `rounding_control` is the VOP-header `vop_rounding_type`.
///
/// Calls [`ReferenceVop::fetch_clamped`] for each of the up to four
/// neighbour fetches needed by the §7.6.2.1 equation: just `A` for
/// the integer-pel case, `A` + `B` (or `A` + `C`) for the
/// half-pel-cardinal case, and all four for the diagonal case.
pub fn fetch_clamped_sample<S: Sample>(
    vop: &ReferenceVop<'_, S>,
    int_x: i32,
    int_y: i32,
    half_x: bool,
    half_y: bool,
    rounding_control: u8,
) -> S {
    let a = vop.fetch_clamped(int_x, int_y);
    let b = if half_x {
        vop.fetch_clamped(int_x + 1, int_y)
    } else {
        a
    };
    let c = if half_y {
        vop.fetch_clamped(int_x, int_y + 1)
    } else {
        a
    };
    let d = if half_x && half_y {
        vop.fetch_clamped(int_x + 1, int_y + 1)
    } else {
        a
    };
    let rc = u32::from(rounding_control & 1);
    match (half_x, half_y) {
        (false, false) => a,
        (true, false) => S::average2(a, b, rc),
        (false, true) => S::average2(a, c, rc),
        (true, true) => S::average4(a, b, c, d, rc),
    }
}

/// Half-sample-interpolate an entire `block_w × block_h` prediction
/// block from a reference plane, given an `(mv_x, mv_y)` motion
/// vector in §7.6.3 half-sample units and the block's top-left
/// pixel origin `(origin_x, origin_y)` in the *current* (predicted)
/// VOP.
///
/// The output is laid out row-major as `block[j][i] = block_w * j +
/// i` and has length `block_w * block_h`.
///
/// `mv_x` / `mv_y` are signed; `vop_rounding_type ∈ {0, 1}` is the
/// VOP-header field. §7.6.4 edge clamping is applied per sample fetch
/// via [`ReferenceVop::fetch_clamped`].
///
/// Returns a freshly allocated `Vec<u8>`. Callers that wish to reuse
/// a buffer should prefer [`interpolate_block_into`].
//
// The signature reflects the §7.6.2.1 inputs one-for-one (motion
// vector x/y, block origin x/y, block w/h, plus the VOP-level
// rounding_control bit). Bundling them into a struct would add a
// shim layer without simplifying the call site.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block<S: Sample>(
    vop: &ReferenceVop<'_, S>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    vop_rounding_type: u8,
) -> Vec<S> {
    let mut out = vec![S::ZERO; block_w * block_h];
    interpolate_block_into(
        vop,
        mv_x,
        mv_y,
        origin_x,
        origin_y,
        block_w,
        block_h,
        vop_rounding_type,
        &mut out,
    );
    out
}

/// Half-sample-interpolate an entire `block_w × block_h` prediction
/// block into a caller-supplied buffer of length `block_w * block_h`.
///
/// See [`interpolate_block`] for the parameter semantics.
///
/// # Panics
///
/// Panics if `out.len() < block_w * block_h`.
//
// Same justification as [`interpolate_block`]: each argument maps
// directly to a §7.6.2.1 input. The buffer-out variant adds one
// `&mut [u8]` parameter for the caller-supplied output.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_into<S: Sample>(
    vop: &ReferenceVop<'_, S>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    vop_rounding_type: u8,
    out: &mut [S],
) {
    assert!(
        out.len() >= block_w * block_h,
        "interpolate_block_into: output buffer too small ({} < {} * {})",
        out.len(),
        block_w,
        block_h,
    );
    let (mvx_int, half_x) = split_half_pel(mv_x);
    let (mvy_int, half_y) = split_half_pel(mv_y);
    let rc = vop_rounding_type & 1;
    // Interior blocks (every sample the §7.6.2.1 equation reads lies
    // inside the plane, so the §7.6.4 clamp is the identity): whole-row
    // arithmetic over plane slices. Same integer expressions as
    // [`interpolate_pixel`].
    let (x0, y0) = (origin_x + mvx_int, origin_y + mvy_int);
    let (need_w, need_h) = (block_w + usize::from(half_x), block_h + usize::from(half_y));
    if block_w > 0 && vop.contains_rect(x0, y0, need_w, need_h) {
        let rc32 = u32::from(rc);
        for (j, dst) in out.chunks_exact_mut(block_w).take(block_h).enumerate() {
            let y = y0 + j as i32;
            let top = vop.row_run(x0, y, need_w).expect("row inside the plane");
            match (half_x, half_y) {
                (false, false) => dst.copy_from_slice(top),
                (true, false) => {
                    for ((d, &a), &b) in dst.iter_mut().zip(top).zip(&top[1..]) {
                        *d = S::average2(a, b, rc32);
                    }
                }
                (false, true) => {
                    let bot = vop
                        .row_run(x0, y + 1, need_w)
                        .expect("row inside the plane");
                    for ((d, &a), &c) in dst.iter_mut().zip(top).zip(bot) {
                        *d = S::average2(a, c, rc32);
                    }
                }
                (true, true) => {
                    let bot = vop
                        .row_run(x0, y + 1, need_w)
                        .expect("row inside the plane");
                    for (i, d) in dst.iter_mut().enumerate() {
                        *d = S::average4(top[i], top[i + 1], bot[i], bot[i + 1], rc32);
                    }
                }
            }
        }
        return;
    }
    for j in 0..block_h {
        for i in 0..block_w {
            let int_x = origin_x + (i as i32) + mvx_int;
            let int_y = origin_y + (j as i32) + mvy_int;
            out[j * block_w + i] = fetch_clamped_sample(vop, int_x, int_y, half_x, half_y, rc);
        }
    }
}


