//! §7.8.6 sample reconstruction for GMC (global motion compensation).
//!
//! Given a [`crate::warp::WarpGeometry`] (the §7.8.4/§7.8.5 warp) and a
//! reference VOP plane, this module produces the GMC prediction for a
//! macroblock by, for every destination pixel, evaluating `(F, G)`
//! (luma) or `(Fc, Gc)` (chroma), splitting it into an integer
//! reference position plus the `1/s`-pel residuals `ri` / `rj`, and
//! bilinearly blending the four surrounding reference samples per the
//! §7.8.6 `sprite_enable == "GMC"` formula:
//!
//! ```text
//! Y = ((s - rj)((s - ri) Y00 + ri Y01)
//!      + rj ((s - ri) Y10 + ri Y11)
//!      + s²/2 - rounding_control) / s²
//! ```
//!
//! where `Y00 = ref(F////s, G////s)`, `Y01 = ref(F////s + 1, G////s)`,
//! `Y10 = ref(F////s, G////s + 1)`, `Y11 = ref(F////s + 1, G////s + 1)`,
//! `ri = F - (F////s) s`, `rj = G - (G////s) s`, and `////` is integer
//! division with truncation toward negative infinity (§3.4).
//! `rounding_control` is the VOP-header `vop_rounding_type` (§7.6.2).
//! Out-of-bounds reference fetches use the §7.6.4 last-full-pel clamp
//! (the rectangular-S(GMC)-VOP bounding-rectangle case).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::half_sample::ReferenceVop;
use crate::sample::Sample;
use crate::warp::WarpGeometry;

/// One 16×16 luminance macroblock of GMC prediction samples.
pub const MB_LUMA_SIDE: usize = 16;
/// One 8×8 chrominance block side (4:2:0).
pub const MB_CHROMA_SIDE: usize = 8;

/// `n //// d` (§3.4): integer division with truncation toward negative
/// infinity. `d` must be positive.
#[inline]
fn div_floor(n: i64, d: i64) -> i64 {
    debug_assert!(d > 0);
    let q = n / d;
    let r = n % d;
    if r != 0 && (r < 0) { q - 1 } else { q }
}

/// Reconstruct one §7.8.6 GMC sample at warp coordinate `(cap_f, cap_g)`
/// (in `1/s`-pel units) from the reference plane.
///
/// `s` is the sprite-warping denominator, `rc` the `vop_rounding_type`.
/// Returns the clamped 8-bit (well, `[0, 2^bpp - 1]`-ranged) sample.
#[inline]
fn reconstruct_sample<S: Sample>(
    reference: &ReferenceVop<'_, S>,
    cap_f: i64,
    cap_g: i64,
    s: i64,
    rc: i64,
    bpp: u32,
) -> u16 {
    // Integer reference position (toward -inf) and 1/s-pel residuals.
    let fx = div_floor(cap_f, s);
    let fy = div_floor(cap_g, s);
    let ri = cap_f - fx * s;
    let rj = cap_g - fy * s;

    // The four neighbour samples (with §7.6.4 last-full-pel clamping).
    let y00 = i64::from(reference.fetch_clamped(fx as i32, fy as i32).working());
    let y01 = i64::from(
        reference
            .fetch_clamped((fx + 1) as i32, fy as i32)
            .working(),
    );
    let y10 = i64::from(
        reference
            .fetch_clamped(fx as i32, (fy + 1) as i32)
            .working(),
    );
    let y11 = i64::from(
        reference
            .fetch_clamped((fx + 1) as i32, (fy + 1) as i32)
            .working(),
    );

    // GMC bilinear blend.
    let numer =
        (s - rj) * ((s - ri) * y00 + ri * y01) + rj * ((s - ri) * y10 + ri * y11) + s * s / 2 - rc;
    let value = numer / (s * s);

    // Clip to [0, 2^bpp - 1].
    let max = (1i64 << bpp) - 1;
    value.clamp(0, max) as u16
}

/// Generate the §7.8.6 GMC luminance prediction for a macroblock whose
/// top-left pixel is at VOP coordinate `(mb_x, mb_y)`.
///
/// Fills a `MB_LUMA_SIDE × MB_LUMA_SIDE` block in row-major order. Each
/// output pixel `(x, y)` (`0 <= x,y < 16`) is the GMC prediction for VOP
/// pixel `(mb_x + x, mb_y + y)`. `rounding_control` is the VOP-header
/// `vop_rounding_type`; `bits_per_pixel` is from the VOL header
/// (typically 8).
pub fn gmc_luma_prediction<S: Sample>(
    geometry: &WarpGeometry,
    reference: &ReferenceVop<'_, S>,
    mb_x: i64,
    mb_y: i64,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> [S; MB_LUMA_SIDE * MB_LUMA_SIDE] {
    let mut out = [S::ZERO; MB_LUMA_SIDE * MB_LUMA_SIDE];
    let s = geometry.s;
    let rc = i64::from(rounding_control);
    for y in 0..MB_LUMA_SIDE {
        for x in 0..MB_LUMA_SIDE {
            let i = mb_x + x as i64;
            let j = mb_y + y as i64;
            let [cap_f, cap_g] = geometry.luma_fg(i, j);
            let sample = reconstruct_sample(reference, cap_f, cap_g, s, rc, bits_per_pixel);
            out[y * MB_LUMA_SIDE + x] = S::narrow(i32::from(sample));
        }
    }
    out
}

/// Generate the §7.8.6 GMC chrominance prediction for an 8×8 chroma
/// block whose top-left chroma pixel is at chroma coordinate
/// `(cb_x, cb_y)` (luma `/ 2` for 4:2:0).
///
/// Fills a `MB_CHROMA_SIDE × MB_CHROMA_SIDE` block in row-major order
/// using the §7.8.5 chroma warp `(Fc, Gc)`.
pub fn gmc_chroma_prediction<S: Sample>(
    geometry: &WarpGeometry,
    reference: &ReferenceVop<'_, S>,
    cb_x: i64,
    cb_y: i64,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> [S; MB_CHROMA_SIDE * MB_CHROMA_SIDE] {
    let mut out = [S::ZERO; MB_CHROMA_SIDE * MB_CHROMA_SIDE];
    let s = geometry.s;
    let rc = i64::from(rounding_control);
    for y in 0..MB_CHROMA_SIDE {
        for x in 0..MB_CHROMA_SIDE {
            let ic = cb_x + x as i64;
            let jc = cb_y + y as i64;
            let [cap_fc, cap_gc] = geometry.chroma_fg(ic, jc);
            let sample = reconstruct_sample(reference, cap_fc, cap_gc, s, rc, bits_per_pixel);
            out[y * MB_CHROMA_SIDE + x] = S::narrow(i32::from(sample));
        }
    }
    out
}


