//! §7.6.2.2 Quarter-sample mode interpolation (Figures 7-31 / 7-32).
//!
//! Quarter-sample motion compensation is selected at the VOL level by
//! `quarter_sample == 1`. It applies **only** to the luminance
//! component of a P- / S(GMC)- / B-VOP; chrominance motion vectors are
//! reduced from quarter-pel units to half-pel units via Table 7-13
//! ([`reduce_qpel_to_half_pel_chroma`]) and then processed by the
//! §7.6.2.1 half-sample interpolation in [`crate::half_sample`].
//!
//! ## Luminance interpolation
//!
//! The §7.6.2.2.1 half-sample positions `b`, `c`, `d` (the cardinal
//! and diagonal half-pels relative to integer-pel `a = A_{-1,-1}`)
//! are computed by an 8-tap symmetric FIR filter with coefficients
//!
//! ```text
//!   (C[4], C[3], C[2], C[1], C[1], C[2], C[3], C[4]) / 256
//! ```
//!
//! where `C = [160, -48, 24, -8]` for `j = 1..=4`. The denominator
//! is `256` and the rounding offset is `128 - rounding_control`, so
//! the per-sample equations from Figure 7-31 are
//!
//! ```text
//!   b_i = ( Σ_{j=1..4} C[j] * (A_{-j, i} + A_{+j, i}) + 128 - rc ) / 256
//!   c   = ( Σ_{j=1..4} C[j] * (A_{-1, -j} + A_{-1, +j}) + 128 - rc ) / 256
//!   d   = ( Σ_{j=1..4} C[j] * (b_{-j} + b_{+j}) + 128 - rc ) / 256
//! ```
//!
//! Each FIR result is clipped to `[0, 2^bpp - 1]` (§7.6.2.2.1 last
//! sentence) **before** being used as an input to a downstream FIR
//! or bilinear stage — `d` consumes already-clipped `b_i`, and the
//! §7.6.2.2.2 quarter samples consume already-clipped `b`, `c`,
//! `d`. This is the ordering required to make the cascade match the
//! spec's two-step description.
//!
//! ## Quarter-sample positions
//!
//! Figure 7-32 names the quarter-pel positions:
//!
//! ```text
//!   A_{-1,-1}   e_{-1}   b_{-1}   f_{-1}   A_{1,-1}
//!     g           h        i        j
//!     c           k        d        l
//!     m           n        o        p
//!   A_{-1, 1}   e_{1}    b_{1}    f_{1}    A_{1, 1}
//! ```
//!
//! Per §7.6.2.2.2 the quarter-pel samples are bilinear (`(X + Y + 1 -
//! rc) / 2`) blends of the surrounding half/integer samples — except
//! `k` and `l` which apply the 8-tap FIR vertically to the
//! `e` / `f` columns:
//!
//! ```text
//!   e_i = (A_{-1, i} + b_i + 1 - rc) / 2
//!   f_i = (b_i + A_{1, i} + 1 - rc) / 2
//!   k   = ( Σ C[j] * (e_{-j} + e_{+j}) + 128 - rc ) / 256
//!   l   = ( Σ C[j] * (f_{-j} + f_{+j}) + 128 - rc ) / 256
//!   g   = (A_{-1,-1} + c + 1 - rc) / 2
//!   h   = (e_{-1} + k + 1 - rc) / 2
//!   i   = (b_{-1} + d + 1 - rc) / 2
//!   j   = (l + f_{-1} + 1 - rc) / 2
//!   m   = (c + A_{-1, 1} + 1 - rc) / 2
//!   n   = (k + e_{1} + 1 - rc) / 2
//!   o   = (d + b_{1} + 1 - rc) / 2
//!   p   = (l + f_{1} + 1 - rc) / 2
//! ```
//!
//! All quarter-sample values are clipped to `[0, 2^bpp - 1]`
//! (§7.6.2.2.2 last sentence).
//!
//! ## Sub-pel index convention
//!
//! Quarter-pel motion-vector components are decoded into a signed
//! integer in §7.6.3 *quarter-sample units*. Two LSBs encode the
//! fractional position:
//!
//! | `(qfrac_x, qfrac_y)` | Position             |
//! | -------------------- | -------------------- |
//! | `(0, 0)`             | `a` (integer-pel `A`)|
//! | `(1, 0)`             | `e_{-1}`             |
//! | `(2, 0)`             | `b_{-1}` (half-pel)  |
//! | `(3, 0)`             | `f_{-1}`             |
//! | `(0, 1)`             | `g`                  |
//! | `(1, 1)`             | `h`                  |
//! | `(2, 1)`             | `i`                  |
//! | `(3, 1)`             | `j`                  |
//! | `(0, 2)`             | `c` (half-pel)       |
//! | `(1, 2)`             | `k`                  |
//! | `(2, 2)`             | `d` (half-pel)       |
//! | `(3, 2)`             | `l`                  |
//! | `(0, 3)`             | `m`                  |
//! | `(1, 3)`             | `n`                  |
//! | `(2, 3)`             | `o`                  |
//! | `(3, 3)`             | `p`                  |
//!
//! [`split_quarter_pel`] decomposes one MV component into
//! `(integer_part, qfrac ∈ 0..=3)`. The integer part uses arithmetic
//! shift by 2, so negative MVs round toward `-∞` and the fractional
//! pair is non-negative — same `floor`-of-`/4` convention §3.4 uses
//! for division.
//!
//! ## Interlaced field-based quarter-sample interpolation (§7.6.2)
//!
//! For interlaced macroblocks (§7.7.2.1) the half- and quarter-sample
//! values are "vertically interpolated between two successive lines of
//! the same field" (§7.6.2), so the vertical FIR taps and bilinear
//! neighbours step by **two** reference lines, not one. The field
//! motion vectors are given in frame coordinates with an always-even
//! vertical component (§7.7.2.1): a multiple of `8` quarter-pels is a
//! full field pel (no vertical interpolation), an odd multiple of `2`
//! selects a vertical sub-pel between adjacent same-field lines.
//!
//! [`FieldRefView`] adapts a progressive reference plane (even lines =
//! top field, odd lines = bottom field) into a single field's line
//! grid: field-line `n` maps to frame line `field_y0 + 2 n`, with the
//! §7.6.4 clamp applied in **field-line space** (the field has
//! `ceil((height - field_y0) / 2)` lines). The same §7.6.2.2 cascade
//! then runs on this grid. The caller halves the frame-coordinate
//! field MVy to obtain the field-grid quarter-pel coordinate
//! ([`field_mvy_to_field_grid`]); the even-MVy invariant makes this an
//! exact (lossless) division.
//!
//! ## Out of scope (this round)
//!
//! * §7.6.1 reference-VOP padding — the caller hands us a fully
//!   reconstructed and padded reference plane.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::half_sample::ReferenceVop;
use crate::sample::Sample;

/// A sample source for the §7.6.2.2 quarter-pel cascade. Both the
/// progressive (frame) reference and the [`FieldRefView`] same-field
/// adapter implement it so the FIR/bilinear math is written once.
///
/// `fetch(x, y)` returns the §7.6.4-clamped integer-pel sample at the
/// source's `(x, y)`; for [`FieldRefView`] the `y` axis is a single
/// field's line index.
trait QpelSource {
    /// The stored sample type of the source.
    type Px: Sample;

    fn fetch(&self, x: i32, y: i32) -> Self::Px;

    /// The `len` samples of source row `y` from column `x`, when the
    /// run needs no §7.6.4 clamp; `None` otherwise (the caller falls
    /// back to per-sample [`QpelSource::fetch`]).
    #[inline]
    fn row_run(&self, _x: i32, _y: i32, _len: usize) -> Option<&[Self::Px]> {
        None
    }
}

impl<P: Sample> QpelSource for ReferenceVop<'_, P> {
    type Px = P;

    #[inline]
    fn fetch(&self, x: i32, y: i32) -> P {
        self.fetch_clamped(x, y)
    }

    #[inline]
    fn row_run(&self, x: i32, y: i32, len: usize) -> Option<&[P]> {
        ReferenceVop::row_run(self, x, y, len)
    }
}

/// View of one interlaced field within a progressive reference plane
/// (§7.6.2 / §7.7.2.1). Field-line `n` is frame line `field_y0 + 2 n`;
/// the §7.6.4 last-full-pel clamp is applied on the frame grid (the
/// VOP's edge line, whichever field it belongs to), so a read past the
/// plane lands on the edge sample exactly as in the half-sample field
/// `mc` routine.
#[derive(Debug, Clone, Copy)]
pub struct FieldRefView<'a, 'b, P: Sample = u8> {
    vop: &'b ReferenceVop<'a, P>,
    /// Frame-line offset of this field's first line: 0 = top field
    /// (even frame lines), 1 = bottom field (odd frame lines).
    field_y0: i32,
}

impl<'a, 'b, P: Sample> FieldRefView<'a, 'b, P> {
    /// Build a field view selecting the top (`field_y0 = 0`) or bottom
    /// (`field_y0 = 1`) field of `vop`. `field_y0` is masked to its low
    /// bit.
    #[inline]
    pub fn new(vop: &'b ReferenceVop<'a, P>, field_y0: i32) -> Self {
        Self {
            vop,
            field_y0: field_y0 & 1,
        }
    }
}

impl<P: Sample> QpelSource for FieldRefView<'_, '_, P> {
    type Px = P;

    #[inline]
    fn fetch(&self, x: i32, y_field: i32) -> P {
        // Map the field line to its frame line, then apply the §7.6.4
        // last-full-pel clamp on the *frame* grid (the rectangular-VOP
        // edge sample, whatever its parity) — the same clamp the
        // half-sample field `mc` routine applies, black-box-confirmed
        // on the encoder's interlaced+qpel streams whose field vectors
        // reach past the bottom edge. (A per-field clamp — the
        // §7.6.1.5 arbitrary-shape padding rule — mispredicts the last
        // rows of such macroblocks.)
        let frame_y = self.field_y0 + 2 * y_field;
        self.vop.fetch_clamped(x, frame_y)
    }

    #[inline]
    fn row_run(&self, x: i32, y_field: i32, len: usize) -> Option<&[P]> {
        self.vop.row_run(x, self.field_y0 + 2 * y_field, len)
    }
}

/// Convert an §7.7.2.1 field motion-vector vertical component (in
/// quarter-pel *frame* coordinates, always even) to the field-grid
/// quarter-pel coordinate consumed by [`interpolate_block_qpel_field`].
///
/// The field grid has half the vertical density of the frame, so a
/// frame-coordinate displacement of `MVy fi` quarter-pels equals
/// `MVy fi / 2` field-grid quarter-pels. Because `MVy fi` is always
/// even (§7.7.2.1) the division is exact for the arithmetic right
/// shift used here; for an (illegal) odd input the shift floors toward
/// `-∞`, keeping the field-grid fraction non-negative.
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::quarter_sample::field_mvy_to_field_grid;
/// // 8 frame quarter-pels (one full field pel) → 4 field-grid
/// // quarter-pels (one full field-grid pel, no interpolation).
/// assert_eq!(field_mvy_to_field_grid(8), 4);
/// // 2 frame quarter-pels (an odd multiple of 2) → 1 field-grid
/// // quarter-pel (a vertical sub-pel between same-field lines).
/// assert_eq!(field_mvy_to_field_grid(2), 1);
/// assert_eq!(field_mvy_to_field_grid(6), 3);
/// assert_eq!(field_mvy_to_field_grid(-2), -1);
/// ```
#[inline]
pub const fn field_mvy_to_field_grid(mvy_frame: i32) -> i32 {
    mvy_frame >> 1
}

/// 8-tap FIR coefficients `C[1..=4] = [160, -48, 24, -8]`. The full
/// symmetric kernel is `(C[4], C[3], C[2], C[1], C[1], C[2], C[3],
/// C[4]) = (-8, 24, -48, 160, 160, -48, 24, -8)`, divided by 256.
pub const QPEL_FIR_C: [i32; 4] = [160, -48, 24, -8];

/// Split a §7.6.3 quarter-pel motion-vector component into the
/// integer-pel offset and the quarter-pel fractional bits.
///
/// `mv` is in quarter-sample units (so `mv = 1` is a quarter-pel
/// motion, `mv = 2` is a half-pel motion, `mv = 4` is a full-pel
/// motion). The integer part is `mv >> 2` (arithmetic shift, rounds
/// toward `-∞`); the fractional position is `mv & 3` in `0..=3`.
///
/// The decomposition satisfies `mv == (integer << 2) + (qfrac as i32)`
/// for all signed inputs because the arithmetic shift on a negative
/// number floors the integer part, leaving the low two bits to encode
/// the fractional position non-negatively. For example
/// `split_quarter_pel(-1) == (-1, 3)` since `-1 = (-1 << 2) + 3`.
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::quarter_sample::split_quarter_pel;
/// assert_eq!(split_quarter_pel(0), (0, 0));
/// assert_eq!(split_quarter_pel(1), (0, 1));
/// assert_eq!(split_quarter_pel(2), (0, 2));
/// assert_eq!(split_quarter_pel(3), (0, 3));
/// assert_eq!(split_quarter_pel(4), (1, 0));
/// assert_eq!(split_quarter_pel(-1), (-1, 3));
/// assert_eq!(split_quarter_pel(-4), (-1, 0));
/// assert_eq!(split_quarter_pel(-5), (-2, 3));
/// ```
#[inline]
pub const fn split_quarter_pel(mv: i32) -> (i32, u8) {
    let integer = mv >> 2;
    let qfrac = (mv & 3) as u8;
    (integer, qfrac)
}

/// Reduce a §7.6.3 quarter-pel luma motion-vector component to a
/// half-pel chrominance motion-vector component using Table 7-13.
///
/// The luma MV component `c` is in quarter-pel units. The
/// chrominance MV component is in half-pel units (because §6.1.3.4's
/// 4:2:0 chroma subsampling halves the spatial resolution). Per
/// §7.6.5's preamble, the luma → chroma reduction in quarter-sample
/// mode divides by 2 (giving "fourth sample resolution" — quarter
/// luma pixels equal half chroma pixels, after the 2× sub-sampling)
/// and applies Table 7-13's modification toward the nearest half-pel
/// chrominance position.
///
/// Table 7-13 maps the quarter-pel fractional position
/// `{0, 1, 2, 3}` to the half-pel fractional position
/// `{0, 1, 1, 1}` — any non-zero quarter-pel offset rounds toward the
/// half-pel position `1` (= 0.5 chroma-pel). The integer part is
/// preserved.
///
/// For negative MVs we use the `floor`-of-`/4` decomposition from
/// [`split_quarter_pel`], so e.g. `-1` (= -0.25 chroma-pel) maps to
/// `-1` (= -0.5 chroma-pel); `-4` (= -1 chroma-pel) maps to `-2` (=
/// -1 chroma-pel). The mapping is anti-symmetric about zero.
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::quarter_sample::reduce_qpel_to_half_pel_chroma;
/// // Table 7-13 fractional column.
/// assert_eq!(reduce_qpel_to_half_pel_chroma(0), 0);
/// assert_eq!(reduce_qpel_to_half_pel_chroma(1), 1);
/// assert_eq!(reduce_qpel_to_half_pel_chroma(2), 1);
/// assert_eq!(reduce_qpel_to_half_pel_chroma(3), 1);
/// // Integer-pel offsets (multiples of 4) double into half-pel
/// // integers (multiples of 2).
/// assert_eq!(reduce_qpel_to_half_pel_chroma(4), 2);
/// assert_eq!(reduce_qpel_to_half_pel_chroma(8), 4);
/// // Mixed: 5 quarter-pels == 1 full-pel + 1 quarter → 2 half-pels
/// // + 1 half-pel = 3 half-pels.
/// assert_eq!(reduce_qpel_to_half_pel_chroma(5), 3);
/// // Negative MVs floor toward -∞: -1 quarter → -1 half-pel.
/// assert_eq!(reduce_qpel_to_half_pel_chroma(-1), -1);
/// assert_eq!(reduce_qpel_to_half_pel_chroma(-4), -2);
/// assert_eq!(reduce_qpel_to_half_pel_chroma(-5), -3);
/// ```
#[inline]
pub const fn reduce_qpel_to_half_pel_chroma(c: i32) -> i32 {
    // Table 7-13 fractional mapping: {0 → 0, 1 → 1, 2 → 1, 3 → 1}.
    // Implementable as `min(qfrac, 1)`. Combined with the integer
    // part doubled, we get the half-pel-units result.
    let (int_part, qfrac) = split_quarter_pel(c);
    let half_pel_frac = if qfrac == 0 { 0i32 } else { 1i32 };
    (int_part << 1) | half_pel_frac
}

/// Apply the §7.6.2.2.1 8-tap symmetric FIR to the eight input
/// samples `s[0..8]` (centred on the half-pel position between
/// `s[3]` and `s[4]`) with rounding control `rc ∈ {0, 1}` and clip
/// the result to `[0, 2^bpp - 1]`.
///
/// The kernel is `(C[4], C[3], C[2], C[1], C[1], C[2], C[3], C[4])
/// / 256` with `C = [160, -48, 24, -8]`. The integer division by
/// `256` is the `/` operator per §3.4 (truncate-toward-zero). For
/// `bits_per_pixel == 8` the result is clipped to `[0, 255]`.
///
/// Used as the building block for the §7.6.2.2.1 `b`, `c`, `d` and
/// §7.6.2.2.2 `k`, `l` formulas. Each FIR result is independently
/// clipped before being used downstream (so the cascade matches the
/// spec's two-step description).
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::quarter_sample::fir_8tap_clip_any;
/// // Flat input → output equals the constant (the FIR coefficients
/// // sum to 256 — symmetric pair sums: 160+160 - 48-48 + 24+24 - 8-8
/// // = 320 - 96 + 48 - 16 = 256).
/// assert_eq!(fir_8tap_clip_any(&[100u8; 8], 0, 8), 100);
/// assert_eq!(fir_8tap_clip_any(&[100u8; 8], 1, 8), 100);
/// ```
#[inline]
pub fn fir_8tap_clip_any<P: Sample>(s: &[P; 8], rounding_control: u8, bits_per_pixel: u32) -> P {
    let rc = (rounding_control & 1) as i32;
    let c = QPEL_FIR_C;
    let acc: i32 = c[0] * (s[3].working() + s[4].working())
        + c[1] * (s[2].working() + s[5].working())
        + c[2] * (s[1].working() + s[6].working())
        + c[3] * (s[0].working() + s[7].working());
    let v = (acc + 128 - rc) / 256;
    let max = (1i32 << bits_per_pixel) - 1;
    P::narrow(v.clamp(0, max))
}

/// Read eight horizontal samples centred on the half-pel position
/// between integer cells `(int_x, int_y)` and `(int_x + 1, int_y)`
/// from a §7.6.4-clamped reference plane.
///
/// Returns `[A_{-3,0}, A_{-2,0}, A_{-1,0}, A_{0,0}, A_{1,0},
/// A_{2,0}, A_{3,0}, A_{4,0}]` (relative to the target half-pel
/// position; in plane coordinates the eight `x` indices are
/// `int_x - 3 .. int_x + 5`).
#[inline]
fn horiz_taps<S: QpelSource>(vop: &S, int_x: i32, int_y: i32) -> [S::Px; 8] {
    let mut out = [<S::Px as Sample>::ZERO; 8];
    for (k, dx) in (-3i32..=4).enumerate() {
        out[k] = vop.fetch(int_x + dx, int_y);
    }
    out
}

/// Read eight vertical samples centred on the half-pel position
/// between integer cells `(int_x, int_y)` and `(int_x, int_y + 1)`.
/// For a [`FieldRefView`] the `int_y` axis is field-line indices, so
/// the taps are eight lines of the same field.
#[inline]
fn vert_taps<S: QpelSource>(vop: &S, int_x: i32, int_y: i32) -> [S::Px; 8] {
    let mut out = [<S::Px as Sample>::ZERO; 8];
    for (k, dy) in (-3i32..=4).enumerate() {
        out[k] = vop.fetch(int_x, int_y + dy);
    }
    out
}

/// §7.6.2.2.1 horizontal half-pel `b` at integer `(int_x, int_y)`.
///
/// Half-pel position is between `(int_x, int_y)` and `(int_x + 1,
/// int_y)`. Equivalent to `(Σ C[j] * (A_{-j, 0} + A_{+j, 0}) + 128 -
/// rc) / 256`, then clipped to `[0, 2^bpp - 1]`.
#[inline]
pub fn half_pel_b_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> P {
    half_pel_b_src(vop, int_x, int_y, rounding_control, bits_per_pixel)
}

#[inline]
fn half_pel_b_src<S: QpelSource>(
    vop: &S,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> S::Px {
    let taps = horiz_taps(vop, int_x, int_y);
    fir_8tap_clip_any(&taps, rounding_control, bits_per_pixel)
}

/// §7.6.2.2.1 vertical half-pel `c` at integer `(int_x, int_y)`.
///
/// Half-pel position is between `(int_x, int_y)` and `(int_x, int_y + 1)`. Equivalent to `(Σ C[j] * (A_{0, -j} + A_{0, +j}) + 128 - rc) / 256`, then clipped.
#[inline]
pub fn half_pel_c_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> P {
    half_pel_c_src(vop, int_x, int_y, rounding_control, bits_per_pixel)
}

#[inline]
fn half_pel_c_src<S: QpelSource>(
    vop: &S,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> S::Px {
    let taps = vert_taps(vop, int_x, int_y);
    fir_8tap_clip_any(&taps, rounding_control, bits_per_pixel)
}

/// §7.6.2.2.1 diagonal half-pel `d` at integer `(int_x, int_y)`.
///
/// `d` is the vertical FIR applied to the eight horizontal half-pel
/// `b` values `b_{-3} .. b_4`. Each `b_i` is independently computed
/// and clipped before entering the second-stage FIR.
#[inline]
pub fn half_pel_d_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> P {
    half_pel_d_src(vop, int_x, int_y, rounding_control, bits_per_pixel)
}

#[inline]
fn half_pel_d_src<S: QpelSource>(
    vop: &S,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> S::Px {
    let mut col = [<S::Px as Sample>::ZERO; 8];
    for (k, dy) in (-3i32..=4).enumerate() {
        col[k] = half_pel_b_src(vop, int_x, int_y + dy, rounding_control, bits_per_pixel);
    }
    fir_8tap_clip_any(&col, rounding_control, bits_per_pixel)
}

/// One bilinear blend `(x + y + 1 - rc) / 2`, clipped to `[0, 2^bpp -
/// 1]`. The §3.4 `/` operator truncates toward zero; for the legal
/// `(x, y)` input range `[0, 2^bpp - 1]` the numerator is in
/// `[0, 2^(bpp+1)]` so truncation is equivalent to `floor`.
#[inline]
fn bilinear<P: Sample>(x: P, y: P, rounding_control: u8, bits_per_pixel: u32) -> P {
    let rc = i32::from(rounding_control & 1);
    let v = (x.working() + y.working() + 1 - rc) / 2;
    let max = (1i32 << bits_per_pixel) - 1;
    P::narrow(v.min(max))
}

/// Interpolate one luma quarter-sample-mode pixel at sub-pel position
/// `(qfrac_x, qfrac_y) ∈ {0, 1, 2, 3}²` relative to the integer-pel
/// anchor `(int_x, int_y) = A_{-1,-1}` (the top-left of the 4×4
/// quarter-pel grid that surrounds it).
///
/// Returns the §7.6.2.2 sample at the chosen sub-pel position. The
/// sixteen positions correspond to Figure 7-32 in the order listed in
/// the module-level [`Sub-pel index convention`](self).
///
/// `rounding_control` is the VOP-header `vop_rounding_type` bit; any
/// other value is masked to its low bit. `bits_per_pixel` is taken
/// from the VOL header (`bits_per_pixel = 8` for `not_8_bit == 0`).
///
/// §7.6.4 last-full-pel clamping is applied to every reference-plane
/// fetch via [`ReferenceVop::fetch_clamped`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn interpolate_quarter_pixel_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    int_x: i32,
    int_y: i32,
    qfrac_x: u8,
    qfrac_y: u8,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> P {
    interpolate_quarter_pixel_src(
        vop,
        int_x,
        int_y,
        qfrac_x,
        qfrac_y,
        rounding_control,
        bits_per_pixel,
    )
}

/// Generic §7.6.2.2 quarter-pel cascade over any [`QpelSource`]. With a
/// [`ReferenceVop`] the `int_y` axis is frame lines (progressive); with
/// a [`FieldRefView`] it is a single field's line indices, so every
/// vertical neighbour is one line of the same field (§7.6.2 interlaced
/// rule). The arithmetic is identical either way.
#[inline]
#[allow(clippy::too_many_arguments)]
fn interpolate_quarter_pixel_src<S: QpelSource>(
    vop: &S,
    int_x: i32,
    int_y: i32,
    qfrac_x: u8,
    qfrac_y: u8,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> S::Px {
    // Figure 7-32 origin: A_{-1,-1} is the integer-pel anchor and
    // sits at plane coordinate (int_x, int_y); A_{1,-1} is at
    // (int_x + 1, int_y); A_{-1, 1} is at (int_x, int_y + 1); and
    // A_{1, 1} is at (int_x + 1, int_y + 1). For a FieldRefView the
    // "+ 1" vertical step is the next line of the same field.
    let rc = rounding_control & 1;
    let bpp = bits_per_pixel;
    let qx = qfrac_x & 3;
    let qy = qfrac_y & 3;

    match (qx, qy) {
        // Row 0 (qy == 0): integer / e_{-1} / b_{-1} / f_{-1}.
        (0, 0) => vop.fetch(int_x, int_y),
        (1, 0) => {
            // e_{-1} = (A_{-1, -1} + b_{-1} + 1 - rc) / 2.
            // Implemented at i = 0 row of Figure 7-32; the spec uses
            // `e_{-1}` to denote the upper-row quarter-pel column.
            let a = vop.fetch(int_x, int_y);
            let b = half_pel_b_src(vop, int_x, int_y, rc, bpp);
            bilinear(a, b, rc, bpp)
        }
        (2, 0) => half_pel_b_src(vop, int_x, int_y, rc, bpp),
        (3, 0) => {
            // f_{-1} = (b_{-1} + A_{1, -1} + 1 - rc) / 2.
            let a = vop.fetch(int_x + 1, int_y);
            let b = half_pel_b_src(vop, int_x, int_y, rc, bpp);
            bilinear(b, a, rc, bpp)
        }
        // Row 1 (qy == 1): g / h / i / j.
        (0, 1) => {
            // g = (A_{-1, -1} + c + 1 - rc) / 2.
            let a = vop.fetch(int_x, int_y);
            let c = half_pel_c_src(vop, int_x, int_y, rc, bpp);
            bilinear(a, c, rc, bpp)
        }
        (1, 1) => {
            // h = (e_{-1} + k + 1 - rc) / 2.
            // e_{-1} is the row-0 quarter at qx=1, qy=0.
            // k is the vertical FIR over the e column (positions
            // e_{-3} .. e_{4}); that needs the eight `e` values
            // each computed independently.
            let e_top = {
                let a = vop.fetch(int_x, int_y);
                let b = half_pel_b_src(vop, int_x, int_y, rc, bpp);
                bilinear(a, b, rc, bpp)
            };
            let k = compute_k(vop, int_x, int_y, rc, bpp);
            bilinear(e_top, k, rc, bpp)
        }
        (2, 1) => {
            // i = (b_{-1} + d + 1 - rc) / 2.
            let b = half_pel_b_src(vop, int_x, int_y, rc, bpp);
            let d = half_pel_d_src(vop, int_x, int_y, rc, bpp);
            bilinear(b, d, rc, bpp)
        }
        (3, 1) => {
            // j = (l + f_{-1} + 1 - rc) / 2.
            let f_top = {
                let a = vop.fetch(int_x + 1, int_y);
                let b = half_pel_b_src(vop, int_x, int_y, rc, bpp);
                bilinear(b, a, rc, bpp)
            };
            let l = compute_l(vop, int_x, int_y, rc, bpp);
            bilinear(l, f_top, rc, bpp)
        }
        // Row 2 (qy == 2): c / k / d / l.
        (0, 2) => half_pel_c_src(vop, int_x, int_y, rc, bpp),
        (1, 2) => compute_k(vop, int_x, int_y, rc, bpp),
        (2, 2) => half_pel_d_src(vop, int_x, int_y, rc, bpp),
        (3, 2) => compute_l(vop, int_x, int_y, rc, bpp),
        // Row 3 (qy == 3): m / n / o / p.
        (0, 3) => {
            // m = (c + A_{-1, 1} + 1 - rc) / 2.
            let a = vop.fetch(int_x, int_y + 1);
            let c = half_pel_c_src(vop, int_x, int_y, rc, bpp);
            bilinear(c, a, rc, bpp)
        }
        (1, 3) => {
            // n = (k + e_{1} + 1 - rc) / 2.
            let e_bot = {
                let a = vop.fetch(int_x, int_y + 1);
                let b = half_pel_b_src(vop, int_x, int_y + 1, rc, bpp);
                bilinear(a, b, rc, bpp)
            };
            let k = compute_k(vop, int_x, int_y, rc, bpp);
            bilinear(k, e_bot, rc, bpp)
        }
        (2, 3) => {
            // o = (d + b_{1} + 1 - rc) / 2.
            let b_bot = half_pel_b_src(vop, int_x, int_y + 1, rc, bpp);
            let d = half_pel_d_src(vop, int_x, int_y, rc, bpp);
            bilinear(d, b_bot, rc, bpp)
        }
        (3, 3) => {
            // p = (l + f_{1} + 1 - rc) / 2.
            let f_bot = {
                let a = vop.fetch(int_x + 1, int_y + 1);
                let b = half_pel_b_src(vop, int_x, int_y + 1, rc, bpp);
                bilinear(b, a, rc, bpp)
            };
            let l = compute_l(vop, int_x, int_y, rc, bpp);
            bilinear(l, f_bot, rc, bpp)
        }
        _ => unreachable!("qfrac masked to 2 bits"),
    }
}

/// §7.6.2.2.2 quarter-sample `k` at integer-anchor `(int_x, int_y)`.
///
/// `k = (Σ C[j] * (e_{-j} + e_{+j}) + 128 - rc) / 256`, where each
/// `e_i = (A_{-1, i} + b_i + 1 - rc) / 2` is the left-column quarter
/// at row `i ∈ {-3..=4}` relative to the integer anchor.
fn compute_k<S: QpelSource>(vop: &S, int_x: i32, int_y: i32, rc: u8, bpp: u32) -> S::Px {
    let mut col = [<S::Px as Sample>::ZERO; 8];
    for (k, dy) in (-3i32..=4).enumerate() {
        let a = vop.fetch(int_x, int_y + dy);
        let b = half_pel_b_src(vop, int_x, int_y + dy, rc, bpp);
        col[k] = bilinear(a, b, rc, bpp);
    }
    fir_8tap_clip_any(&col, rc, bpp)
}

/// §7.6.2.2.2 quarter-sample `l` at integer-anchor `(int_x, int_y)`.
///
/// `l = (Σ C[j] * (f_{-j} + f_{+j}) + 128 - rc) / 256`, where each
/// `f_i = (b_i + A_{1, i} + 1 - rc) / 2` is the right-column quarter
/// at row `i ∈ {-3..=4}`.
fn compute_l<S: QpelSource>(vop: &S, int_x: i32, int_y: i32, rc: u8, bpp: u32) -> S::Px {
    let mut col = [<S::Px as Sample>::ZERO; 8];
    for (k, dy) in (-3i32..=4).enumerate() {
        let b = half_pel_b_src(vop, int_x, int_y + dy, rc, bpp);
        let a = vop.fetch(int_x + 1, int_y + dy);
        col[k] = bilinear(b, a, rc, bpp);
    }
    fir_8tap_clip_any(&col, rc, bpp)
}

/// §7.6.2.2 / Figure 7-30 mirrored reference block.
///
/// "For each block of size MxN in the reference VOP which position is
/// defined by the decoded motion vector for the block to be predicted,
/// a reference block of size (M+1)x(N+1) biased in the direction of
/// the half or quarter sample position is read from the reconstructed
/// and padded reference VOP. Then, this reference block is
/// symmetrically extended at the block boundaries by three samples
/// using block boundary mirroring according to Figure 7-30."
///
/// The `(M+1)×(N+1)` interior samples are fetched once (with the
/// §7.6.4 last-full-pel clamp — "an edge sample is used **prior to**
/// block boundary mirroring"); [`QpelSource::fetch`] then serves the
/// FIR/bilinear cascade in block-relative coordinates, reflecting any
/// index up to three samples outside the block back into it. Figure
/// 7-30 mirrors about the boundary *between* samples (the sample
/// adjacent to the boundary is repeated first): `E[-k] = R[k-1]` and
/// `E[size-1+k] = R[size-k]` for `k = 1..=3`.
struct MirroredRefBlock<P: Sample> {
    /// Row-major `(M+1)×(N+1)` interior samples.
    data: Vec<P>,
    /// Interior width `M + 1`.
    w: i32,
    /// Interior height `N + 1`.
    h: i32,
}

impl<P: Sample> MirroredRefBlock<P> {
    /// Read the `(w)×(h)` interior block whose top-left integer-pel
    /// sits at source coordinate `(x0, y0)`.
    fn read<S: QpelSource<Px = P>>(src: &S, x0: i32, y0: i32, w: usize, h: usize) -> Self {
        let mut data = vec![P::ZERO; w * h];
        for (j, row) in data.chunks_exact_mut(w).enumerate() {
            for (i, px) in row.iter_mut().enumerate() {
                *px = src.fetch(x0 + i as i32, y0 + j as i32);
            }
        }
        Self {
            data,
            w: w as i32,
            h: h as i32,
        }
    }
}

/// Figure 7-30 reflection of one axis index into `0..size`. Only
/// indices within three samples of the block are ever requested (the
/// 8-tap FIR reaches at most 3 beyond the `(M+1)`-sample interior).
#[inline]
const fn mirror_index(t: i32, size: i32) -> i32 {
    if t < 0 {
        -t - 1
    } else if t >= size {
        2 * size - 1 - t
    } else {
        t
    }
}

impl<P: Sample> QpelSource for MirroredRefBlock<P> {
    type Px = P;

    #[inline]
    fn fetch(&self, x: i32, y: i32) -> P {
        let mx = mirror_index(x, self.w);
        let my = mirror_index(y, self.h);
        self.data[(my * self.w + mx) as usize]
    }
}

/// [`fir_8tap_clip`] over sixteen positions at once: `out[i]` is the
/// FIR of `taps[0][i] ..= taps[7][i]` (the eight tap rows), rounded
/// and clipped exactly as the scalar form.
#[inline]
fn fir_rows<P: Sample>(
    taps: &[&[P; CASCADE_MAX_SIDE]; 8],
    rounding_control: u8,
    bits_per_pixel: u32,
    out: &mut [P; CASCADE_MAX_SIDE],
) {
    let rc = i32::from(rounding_control & 1);
    let c = QPEL_FIR_C;
    let max = (1i32 << bits_per_pixel) - 1;
    for i in 0..CASCADE_MAX_SIDE {
        let acc = c[0] * (taps[3][i].working() + taps[4][i].working())
            + c[1] * (taps[2][i].working() + taps[5][i].working())
            + c[2] * (taps[1][i].working() + taps[6][i].working())
            + c[3] * (taps[0][i].working() + taps[7][i].working());
        out[i] = P::narrow(((acc + 128 - rc) / 256).clamp(0, max));
    }
}

/// Largest block side the stack-buffered block cascade
/// ([`cascade_block`]) handles — the 16×16 / 16×8 / 8×8 luminance
/// prediction blocks of §7.6.2.2 and §7.7.2.1.
const CASCADE_MAX_SIDE: usize = 16;

/// The §7.6.2.2 cascade over a whole `w × h` block, evaluated
/// separably: one horizontal pass per interior row, one vertical pass
/// per output row. Sample for sample this is
/// [`interpolate_quarter_pixel_src`] over a [`MirroredRefBlock`] —
/// every position of Figure 7-32 is a horizontal stage
/// (`A` / `e` / `b` / `f` for `qfx` 0..=3) followed by a vertical one
/// (identity, or the 8-tap FIR over the stage-1 column blended as
/// `g h i j` / `c k d l` / `m n o p`), and the Figure 7-30 mirroring
/// is separable too, so the stage-1 value of a mirrored row is the
/// stage-1 value of the row it mirrors.
///
/// `src` is the `(w + 1) × (h + 1)` interior block read at
/// `(x0, y0)` with the §7.6.4 clamp.
#[allow(clippy::too_many_arguments)]
fn cascade_block<S: QpelSource>(
    src: &S,
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    qfx: u8,
    qfy: u8,
    rc: u8,
    bpp: u32,
    out: &mut [S::Px],
) {
    debug_assert!((1..=CASCADE_MAX_SIDE).contains(&w) && (1..=CASCADE_MAX_SIDE).contains(&h));
    if qfx & 3 == 0 && qfy & 3 == 0 {
        // Integer position: the samples themselves.
        for (j, dst) in out.chunks_exact_mut(w).take(h).enumerate() {
            let y = y0 + j as i32;
            match src.row_run(x0, y, w) {
                Some(run) => dst.copy_from_slice(run),
                None => {
                    for (i, d) in dst.iter_mut().enumerate() {
                        *d = src.fetch(x0 + i as i32, y);
                    }
                }
            }
        }
        return;
    }
    let (w1, h1) = (w + 1, h + 1);
    // Stage 1: the horizontal position of every interior row.
    let mut stage = [[<S::Px as Sample>::ZERO; CASCADE_MAX_SIDE]; CASCADE_MAX_SIDE + 1];
    // One interior row extended by the three mirrored samples per side.
    let mut ext = [<S::Px as Sample>::ZERO; CASCADE_MAX_SIDE + 1 + 6];
    for (r, stage_row) in stage.iter_mut().enumerate().take(h1) {
        let y = y0 + r as i32;
        match src.row_run(x0, y, w1) {
            Some(run) => ext[3..3 + w1].copy_from_slice(run),
            None => {
                for (i, e) in ext[3..3 + w1].iter_mut().enumerate() {
                    *e = src.fetch(x0 + i as i32, y);
                }
            }
        }
        // Figure 7-30: E[-k] = R[k-1], E[size-1+k] = R[size-k].
        for k in 0..3 {
            ext[2 - k] = ext[3 + k];
            ext[3 + w1 + k] = ext[3 + w1 - 1 - k];
        }
        // The half-sample row `b` over the full stack width (columns
        // past `w` read zero padding and are never used).
        let mut half = [<S::Px as Sample>::ZERO; CASCADE_MAX_SIDE];
        if qfx & 3 != 0 {
            let taps: [&[S::Px; CASCADE_MAX_SIDE]; 8] = core::array::from_fn(|k| {
                ext[k..k + CASCADE_MAX_SIDE]
                    .try_into()
                    .expect("sixteen samples")
            });
            fir_rows(&taps, rc, bpp, &mut half);
        }
        match qfx & 3 {
            0 => stage_row.copy_from_slice(&ext[3..3 + CASCADE_MAX_SIDE]),
            1 => {
                for (i, t) in stage_row.iter_mut().enumerate() {
                    *t = bilinear(ext[i + 3], half[i], rc, bpp);
                }
            }
            2 => *stage_row = half,
            _ => {
                for (i, t) in stage_row.iter_mut().enumerate() {
                    *t = bilinear(half[i], ext[i + 4], rc, bpp);
                }
            }
        }
    }
    // Stage 2: the vertical position.
    let qfy = qfy & 3;
    for (j, dst) in out.chunks_exact_mut(w).take(h).enumerate() {
        if qfy == 0 {
            dst.copy_from_slice(&stage[j][..w]);
            continue;
        }
        let rows: [&[S::Px; CASCADE_MAX_SIDE]; 8] = core::array::from_fn(|k| {
            &stage[mirror_index(j as i32 + k as i32 - 3, h1 as i32) as usize]
        });
        let mut line = [<S::Px as Sample>::ZERO; CASCADE_MAX_SIDE];
        fir_rows(&rows, rc, bpp, &mut line);
        match qfy {
            1 => {
                for (i, v) in line.iter_mut().enumerate() {
                    *v = bilinear(stage[j][i], *v, rc, bpp);
                }
            }
            2 => {}
            _ => {
                for (i, v) in line.iter_mut().enumerate() {
                    *v = bilinear(*v, stage[j + 1][i], rc, bpp);
                }
            }
        }
        dst.copy_from_slice(&line[..w]);
    }
}

/// Quarter-sample-interpolate a `block_w × block_h` luminance
/// prediction block from a reference plane, given an `(mv_x, mv_y)`
/// motion vector in §7.6.3 quarter-pel units and the block's
/// top-left pixel origin `(origin_x, origin_y)` in the *current*
/// (predicted) VOP.
///
/// The output is laid out row-major as `block[j][i] = block_w * j + i`
/// and has length `block_w * block_h`.
///
/// `mv_x` / `mv_y` are signed quarter-pel motion-vector components;
/// `vop_rounding_type ∈ {0, 1}` is the VOP-header field;
/// `bits_per_pixel` is from the VOL header.
///
/// Per §7.6.2.2 the sub-pel cascade runs on a per-block
/// `(M+1)×(N+1)` reference block that is symmetrically extended by
/// three samples at each boundary (`MirroredRefBlock`) — motion
/// compensation of four 8×8 blocks with one shared vector therefore
/// does **not** equal one 16×16 interpolation with that vector
/// (§7.6.9.5.3 NOTE). §7.6.4 edge clamping applies while reading the
/// interior block, prior to the mirroring.
//
// The signature reflects the §7.6.2.2 inputs one-for-one (motion
// vector x/y, block origin x/y, block w/h, rounding control, bpp).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
) -> Vec<P> {
    let mut out = vec![P::ZERO; block_w * block_h];
    interpolate_block_qpel_into_any(
        vop,
        mv_x,
        mv_y,
        origin_x,
        origin_y,
        block_w,
        block_h,
        vop_rounding_type,
        bits_per_pixel,
        &mut out,
    );
    out
}

/// Quarter-sample-interpolate a `block_w × block_h` luminance
/// prediction block into a caller-supplied buffer of length
/// `block_w * block_h`.
///
/// See [`interpolate_block_qpel`] for parameter semantics.
///
/// # Panics
///
/// Panics if `out.len() < block_w * block_h`.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel_into_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
    out: &mut [P],
) {
    assert!(
        out.len() >= block_w * block_h,
        "interpolate_block_qpel_into: output buffer too small ({} < {} * {})",
        out.len(),
        block_w,
        block_h,
    );
    let (mvx_int, qfx) = split_quarter_pel(mv_x);
    let (mvy_int, qfy) = split_quarter_pel(mv_y);
    let rc = vop_rounding_type & 1;
    // §7.6.2.2: read the (M+1)x(N+1) reference block (biased toward
    // the sub-pel direction — the split fraction is non-negative, so
    // the extra column/row sits at the right/bottom) and mirror-extend
    // it; the cascade then runs in block-relative coordinates.
    if (1..=CASCADE_MAX_SIDE).contains(&block_w) && (1..=CASCADE_MAX_SIDE).contains(&block_h) {
        cascade_block(
            vop,
            origin_x + mvx_int,
            origin_y + mvy_int,
            block_w,
            block_h,
            qfx,
            qfy,
            rc,
            bits_per_pixel,
            out,
        );
        return;
    }
    let block = MirroredRefBlock::read(
        vop,
        origin_x + mvx_int,
        origin_y + mvy_int,
        block_w + 1,
        block_h + 1,
    );
    for j in 0..block_h {
        for i in 0..block_w {
            out[j * block_w + i] = interpolate_quarter_pixel_src(
                &block,
                i as i32,
                j as i32,
                qfx,
                qfy,
                rc,
                bits_per_pixel,
            );
        }
    }
}

/// Quarter-sample-interpolate one interlaced **field** block from a
/// progressive reference plane (§7.6.2 / §7.7.2.1), into a
/// caller-supplied buffer of length `block_w * block_h`.
///
/// The block holds the `block_h` consecutive lines of a single output
/// field (a 16×8 luma field block for the standard interlaced
/// macroblock). `ref_field_y0` selects the reference field
/// (`forward_top_field_reference` / `forward_bottom_field_reference`,
/// §6.3.7.2: 0 = top reference field, 1 = bottom). `origin_x` /
/// `origin_y` are the **frame**-coordinate top-left pixel of the
/// current macroblock. The driver in [`crate::field_motion`] is
/// responsible for writing the returned lines into the correct output
/// field (top or bottom) of the prediction macroblock.
///
/// `mv_x` is the field motion vector's horizontal component in §7.6.3
/// quarter-pel frame units; `mv_y` is its vertical component in
/// quarter-pel **frame** coordinates (always even per §7.7.2.1).
/// Internally `mv_y` is halved ([`field_mvy_to_field_grid`]) to obtain
/// the field-grid quarter-pel coordinate, and a [`FieldRefView`]
/// presents the chosen reference field so every vertical neighbour is
/// one line of the same field (§7.6.2). The horizontal axis is
/// unchanged from the progressive case.
///
/// `out[j * block_w + i]` is output-field line `j` (the j-th line of
/// the selected field), column `i`.
///
/// # Panics
///
/// Panics if `out.len() < block_w * block_h`.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel_field_into_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    ref_field_y0: i32,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
    out: &mut [P],
) {
    assert!(
        out.len() >= block_w * block_h,
        "interpolate_block_qpel_field_into: output buffer too small ({} < {} * {})",
        out.len(),
        block_w,
        block_h,
    );
    let field = FieldRefView::new(vop, ref_field_y0);
    // Field-grid quarter-pel coordinate: halve the always-even
    // frame-coordinate MVy (§7.7.2.1), then split into the field-line
    // integer step and the field-grid quarter-pel fraction.
    let mv_y_field = field_mvy_to_field_grid(mv_y);
    let (mvx_int, qfx) = split_quarter_pel(mv_x);
    let (mvy_int_field, qfy) = split_quarter_pel(mv_y_field);
    let rc = vop_rounding_type & 1;
    // The macroblock's first line in the reference field's line grid:
    // the frame-coordinate `origin_y` line is field-grid line
    // `origin_y / 2`.
    let origin_field_line = origin_y >> 1;
    // §7.6.2.2 block-boundary mirroring, in field-line space: the
    // (M+1)x(N+1) interior block is read from the single-field view
    // (its vertical axis already steps two frame lines per index) and
    // mirror-extended by three samples per Figure 7-30.
    if (1..=CASCADE_MAX_SIDE).contains(&block_w) && (1..=CASCADE_MAX_SIDE).contains(&block_h) {
        cascade_block(
            &field,
            origin_x + mvx_int,
            origin_field_line + mvy_int_field,
            block_w,
            block_h,
            qfx,
            qfy,
            rc,
            bits_per_pixel,
            out,
        );
        return;
    }
    let block = MirroredRefBlock::read(
        &field,
        origin_x + mvx_int,
        origin_field_line + mvy_int_field,
        block_w + 1,
        block_h + 1,
    );
    for j in 0..block_h {
        for i in 0..block_w {
            out[j * block_w + i] = interpolate_quarter_pixel_src(
                &block,
                i as i32,
                j as i32,
                qfx,
                qfy,
                rc,
                bits_per_pixel,
            );
        }
    }
}

/// Quarter-sample-interpolate one interlaced field block into a freshly
/// allocated `Vec`. See [`interpolate_block_qpel_field_into`] for
/// parameter semantics.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel_field_any<P: Sample>(
    vop: &ReferenceVop<'_, P>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    ref_field_y0: i32,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
) -> Vec<P> {
    let mut out = vec![P::ZERO; block_w * block_h];
    interpolate_block_qpel_field_into_any(
        vop,
        mv_x,
        mv_y,
        origin_x,
        origin_y,
        block_w,
        block_h,
        ref_field_y0,
        vop_rounding_type,
        bits_per_pixel,
        &mut out,
    );
    out
}

/// [`fir_8tap_clip_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[inline]
pub fn fir_8tap_clip(s: &[u8; 8], rounding_control: u8, bits_per_pixel: u32) -> u8 {
    fir_8tap_clip_any(s, rounding_control, bits_per_pixel)
}

/// [`half_pel_b_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[inline]
pub fn half_pel_b(
    vop: &ReferenceVop<'_>,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> u8 {
    half_pel_b_any(vop, int_x, int_y, rounding_control, bits_per_pixel)
}

/// [`half_pel_c_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[inline]
pub fn half_pel_c(
    vop: &ReferenceVop<'_>,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> u8 {
    half_pel_c_any(vop, int_x, int_y, rounding_control, bits_per_pixel)
}

/// [`half_pel_d_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[inline]
pub fn half_pel_d(
    vop: &ReferenceVop<'_>,
    int_x: i32,
    int_y: i32,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> u8 {
    half_pel_d_any(vop, int_x, int_y, rounding_control, bits_per_pixel)
}

/// [`interpolate_quarter_pixel_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn interpolate_quarter_pixel(
    vop: &ReferenceVop<'_>,
    int_x: i32,
    int_y: i32,
    qfrac_x: u8,
    qfrac_y: u8,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> u8 {
    interpolate_quarter_pixel_any(
        vop,
        int_x,
        int_y,
        qfrac_x,
        qfrac_y,
        rounding_control,
        bits_per_pixel,
    )
}

/// [`interpolate_block_qpel_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel(
    vop: &ReferenceVop<'_>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
) -> Vec<u8> {
    interpolate_block_qpel_any(
        vop,
        mv_x,
        mv_y,
        origin_x,
        origin_y,
        block_w,
        block_h,
        vop_rounding_type,
        bits_per_pixel,
    )
}

/// [`interpolate_block_qpel_into_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel_into(
    vop: &ReferenceVop<'_>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
    out: &mut [u8],
) {
    interpolate_block_qpel_into_any(
        vop,
        mv_x,
        mv_y,
        origin_x,
        origin_y,
        block_w,
        block_h,
        vop_rounding_type,
        bits_per_pixel,
        out,
    )
}

/// [`interpolate_block_qpel_field_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel_field(
    vop: &ReferenceVop<'_>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    ref_field_y0: i32,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
) -> Vec<u8> {
    interpolate_block_qpel_field_any(
        vop,
        mv_x,
        mv_y,
        origin_x,
        origin_y,
        block_w,
        block_h,
        ref_field_y0,
        vop_rounding_type,
        bits_per_pixel,
    )
}

/// [`interpolate_block_qpel_field_into_any`] over 8-bit samples (the store of every VOL that is not
/// N-bit with more than 8 bits per pixel).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_block_qpel_field_into(
    vop: &ReferenceVop<'_>,
    mv_x: i32,
    mv_y: i32,
    origin_x: i32,
    origin_y: i32,
    block_w: usize,
    block_h: usize,
    ref_field_y0: i32,
    vop_rounding_type: u8,
    bits_per_pixel: u32,
    out: &mut [u8],
) {
    interpolate_block_qpel_field_into_any(
        vop,
        mv_x,
        mv_y,
        origin_x,
        origin_y,
        block_w,
        block_h,
        ref_field_y0,
        vop_rounding_type,
        bits_per_pixel,
        out,
    )
}


