//! §7.7.2.1 field-based motion-compensated reconstruction for
//! interlaced P-VOPs.
//!
//! When a P-VOP macroblock is field predicted (`field_prediction == 1`,
//! §6.2.6.3), its 16×16 luminance area is reconstructed from **two**
//! motion vectors — one per output field. The top output field (even
//! lines 0, 2, 4, …) is predicted by the top-field MV, the bottom output
//! field (odd lines 1, 3, 5, …) by the bottom-field MV. Each field MV
//! independently selects which **reference** field (top or bottom) it
//! draws from, via the `forward_top_field_reference` /
//! `forward_bottom_field_reference` flags (§6.3.7.2). The reference VOP
//! is a single progressive plane in which the even lines are the top
//! field and the odd lines are the bottom field (§7.7.2.1 final
//! paragraph).
//!
//! ## §7.7.2.1 final motion-vector reconstruction
//!
//! The decoded differentials `(MVDx f1, MVDy f1)` / `(MVDx f2, MVDy f2)`
//! (the [`crate::motion::FieldMvPair`] top/bottom bodies) and the single
//! shared predictor `(Px, Py)` reconstruct the two field motion vectors:
//!
//! ```text
//!   MVx f1 = MVDx f1 + Px
//!   MVy f1 = 2 * (MVDy f1 + (Py / 2))
//!   MVx f2 = MVDx f2 + Px
//!   MVy f2 = 2 * (MVDy f2 + (Py / 2))
//! ```
//!
//! where `/` is integer division with truncation toward 0 (§7.7.2.1).
//! The vertical component of a field motion vector is therefore always
//! even in half-pel frame coordinates: vertical half-pel interpolation
//! happens between adjacent lines **of the same field**, which are two
//! frame lines apart. [`reconstruct_field_motion_vectors`] performs this
//! reconstruction.
//!
//! ## §7.7.2.1 `field_motion_compensate_one_reference`
//!
//! The prediction macroblock is then assembled by the spec's
//! `field_motion_compensate_one_reference` pseudo code, which issues six
//! [`mc`] calls: top-field luma, bottom-field luma, then top/bottom Cb
//! and Cr. The chrominance motion vectors are `Div2Round` of the luma
//! field MVs (§7.7.2.1 — [`div2_round`]). Each [`mc`] call uses
//! `y_incr = 2` so it writes only every other destination line, the
//! `pred_y0` field offset selecting top (0) or bottom (1).
//!
//! ## `mc` — the §7.7.2.1 / §7.6.2 half-sample reference routine
//!
//! [`mc`] reproduces the spec's `mc(pred, ref, x, y, width, height,
//! dx_halfpel, dy_halfpel, rounding, pred_y0, ref_y0, y_incr)` verbatim.
//! With `y_incr = 1` and `pred_y0 = ref_y0 = 0` it is the ordinary frame
//! half-sample fetch (equivalent to
//! [`crate::half_sample::interpolate_block_into`]); with `y_incr = 2` it
//! is the field fetch where the two vertically-averaged reference lines
//! are `y_ref` and `y_ref + 2` (the next line of the same reference
//! field).
//!
//! The §7.6.4 last-full-pel edge clamp is applied through
//! [`crate::half_sample::ReferenceVop`].
//!
//! ## §7.6.2.2 quarter-sample field MC
//!
//! When `quarter_sample == 1` the spec replaces the two luma [`mc`]
//! calls with the §7.6.2.2 quarter-pel interpolation "accordingly"
//! (§7.7.2.1, `field_motion_compensate_one_reference`), still on the
//! field reference grid (vertical neighbours are same-field lines).
//! [`field_motion_compensate_one_reference_qpel`] interpolates each
//! 16-wide field block as **two 8×8 blocks** (per-sub-block Figure
//! 7-30 mirroring — black-box-arbitrated, see the function docs) via
//! [`crate::quarter_sample::interpolate_block_qpel_field_into`] and
//! keeps the four [`mc`] chroma calls. Per §7.7.2.2 the quarter-sample
//! chroma vectors are `Div2Round` of the luma field MV **divided by
//! 2** (quarter → half): truncating on the horizontal component
//! ([`div2_round`]`(`[`half_pel_chroma_mv_from_qpel`]`)`), flooring on
//! the field-grid vertical component ([`field_chroma_dy_qpel`] —
//! probe-arbitrated), with chroma interpolated in half-sample mode
//! exactly as in the half-sample driver.
//!
//! ## Scope
//!
//! * The predictor `(Px, Py)` is supplied by the caller — the §7.7.2.1
//!   CASE 1 / 2 / 3 median selection over field-aware neighbour vectors
//!   is the motion-vector-prediction module's responsibility; this
//!   module consumes the finished predictor and the decoded
//!   differentials.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::half_sample::ReferenceVop;
use crate::motion::{FieldMvPair, MotionVector};
use crate::quarter_sample::interpolate_block_qpel_field_into_any;
use crate::reconstruct::{InterPredictionMacroblock, MACROBLOCK_CHROMA_SIDE, MACROBLOCK_LUMA_SIDE};
use crate::sample::Sample;

/// `Div2Round(x) = (x >> 1) | (x & 1)` (§7.7.2.1).
///
/// Halves a motion-vector component while keeping any half-pel residue —
/// the `| (x & 1)` term forces an odd input to round its fractional bit
/// up into the result's LSB rather than truncating it. Used both to
/// reconstruct the §7.7.2.1 chrominance field MVs from the luminance
/// field MVs and (in the CASE 2 / 3 predictor derivation, elsewhere) to
/// average two field MVs into a frame predictor candidate.
///
/// The shift is arithmetic (`>>` on `i32`), so negative inputs round
/// toward `-∞` before the `| (x & 1)` adjustment, matching the spec's
/// bit-level definition.
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::field_motion::div2_round;
/// assert_eq!(div2_round(0), 0);
/// assert_eq!(div2_round(4), 2);
/// assert_eq!(div2_round(3), 1); // (3 >> 1) | (3 & 1) = 1 | 1 = 1
/// assert_eq!(div2_round(-3), -1); // (-2) | (1) = -1
/// ```
#[inline]
pub const fn div2_round(x: i32) -> i32 {
    (x >> 1) | (x & 1)
}

/// The two reconstructed field motion vectors of one prediction
/// direction (§7.7.2.1) — top-field `MV f1` and bottom-field `MV f2`,
/// both in half-pel frame coordinates with even vertical components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldMotionVectors {
    /// Top-field motion vector (`MVx f1`, `MVy f1`).
    pub top: MotionVector,
    /// Bottom-field motion vector (`MVx f2`, `MVy f2`).
    pub bottom: MotionVector,
}

/// Reconstruct the §7.7.2.1 field motion vectors from a decoded
/// [`FieldMvPair`] differential and the shared predictor `(px, py)`.
///
/// Both fields share the single predictor; the vertical component is
/// reconstructed as `2 * (MVDy + (Py / 2))` so it is always even in
/// half-pel frame coordinates (the predictor's vertical half is taken
/// in field coordinates, the differential added there, then doubled
/// back to frame coordinates). `/` is integer division truncating
/// toward 0, matching `i32::div_euclid` only for non-negative `py`; the
/// spec's truncation-toward-0 is reproduced with Rust's `/` operator
/// directly (which truncates toward 0).
pub fn reconstruct_field_motion_vectors(pair: FieldMvPair, px: i32, py: i32) -> FieldMotionVectors {
    // Py / 2 with truncation toward 0 — Rust's `/` already truncates
    // toward 0, matching §7.7.2.1's stated convention.
    let py_half = py / 2;
    let top = MotionVector {
        x: pair.top.dx + px,
        y: 2 * (pair.top.dy + py_half),
    };
    let bottom = MotionVector {
        x: pair.bottom.dx + px,
        y: 2 * (pair.bottom.dy + py_half),
    };
    FieldMotionVectors { top, bottom }
}

/// [`reconstruct_field_motion_vectors`] with the §7.6.3 modulo wrap
/// applied to each reconstructed component on its own grid — the
/// horizontal in frame units, the vertical in **field** units before
/// the doubling (`MVy = 2 * wrap(MVDy + Py / 2)`). §7.6.3 declares its
/// general decoding process (which includes the `[low:high]` wrap)
/// "valid for the motion vector decoding in interlaced/progressive
/// P-, S(GMC)- and B-VOPs except that the generation of the predictor
/// (Px, Py) may be different"; §7.7.2.1 supplies that predictor and
/// the field-grid halving/doubling. For a conformant stream every
/// component is already inside `[low:high]` and the wrap is a no-op.
pub fn reconstruct_field_motion_vectors_wrapped(
    pair: FieldMvPair,
    px: i32,
    py: i32,
    vop_fcode: u8,
) -> FieldMotionVectors {
    let f = 1i32 << (vop_fcode.clamp(1, 7) - 1);
    let (low, high, range) = (-32 * f, 32 * f - 1, 64 * f);
    let wrap = |mut v: i32| {
        if v < low {
            v += range;
        }
        if v > high {
            v -= range;
        }
        v
    };
    let py_half = py / 2;
    let top = MotionVector {
        x: wrap(pair.top.dx + px),
        y: 2 * wrap(pair.top.dy + py_half),
    };
    let bottom = MotionVector {
        x: wrap(pair.bottom.dx + px),
        y: 2 * wrap(pair.bottom.dy + py_half),
    };
    FieldMotionVectors { top, bottom }
}

/// The §7.7.2.1 / §7.6.2 half-sample motion-compensation routine `mc`.
///
/// Fills the `width × height` block of `pred` (a row-major plane of
/// `stride` width) anchored at destination column `x` with the
/// half-sample-interpolated reference samples, stepping the destination
/// rows by `y_incr` and offsetting by `pred_y0`. The reference is read
/// through `reference` with the §7.6.4 last-full-pel clamp.
///
/// Parameters map one-for-one to the spec's `mc(...)`:
///
/// * `x`, `y` — destination/reference block coordinates for `MV = (0,0)`.
/// * `width`, `height` — block dimensions (16×16 luma, 8×8 chroma).
/// * `dx_halfpel`, `dy_halfpel` — the half-pel-resolution motion vector.
/// * `rounding` — `vop_rounding_type` (0 or 1).
/// * `pred_y0` — destination field offset (0 = top, 1 = bottom).
/// * `ref_y0` — reference field offset (0 = top ref, 1 = bottom ref).
/// * `y_incr` — vertical increment (1 = frame, 2 = field).
///
/// The vertical half-pel test is `dy_halfpel & y_incr`: for the frame
/// case (`y_incr = 1`) the LSB; for the field case (`y_incr = 2`) the
/// bit-1 weight, so the two averaged reference lines (`y_ref`,
/// `y_ref + y_incr`) are adjacent lines of the same field.
///
/// # Panics
///
/// Panics if a written sample index would fall outside `pred`.
#[allow(clippy::too_many_arguments)]
pub fn mc<S: Sample>(
    pred: &mut [S],
    pred_stride: usize,
    reference: &ReferenceVop<'_, S>,
    x: i32,
    y: i32,
    width: usize,
    height: usize,
    dx_halfpel: i32,
    dy_halfpel: i32,
    rounding: u8,
    pred_y0: usize,
    ref_y0: i32,
    y_incr: i32,
) {
    let rc = (rounding & 1) as i32;
    // dx = dx_halfpel >> 1 (arithmetic shift → floor for negatives).
    let dx = dx_halfpel >> 1;
    // dy = y_incr * (dy_halfpel >> y_incr).
    let dy = y_incr * (dy_halfpel >> y_incr);
    let half_x = (dx_halfpel & 1) != 0;
    let half_y = (dy_halfpel & y_incr) != 0;
    let y_incr_u = y_incr as usize;
    // §7.6.4 edge clamp: the last full-pel position inside the decoded
    // VOP area, on the *frame* grid for both field parities (the
    // §7.6.1.5 per-field rule governs arbitrary-shape padding inside
    // the bounding rectangle, not the rectangular-VOP edge read) —
    // black-box-confirmed on the interlaced conformance corpus.
    let fetch = |xr: i32, yr: i32| -> i32 { reference.fetch_clamped(xr, yr).working() };

    // Interior block (every sample read lies inside the plane, so the
    // clamp is the identity): whole-row arithmetic over plane slices,
    // the same integer expressions as the per-sample walk below.
    let need_w = width + usize::from(half_x);
    let (x0, y_first) = (x + dx, y + dy + ref_y0);
    let rows = height.div_ceil(y_incr_u);
    let y_last = y_first + (rows as i32 - 1) * y_incr + if half_y { y_incr } else { 0 };
    if width > 0
        && rows > 0
        && reference.row_run(x0, y_first, need_w).is_some()
        && reference.row_run(x0, y_last, need_w).is_some()
    {
        let rc32 = rc as u32;
        for r in 0..rows {
            let y_ref = y_first + r as i32 * y_incr;
            let top = reference
                .row_run(x0, y_ref, need_w)
                .expect("row inside the plane");
            let dst_row = r * y_incr_u + pred_y0;
            let dst = &mut pred[dst_row * pred_stride..dst_row * pred_stride + width];
            match (half_y, half_x) {
                (false, false) => dst.copy_from_slice(&top[..width]),
                (false, true) => {
                    for ((d, &a), &b) in dst.iter_mut().zip(top).zip(&top[1..]) {
                        *d = S::average2(a, b, rc32);
                    }
                }
                (true, false) => {
                    let bot = reference
                        .row_run(x0, y_ref + y_incr, need_w)
                        .expect("row inside the plane");
                    for ((d, &a), &c) in dst.iter_mut().zip(top).zip(bot) {
                        *d = S::average2(a, c, rc32);
                    }
                }
                (true, true) => {
                    let bot = reference
                        .row_run(x0, y_ref + y_incr, need_w)
                        .expect("row inside the plane");
                    for (i, d) in dst.iter_mut().enumerate() {
                        *d = S::average4(top[i], top[i + 1], bot[i], bot[i + 1], rc32);
                    }
                }
            }
        }
        return;
    }

    let mut iy: usize = 0;
    while iy < height {
        for ix in 0..width {
            let x_ref = x + dx + ix as i32;
            let y_ref = y + dy + iy as i32 + ref_y0;
            let value: i32 = match (half_y, half_x) {
                (true, true) => {
                    (fetch(x_ref, y_ref)
                        + fetch(x_ref + 1, y_ref)
                        + fetch(x_ref, y_ref + y_incr)
                        + fetch(x_ref + 1, y_ref + y_incr)
                        + 2
                        - rc)
                        >> 2
                }
                (true, false) => (fetch(x_ref, y_ref) + fetch(x_ref, y_ref + y_incr) + 1 - rc) >> 1,
                (false, true) => (fetch(x_ref, y_ref) + fetch(x_ref + 1, y_ref) + 1 - rc) >> 1,
                (false, false) => fetch(x_ref, y_ref),
            };
            let dst_row = iy + pred_y0;
            pred[dst_row * pred_stride + ix] = S::narrow(value);
        }
        iy += y_incr_u;
    }
}

/// §7.7.2.1 `field_motion_compensate_one_reference` — assemble the
/// field-predicted 4:2:0 prediction macroblock from a single reference
/// VOP and the two reconstructed field motion vectors.
///
/// `luma_ref` / `cb_ref` / `cr_ref` are the reference VOP planes
/// (even lines = top field, odd lines = bottom field). `(x, y)` is the
/// luma top-left coordinate of the current macroblock; chroma uses
/// `(x/2, y/2)`. `top_field_ref` / `bottom_field_ref` are the
/// §6.3.7.2 `forward_top_field_reference` /
/// `forward_bottom_field_reference` flags (`false` = top ref field,
/// `true` = bottom ref field), wired into `mc`'s `ref_y0`.
///
/// Per §7.7.2.1 the chroma field MVs are `Div2Round` of the
/// corresponding luma field MV components.
///
/// Returns the assembled [`InterPredictionMacroblock`] (`p[y][x]` in
/// the display range), ready for the §7.3 residual add in
/// [`crate::reconstruct::reconstruct_inter_macroblock_into`].
#[allow(clippy::too_many_arguments)]
pub fn field_motion_compensate_one_reference<S: Sample>(
    luma_ref: &ReferenceVop<'_, S>,
    cb_ref: &ReferenceVop<'_, S>,
    cr_ref: &ReferenceVop<'_, S>,
    mvs: FieldMotionVectors,
    top_field_ref: bool,
    bottom_field_ref: bool,
    x: i32,
    y: i32,
    rounding_type: u8,
) -> InterPredictionMacroblock {
    let top_ref_y0 = top_field_ref as i32;
    let bot_ref_y0 = bottom_field_ref as i32;

    let mut luma = [S::ZERO; MACROBLOCK_LUMA_SIDE * MACROBLOCK_LUMA_SIDE];
    let mut cb = [S::ZERO; MACROBLOCK_CHROMA_SIDE * MACROBLOCK_CHROMA_SIDE];
    let mut cr = [S::ZERO; MACROBLOCK_CHROMA_SIDE * MACROBLOCK_CHROMA_SIDE];

    // Luma: top field (pred_y0 = 0) then bottom field (pred_y0 = 1).
    mc(
        &mut luma,
        MACROBLOCK_LUMA_SIDE,
        luma_ref,
        x,
        y,
        MACROBLOCK_LUMA_SIDE,
        MACROBLOCK_LUMA_SIDE,
        mvs.top.x,
        mvs.top.y,
        rounding_type,
        0,
        top_ref_y0,
        2,
    );
    mc(
        &mut luma,
        MACROBLOCK_LUMA_SIDE,
        luma_ref,
        x,
        y,
        MACROBLOCK_LUMA_SIDE,
        MACROBLOCK_LUMA_SIDE,
        mvs.bottom.x,
        mvs.bottom.y,
        rounding_type,
        1,
        bot_ref_y0,
        2,
    );

    let cx = x / 2;
    let cy = y / 2;
    let top_cx = div2_round(mvs.top.x);
    let top_cy = field_chroma_dy(mvs.top.y);
    let bot_cx = div2_round(mvs.bottom.x);
    let bot_cy = field_chroma_dy(mvs.bottom.y);

    for (plane, reference) in [(&mut cb, cb_ref), (&mut cr, cr_ref)] {
        mc(
            plane,
            MACROBLOCK_CHROMA_SIDE,
            reference,
            cx,
            cy,
            MACROBLOCK_CHROMA_SIDE,
            MACROBLOCK_CHROMA_SIDE,
            top_cx,
            top_cy,
            rounding_type,
            0,
            top_ref_y0,
            2,
        );
        mc(
            plane,
            MACROBLOCK_CHROMA_SIDE,
            reference,
            cx,
            cy,
            MACROBLOCK_CHROMA_SIDE,
            MACROBLOCK_CHROMA_SIDE,
            bot_cx,
            bot_cy,
            rounding_type,
            1,
            bot_ref_y0,
            2,
        );
    }

    let mut out = InterPredictionMacroblock::zero();
    for row in 0..MACROBLOCK_LUMA_SIDE {
        for col in 0..MACROBLOCK_LUMA_SIDE {
            out.luma[row][col] = luma[row * MACROBLOCK_LUMA_SIDE + col].working();
        }
    }
    for row in 0..MACROBLOCK_CHROMA_SIDE {
        for col in 0..MACROBLOCK_CHROMA_SIDE {
            out.cb[row][col] = cb[row * MACROBLOCK_CHROMA_SIDE + col].working();
            out.cr[row][col] = cr[row * MACROBLOCK_CHROMA_SIDE + col].working();
        }
    }
    out
}

/// The §7.7.2.1 chrominance **vertical** component for the field-mode
/// [`mc`] calls, from the luma field MV's vertical component (frame
/// half-pel units, always even).
///
/// The field-mode `mc` encodes the vertical sub-position with **bit 1**
/// as the same-field half-sample flag (`dy = y_incr * (dy_halfpel >>
/// y_incr)`, `half = dy_halfpel & y_incr` with `y_incr == 2`), so the
/// 4:2:0 halving must land on that grid: `2 * Div2Round(MVy / 2)` —
/// halve to field units (exact — the component is even), then the
/// §7.7.2.1 `Div2Round` snap of any fractional chroma offset onto the
/// half-sample position, re-encoded with the half flag on bit 1.
///
/// Feeding `Div2Round(MVy)` straight into the field-mode `mc` (a
/// literal composition of the two §7.7.2.1 pseudo-code fragments)
/// silently drops bit 0, collapsing the `MVy ≡ +2 (mod 8)` cases to a
/// pure copy while their negative mirrors keep the interpolation —
/// the black-box reference decode confirms the symmetric snap.
#[inline]
pub const fn field_chroma_dy(luma_field_mvy: i32) -> i32 {
    2 * div2_round(luma_field_mvy / 2)
}

/// Half-pel-units equivalent of a quarter-pel luma field motion-vector
/// component (§7.7.2.2): the luma quarter-pel value "divided by 2 in
/// case of quarter_sample mode" before the [`div2_round`] chroma
/// scaling. `/` truncates toward 0 per §3.4, which for an even input
/// (the always-even vertical field component, §7.7.2.1) is exact.
///
/// For the horizontal component this rounds an odd quarter-pel value
/// toward zero into half-pel units; the subsequent [`div2_round`] then
/// performs the §6.1.3.4 4:2:0 chroma sub-sampling halve-with-residue.
#[inline]
pub const fn half_pel_chroma_mv_from_qpel(qpel_component: i32) -> i32 {
    qpel_component / 2
}

/// Chroma **vertical** field motion-vector derivation in
/// quarter-sample mode: `2 * Div2Round(mv_y >> 2)`, where `mv_y` is
/// the luma field MV's vertical component in quarter-pel frame
/// coordinates (always even, §7.7.2.1) and the result is the chroma
/// field MV in the same frame-half-pel representation the [`mc`]
/// chroma calls consume (4 units per field line, bit 1 = half sample).
///
/// §7.7.2.2 prints the derivation as "applying Div2Round to the
/// luminance motion vectors, divided by 2 in case of quarter_sample
/// mode", which pins neither the order of the two halvings on the
/// field grid nor the rounding direction of the quarter → half step
/// (the printed `field_motion_compensate_one_reference` chroma calls
/// are already defective in half-sample mode — see [`field_chroma_dy`]'s
/// symmetric-snap correction). Black-box pixel arbitration over
/// constructed single-macroblock field-prediction probe streams
/// (`tests/fixtures/NOTES.md`, field-qpel probe set) uniquely
/// determines the reference behaviour: the field-grid quarter-pel
/// value `mv_y / 2` is halved **toward minus infinity** (`>> 1`, i.e.
/// `mv_y >> 2` overall) and the result `Div2Round`-snapped — the
/// truncating alternative `Div2Round((mv_y / 2) / 2)` mispredicts
/// every probe with a negative odd field-grid component while this
/// form reproduces all of them bit-exactly. The horizontal component
/// keeps the truncating §7.6.5 quarter-mode derivation
/// (`Div2Round(mv_x / 2)`), likewise probe-confirmed for both signs.
#[inline]
pub const fn field_chroma_dy_qpel(luma_field_mvy_qpel: i32) -> i32 {
    2 * div2_round(luma_field_mvy_qpel >> 2)
}

/// §7.7.2.1 `field_motion_compensate_one_reference` in **quarter-sample
/// mode** (`quarter_sample == 1`).
///
/// Identical to [`field_motion_compensate_one_reference`] except the two
/// luma field blocks are interpolated with the §7.6.2.2 quarter-pel
/// cascade on the field reference grid
/// ([`interpolate_block_qpel_field_into`](crate::quarter_sample::interpolate_block_qpel_field_into)) rather than the half-sample
/// [`mc`] routine. The luma field MVs (`mvs.top` / `mvs.bottom`) are in
/// quarter-pel frame coordinates with even vertical components
/// (§7.7.2.1).
///
/// ## Luma sub-block granularity (black-box-arbitrated)
///
/// Each 16-wide field block is interpolated as **two 8×8 blocks**
/// (8 columns × 8 field lines), each with its own §7.6.2.2 /
/// Figure 7-30 `(M+1)×(N+1)` read + boundary mirroring. §7.6.2.2
/// defines the process "for each block of size MxN" without pinning
/// M×N for a field-predicted macroblock (the §7.7.2.1 pseudo code
/// compensates a field per [`mc`] call, but the quarter-sample text
/// only says the macroblock is calculated "as described in subclause
/// 7.6.2.2, accordingly"); the spec's block-level unit is the 8×8
/// block (§3). Probe-stream arbitration (constructed field-prediction
/// P-VOPs over a conformant interlaced+qpel anchor, see
/// `tests/fixtures/NOTES.md`) determines the 8×8 reading uniquely: a
/// single 16-wide interpolation mispredicts isolated samples in the
/// columns whose FIR taps span the centre seam, while the two-8×8
/// split reproduces every probe bit-exactly (the progressive 16×16
/// 1-MV macroblock keeps its single-block interpolation, pinned by
/// the bit-exact progressive qpel conformance streams).
///
/// ## Chroma
///
/// The four [`mc`] calls run in half-sample field mode; the horizontal
/// chroma MV is `Div2Round(mv_x / 2)` (truncating quarter → half, then
/// the 4:2:0 halve) and the vertical is [`field_chroma_dy_qpel`]
/// (floor-halving on the field grid — see its docs for the
/// arbitration).
///
/// `bits_per_pixel` is the VOL `bits_per_pixel` (8 for `not_8_bit ==
/// 0`); it drives the §7.6.2.2.1 FIR clip.
#[allow(clippy::too_many_arguments)]
pub fn field_motion_compensate_one_reference_qpel<S: Sample>(
    luma_ref: &ReferenceVop<'_, S>,
    cb_ref: &ReferenceVop<'_, S>,
    cr_ref: &ReferenceVop<'_, S>,
    mvs: FieldMotionVectors,
    top_field_ref: bool,
    bottom_field_ref: bool,
    x: i32,
    y: i32,
    rounding_type: u8,
    bits_per_pixel: u32,
) -> InterPredictionMacroblock {
    let top_ref_y0 = top_field_ref as i32;
    let bot_ref_y0 = bottom_field_ref as i32;

    // --- Luma: each 16-wide field block as two 8×8 §7.6.2.2 blocks
    // (per-sub-block Figure 7-30 mirroring — see the function docs for
    // the probe arbitration). The field interpolator returns the 8
    // lines of one field; the top field's lines land on even
    // destination rows, the bottom field's on odd rows.
    let half_h = MACROBLOCK_LUMA_SIDE / 2;
    let sub_w = MACROBLOCK_LUMA_SIDE / 2;
    let mut top_field = [S::ZERO; MACROBLOCK_LUMA_SIDE * (MACROBLOCK_LUMA_SIDE / 2)];
    let mut bot_field = [S::ZERO; MACROBLOCK_LUMA_SIDE * (MACROBLOCK_LUMA_SIDE / 2)];
    for (field_buf, mv, ref_y0) in [
        (&mut top_field, mvs.top, top_ref_y0),
        (&mut bot_field, mvs.bottom, bot_ref_y0),
    ] {
        for sub in 0..2 {
            let x_off = sub * sub_w;
            let mut sub_buf = [S::ZERO; (MACROBLOCK_LUMA_SIDE / 2) * (MACROBLOCK_LUMA_SIDE / 2)];
            interpolate_block_qpel_field_into_any(
                luma_ref,
                mv.x,
                mv.y,
                x + x_off as i32,
                y,
                sub_w,
                half_h,
                ref_y0,
                rounding_type,
                bits_per_pixel,
                &mut sub_buf,
            );
            for (line, sub_line) in sub_buf.chunks_exact(sub_w).enumerate() {
                let dst = line * MACROBLOCK_LUMA_SIDE + x_off;
                field_buf[dst..dst + sub_w].copy_from_slice(sub_line);
            }
        }
    }

    // --- Chroma: half-sample field mc. Horizontal Div2Round(qpel / 2)
    // (truncating), vertical `field_chroma_dy_qpel` (floor on the
    // field grid — black-box-arbitrated, see its docs). ---
    let top_cx = div2_round(half_pel_chroma_mv_from_qpel(mvs.top.x));
    let top_cy = field_chroma_dy_qpel(mvs.top.y);
    let bot_cx = div2_round(half_pel_chroma_mv_from_qpel(mvs.bottom.x));
    let bot_cy = field_chroma_dy_qpel(mvs.bottom.y);
    let cx = x / 2;
    let cy = y / 2;
    let mut cb = [S::ZERO; MACROBLOCK_CHROMA_SIDE * MACROBLOCK_CHROMA_SIDE];
    let mut cr = [S::ZERO; MACROBLOCK_CHROMA_SIDE * MACROBLOCK_CHROMA_SIDE];
    for (plane, reference) in [(&mut cb, cb_ref), (&mut cr, cr_ref)] {
        mc(
            plane,
            MACROBLOCK_CHROMA_SIDE,
            reference,
            cx,
            cy,
            MACROBLOCK_CHROMA_SIDE,
            MACROBLOCK_CHROMA_SIDE,
            top_cx,
            top_cy,
            rounding_type,
            0,
            top_ref_y0,
            2,
        );
        mc(
            plane,
            MACROBLOCK_CHROMA_SIDE,
            reference,
            cx,
            cy,
            MACROBLOCK_CHROMA_SIDE,
            MACROBLOCK_CHROMA_SIDE,
            bot_cx,
            bot_cy,
            rounding_type,
            1,
            bot_ref_y0,
            2,
        );
    }

    let mut out = InterPredictionMacroblock::zero();
    for r in 0..half_h {
        for col in 0..MACROBLOCK_LUMA_SIDE {
            // Top field's line r → destination even row 2r.
            out.luma[2 * r][col] = top_field[r * MACROBLOCK_LUMA_SIDE + col].working();
            // Bottom field's line r → destination odd row 2r + 1.
            out.luma[2 * r + 1][col] = bot_field[r * MACROBLOCK_LUMA_SIDE + col].working();
        }
    }
    for row in 0..MACROBLOCK_CHROMA_SIDE {
        for col in 0..MACROBLOCK_CHROMA_SIDE {
            out.cb[row][col] = cb[row * MACROBLOCK_CHROMA_SIDE + col].working();
            out.cr[row][col] = cr[row * MACROBLOCK_CHROMA_SIDE + col].working();
        }
    }
    out
}


