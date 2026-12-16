//! §7.7.2.2 interlaced **direct** mode motion-vector derivation for
//! B-VOPs.
//!
//! Interlaced direct mode is used when the co-located macroblock (same
//! coordinates) of the *future* reference VOP is itself field-predicted
//! (`field_prediction == 1`) — and not skipped / GMC / intra (those force
//! progressive direct mode, §7.6.9.5). Four derived field motion vectors
//! are computed from the future macroblock's two forward **field** motion
//! vectors `MV[i]` (`i == 0` top, `i == 1` bottom), a single transmitted
//! differential `MVD[0]`, and the §7.7.2.2 field-period temporal
//! references `TRB[i]` / `TRD[i]`:
//!
//! ```text
//!   for (i = 0; i < 2; i++) {
//!     mvf[i].x = (TRB[i] * MV[i].x) / TRD[i] + MVD[0].x;
//!     mvf[i].y = (TRB[i] * MV[i].y) / TRD[i] + MVD[0].y;
//!     mvb[i].x = (MVD[0].x == 0) ? (((TRB[i]-TRD[i]) * MV[i].x) / TRD[i])
//!                                : (mvf[i].x - MV[i].x);
//!     mvb[i].y = (MVD[0].y == 0) ? (((TRB[i]-TRD[i]) * MV[i].y) / TRD[i])
//!                                : (mvf[i].y - MV[i].y);
//!   }
//! ```
//!
//! `/` is integer division truncating toward zero (§3.4). `mvf[0]` /
//! `mvf[1]` are the top / bottom forward field MVs; `mvb[0]` / `mvb[1]`
//! the top / bottom backward field MVs. (Note the spec's pseudo code
//! lists the single bitstream delta as `MVD[0]` for both fields; the
//! `MVD[i]` index in the `?:` guard refers to that same `MVD[0]`.)
//! The *vertical* arithmetic runs on the field grid (the co-located
//! `MV[i].y` halved from its even frame-coordinate form, the sum
//! doubled back for the frame-coordinate `mc` call) so the §7.7.2
//! evenness invariant of field motion vectors is preserved — see
//! `derive_field` for the clause-level derivation.
//!
//! ## §7.7.2.2 field-period temporal references
//!
//! `TRB[i]` / `TRD[i]` are distances in time expressed in **field**
//! periods (Figure 7-48):
//!
//! ```text
//!   TRD[i] = 2*(T(future)//Tframe - T(past)//Tframe) + δ[i]
//!   TRB[i] = 2*(T(current)//Tframe - T(past)//Tframe) + δ[i]
//! ```
//!
//! where `T(future)` / `T(current)` / `T(past)` are the cumulative VOP
//! display times and `Tframe` is the frame period. `//` is integer
//! division. `δ[i]` (Table 7-16) is selected by the current field parity
//! (top `i==0` / bottom `i==1`), the reference field of the co-located
//! future macroblock for that field, and `top_field_first`. This module
//! takes the already-computed frame distances `trd_frame =
//! T(future)//Tframe - T(past)//Tframe` and `trb_frame =
//! T(current)//Tframe - T(past)//Tframe` (the same frame-period distances
//! the progressive §7.6.7 direct mode uses) and applies the `2*… + δ`
//! field-period conversion.
//!
//! ## Clean-room provenance
//!
//! Truth taken from `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`
//! §7.7.2.2 (interlaced direct mode pseudo code, Figure 7-48, Table
//! 7-16). No external MPEG-4 implementation consulted.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::interlaced_information::FieldReference;
use crate::motion::MotionVector;
use crate::sample::Sample;

/// One field of the §7.7.2.2 interlaced-direct derivation: the future
/// macroblock's forward field motion vector `MV[i]` and the reference
/// field that macroblock selected for this field (drives the Table 7-16
/// `δ` lookup).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColocatedFutureField {
    /// `MV[i]` — the co-located future P-VOP macroblock's forward field
    /// motion vector for this field (`i == 0` top, `i == 1` bottom).
    pub mv: MotionVector,
    /// The reference field the co-located future macroblock selected for
    /// this field (Table 7-16 row selector).
    pub reference_field: FieldReference,
}

/// The four derived field motion vectors of an interlaced-direct B-VOP
/// macroblock (§7.7.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterlacedDirectMvs {
    /// `mvf[0]` — top-field forward.
    pub forward_top: MotionVector,
    /// `mvf[1]` — bottom-field forward.
    pub forward_bottom: MotionVector,
    /// `mvb[0]` — top-field backward.
    pub backward_top: MotionVector,
    /// `mvb[1]` — bottom-field backward.
    pub backward_bottom: MotionVector,
}

/// Table 7-16 — selection of the parameter `δ`.
///
/// Indexed by the co-located future macroblock's reference fields for the
/// top (`i == 0`) and bottom (`i == 1`) field, and by `top_field_first`.
/// Returns `(δ[0], δ[1])` — the top-field and bottom-field offsets.
///
/// | top ref | bottom ref | tff==0 (δ0, δ1) | tff==1 (δ0, δ1) |
/// |---------|------------|-----------------|-----------------|
/// | Top     | Top        | (0, -1)         | (0, 1)          |
/// | Top     | Bottom     | (0, 0)          | (0, 0)          |
/// | Bottom  | Top        | (1, -1)         | (-1, 1)         |
/// | Bottom  | Bottom     | (1, 0)          | (-1, 0)         |
pub fn delta(
    top_reference_field: FieldReference,
    bottom_reference_field: FieldReference,
    top_field_first: bool,
) -> (i32, i32) {
    use FieldReference::{Bottom, Top};
    match (top_reference_field, bottom_reference_field, top_field_first) {
        (Top, Top, false) => (0, -1),
        (Top, Top, true) => (0, 1),
        (Top, Bottom, false) => (0, 0),
        (Top, Bottom, true) => (0, 0),
        (Bottom, Top, false) => (1, -1),
        (Bottom, Top, true) => (-1, 1),
        (Bottom, Bottom, false) => (1, 0),
        (Bottom, Bottom, true) => (-1, 0),
    }
}

/// Convert the §7.6.7 frame-period temporal distances into the §7.7.2.2
/// field-period `TRB[i]` / `TRD[i]` for one field:
/// `TRD = 2*trd_frame + δ`, `TRB = 2*trb_frame + δ`.
#[inline]
fn field_temporal(trb_frame: i32, trd_frame: i32, delta_i: i32) -> (i32, i32) {
    (2 * trb_frame + delta_i, 2 * trd_frame + delta_i)
}

/// Derive one field's forward / backward direct MVs from the future
/// macroblock's field MV, the transmitted delta, and that field's
/// `TRB` / `TRD`.
///
/// Returns `(mvf, mvb)` in **frame** half-sample coordinates (the form
/// [`crate::field_motion::mc`] consumes). `/` truncates toward zero
/// (§3.4, Rust `/`).
///
/// ## Vertical components run on the field grid
///
/// §7.7.2 fixes an invariant for every field motion vector: "the
/// vertical component of field motion vectors [is] always even (in
/// half- or quarter-pel frame coordinates)" — one field line spans two
/// frame lines, so a field MV's frame-coordinate vertical is always a
/// doubled field-grid value, and §7.7.2.1 recovers coded field MVs as
/// `MVy = 2 * (MVDy + Py / 2)` (the wire delta lives on the field
/// grid). The four derived vectors here are field motion vectors fed
/// straight into `field_motion_compensate_one_reference`, and `MVD[0]`
/// is the §7.7.2.2 "field direct mode" delta (decoded with
/// `f_code == 1`); were the sum `(TRB*MV)/TRD + MVD[0]` evaluated on
/// frame coordinates, an odd `MVD[0].y` would produce an odd `mvf.y`,
/// violating the invariant (and silently losing its low bit in the
/// §7.6.9.1 `mc` routine, whose field path masks `dy_halfpel` with
/// `y_incr == 2`). The §7.7.2.2 vertical arithmetic therefore runs in
/// field-grid units: the co-located `MV[i].y` (frame coordinates, even
/// by the invariant) is halved exactly, scaled and summed with
/// `MVD[0].y` on the field grid, and the result is doubled back to the
/// frame coordinates. Horizontal components have no field/frame split.
/// This reading is black-box-confirmed: a conformant reference decode
/// reconstructs a direct macroblock with `MVD[0].y == -21` at exactly
/// 21 frame lines (= 42 half-sample frame units) of vertical
/// displacement in both derived fields (see `tests/conformance.rs`).
fn derive_field(
    mv: MotionVector,
    delta_mv: MotionVector,
    trb: i32,
    trd: i32,
) -> (MotionVector, MotionVector) {
    // §7.7.2 invariant: field MVs are vertically even in frame coords.
    debug_assert!(mv.y % 2 == 0, "co-located field MV.y must be even");
    let mv_y_field = mv.y / 2;
    // mvf = TRB*MV/TRD + MVD[0]  (y on the field grid, then doubled).
    let mvf_y_field = (trb * mv_y_field) / trd + delta_mv.y;
    let mvf = MotionVector {
        x: (trb * mv.x) / trd + delta_mv.x,
        y: 2 * mvf_y_field,
    };
    // mvb component: when the delta component is 0, the scaled
    // (TRB-TRD)*MV/TRD form; otherwise mvf - MV (both identities on the
    // field grid for y; doubling distributes over the subtraction).
    let mvb = MotionVector {
        x: if delta_mv.x == 0 {
            ((trb - trd) * mv.x) / trd
        } else {
            mvf.x - mv.x
        },
        y: if delta_mv.y == 0 {
            2 * (((trb - trd) * mv_y_field) / trd)
        } else {
            2 * (mvf_y_field - mv_y_field)
        },
    };
    (mvf, mvb)
}

/// §7.7.2.2 interlaced-direct field motion-vector derivation.
///
/// * `top` / `bottom` — the co-located future macroblock's two forward
///   field MVs + their reference fields.
/// * `delta_mv` — the single transmitted differential `MVD[0]` (decoded
///   with `f_code == 1`, §7.7.2.2; shared by both fields).
/// * `trb_frame` / `trd_frame` — the §7.6.7 *frame-period* distances
///   (`T(current)//Tframe - T(past)//Tframe` and
///   `T(future)//Tframe - T(past)//Tframe`).
/// * `top_field_first` — the B-VOP's `top_field_first` flag.
///
/// Returns the four derived field MVs (`mvf[0..2]`, `mvb[0..2]`). The δ
/// lookup uses the *future macroblock's* per-field reference selections
/// (`top.reference_field`, `bottom.reference_field`).
pub fn interlaced_direct_mvs(
    top: ColocatedFutureField,
    bottom: ColocatedFutureField,
    delta_mv: MotionVector,
    trb_frame: i32,
    trd_frame: i32,
    top_field_first: bool,
) -> InterlacedDirectMvs {
    let (delta_top, delta_bottom) =
        delta(top.reference_field, bottom.reference_field, top_field_first);
    let (trb_top, trd_top) = field_temporal(trb_frame, trd_frame, delta_top);
    let (trb_bot, trd_bot) = field_temporal(trb_frame, trd_frame, delta_bottom);

    let (mvf0, mvb0) = derive_field(top.mv, delta_mv, trb_top, trd_top);
    let (mvf1, mvb1) = derive_field(bottom.mv, delta_mv, trb_bot, trd_bot);

    InterlacedDirectMvs {
        forward_top: mvf0,
        forward_bottom: mvf1,
        backward_top: mvb0,
        backward_bottom: mvb1,
    }
}

/// §7.7.2.2 interlaced-direct prediction macroblock assembly.
///
/// Runs the two §7.7.2.2 `field_motion_compensate_one_reference` calls of
/// the interlaced-direct pseudo code and averages them
/// `(fwd + bak + 1) >> 1`:
///
/// * **forward** uses `mvf[0]` (top) / `mvf[1]` (bottom) against the
///   *forward* (past) reference, with the co-located future macroblock's
///   `top` / `bottom` reference fields;
/// * **backward** uses `mvb[0]` (top) / `mvb[1]` (bottom) against the
///   *backward* (future) reference, with reference fields fixed at
///   top → Top, bottom → Bottom (the spec's `0, 1` literal).
///
/// The *printed* backward call passes `mvb[1]` in all four MV slots —
/// which contradicts the callee signature (§7.7.2 fixes slots 7–10 as
/// `top_x, top_y, bot_x, bot_y`), leaves the prose-defined `mvb[0]`
/// ("top field backward") unused, and breaks symmetry with the sibling
/// forward call (`mvf[0], mvf[0], mvf[1], mvf[1]`). The resolved reading
/// (top slot = `mvb[0]`) is confirmed against a conformant black-box
/// stream — see `tests/conformance.rs`
/// `interlaced_direct_bframes_stream_matches_reference_decode` and the
/// in-repo erratum `docs/video/mpeg4-visual/mpeg4-visual-errata.md` (E1).
///
/// `mb_x` / `mb_y` are the top-left luma pixel coordinates.
/// `sample_mode` selects the half- or quarter-sample luma field
/// interpolation: the printed pseudo code's `mc` routine is
/// half-sample, but in a `quarter_sample == 1` VOL the §7.7.2.1
/// blanket rule applies ("In quarter_sample mode the macroblock is
/// calculated as described in subclause 7.6.2.2, accordingly"), so
/// the derived quarter-pel field MVs compensate through the §7.6.2.2
/// field cascade exactly like the explicit field-prediction modes.
#[allow(clippy::too_many_arguments)]
pub fn interlaced_direct_prediction<S: Sample>(
    mvs: InterlacedDirectMvs,
    forward_top_ref: FieldReference,
    forward_bottom_ref: FieldReference,
    references: &crate::bvop_field_motion::BVopFieldReferences<'_, S>,
    mb_x: i32,
    mb_y: i32,
    rounding_type: u8,
    sample_mode: crate::bvop_field_motion::FieldSampleMode,
) -> crate::reconstruct::InterPredictionMacroblock {
    use crate::bvop_field_motion::FieldSampleMode;
    use crate::field_motion::{
        FieldMotionVectors, field_motion_compensate_one_reference,
        field_motion_compensate_one_reference_qpel,
    };
    use crate::reconstruct::{MACROBLOCK_CHROMA_SIDE, MACROBLOCK_LUMA_SIDE};

    let compensate = |luma: &crate::half_sample::ReferenceVop<'_, S>,
                      cb: &crate::half_sample::ReferenceVop<'_, S>,
                      cr: &crate::half_sample::ReferenceVop<'_, S>,
                      mvs: FieldMotionVectors,
                      top_ref: bool,
                      bottom_ref: bool| match sample_mode {
        FieldSampleMode::HalfSample => field_motion_compensate_one_reference(
            luma,
            cb,
            cr,
            mvs,
            top_ref,
            bottom_ref,
            mb_x,
            mb_y,
            rounding_type,
        ),
        FieldSampleMode::QuarterSample { bits_per_pixel } => {
            field_motion_compensate_one_reference_qpel(
                luma,
                cb,
                cr,
                mvs,
                top_ref,
                bottom_ref,
                mb_x,
                mb_y,
                rounding_type,
                bits_per_pixel,
            )
        }
    };

    let fwd = compensate(
        references.forward_luma,
        references.forward_cb,
        references.forward_cr,
        FieldMotionVectors {
            top: mvs.forward_top,
            bottom: mvs.forward_bottom,
        },
        forward_top_ref.as_bit(),
        forward_bottom_ref.as_bit(),
    );
    // §7.7.2.2 backward call, erratum-corrected (E1): mvb[0] drives the
    // top field, mvb[1] the bottom field — matching the callee signature
    // and the forward call's ordering. Reference fields are fixed at
    // (top → Top, bottom → Bottom), the pseudo code's `0, 1` literals.
    let bak = compensate(
        references.backward_luma,
        references.backward_cb,
        references.backward_cr,
        FieldMotionVectors {
            top: mvs.backward_top,
            bottom: mvs.backward_bottom,
        },
        false,
        true,
    );

    let mut out = crate::reconstruct::InterPredictionMacroblock::zero();
    for y in 0..MACROBLOCK_LUMA_SIDE {
        for x in 0..MACROBLOCK_LUMA_SIDE {
            out.luma[y][x] = (fwd.luma[y][x] + bak.luma[y][x] + 1) >> 1;
        }
    }
    for y in 0..MACROBLOCK_CHROMA_SIDE {
        for x in 0..MACROBLOCK_CHROMA_SIDE {
            out.cb[y][x] = (fwd.cb[y][x] + bak.cb[y][x] + 1) >> 1;
            out.cr[y][x] = (fwd.cr[y][x] + bak.cr[y][x] + 1) >> 1;
        }
    }
    out
}


