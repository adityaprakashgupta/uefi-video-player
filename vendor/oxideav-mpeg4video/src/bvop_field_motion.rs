//! §7.7.2.2 field motion-compensated reconstruction for interlaced
//! B-VOPs.
//!
//! When an interlaced B-VOP macroblock is field-predicted
//! (`field_prediction == 1`, §6.2.6.3) and **not** direct mode, its
//! 16×16 luminance area is reconstructed by the §7.7.2.2
//! `field_motion_compensate_one_reference()` pseudo code — the same
//! per-reference field fetch used by interlaced P-VOPs
//! ([`crate::field_motion::field_motion_compensate_one_reference`]) —
//! once per active prediction direction, with the bidirectional case
//! averaging the forward and backward field predictions.
//!
//! ## §7.7.2.2 mode map (Table 7-15)
//!
//! | `mb_type` | Mode                | PMVs read | PMVs updated | References  |
//! |-----------|---------------------|-----------|--------------|-------------|
//! | `"0001"`  | Field forward       | 0,1       | 0,1          | forward     |
//! | `"001"`   | Field backward      | 2,3       | 2,3          | backward    |
//! | `"01"`    | Field bidirectional | 0,1,2,3   | 0,1,2,3      | both        |
//!
//! The four predictor slots (Table 7-14: top-fwd, bot-fwd, top-bwd,
//! bot-bwd) live in [`crate::bvop_field_predictor::FieldPmvBank`], which
//! reconstructs each field component per the §7.7.2.2 rule
//! `PMV[k].y = 2 * (PMV[k].y / 2 + MVD[i].y)` and writes the result back
//! into the bank for the next macroblock. This module consumes the
//! reconstructed `(top, bottom)` field-MV pairs that bank produces and
//! assembles the prediction macroblock.
//!
//! ## §7.7.2.2 field MC + bidirectional average
//!
//! Each direction calls `field_motion_compensate_one_reference` with the
//! direction's top/bottom field MVs and its top/bottom
//! `*_field_reference` flags (§6.3.6.3), producing one
//! [`InterPredictionMacroblock`]. The forward / backward case copies that
//! block straight through; the bidirectional case averages the two with
//! the §7.7.2.2 rounding
//! `pred[y][x] = (pred_fwd[y][x] + pred_bak[y][x] + 1) >> 1` across all
//! three planes.
//!
//! ## Quarter-sample mode
//!
//! When `quarter_sample == 1` the per-reference luma blocks use the
//! §7.6.2.2 quarter-pel cascade on the field reference grid
//! ([`crate::field_motion::field_motion_compensate_one_reference_qpel`]);
//! the field MVs are then in quarter-pel frame coordinates. The chroma
//! path inside that routine applies the §7.7.2.2 `Div2Round`-of-half rule
//! (the luma quarter-pel value divided by 2, then `Div2Round`).
//!
//! ## Scope
//!
//! Interlaced **direct** mode (§7.7.2.2, last pseudo-code block) is *not*
//! handled here — it needs the field-period temporal references
//! `TRB[i]` / `TRD[i]` and the Table 7-16 `δ` parity selection, a
//! distinct sub-subsystem. This module owns the three non-direct field
//! modes (forward / backward / bidirectional), whose pseudo code is fully
//! self-contained in §7.7.2.2.
//!
//! ## Clean-room provenance
//!
//! Truth taken from `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`
//! §7.7.2.2 (motion vector decoding in B-VOP) and §7.7.2.1
//! (`field_motion_compensate_one_reference` pseudo code). No external
//! MPEG-4 implementation consulted.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bvop_field_predictor::{FieldMvDirection, FieldPmvBank};
use crate::field_motion::{
    FieldMotionVectors, field_motion_compensate_one_reference,
    field_motion_compensate_one_reference_qpel,
};
use crate::half_sample::ReferenceVop;
use crate::interlaced_information::FieldReference;
use crate::motion::MotionVector;
use crate::reconstruct::{InterPredictionMacroblock, MACROBLOCK_CHROMA_SIDE, MACROBLOCK_LUMA_SIDE};
use crate::sample::Sample;

/// The four §7.7.2.2 field motion-vector differentials of one macroblock,
/// in the bitstream order `MVD[0..4]` (top-fwd, bot-fwd, top-bwd,
/// bot-bwd). A forward-only macroblock populates `MVD[0..2]`, a
/// backward-only `MVD[0..2]` (top-bwd, bot-bwd), a bidirectional all
/// four.
///
/// These are the decoded `(MVDx, MVDy)` deltas — the predictor add and
/// the §7.7.2.2 vertical doubling are performed inside
/// [`FieldPmvBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldMvDeltas {
    /// Top-field differential of the active forward / backward direction.
    pub top: MotionVector,
    /// Bottom-field differential of the active forward / backward
    /// direction.
    pub bottom: MotionVector,
}

/// The four §6.3.6.3 field-reference flags of an interlaced B-VOP
/// macroblock — which reference field (top / bottom) each output field
/// draws from, per prediction direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldReferenceFlags {
    /// `forward_top_field_reference`.
    pub forward_top: FieldReference,
    /// `forward_bottom_field_reference`.
    pub forward_bottom: FieldReference,
    /// `backward_top_field_reference`.
    pub backward_top: FieldReference,
    /// `backward_bottom_field_reference`.
    pub backward_bottom: FieldReference,
}

impl FieldReferenceFlags {
    /// All four references point at the top field (the all-`0` default).
    pub const ALL_TOP: FieldReferenceFlags = FieldReferenceFlags {
        forward_top: FieldReference::Top,
        forward_bottom: FieldReference::Top,
        backward_top: FieldReference::Top,
        backward_bottom: FieldReference::Top,
    };
}

/// The six reference planes (forward + backward luma / Cb / Cr) a
/// field-predicted B-VOP macroblock draws from.
///
/// Each plane is a progressive VOP plane in which even lines are the top
/// field and odd lines the bottom field (§7.7.2.1). `forward_*` are the
/// past anchor's planes, `backward_*` the future anchor's.
#[derive(Debug, Clone, Copy)]
pub struct BVopFieldReferences<'a, S: Sample = u8> {
    /// Forward (past) luminance reference plane.
    pub forward_luma: &'a ReferenceVop<'a, S>,
    /// Forward (past) Cb reference plane.
    pub forward_cb: &'a ReferenceVop<'a, S>,
    /// Forward (past) Cr reference plane.
    pub forward_cr: &'a ReferenceVop<'a, S>,
    /// Backward (future) luminance reference plane.
    pub backward_luma: &'a ReferenceVop<'a, S>,
    /// Backward (future) Cb reference plane.
    pub backward_cb: &'a ReferenceVop<'a, S>,
    /// Backward (future) Cr reference plane.
    pub backward_cr: &'a ReferenceVop<'a, S>,
}

/// Sample-accuracy selector for the §7.7.2.2 luma field interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldSampleMode {
    /// Half-sample luma interpolation (`quarter_sample == 0`).
    HalfSample,
    /// Quarter-sample luma interpolation (`quarter_sample == 1`).
    /// `bits_per_pixel` drives the §7.6.2.2.1 FIR clip.
    QuarterSample {
        /// VOL `bits_per_pixel` (8 for `not_8_bit == 0`).
        bits_per_pixel: u32,
    },
}

/// §7.7.2.2 average two prediction macroblocks
/// `(fwd + bak + 1) >> 1` across all three planes.
fn average_into(
    fwd: &InterPredictionMacroblock,
    bak: &InterPredictionMacroblock,
) -> InterPredictionMacroblock {
    let mut out = InterPredictionMacroblock::zero();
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

/// Compensate one prediction direction from a single reference, choosing
/// the half- or quarter-sample luma interpolator.
#[allow(clippy::too_many_arguments)]
fn compensate_one<S: Sample>(
    luma_ref: &ReferenceVop<'_, S>,
    cb_ref: &ReferenceVop<'_, S>,
    cr_ref: &ReferenceVop<'_, S>,
    mvs: FieldMotionVectors,
    top_field_ref: FieldReference,
    bottom_field_ref: FieldReference,
    x: i32,
    y: i32,
    rounding_type: u8,
    sample_mode: FieldSampleMode,
) -> InterPredictionMacroblock {
    match sample_mode {
        FieldSampleMode::HalfSample => field_motion_compensate_one_reference(
            luma_ref,
            cb_ref,
            cr_ref,
            mvs,
            top_field_ref.as_bit(),
            bottom_field_ref.as_bit(),
            x,
            y,
            rounding_type,
        ),
        FieldSampleMode::QuarterSample { bits_per_pixel } => {
            field_motion_compensate_one_reference_qpel(
                luma_ref,
                cb_ref,
                cr_ref,
                mvs,
                top_field_ref.as_bit(),
                bottom_field_ref.as_bit(),
                x,
                y,
                rounding_type,
                bits_per_pixel,
            )
        }
    }
}

/// §7.7.2.2 field **forward** mode (`mb_type == "0001"`,
/// `field_prediction == 1`).
///
/// Reconstructs the top/bottom forward field MVs through `bank`
/// (updating PMV slots 0,1) and compensates from the forward reference.
/// `deltas` carries `MVD[0]` (top) / `MVD[1]` (bottom).
#[allow(clippy::too_many_arguments)]
pub fn field_forward_prediction<S: Sample>(
    bank: &mut FieldPmvBank,
    deltas: FieldMvDeltas,
    references: &BVopFieldReferences<'_, S>,
    refs: FieldReferenceFlags,
    mb_x: i32,
    mb_y: i32,
    rounding_type: u8,
    sample_mode: FieldSampleMode,
) -> InterPredictionMacroblock {
    let FieldMvDirection { top, bottom } = bank.field_forward(deltas.top, deltas.bottom);
    compensate_one(
        references.forward_luma,
        references.forward_cb,
        references.forward_cr,
        FieldMotionVectors { top, bottom },
        refs.forward_top,
        refs.forward_bottom,
        mb_x,
        mb_y,
        rounding_type,
        sample_mode,
    )
}

/// §7.7.2.2 field **backward** mode (`mb_type == "001"`,
/// `field_prediction == 1`).
///
/// Reconstructs the top/bottom backward field MVs through `bank`
/// (updating PMV slots 2,3 — with the §7.7.2.2 bottom-x quirk that reads
/// `PMV[1]`.x) and compensates from the backward reference.
#[allow(clippy::too_many_arguments)]
pub fn field_backward_prediction<S: Sample>(
    bank: &mut FieldPmvBank,
    deltas: FieldMvDeltas,
    references: &BVopFieldReferences<'_, S>,
    refs: FieldReferenceFlags,
    mb_x: i32,
    mb_y: i32,
    rounding_type: u8,
    sample_mode: FieldSampleMode,
) -> InterPredictionMacroblock {
    let FieldMvDirection { top, bottom } = bank.field_backward(deltas.top, deltas.bottom);
    compensate_one(
        references.backward_luma,
        references.backward_cb,
        references.backward_cr,
        FieldMotionVectors { top, bottom },
        refs.backward_top,
        refs.backward_bottom,
        mb_x,
        mb_y,
        rounding_type,
        sample_mode,
    )
}

/// §7.7.2.2 field **bidirectional** mode (`mb_type == "01"`,
/// `field_prediction == 1`).
///
/// Reconstructs all four field MVs through `bank` (updating all four PMV
/// slots), compensates the forward and backward predictions
/// independently, and averages them with the §7.7.2.2 rounding
/// `(fwd + bak + 1) >> 1`. `mvd` is the four differentials in bitstream
/// order `MVD[0..4]` (top-fwd, bot-fwd, top-bwd, bot-bwd).
#[allow(clippy::too_many_arguments)]
pub fn field_bidirectional_prediction<S: Sample>(
    bank: &mut FieldPmvBank,
    mvd: [MotionVector; 4],
    references: &BVopFieldReferences<'_, S>,
    refs: FieldReferenceFlags,
    mb_x: i32,
    mb_y: i32,
    rounding_type: u8,
    sample_mode: FieldSampleMode,
) -> InterPredictionMacroblock {
    let (forward, backward) = bank.field_bidirectional(mvd);
    let fwd = compensate_one(
        references.forward_luma,
        references.forward_cb,
        references.forward_cr,
        FieldMotionVectors {
            top: forward.top,
            bottom: forward.bottom,
        },
        refs.forward_top,
        refs.forward_bottom,
        mb_x,
        mb_y,
        rounding_type,
        sample_mode,
    );
    let bak = compensate_one(
        references.backward_luma,
        references.backward_cb,
        references.backward_cr,
        FieldMotionVectors {
            top: backward.top,
            bottom: backward.bottom,
        },
        refs.backward_top,
        refs.backward_bottom,
        mb_x,
        mb_y,
        rounding_type,
        sample_mode,
    );
    average_into(&fwd, &bak)
}


