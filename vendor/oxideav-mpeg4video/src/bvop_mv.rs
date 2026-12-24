//! §7.6.8 frame-level B-VOP motion-vector decode driver.
//!
//! This is the B-VOP analogue of the P-VOP [`MvDriver`](crate::pvop_mv::MvDriver):
//! it walks the macroblocks of one **progressive, non-scalable** B-VOP
//! in raster order, decoding each one's §6.2.6 header + motion-vector
//! bodies, resolving the §7.6.9 prediction mode (direct / forward /
//! backward / bidirectional), reconstructing the forward / backward
//! motion vectors against the §7.6.8 running predictor bank, and emitting
//! a [`BVopMbDecode`] ready to feed the §7.6.9 →§7.3 reconstruction
//! bridge ([`predict_b_vop_macroblock`](crate::bvop_prediction::predict_b_vop_macroblock)).
//!
//! ## §7.6.8 predictor threading
//!
//! Unlike a P-VOP — whose predictor is the §7.6.5 spatial median of the
//! three neighbouring block vectors — a progressive B-VOP carries a
//! single running predictor *per direction*:
//!
//! > "the forward and backward vectors have their own vector predictors,
//! > which are reset to zero only at the beginning of each macroblock
//! > row. The vector predictors are updated in the following three
//! > cases:
//! >  * after decoding a macroblock of forward mode only the forward
//! >    predictor is set to the decoded forward vector
//! >  * after decoding a macroblock of backward mode only the backward
//! >    predictor is set to the decoded backward vector
//! >  * after decoding a macroblock of bi-directional mode both the
//! >    forward and backward predictors are updated separately with the
//! >    decoded vectors of the same type (forward/backward)."
//!
//! Direct-mode macroblocks neither read nor update these predictors:
//! their delta vector `MVD` is decoded with a predictor of zero and an
//! `f_code` of one (§7.6.8 first paragraph), and §7.6.9.5.2 then scales
//! the co-located anchor MV to produce `MVF` / `MVB`.
//!
//! ## §6.2.6 `modb` discriminator
//!
//! The §6.2.6 `modb` codeword distinguishes `"1"` (no `mb_type`, no
//! `cbpb`; the macroblock takes the default type and codes no motion
//! bodies) from `"01"` (an explicit `mb_type` follows). Both store the
//! numeric value `1` in some encodings — this driver distinguishes them
//! via the `mb_type_present` flag returned by
//! [`parse_b_vop_mb_header`], surfaced as
//! [`BVopMbHeader::mb_type_present`].
//!
//! ## §7.6.9.6 skipped-macroblock handling
//!
//! When the co-located macroblock in the most recently decoded anchor
//! (I- / P-VOP) is *skipped* (`not_coded == 1`), §7.6.9.6 forces the
//! current B-macroblock:
//!
//! * if `modb == "1"` → direct mode with a **zero** delta vector;
//! * otherwise → forward mode with the **zero** motion vector.
//!
//! The caller supplies the co-located-skipped flag to
//! [`BVopMvDriver::decode_macroblock`]; the driver applies these
//! overrides before consuming any `mb_type` / motion bits.
//!
//! ## Clean-room provenance
//!
//! Truth taken from `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`
//! §6.2.6 (`macroblock()` B-VOP branch), §7.6.8 (vector decoding
//! process of non-scalable progressive B-VOPs), §7.6.9 (motion
//! compensation), §7.6.9.5.1/.2 (direct mode), §7.6.9.6 (skipped MBs).
//! No external MPEG-4 implementation consulted.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::BitReader;
use crate::block::{InterMacroblock, MacroblockTextureContext, decode_b_vop_inter_macroblock};
use crate::bvop::{
    BMbTypeTable, BVopMbHeader, BVopMbParseError, BVopMbType, BVopMotionVectors, BVopMvBody,
    decode_b_vop_mb_motion_vectors, parse_b_vop_mb_header,
};
use crate::bvop_field_direct::{
    ColocatedFutureField, InterlacedDirectMvs, interlaced_direct_mvs, interlaced_direct_prediction,
};
use crate::bvop_field_motion::{
    BVopFieldReferences, FieldMvDeltas, FieldReferenceFlags, FieldSampleMode,
    field_backward_prediction, field_bidirectional_prediction, field_forward_prediction,
};
use crate::bvop_field_predictor::FieldPmvBank;
use crate::bvop_prediction::{BVopMvPair, BVopPredictionMode, MB_SUB_BLOCKS};
use crate::chroma_mv::{ChromaMvError, chroma_mv_from_luma_blocks};
use crate::interlaced_information::FieldReference;
use crate::motion::{
    DirectCoLocatedMv, DirectModeMv, DirectMvError, DirectMvUnits, MotionVector, MotionVectorDelta,
    direct_mode_motion_vector, reconstruct_motion_vector,
};
use crate::sample::Sample;
use crate::vol::VolHeader;
use crate::vop::VopCodingType;

/// Errors surfaced while driving one B-VOP macroblock through the
/// §7.6.8 decode pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BVopMvDriverError {
    /// A §6.2.6 header / motion-vector body failed to decode.
    Parse(BVopMbParseError),
    /// The §7.6.9.5.2 direct-mode derivation rejected its temporal
    /// references (TRB / TRD out of range).
    Direct(DirectMvError),
    /// The §7.6.5 chroma-MV reduction failed.
    Chroma(ChromaMvError),
    /// `decode_macroblock` was called with a raster position outside the
    /// driver's `mb_rows × mb_cols` grid.
    OutOfBounds {
        /// The requested macroblock row.
        mb_row: usize,
        /// The requested macroblock column.
        mb_col: usize,
    },
    /// The interlaced field-prediction path is not yet handled by this
    /// frame driver. Field-predicted B-VOP macroblocks decode their
    /// motion bodies into [`BVopMvBody::Field`] pairs; that path is
    /// threaded through [`crate::bvop_field_predictor`] in a later
    /// round, not this progressive frame walk.
    FieldPredictionUnsupported,
    /// The §6.2.6 / §7.4 texture (residual) decode for this macroblock
    /// failed (e.g. a malformed Tcoef EVENT).
    Texture(crate::block::BlockAssemblyError),
}

impl core::fmt::Display for BVopMvDriverError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BVopMvDriverError::Parse(e) => write!(f, "b-vop macroblock decode failed: {e}"),
            BVopMvDriverError::Direct(e) => {
                write!(f, "b-vop direct-mode mv derivation failed: {e}")
            }
            BVopMvDriverError::Chroma(e) => {
                write!(f, "b-vop chroma-mv reduction failed: {e}")
            }
            BVopMvDriverError::OutOfBounds { mb_row, mb_col } => write!(
                f,
                "b-vop macroblock ({mb_row}, {mb_col}) is outside the VOP grid"
            ),
            BVopMvDriverError::FieldPredictionUnsupported => write!(
                f,
                "b-vop field-prediction is not handled by the progressive frame driver"
            ),
            BVopMvDriverError::Texture(e) => {
                write!(f, "b-vop residual texture decode failed: {e}")
            }
        }
    }
}

impl From<crate::block::BlockAssemblyError> for BVopMvDriverError {
    fn from(e: crate::block::BlockAssemblyError) -> Self {
        BVopMvDriverError::Texture(e)
    }
}


impl From<BVopMbParseError> for BVopMvDriverError {
    fn from(e: BVopMbParseError) -> Self {
        BVopMvDriverError::Parse(e)
    }
}

impl From<DirectMvError> for BVopMvDriverError {
    fn from(e: DirectMvError) -> Self {
        BVopMvDriverError::Direct(e)
    }
}

impl From<ChromaMvError> for BVopMvDriverError {
    fn from(e: ChromaMvError) -> Self {
        BVopMvDriverError::Chroma(e)
    }
}

/// The fully resolved motion state of one decoded B-VOP macroblock,
/// ready as the §7.6.9 input to
/// [`predict_b_vop_macroblock`](crate::bvop_prediction::predict_b_vop_macroblock).
///
/// `prediction_mode` selects which §7.6.9 sub-clause the prediction
/// generator runs; `mvs` carries the four per-sub-block `(MVF, MVB)`
/// pairs (only `mvs[0]` is read for the non-direct modes — the spec
/// replicates the single MB vector across all four sub-blocks);
/// `forward_chroma_mv` / `backward_chroma_mv` are the §7.6.5-reduced
/// chroma vectors the generator consumes directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopMbDecode {
    /// The decoded §6.2.6 macroblock type.
    pub mb_type: BVopMbType,
    /// The resolved §7.6.9 prediction mode.
    pub prediction_mode: BVopPredictionMode,
    /// `cbpb` (coded-block pattern for B-VOP) — `None` when `modb`
    /// carried no `cbpb` field (no residual is coded; the MB is a pure
    /// motion-compensated copy / average).
    pub cbpb: Option<u8>,
    /// `dbquant` delta applied to the running quantiser (§6.3.6), if
    /// present.
    pub dbquant_delta: Option<i8>,
    /// The four per-sub-block `(MVF, MVB)` pairs.
    pub mvs: [BVopMvPair; MB_SUB_BLOCKS],
    /// The §7.6.5-reduced forward chroma motion vector (half-sample
    /// units).
    pub forward_chroma_mv: MotionVector,
    /// The §7.6.5-reduced backward chroma motion vector (half-sample
    /// units).
    pub backward_chroma_mv: MotionVector,
}

/// The six §7.6.9.5.1-padded anchor reference planes (forward + backward
/// luma / Cb / Cr) a B-VOP macroblock reconstruction reads from.
///
/// Grouped into one struct so the [`BVopMbDecode::reconstruct`] bridge
/// avoids a 16-argument signature. `forward_*` are the previous anchor
/// VOP's planes, `backward_*` the temporally next anchor's.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopAnchorPlanes<'a, S: Sample = u8> {
    /// Forward (previous anchor) luma plane.
    pub forward_luma: &'a crate::half_sample::ReferenceVop<'a, S>,
    /// Backward (next anchor) luma plane.
    pub backward_luma: &'a crate::half_sample::ReferenceVop<'a, S>,
    /// Forward Cb plane.
    pub forward_cb: &'a crate::half_sample::ReferenceVop<'a, S>,
    /// Backward Cb plane.
    pub backward_cb: &'a crate::half_sample::ReferenceVop<'a, S>,
    /// Forward Cr plane.
    pub forward_cr: &'a crate::half_sample::ReferenceVop<'a, S>,
    /// Backward Cr plane.
    pub backward_cr: &'a crate::half_sample::ReferenceVop<'a, S>,
}

impl BVopMbDecode {
    /// Fully reconstruct this macroblock end-to-end: §7.6.9
    /// motion-compensated prediction (forward / backward / bidirectional
    /// / direct, dispatched on [`Self::prediction_mode`]) plus the §7.3
    /// step-2 add of the §7.4 residual and the step-3 display clip.
    ///
    /// This is the §7.6.9 → §7.3 bridge: it routes the decoded motion
    /// state ([`Self::mvs`], [`Self::forward_chroma_mv`],
    /// [`Self::backward_chroma_mv`], [`Self::prediction_mode`]) into
    /// [`reconstruct_b_vop_macroblock`](crate::bvop_prediction::reconstruct_b_vop_macroblock).
    ///
    /// * `anchors` — the six §7.6.9.5.1-padded reference planes.
    /// * `residual` — the already-decoded §7.4 inter residual macroblock
    ///   for this MB (`cbpb == None` / all-zero blocks → a zero residual,
    ///   yielding a pure motion-compensated copy / average).
    /// * `mb_origin_x` / `mb_origin_y` — top-left **luma** pixel position
    ///   in the current B-VOP (`16 * mb_col`, `16 * mb_row`).
    /// * `vop_rounding_type` — §7.6.7 half-pel rounding control.
    /// * `mode` — half-pel vs quarter-pel luma interpolation.
    /// * `bits_per_pixel` — §6.3.3 sample depth for the §7.3 step-3 clip.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct<S: Sample>(
        &self,
        anchors: &BVopAnchorPlanes<'_, S>,
        residual: &crate::block::InterMacroblock,
        mb_origin_x: i32,
        mb_origin_y: i32,
        vop_rounding_type: u8,
        mode: crate::bvop_prediction::BVopSampleMode,
        bits_per_pixel: u32,
    ) -> crate::reconstruct::ReconstructedMacroblock {
        crate::bvop_prediction::reconstruct_b_vop_macroblock(
            anchors.forward_luma,
            anchors.backward_luma,
            anchors.forward_cb,
            anchors.backward_cb,
            anchors.forward_cr,
            anchors.backward_cr,
            &self.mvs,
            self.forward_chroma_mv,
            self.backward_chroma_mv,
            residual,
            mb_origin_x,
            mb_origin_y,
            vop_rounding_type,
            mode,
            self.prediction_mode,
            bits_per_pixel,
        )
    }
}

impl BVopMbDecode {
    /// The sub-pel grid [`Self::mvs`] is expressed on, given the VOL's
    /// `sample_mode`.
    ///
    /// In a `quarter_sample == 1` VOL the §7.6.9.5.2 direct derivation
    /// runs on the quarter-pel grid (both the co-located MV and
    /// `MVD[0]` are quarter-pel — see [`BVopMvDriver::direct_mvs`]),
    /// §7.6.2 restricts the §7.6.2.1 bilinear process to
    /// `quarter_sample == 0`, and the §7.6.9.5.3 NOTE confirms the
    /// direct-mode 8×8 compensation runs through the §7.6.2.2
    /// block-boundary mirroring. Every macroblock — direct included —
    /// therefore follows the VOL's sample mode.
    pub fn luma_sample_mode(
        &self,
        vol_mode: crate::bvop_prediction::BVopSampleMode,
    ) -> crate::bvop_prediction::BVopSampleMode {
        vol_mode
    }
}

/// The §7.6.9.5.1 / §7.6.9.6 co-located anchor state for one B-VOP
/// macroblock, supplied by the caller to
/// [`BVopMvDriver::decode_vop_motion`].
///
/// `skipped` is the §7.6.9.6 flag (the co-located macroblock in the
/// most recently decoded anchor was `not_coded`); `mv` is the
/// §7.6.9.5.1 co-located block vector (after §7.6.1.6 vector padding)
/// consulted by direct mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct CoLocatedAnchor {
    /// §7.6.9.6: whether the co-located anchor macroblock was skipped.
    pub skipped: bool,
    /// §7.6.9.5.1 / §7.6.9.5.2: the co-located anchor **block**
    /// vectors `{MV[i], i = 0..3}` in Figure 6-8 order, after the
    /// §7.6.1.6 vector padding. A 1-MV co-located macroblock
    /// replicates its single vector into all four slots
    /// ([`CoLocatedAnchor::uniform`]); a 4-MV (inter4v) macroblock
    /// supplies its four sub-block vectors, giving direct mode a
    /// distinct `(MVF[i], MVB[i])` pair per 8×8 block.
    pub mvs: [DirectCoLocatedMv; MB_SUB_BLOCKS],
}

impl CoLocatedAnchor {
    /// A co-located macroblock whose four block vectors are the same
    /// resolved vector (the 1-MV / skipped / GMC-averaged cases).
    pub fn uniform(skipped: bool, mv: DirectCoLocatedMv) -> Self {
        Self {
            skipped,
            mvs: [mv; MB_SUB_BLOCKS],
        }
    }
}

impl Default for CoLocatedAnchor {
    /// A non-skipped, transparent/absent co-located macroblock — the
    /// safe default when the caller has no anchor MV grid (direct mode
    /// then derives `MVF` / `MVB` from a zero `MV` per §7.6.9.5.1's
    /// final sentence).
    fn default() -> Self {
        Self::uniform(false, DirectCoLocatedMv::TransparentOrAbsent)
    }
}

/// Per-VOP texture parameters the residual-threaded B-VOP frame loop
/// ([`BVopMvDriver::decode_vop`]) needs in addition to the motion state.
///
/// `base_quantiser_scale` is the B-VOP's `vop_quant` (§6.3.5); the
/// driver applies each macroblock's `dbquant` delta to a running copy of
/// it (§6.3.6, Table 6-33) and clips to `[1, max_quantiser_scale]`
/// (`max_quantiser_scale == 2^quant_precision - 1`, default 31).
/// `bits_per_pixel` and `quant_type` come from the §6.3.3 / §6.3.2 VOL
/// header and map straight onto [`MacroblockTextureContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopTextureParams {
    /// §6.3.5 `vop_quant` — the B-VOP base quantiser scale.
    pub base_quantiser_scale: u32,
    /// §6.3.5 `alternate_vertical_scan_flag` from the interlaced VOP
    /// header — selects the Figure 7-4 (b) inverse scan for every
    /// block of the VOP. `false` for progressive VOLs.
    pub alternate_vertical_scan: bool,
    /// `2^quant_precision - 1` — the §6.3.3 upper clip for the running
    /// quantiser after each `dbquant` (31 for the default 5-bit
    /// precision).
    pub max_quantiser_scale: u32,
    /// §6.3.3 sample depth used by the §7.4.5 IDCT saturation.
    pub bits_per_pixel: u32,
    /// §6.3.2 `quant_type` — `true` selects §7.4.4.1 method 1 (with a
    /// quantisation matrix), `false` selects §7.4.4.2 method 2.
    pub quant_type: bool,
    /// The inverse transform for the residuals (see
    /// [`MacroblockTextureContext::transform`]).
    pub transform: crate::idct::BlockTransform,
}

/// One fully-decoded progressive B-VOP macroblock: the §7.6.8 motion
/// state plus its §7.4 inter residual, with the running quantiser scale
/// that decoded the residual.
///
/// Produced by [`BVopMvDriver::decode_vop`]; ready to feed
/// [`BVopMbDecode::reconstruct`] (the residual is in `residual`).
#[derive(Debug, Clone)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopMbTexturedDecode {
    /// The §7.6.8 motion state (type, prediction mode, MVs, chroma MVs).
    pub motion: BVopMbDecode,
    /// The §7.4 inter residual for this macroblock (wholly zero when the
    /// macroblock coded no `cbpb`).
    pub residual: InterMacroblock,
    /// The §6.3.6 running quantiser scale used to dequantise this
    /// macroblock's residual (after applying its `dbquant`).
    pub quantiser_scale: u32,
}

/// The §7.7.2.2 prediction mode of an interlaced field-predicted B-VOP
/// macroblock, carrying its already-bank-updated motion state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum BVopFieldMode {
    /// Field forward (`mb_type == "0001"`): forward top/bottom field
    /// deltas, compensated from the forward (past) anchor.
    Forward(FieldMvDeltas),
    /// Field backward (`mb_type == "001"`): backward top/bottom field
    /// deltas, compensated from the backward (future) anchor.
    Backward(FieldMvDeltas),
    /// Field bidirectional (`mb_type == "01"`): the four differentials in
    /// bitstream order `MVD[0..4]` (top-fwd, bot-fwd, top-bwd, bot-bwd),
    /// forward + backward compensated and averaged.
    Bidirectional([MotionVector; 4]),
}

/// One fully-decoded interlaced **field-predicted** B-VOP macroblock
/// (§7.7.2.2 forward / backward / bidirectional). Produced by
/// [`BVopMvDriver::decode_field_macroblock`]; reconstructed to pixels via
/// [`BVopFieldMbDecode::reconstruct`].
///
/// The motion bodies have already been added to the driver's running
/// four-PMV bank, so `mode` carries the decoded **differentials**; the
/// reconstruction re-runs the bank-equivalent field MC against the
/// supplied reference planes. (The bank state at decode time is captured
/// so reconstruction is independent of subsequent macroblocks.)
#[derive(Debug, Clone)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopFieldMbDecode {
    /// The §7.7.2.2 field prediction mode + decoded differentials.
    pub mode: BVopFieldMode,
    /// The four §6.3.6.3 `*_field_reference` flags.
    pub references: FieldReferenceFlags,
    /// `cbpb` (coded-block pattern) — `None` when no residual is coded.
    pub cbpb: Option<u8>,
    /// `dbquant` delta applied to the running quantiser (§6.3.6).
    pub dbquant_delta: Option<i8>,
    /// The four-PMV bank snapshot **before** this macroblock's update,
    /// so [`BVopFieldMbDecode::reconstruct`] reproduces the exact field
    /// MVs the driver decoded.
    pub bank_before: FieldPmvBank,
}

impl BVopFieldMbDecode {
    /// Reconstruct this field-predicted macroblock end-to-end: §7.7.2.2
    /// field motion-compensated prediction + §7.3 step-2 residual add +
    /// step-3 display clip.
    ///
    /// * `references` — the six forward/backward reference planes.
    /// * `residual` — the already-decoded §7.4 inter residual.
    /// * `mb_origin_x` / `mb_origin_y` — top-left luma pixel position.
    /// * `vop_rounding_type` — §7.6.7 half-pel rounding control.
    /// * `sample_mode` — half- vs quarter-sample luma interpolation.
    /// * `bits_per_pixel` — §6.3.3 sample depth for the §7.3 clip.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct<S: Sample>(
        &self,
        references: &BVopFieldReferences<'_, S>,
        residual: &InterMacroblock,
        mb_origin_x: i32,
        mb_origin_y: i32,
        vop_rounding_type: u8,
        sample_mode: FieldSampleMode,
        bits_per_pixel: u32,
    ) -> crate::reconstruct::ReconstructedMacroblock {
        let mut bank = self.bank_before;
        let prediction = match self.mode {
            BVopFieldMode::Forward(deltas) => field_forward_prediction(
                &mut bank,
                deltas,
                references,
                self.references,
                mb_origin_x,
                mb_origin_y,
                vop_rounding_type,
                sample_mode,
            ),
            BVopFieldMode::Backward(deltas) => field_backward_prediction(
                &mut bank,
                deltas,
                references,
                self.references,
                mb_origin_x,
                mb_origin_y,
                vop_rounding_type,
                sample_mode,
            ),
            BVopFieldMode::Bidirectional(mvd) => field_bidirectional_prediction(
                &mut bank,
                mvd,
                references,
                self.references,
                mb_origin_x,
                mb_origin_y,
                vop_rounding_type,
                sample_mode,
            ),
        };
        crate::reconstruct::reconstruct_inter_macroblock(&prediction, residual, bits_per_pixel)
    }
}

/// The §7.7.2.2 co-located **future** P-VOP macroblock's two forward
/// field motion vectors (`MV[0]` top, `MV[1]` bottom) and their per-field
/// reference selections, supplied to
/// [`BVopMvDriver::decode_interlaced_direct_macroblock`].
///
/// These come from the reference-frame chain: the macroblock at the same
/// coordinates in the temporally next (future) anchor must itself be
/// field-predicted (`field_prediction == 1`) for interlaced direct mode
/// to apply (§7.7.2.2; otherwise progressive direct mode is used). The
/// driver derives the four direct field MVs from these plus the single
/// transmitted `MVD[0]` and the frame-period `TRB` / `TRD` it already
/// owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct ColocatedFutureFieldMvs {
    /// `MV[0]` — the future macroblock's top-field forward MV + reference
    /// field.
    pub top: ColocatedFutureField,
    /// `MV[1]` — the future macroblock's bottom-field forward MV +
    /// reference field.
    pub bottom: ColocatedFutureField,
}

impl ColocatedFutureFieldMvs {
    /// Build the §7.7.2.2 co-located future field MVs from a decoded
    /// interlaced P-VOP macroblock's reconstructed forward field motion
    /// vectors ([`crate::field_motion::FieldMotionVectors`]) and that
    /// macroblock's `top_field_reference` / `bottom_field_reference`
    /// flags (§6.3.6.3).
    ///
    /// This is the reference-frame-chain bridge: when a B-VOP's co-located
    /// future P-VOP macroblock was field-predicted, its two forward field
    /// MVs (`MVx f1 / MVy f1`, `MVx f2 / MVy f2`) and the reference fields
    /// it selected drive interlaced direct mode. Feed the result straight
    /// into [`BVopMvDriver::decode_interlaced_direct_macroblock`].
    pub fn from_field_motion(
        field_mvs: crate::field_motion::FieldMotionVectors,
        top_field_reference: FieldReference,
        bottom_field_reference: FieldReference,
    ) -> Self {
        Self {
            top: ColocatedFutureField {
                mv: field_mvs.top,
                reference_field: top_field_reference,
            },
            bottom: ColocatedFutureField {
                mv: field_mvs.bottom,
                reference_field: bottom_field_reference,
            },
        }
    }
}

/// One fully-decoded interlaced **direct** B-VOP macroblock (§7.7.2.2
/// last pseudo-code block). Produced by
/// [`BVopMvDriver::decode_interlaced_direct_macroblock`]; reconstructed to
/// pixels via [`BVopInterlacedDirectMbDecode::reconstruct`].
///
/// Unlike the three non-direct field modes, interlaced direct mode does
/// not touch the §7.7.2.2 four-PMV bank — its four field MVs are derived
/// purely from the co-located future field MVs, the single `MVD[0]`, and
/// the field-period temporal references (§7.7.2.2). The derived MVs and
/// the future macroblock's forward reference fields are captured here so
/// reconstruction is self-contained.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopInterlacedDirectMbDecode {
    /// The four derived field MVs (`mvf[0..2]` forward, `mvb[0..2]`
    /// backward).
    pub mvs: InterlacedDirectMvs,
    /// The future macroblock's `colocated_future_mb_top_field_reference`
    /// (the forward MC's top reference field).
    pub forward_top_ref: FieldReference,
    /// The future macroblock's
    /// `colocated_future_mb_bottom_field_reference` (the forward MC's
    /// bottom reference field).
    pub forward_bottom_ref: FieldReference,
    /// `cbpb` (coded-block pattern) — `None` when no residual is coded.
    pub cbpb: Option<u8>,
    /// `dbquant` delta applied to the running quantiser (§6.3.6).
    pub dbquant_delta: Option<i8>,
}

impl BVopInterlacedDirectMbDecode {
    /// Reconstruct this interlaced-direct macroblock end-to-end: §7.7.2.2
    /// forward + backward field MC, the `(fwd + bak + 1) >> 1` average,
    /// the §7.3 step-2 residual add, and the step-3 display clip.
    ///
    /// * `references` — the six forward/backward reference planes.
    /// * `residual` — the already-decoded §7.4 inter residual.
    /// * `mb_origin_x` / `mb_origin_y` — top-left luma pixel position.
    /// * `field_mode` — half- vs quarter-sample luma field
    ///   interpolation (the VOL `quarter_sample` selection; unlike
    ///   *progressive* direct mode, whose vectors convert to the
    ///   half-pel grid per §7.6.9.5.2, the §7.7.2.2 interlaced-direct
    ///   vectors stay on the VOL grid and compensate accordingly).
    /// * `bits_per_pixel` — §6.3.3 sample depth for the §7.3 clip.
    ///
    /// Direct-mode B-VOP MC always uses rounding control `0`
    /// (§7.7.2.2 pseudo code's final `mc` argument).
    pub fn reconstruct<S: Sample>(
        &self,
        references: &BVopFieldReferences<'_, S>,
        residual: &InterMacroblock,
        mb_origin_x: i32,
        mb_origin_y: i32,
        field_mode: FieldSampleMode,
        bits_per_pixel: u32,
    ) -> crate::reconstruct::ReconstructedMacroblock {
        let prediction = interlaced_direct_prediction(
            self.mvs,
            self.forward_top_ref,
            self.forward_bottom_ref,
            references,
            mb_origin_x,
            mb_origin_y,
            0,
            field_mode,
        );
        crate::reconstruct::reconstruct_inter_macroblock(&prediction, residual, bits_per_pixel)
    }
}

/// The co-located anchor state a unified interlaced B-VOP macroblock
/// decode ([`BVopMvDriver::decode_interlaced_macroblock`]) needs, covering
/// all three §7.6.9 / §7.7.2.2 paths.
///
/// The macroblock's prediction mode is only known after the §6.2.6 header
/// is parsed, so the dispatcher must hold the inputs for every path it
/// might take: the §7.6.9.5.1 / §7.6.9.6 progressive co-located anchor
/// (used by a *progressive* direct MB), and — when the co-located *future*
/// macroblock was field-predicted — its forward field MVs + the B-VOP's
/// `top_field_first` (used by an *interlaced* direct MB). When
/// `future_field_mvs` is `None`, a Direct macroblock resolves to
/// progressive direct mode (§7.7.2.2: the future MB is skipped / GMC /
/// intra / frame-predicted).
#[derive(Debug, Clone, Copy)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopInterlacedAnchor {
    /// The §7.6.9.5.1 / §7.6.9.6 progressive co-located anchor (skipped
    /// flag + co-located block MV) for the progressive paths.
    pub progressive: CoLocatedAnchor,
    /// The co-located *future* macroblock's forward field MVs + reference
    /// fields, present only when that macroblock was field-predicted
    /// (enabling interlaced direct mode). `None` forces progressive direct.
    pub future_field_mvs: Option<ColocatedFutureFieldMvs>,
    /// The B-VOP's `top_field_first` flag (§6.3.5), used by the interlaced
    /// direct δ selection.
    pub top_field_first: bool,
}

/// One decoded interlaced B-VOP macroblock, tagged by which §7.6.9 /
/// §7.7.2.2 path [`BVopMvDriver::decode_interlaced_macroblock`] dispatched.
///
/// Each variant carries the same per-MB decode the dedicated entry point
/// produces, so the caller reconstructs via the matching `reconstruct`.
#[derive(Debug, Clone)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum BVopInterlacedMb {
    /// A progressive (frame-predicted, or progressive-direct) macroblock —
    /// reconstruct with [`BVopMbDecode::reconstruct`] + anchor planes.
    Progressive(BVopMbDecode),
    /// An interlaced field-predicted macroblock (forward / backward /
    /// bidirectional) — reconstruct with [`BVopFieldMbDecode::reconstruct`].
    Field(BVopFieldMbDecode),
    /// An interlaced-direct macroblock — reconstruct with
    /// [`BVopInterlacedDirectMbDecode::reconstruct`].
    InterlacedDirect(BVopInterlacedDirectMbDecode),
}

impl BVopInterlacedMb {
    /// The macroblock's `cbpb` (coded-block pattern), `None` when no
    /// residual is coded — uniform across the three path variants.
    pub fn cbpb(&self) -> Option<u8> {
        match self {
            BVopInterlacedMb::Progressive(d) => d.cbpb,
            BVopInterlacedMb::Field(d) => d.cbpb,
            BVopInterlacedMb::InterlacedDirect(d) => d.cbpb,
        }
    }

    /// The macroblock's `dbquant` delta (§6.3.6), `None` when absent —
    /// uniform across the three path variants.
    pub fn dbquant_delta(&self) -> Option<i8> {
        match self {
            BVopInterlacedMb::Progressive(d) => d.dbquant_delta,
            BVopInterlacedMb::Field(d) => d.dbquant_delta,
            BVopInterlacedMb::InterlacedDirect(d) => d.dbquant_delta,
        }
    }
}

/// One fully-decoded interlaced B-VOP macroblock: the path-tagged motion
/// state plus its §7.4 inter residual and the running quantiser scale that
/// decoded it. Produced by [`BVopMvDriver::decode_interlaced_vop`].
#[derive(Debug, Clone)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopInterlacedTexturedDecode {
    /// The path-tagged motion state.
    pub motion: BVopInterlacedMb,
    /// The §7.4 inter residual (wholly zero when no `cbpb` was coded).
    pub residual: InterMacroblock,
    /// The §6.3.6 running quantiser scale used to dequantise the residual.
    pub quantiser_scale: u32,
}

impl BVopInterlacedTexturedDecode {
    /// Reconstruct this macroblock to pixels, dispatching on its path
    /// variant: the progressive path consumes the `progressive_anchors`
    /// ([`BVopAnchorPlanes`]) + `progressive_mode` ([`BVopSampleMode`]);
    /// the field-prediction and interlaced-direct paths consume the
    /// `field_references` ([`BVopFieldReferences`]) + `field_mode`
    /// ([`FieldSampleMode`]).
    ///
    /// This closes the §7.6.9 / §7.7.2.2 → §7.3 reconstruction loop for an
    /// interlaced B-VOP: it routes to the matching per-variant
    /// `reconstruct` and adds this macroblock's residual with the §7.3
    /// display clip, so the caller never has to `match` the variant.
    ///
    /// * `mb_origin_x` / `mb_origin_y` — top-left luma pixel position.
    /// * `vop_rounding_type` — §7.6.7 half-pel rounding control (progressive
    ///   path; the field / interlaced-direct B-VOP MC always rounds with 0).
    /// * `bits_per_pixel` — §6.3.3 sample depth for the §7.3 clip.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct<S: Sample>(
        &self,
        progressive_anchors: &BVopAnchorPlanes<'_, S>,
        progressive_mode: crate::bvop_prediction::BVopSampleMode,
        field_references: &BVopFieldReferences<'_, S>,
        field_mode: FieldSampleMode,
        mb_origin_x: i32,
        mb_origin_y: i32,
        vop_rounding_type: u8,
        bits_per_pixel: u32,
    ) -> crate::reconstruct::ReconstructedMacroblock {
        match &self.motion {
            BVopInterlacedMb::Progressive(d) => d.reconstruct(
                progressive_anchors,
                &self.residual,
                mb_origin_x,
                mb_origin_y,
                vop_rounding_type,
                progressive_mode,
                bits_per_pixel,
            ),
            BVopInterlacedMb::Field(d) => d.reconstruct(
                field_references,
                &self.residual,
                mb_origin_x,
                mb_origin_y,
                vop_rounding_type,
                field_mode,
                bits_per_pixel,
            ),
            BVopInterlacedMb::InterlacedDirect(d) => d.reconstruct(
                field_references,
                &self.residual,
                mb_origin_x,
                mb_origin_y,
                field_mode,
                bits_per_pixel,
            ),
        }
    }
}

/// The §7.6.8 progressive, non-scalable B-VOP motion-vector decode
/// driver.
///
/// Owns the running §7.6.8 predictor bank and the per-VOP temporal /
/// fcode parameters. Walk one macroblock at a time via
/// [`BVopMvDriver::decode_macroblock`], calling
/// [`BVopMvDriver::start_row`] at the start of each macroblock row to
/// honour the §7.6.8 "reset to zero only at the beginning of each
/// macroblock row" rule.
#[derive(Debug, Clone)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopMvDriver {
    mb_rows: usize,
    mb_cols: usize,
    vop_fcode_forward: u8,
    vop_fcode_backward: u8,
    /// §7.6.7 temporal distance B-VOP → previous (forward) anchor.
    trb: i32,
    /// §7.6.7 temporal distance next anchor → previous anchor.
    trd: i32,
    /// §6.3.3 `quarter_sample`: the decoded forward/backward vectors
    /// are quarter-pel units, the §7.6.5 chroma reduction runs on the
    /// finer grid, and direct mode converts the co-located MV to
    /// half-pel per §7.6.9.5.2 fourth paragraph.
    quarter_sample: bool,
    /// Ecosystem-compat switch (see [`crate::compat`]): when `true`,
    /// the §7.7.2.2 interlaced-direct derivation reads the co-located
    /// future macroblock's field motion vectors as **zero** — the
    /// derived vectors reduce to `mvf[i] = mvb[i] = MVD[0]` on the
    /// field grid while the forward reference fields keep the
    /// co-located selections (the black-box-observed ecosystem
    /// behaviour). When `false` (the spec default) the derivation uses
    /// the co-located `MV[i]` term as printed.
    zero_colocated_direct: bool,
    /// §7.6.8 / §7.7.2.2 four-PMV predictor bank (Table 7-14), reset at
    /// each row start. Progressive frame modes read/write slots 0 and 2
    /// (with the pair-update of Table 7-15, which is invisible to a
    /// purely progressive VOP); interlaced field modes use all four.
    field_predictor: FieldPmvBank,
}

impl BVopMvDriver {
    /// Create a driver for a `mb_rows × mb_cols` progressive,
    /// non-scalable B-VOP.
    ///
    /// `vop_fcode_forward` / `vop_fcode_backward` come from the VOP
    /// header (§6.3.5, `1..=7`). `trb` / `trd` are the §7.6.7 temporal
    /// references used by direct mode (`trb`: this B-VOP to the previous
    /// anchor; `trd`: next anchor to previous anchor). Pass any
    /// positive `trd >= trb` when the VOP contains no direct-mode
    /// macroblocks.
    pub fn new(
        mb_rows: usize,
        mb_cols: usize,
        vop_fcode_forward: u8,
        vop_fcode_backward: u8,
        trb: i32,
        trd: i32,
    ) -> Self {
        Self {
            mb_rows,
            mb_cols,
            vop_fcode_forward,
            vop_fcode_backward,
            trb,
            trd,
            quarter_sample: false,
            zero_colocated_direct: false,
            field_predictor: FieldPmvBank::with_fcodes(vop_fcode_forward, vop_fcode_backward),
        }
    }

    /// Select the §6.3.3 `quarter_sample` mode (builder-style; the
    /// [`BVopMvDriver::new`] default is half-sample). In quarter-sample
    /// mode every decoded vector — explicit forward / backward /
    /// bidirectional MVs, the co-located MVs, and the §7.6.9.5 direct
    /// delta `MVD[0]` — is in quarter-pel units, the §7.6.9.5.2 direct
    /// derivation runs on that grid without unit conversion, and the
    /// §7.6.5 chroma reductions apply the quarter-mode per-vector
    /// `/ 2` pre-halving (see [`BVopMbDecode::luma_sample_mode`]).
    pub fn with_quarter_sample(mut self, quarter_sample: bool) -> Self {
        self.quarter_sample = quarter_sample;
        self
    }

    /// Select the ecosystem-compat §7.7.2.2 interlaced-direct
    /// derivation (builder-style; the [`BVopMvDriver::new`] default is
    /// the literal spec text). When enabled, the co-located future
    /// macroblock's field motion vectors are read as zero — the four
    /// derived field MVs reduce to `mvf[i] = mvb[i] = MVD[0]` on the
    /// field grid — while the forward reference fields still follow
    /// the co-located macroblock's per-field selections. This is the
    /// black-box-observed behaviour of widely deployed decoders; see
    /// [`crate::compat`] for the divergence write-up.
    pub fn with_zero_colocated_direct(mut self, zero_colocated_direct: bool) -> Self {
        self.zero_colocated_direct = zero_colocated_direct;
        self
    }

    /// Number of macroblock rows in the VOP.
    pub fn mb_rows(&self) -> usize {
        self.mb_rows
    }

    /// Number of macroblock columns in the VOP.
    pub fn mb_cols(&self) -> usize {
        self.mb_cols
    }

    /// §7.6.8 row-start reset: zero the forward and backward running
    /// predictors. Call once before the first macroblock of each row
    /// (and after a video-packet `resync_marker`, which §7.6.8 treats
    /// the same as a new row for predictor purposes).
    pub fn start_row(&mut self) {
        self.field_predictor.reset_row();
    }

    /// Decode one progressive B-VOP macroblock at raster position
    /// `(mb_row, mb_col)`.
    ///
    /// * `br` is positioned at the start of the macroblock's §6.2.6
    ///   `modb` field. On `Ok` it sits immediately after the last
    ///   motion-vector body consumed.
    /// * `vol` / `vop_coding_type` gate the §6.2.6 header decode (the
    ///   driver is rectangular 4:2:0 progressive only — non-rectangular
    ///   / non-4:2:0 / interlaced field-prediction return typed
    ///   errors).
    /// * `co_located_skipped` is the §7.6.9.6 flag: `true` when the
    ///   co-located macroblock in the most recently decoded anchor was
    ///   *skipped* (`not_coded`). When set, the §7.6.9.6 overrides
    ///   apply before any `mb_type` decode.
    /// * `co_located_mvs` are the §7.6.9.5.1 co-located anchor block
    ///   vectors `{MV[i]}` (after §7.6.1.6 vector padding) used by
    ///   direct mode — one per Figure 6-8 luminance sub-block;
    ///   pass [`DirectCoLocatedMv::TransparentOrAbsent`] slots for a
    ///   transparent / unavailable macroblock.
    // Args map directly to the §6.2.6 / §7.6.9 macroblock-decode inputs;
    // grouping them into a struct would obscure the call site.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_macroblock(
        &mut self,
        br: &mut BitReader<'_>,
        vol: &VolHeader,
        vop_coding_type: VopCodingType,
        mb_row: usize,
        mb_col: usize,
        co_located_skipped: bool,
        co_located_mvs: [DirectCoLocatedMv; MB_SUB_BLOCKS],
    ) -> Result<BVopMbDecode, BVopMvDriverError> {
        if mb_row >= self.mb_rows || mb_col >= self.mb_cols {
            return Err(BVopMvDriverError::OutOfBounds { mb_row, mb_col });
        }

        let header = parse_b_vop_mb_header(br, vol, vop_coding_type, BMbTypeTable::B4)?;

        // §7.6.9.6 skipped co-located macroblock override.
        if co_located_skipped {
            return self.decode_co_located_skipped(br, &header, co_located_mvs);
        }

        // Field prediction is out of scope for this progressive frame
        // driver; surface a typed error rather than silently treating
        // a field-pair as a frame vector.
        // `field_prediction` surfaces as `Some(_)` for both the
        // `field_prediction == 1` (populated forward / backward field
        // references) and the `field_prediction == 0`
        // (frame-prediction-in-interlaced, empty body) cases; only the
        // former codes field-pair motion bodies. Detect actual field
        // prediction by a populated forward / backward reference.
        let field_predicted = header.interlaced_info.as_ref().is_some_and(|info| {
            info.field_prediction
                .is_some_and(|fp| fp.forward.is_some() || fp.backward.is_some())
        });
        if field_predicted {
            return Err(BVopMvDriverError::FieldPredictionUnsupported);
        }

        match header.mb_type {
            BVopMbType::Direct => self.decode_direct(br, &header, co_located_mvs),
            BVopMbType::Forward => self.decode_forward(br, &header),
            BVopMbType::Backward => self.decode_backward(br, &header),
            BVopMbType::Interpolated => self.decode_bidirectional(br, &header),
        }
    }

    /// Decode one interlaced **field-predicted** B-VOP macroblock
    /// (§7.7.2.2 forward / backward / bidirectional) at raster position
    /// `(mb_row, mb_col)`.
    ///
    /// This is the field-prediction analogue of
    /// [`BVopMvDriver::decode_macroblock`]: where that method rejects a
    /// field-predicted macroblock with
    /// [`BVopMvDriverError::FieldPredictionUnsupported`], this method
    /// decodes the §6.2.6 field motion bodies, threads them through the
    /// §7.7.2.2 four-PMV bank (reset per row by
    /// [`BVopMvDriver::start_row`]), and returns a [`BVopFieldMbDecode`]
    /// ready for [`BVopFieldMbDecode::reconstruct`].
    ///
    /// Interlaced **direct** mode is still rejected with
    /// `FieldPredictionUnsupported` — it needs the §7.7.2.2 field-period
    /// `TRB[i]` / `TRD[i]` temporal references and the Table 7-16 `δ`
    /// parity selection, a distinct sub-subsystem. A macroblock that is
    /// *not* field-predicted (frame prediction, even in an interlaced
    /// VOL) returns `FieldPredictionUnsupported` too — drive it through
    /// [`BVopMvDriver::decode_macroblock`] instead.
    ///
    /// `br` is positioned at the start of the macroblock's §6.2.6 `modb`
    /// field. On `Ok` it sits immediately after the last motion-vector
    /// body (before the texture).
    pub fn decode_field_macroblock(
        &mut self,
        br: &mut BitReader<'_>,
        vol: &VolHeader,
        vop_coding_type: VopCodingType,
        mb_row: usize,
        mb_col: usize,
    ) -> Result<BVopFieldMbDecode, BVopMvDriverError> {
        if mb_row >= self.mb_rows || mb_col >= self.mb_cols {
            return Err(BVopMvDriverError::OutOfBounds { mb_row, mb_col });
        }

        let header = parse_b_vop_mb_header(br, vol, vop_coding_type, BMbTypeTable::B4)?;

        // The macroblock must actually be field-predicted (a populated
        // forward / backward field-reference pair). A frame-predicted MB
        // belongs on `decode_macroblock`.
        let field = header
            .interlaced_info
            .as_ref()
            .and_then(|info| info.field_prediction)
            .filter(|fp| fp.forward.is_some() || fp.backward.is_some());
        let Some(field) = field else {
            return Err(BVopMvDriverError::FieldPredictionUnsupported);
        };

        // Interlaced direct mode is out of scope (§7.7.2.2 last block).
        if header.mb_type == BVopMbType::Direct {
            return Err(BVopMvDriverError::FieldPredictionUnsupported);
        }

        self.field_from_header(br, &header, &field)
    }

    /// Decode the §6.2.6 field motion bodies of an already-parsed,
    /// confirmed-field-predicted, non-direct macroblock header, threading
    /// them through the §7.7.2.2 four-PMV bank.
    fn field_from_header(
        &mut self,
        br: &mut BitReader<'_>,
        header: &BVopMbHeader,
        field: &crate::interlaced_information::FieldPrediction,
    ) -> Result<BVopFieldMbDecode, BVopMvDriverError> {
        // Interlaced direct mode is handled separately (§7.7.2.2 last
        // block); this helper is only reached for the non-direct field
        // modes.
        if header.mb_type == BVopMbType::Direct {
            return Err(BVopMvDriverError::FieldPredictionUnsupported);
        }

        let references = field_reference_flags(field);
        let bank_before = self.field_predictor;

        let bodies = decode_b_vop_mb_motion_vectors(
            br,
            header.mb_type,
            true,
            self.vop_fcode_forward,
            self.vop_fcode_backward,
        )?;

        let mode = self.apply_field_bodies(header.mb_type, &bodies)?;

        Ok(BVopFieldMbDecode {
            mode,
            references,
            cbpb: header.cbpb,
            dbquant_delta: header.dbquant_delta,
            bank_before,
        })
    }

    /// Thread the decoded §6.2.6 field motion bodies through the
    /// §7.7.2.2 four-PMV bank, updating it in place and returning the
    /// decoded differentials packaged by mode.
    fn apply_field_bodies(
        &mut self,
        mb_type: BVopMbType,
        bodies: &BVopMotionVectors,
    ) -> Result<BVopFieldMode, BVopMvDriverError> {
        match mb_type {
            BVopMbType::Forward => {
                let deltas = field_deltas(bodies.forward)?;
                self.field_predictor
                    .field_forward(deltas.top, deltas.bottom);
                Ok(BVopFieldMode::Forward(deltas))
            }
            BVopMbType::Backward => {
                let deltas = field_deltas(bodies.backward)?;
                self.field_predictor
                    .field_backward(deltas.top, deltas.bottom);
                Ok(BVopFieldMode::Backward(deltas))
            }
            BVopMbType::Interpolated => {
                let fwd = field_deltas(bodies.forward)?;
                let bwd = field_deltas(bodies.backward)?;
                let mvd = [fwd.top, fwd.bottom, bwd.top, bwd.bottom];
                self.field_predictor.field_bidirectional(mvd);
                Ok(BVopFieldMode::Bidirectional(mvd))
            }
            BVopMbType::Direct => Err(BVopMvDriverError::FieldPredictionUnsupported),
        }
    }

    /// Decode one interlaced **direct** B-VOP macroblock (§7.7.2.2 last
    /// pseudo-code block) at raster position `(mb_row, mb_col)`.
    ///
    /// Interlaced direct mode applies when the co-located macroblock of
    /// the *future* reference VOP is itself field-predicted
    /// (`field_prediction == 1`, §7.7.2.2). The caller establishes that
    /// from the reference-frame chain and supplies the future macroblock's
    /// two forward field MVs (`future_field_mvs`) plus the B-VOP's
    /// `top_field_first` flag. The four derived field MVs are then
    /// computed from those, the single transmitted `MVD[0]`, and the
    /// driver's frame-period `TRB` / `TRD` (the same `trb` / `trd` the
    /// progressive §7.6.9.5.2 direct path uses).
    ///
    /// `br` is positioned at the start of the macroblock's §6.2.6 `modb`
    /// field. The macroblock must decode to the Direct type (a `modb`
    /// `"1"` default or an explicit Direct `mb_type`); a non-direct
    /// macroblock returns [`BVopMvDriverError::FieldPredictionUnsupported`]
    /// (drive it through [`BVopMvDriver::decode_field_macroblock`] or
    /// [`BVopMvDriver::decode_macroblock`] instead). On `Ok`, `br` sits
    /// immediately after the single `MVD[0]` body (before the texture);
    /// a `modb == "1"` direct macroblock codes no `MVD[0]` (the delta is
    /// implicitly zero) and the reader stops after `modb`.
    ///
    /// `MVD[0]` is decoded assuming `f_code == 1` regardless of the VOP
    /// header f_codes (§7.7.2.2). The four-PMV bank is **not** touched —
    /// direct mode neither reads nor updates it.
    // Args map directly to the §6.2.6 / §7.7.2.2 interlaced-direct decode
    // inputs; grouping them into a struct would obscure the call site.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_interlaced_direct_macroblock(
        &mut self,
        br: &mut BitReader<'_>,
        vol: &VolHeader,
        vop_coding_type: VopCodingType,
        mb_row: usize,
        mb_col: usize,
        future_field_mvs: ColocatedFutureFieldMvs,
        top_field_first: bool,
    ) -> Result<BVopInterlacedDirectMbDecode, BVopMvDriverError> {
        if mb_row >= self.mb_rows || mb_col >= self.mb_cols {
            return Err(BVopMvDriverError::OutOfBounds { mb_row, mb_col });
        }

        let header = parse_b_vop_mb_header(br, vol, vop_coding_type, BMbTypeTable::B4)?;
        self.interlaced_direct_from_header(br, &header, future_field_mvs, top_field_first)
    }

    /// Decode the single `MVD[0]` body of an already-parsed Direct
    /// macroblock header and derive the four §7.7.2.2 interlaced-direct
    /// field MVs.
    fn interlaced_direct_from_header(
        &mut self,
        br: &mut BitReader<'_>,
        header: &BVopMbHeader,
        future_field_mvs: ColocatedFutureFieldMvs,
        top_field_first: bool,
    ) -> Result<BVopInterlacedDirectMbDecode, BVopMvDriverError> {
        if header.mb_type != BVopMbType::Direct {
            return Err(BVopMvDriverError::FieldPredictionUnsupported);
        }

        // §6.2.6: a `modb == "1"` direct macroblock codes no `MVD[0]`
        // body (the whole subtree after `modb` is absent) → the delta is
        // implicitly zero. An explicit Direct `mb_type` (`modb == "01"`)
        // carries the single direct body, decoded with f_code 1.
        let delta = if header.mb_type_present {
            let bodies = decode_b_vop_mb_motion_vectors(
                br,
                BVopMbType::Direct,
                false,
                self.vop_fcode_forward,
                self.vop_fcode_backward,
            )?;
            bodies.direct.unwrap_or(MotionVectorDelta { dx: 0, dy: 0 })
        } else {
            MotionVectorDelta { dx: 0, dy: 0 }
        };
        let delta_mv = MotionVector {
            x: delta.dx,
            y: delta.dy,
        };

        // Ecosystem-compat (see `crate::compat`): the observed
        // reference decodes evaluate the §7.7.2.2 derivation with the
        // co-located field MVs read as zero (the derived vectors
        // reduce to `mvf[i] = mvb[i] = MVD[0]` on the field grid); the
        // reference-field selections stay co-located, so only the
        // `.mv` term is zeroed here.
        let zero = MotionVector { x: 0, y: 0 };
        let derive_from = if self.zero_colocated_direct {
            ColocatedFutureFieldMvs {
                top: ColocatedFutureField {
                    mv: zero,
                    reference_field: future_field_mvs.top.reference_field,
                },
                bottom: ColocatedFutureField {
                    mv: zero,
                    reference_field: future_field_mvs.bottom.reference_field,
                },
            }
        } else {
            future_field_mvs
        };

        let mvs = interlaced_direct_mvs(
            derive_from.top,
            derive_from.bottom,
            delta_mv,
            self.trb,
            self.trd,
            top_field_first,
        );

        Ok(BVopInterlacedDirectMbDecode {
            mvs,
            forward_top_ref: future_field_mvs.top.reference_field,
            forward_bottom_ref: future_field_mvs.bottom.reference_field,
            cbpb: header.cbpb,
            dbquant_delta: header.dbquant_delta,
        })
    }

    /// Decode one interlaced B-VOP macroblock with **automatic path
    /// dispatch**: parse the §6.2.6 header once, then route to the
    /// progressive (§7.6.9), interlaced field-prediction (§7.7.2.2
    /// forward / backward / bidirectional), or interlaced-direct
    /// (§7.7.2.2) decode based on the decoded `mb_type` +
    /// `field_prediction`.
    ///
    /// This is the unified entry the dedicated
    /// [`BVopMvDriver::decode_macroblock`] /
    /// [`BVopMvDriver::decode_field_macroblock`] /
    /// [`BVopMvDriver::decode_interlaced_direct_macroblock`] methods feed:
    /// a frame loop over an interlaced B-VOP can call this once per
    /// macroblock without peeking the header to pre-select the path.
    ///
    /// Dispatch rules:
    /// * `field_prediction == 1` (populated forward / backward field
    ///   references) + non-direct → field-predicted
    ///   ([`BVopInterlacedMb::Field`]).
    /// * Direct `mb_type` with `anchor.future_field_mvs == Some(_)` (the
    ///   co-located future macroblock was field-predicted) → interlaced
    ///   direct ([`BVopInterlacedMb::InterlacedDirect`]).
    /// * Otherwise → progressive ([`BVopInterlacedMb::Progressive`]),
    ///   including a progressive-direct MB (Direct type with no future
    ///   field MVs) and the §7.6.9.6 co-located-skipped overrides.
    ///
    /// `br` is positioned at the start of the macroblock's `modb` field;
    /// on `Ok` it sits after the last motion body (before the texture).
    /// Returns the decoded macroblock plus its §6.2.6.3 `dct_type ==
    /// 1` flag — the caller inverse-field-DCT-permutes the residual
    /// luminance it decodes next (§7.7.1 applies to B residuals too).
    pub fn decode_interlaced_macroblock(
        &mut self,
        br: &mut BitReader<'_>,
        vol: &VolHeader,
        vop_coding_type: VopCodingType,
        mb_row: usize,
        mb_col: usize,
        anchor: BVopInterlacedAnchor,
    ) -> Result<(BVopInterlacedMb, bool), BVopMvDriverError> {
        if mb_row >= self.mb_rows || mb_col >= self.mb_cols {
            return Err(BVopMvDriverError::OutOfBounds { mb_row, mb_col });
        }

        let header = parse_b_vop_mb_header(br, vol, vop_coding_type, BMbTypeTable::B4)?;
        let field_dct = header
            .interlaced_info
            .as_ref()
            .and_then(|info| info.dct_type)
            .map(|d| matches!(d, crate::interlaced_information::DctType::Field))
            .unwrap_or(false);

        // §7.6.9.6 co-located-skipped override takes precedence over every
        // path — a skipped co-located anchor forces progressive direct /
        // forward regardless of the decoded type (§7.6.9.6).
        if anchor.progressive.skipped {
            return self
                .decode_co_located_skipped(br, &header, anchor.progressive.mvs)
                .map(|d| (BVopInterlacedMb::Progressive(d), field_dct));
        }

        // Field-predicted, non-direct → field path.
        let field = header
            .interlaced_info
            .as_ref()
            .and_then(|info| info.field_prediction)
            .filter(|fp| fp.forward.is_some() || fp.backward.is_some());
        if let Some(field) = field
            && header.mb_type != BVopMbType::Direct
        {
            return self
                .field_from_header(br, &header, &field)
                .map(|d| (BVopInterlacedMb::Field(d), field_dct));
        }

        // Direct macroblock: interlaced direct when the future MB was
        // field-predicted, progressive direct otherwise (§7.7.2.2).
        if header.mb_type == BVopMbType::Direct {
            if let Some(future) = anchor.future_field_mvs {
                return self
                    .interlaced_direct_from_header(br, &header, future, anchor.top_field_first)
                    .map(|d| (BVopInterlacedMb::InterlacedDirect(d), field_dct));
            }
            return self
                .decode_direct(br, &header, anchor.progressive.mvs)
                .map(|d| (BVopInterlacedMb::Progressive(d), field_dct));
        }

        // Progressive frame-predicted forward / backward / interpolated.
        match header.mb_type {
            BVopMbType::Forward => self.decode_forward(br, &header),
            BVopMbType::Backward => self.decode_backward(br, &header),
            BVopMbType::Interpolated => self.decode_bidirectional(br, &header),
            BVopMbType::Direct => unreachable!("Direct handled above"),
        }
        .map(|d| (BVopInterlacedMb::Progressive(d), field_dct))
    }

    /// Decode an entire **interlaced** B-VOP end-to-end in raster order:
    /// the unified per-macroblock motion dispatch
    /// ([`BVopMvDriver::decode_interlaced_macroblock`]) threaded with the
    /// §6.2.6 / §7.4 residual decode + `dbquant` running-quantiser
    /// accumulation, mirroring the progressive
    /// [`BVopMvDriver::decode_vop`].
    ///
    /// For each `(mb_row, mb_col)` it calls [`BVopMvDriver::start_row`] at
    /// row starts (resetting both the progressive and the §7.7.2.2
    /// four-PMV predictors), dispatches the macroblock's motion through the
    /// unified path, applies its `dbquant` to the running quantiser scale
    /// (clipped to `[1, max_quantiser_scale]`, §6.3.6), then consumes the
    /// §7.4 inter residual gated by the macroblock's `cbpb`. Returns one
    /// [`BVopInterlacedTexturedDecode`] per macroblock (row-major), each
    /// carrying the path-tagged motion, the residual, and the quantiser
    /// scale — ready for the matching `reconstruct`.
    ///
    /// `anchor` supplies the per-MB [`BVopInterlacedAnchor`] (progressive
    /// co-located anchor + optional co-located future field MVs +
    /// `top_field_first`) exactly once per macroblock in raster order.
    /// `br` is left positioned immediately after the final macroblock's
    /// last texture block. As with the progressive loop this assumes the
    /// texture immediately follows the motion bodies of the same
    /// macroblock; a VOP carrying `resync_marker`-split texture must drive
    /// macroblocks one at a time.
    pub fn decode_interlaced_vop<F>(
        &mut self,
        br: &mut BitReader<'_>,
        vol: &VolHeader,
        vop_coding_type: VopCodingType,
        texture: BVopTextureParams,
        mut anchor: F,
    ) -> Result<Vec<BVopInterlacedTexturedDecode>, BVopMvDriverError>
    where
        F: FnMut(usize, usize) -> BVopInterlacedAnchor,
    {
        let quant_matrix = crate::block::nonintra_quant_matrix(vol);
        let mut out = Vec::with_capacity(self.mb_rows * self.mb_cols);
        let mut quantiser_scale = texture.base_quantiser_scale;
        for mb_row in 0..self.mb_rows {
            self.start_row();
            for mb_col in 0..self.mb_cols {
                let mb_anchor = anchor(mb_row, mb_col);
                let (motion, field_dct) = self.decode_interlaced_macroblock(
                    br,
                    vol,
                    vop_coding_type,
                    mb_row,
                    mb_col,
                    mb_anchor,
                )?;

                // §6.3.6: apply this macroblock's dbquant to the running
                // quantiser scale, clipped to `[1, max_quantiser_scale]`.
                if let Some(delta) = motion.dbquant_delta() {
                    let updated = quantiser_scale as i64 + delta as i64;
                    quantiser_scale = updated.clamp(1, texture.max_quantiser_scale as i64) as u32;
                }

                let ctx = MacroblockTextureContext {
                    quantiser_scale,
                    bits_per_pixel: texture.bits_per_pixel,
                    quant_type: texture.quant_type,
                    ac_pred_flag: false,
                    alternate_vertical_scan: texture.alternate_vertical_scan,
                    // B-VOP residuals are inter blocks only; the intra
                    // mismatch exemption is never consulted here.
                    intra_mismatch_exempt: false,
                    transform: texture.transform,
                };
                let mut residual =
                    decode_b_vop_inter_macroblock(br, motion.cbpb(), ctx, &quant_matrix)?;
                // §7.7.1: a dct_type == 1 residual holds field lines —
                // re-interleave before the frame-order prediction add.
                if field_dct {
                    residual.luma = crate::reconstruct::inverse_field_dct_luma(&residual.luma);
                }

                out.push(BVopInterlacedTexturedDecode {
                    motion,
                    residual,
                    quantiser_scale,
                });
            }
        }
        Ok(out)
    }

    /// Decode the motion state of an entire progressive B-VOP in raster
    /// order, returning one [`BVopMbDecode`] per macroblock (row-major,
    /// `mb_rows * mb_cols` entries).
    ///
    /// This is the frame-level §7.6.8 walk: it calls
    /// [`BVopMvDriver::start_row`] at the start of each macroblock row
    /// (honouring the "predictors reset to zero only at the beginning of
    /// each macroblock row" rule) and threads the running predictor bank
    /// across the macroblocks of each row via repeated
    /// [`BVopMvDriver::decode_macroblock`] calls.
    ///
    /// `co_located` supplies, for each `(mb_row, mb_col)`, the §7.6.9.5.1
    /// / §7.6.9.6 co-located anchor state — whether the co-located
    /// macroblock in the most recently decoded anchor was *skipped* and
    /// its (vector-padded) block MV for direct mode. The closure is
    /// called exactly once per macroblock in raster order.
    ///
    /// The bit reader is left positioned immediately after the final
    /// macroblock's last motion-vector body. This walker does **not**
    /// consume the §6.2.6 texture (residual) bodies — those are decoded
    /// separately by the caller's texture path; this driver owns only
    /// the §7.6.8 motion-vector decode and predictor threading. A VOP
    /// that interleaves texture between macroblocks must instead drive
    /// macroblocks one at a time via [`BVopMvDriver::decode_macroblock`].
    pub fn decode_vop_motion<F>(
        &mut self,
        br: &mut BitReader<'_>,
        vol: &VolHeader,
        vop_coding_type: VopCodingType,
        mut co_located: F,
    ) -> Result<Vec<BVopMbDecode>, BVopMvDriverError>
    where
        F: FnMut(usize, usize) -> CoLocatedAnchor,
    {
        let mut out = Vec::with_capacity(self.mb_rows * self.mb_cols);
        for mb_row in 0..self.mb_rows {
            self.start_row();
            for mb_col in 0..self.mb_cols {
                let anchor = co_located(mb_row, mb_col);
                let decode = self.decode_macroblock(
                    br,
                    vol,
                    vop_coding_type,
                    mb_row,
                    mb_col,
                    anchor.skipped,
                    anchor.mvs,
                )?;
                out.push(decode);
            }
        }
        Ok(out)
    }

    /// Decode an entire progressive B-VOP **end-to-end** in raster order:
    /// the §7.6.8 motion walk threaded with the §6.2.6 / §7.4 residual
    /// (texture) decode that follows each macroblock's motion bodies.
    ///
    /// This is the residual-threaded frame loop on top of
    /// [`BVopMvDriver::decode_vop_motion`]: for each `(mb_row, mb_col)`
    /// it decodes the motion state (leaving `br` at the start of the
    /// macroblock's texture), applies the macroblock's `dbquant` delta to
    /// the running quantiser scale (§6.3.6, clipped to
    /// `[1, max_quantiser_scale]`), then consumes the §7.4 inter residual
    /// gated by the macroblock's `cbpb`. `br` is left positioned
    /// immediately after the final macroblock's last texture block.
    ///
    /// The returned [`BVopMbTexturedDecode`]s (row-major,
    /// `mb_rows * mb_cols` entries) each carry the motion state, the
    /// decoded residual, and the running quantiser scale; feed each into
    /// [`BVopMbDecode::reconstruct`] with the anchor planes to produce the
    /// displayed macroblock.
    ///
    /// `co_located` supplies the §7.6.9.5.1 / §7.6.9.6 anchor state per
    /// macroblock exactly as for [`BVopMvDriver::decode_vop_motion`].
    /// This frame loop assumes the texture immediately follows the motion
    /// bodies of the *same* macroblock (the §6.2.6 macroblock-layer
    /// order); a VOP carrying video packets with `resync_marker`-split
    /// texture must drive macroblocks one at a time.
    pub fn decode_vop<F>(
        &mut self,
        br: &mut BitReader<'_>,
        vol: &VolHeader,
        vop_coding_type: VopCodingType,
        texture: BVopTextureParams,
        mut co_located: F,
    ) -> Result<Vec<BVopMbTexturedDecode>, BVopMvDriverError>
    where
        F: FnMut(usize, usize) -> CoLocatedAnchor,
    {
        let quant_matrix = crate::block::nonintra_quant_matrix(vol);
        let mut out = Vec::with_capacity(self.mb_rows * self.mb_cols);
        // §6.3.6: the running quantiser scale carries across macroblocks
        // within the VOP, modified only by each macroblock's dbquant.
        let mut quantiser_scale = texture.base_quantiser_scale;
        for mb_row in 0..self.mb_rows {
            self.start_row();
            for mb_col in 0..self.mb_cols {
                let anchor = co_located(mb_row, mb_col);
                let motion = self.decode_macroblock(
                    br,
                    vol,
                    vop_coding_type,
                    mb_row,
                    mb_col,
                    anchor.skipped,
                    anchor.mvs,
                )?;

                // §6.3.6: apply this macroblock's dbquant (Table 6-33
                // value already resolved into `dbquant_delta`) to the
                // running quantiser scale, clipped to
                // `[1, max_quantiser_scale]`. dbquant is present only when
                // cbpb != 0 and the type is non-direct, so the residual
                // it gates always uses the updated scale.
                if let Some(delta) = motion.dbquant_delta {
                    let updated = quantiser_scale as i64 + delta as i64;
                    quantiser_scale = updated.clamp(1, texture.max_quantiser_scale as i64) as u32;
                }

                let ctx = MacroblockTextureContext {
                    quantiser_scale,
                    bits_per_pixel: texture.bits_per_pixel,
                    quant_type: texture.quant_type,
                    ac_pred_flag: false,
                    alternate_vertical_scan: texture.alternate_vertical_scan,
                    // B-VOP residuals are inter blocks only; the intra
                    // mismatch exemption is never consulted here.
                    intra_mismatch_exempt: false,
                    transform: texture.transform,
                };
                let residual = decode_b_vop_inter_macroblock(br, motion.cbpb, ctx, &quant_matrix)?;

                out.push(BVopMbTexturedDecode {
                    motion,
                    residual,
                    quantiser_scale,
                });
            }
        }
        Ok(out)
    }

    /// §7.6.9.6: a skipped co-located anchor macroblock forces the
    /// current B-MB to direct (zero delta) when `modb == "1"`, else
    /// forward with the zero MV. No motion bits are present in the
    /// `modb == "1"` case (its whole subtree is absent); the explicit
    /// branch still parses the header but the spec's override replaces
    /// the decoded type's reconstruction.
    fn decode_co_located_skipped(
        &mut self,
        br: &mut BitReader<'_>,
        header: &BVopMbHeader,
        co_located_mvs: [DirectCoLocatedMv; MB_SUB_BLOCKS],
    ) -> Result<BVopMbDecode, BVopMvDriverError> {
        if !header.mb_type_present {
            // modb == "1" → direct mode with a zero delta vector. No
            // motion bodies are coded.
            let zero_delta = MotionVectorDelta { dx: 0, dy: 0 };
            let mvs = self.direct_mvs(co_located_mvs, zero_delta)?;
            let (fwd_chroma, bwd_chroma) = direct_chroma_mvs(&mvs, self.quarter_sample)?;
            return Ok(BVopMbDecode {
                mb_type: BVopMbType::Direct,
                prediction_mode: BVopPredictionMode::Direct,
                cbpb: header.cbpb,
                dbquant_delta: header.dbquant_delta,
                mvs,
                forward_chroma_mv: fwd_chroma,
                backward_chroma_mv: bwd_chroma,
            });
        }

        // modb != "1" but co-located skipped → forward mode, zero MV.
        // The §6.2.6 body for the decoded mb_type would normally code
        // motion vectors; the spec's §7.6.9.6 override supersedes the
        // reconstruction, but the bitstream still carries whatever
        // bodies the decoded mb_type implies, so consume them to keep
        // the reader aligned, then discard.
        let _ = decode_b_vop_mb_motion_vectors(
            br,
            header.mb_type,
            false,
            self.vop_fcode_forward,
            self.vop_fcode_backward,
        )?;
        let zero = MotionVector { x: 0, y: 0 };
        let mvs = [BVopMvPair {
            forward: zero,
            backward: zero,
        }; MB_SUB_BLOCKS];
        // §7.6.8 / Table 7-15: forward mode updates only the forward
        // predictor pair.
        self.field_predictor.set_frame_forward(zero);
        Ok(BVopMbDecode {
            mb_type: BVopMbType::Forward,
            prediction_mode: BVopPredictionMode::ForwardOnly,
            cbpb: header.cbpb,
            dbquant_delta: header.dbquant_delta,
            mvs,
            forward_chroma_mv: zero,
            backward_chroma_mv: zero,
        })
    }

    /// Direct mode (§7.6.9.5). The single delta vector is decoded with
    /// predictor zero and f_code one (§7.6.8); the predictor bank is not
    /// touched.
    fn decode_direct(
        &mut self,
        br: &mut BitReader<'_>,
        header: &BVopMbHeader,
        co_located_mvs: [DirectCoLocatedMv; MB_SUB_BLOCKS],
    ) -> Result<BVopMbDecode, BVopMvDriverError> {
        // §6.2.6: when `modb == "1"` (no explicit `mb_type`), the whole
        // subtree after `modb` is absent — there is no `motion_vector`
        // body. The direct delta vector is then implicitly zero. Only a
        // `modb == "01"` macroblock that *decoded* the Direct type
        // (Table B.4 row `1`) carries a direct body on the wire.
        let delta = if header.mb_type_present {
            let bodies = decode_b_vop_mb_motion_vectors(
                br,
                BVopMbType::Direct,
                false,
                self.vop_fcode_forward,
                self.vop_fcode_backward,
            )?;
            bodies.direct.unwrap_or(MotionVectorDelta { dx: 0, dy: 0 })
        } else {
            MotionVectorDelta { dx: 0, dy: 0 }
        };
        let mvs = self.direct_mvs(co_located_mvs, delta)?;
        let (fwd_chroma, bwd_chroma) = direct_chroma_mvs(&mvs, self.quarter_sample)?;
        Ok(BVopMbDecode {
            mb_type: BVopMbType::Direct,
            prediction_mode: BVopPredictionMode::Direct,
            cbpb: header.cbpb,
            dbquant_delta: header.dbquant_delta,
            mvs,
            forward_chroma_mv: fwd_chroma,
            backward_chroma_mv: bwd_chroma,
        })
    }

    /// Forward mode (§7.6.9.2). One forward MV, predicted from the
    /// running forward predictor; the predictor is then set to the
    /// decoded vector (§7.6.8 case 1).
    fn decode_forward(
        &mut self,
        br: &mut BitReader<'_>,
        header: &BVopMbHeader,
    ) -> Result<BVopMbDecode, BVopMvDriverError> {
        let bodies = decode_b_vop_mb_motion_vectors(
            br,
            BVopMbType::Forward,
            false,
            self.vop_fcode_forward,
            self.vop_fcode_backward,
        )?;
        let delta = frame_delta(bodies.forward)?;
        let pred = self
            .field_predictor
            .get(crate::bvop_field_predictor::PMV_TOP_FWD);
        let mv = reconstruct_motion_vector(delta, pred.x, pred.y, self.vop_fcode_forward)
            .map_err(BVopMbParseError::Motion)?;
        // Table 7-15: frame forward uses PMV[0], updates PMV[0] and
        // PMV[1] (both forward field slots take the frame value). In a
        // progressive B-VOP only slot 0 is ever read back, so this is
        // exactly the §7.6.8 running forward predictor; in an
        // interlaced B-VOP the shared bank is what makes frame- and
        // field-predicted macroblocks see each other's updates.
        self.field_predictor.set_frame_forward(mv);
        let mvs = replicated_pair(mv, MotionVector { x: 0, y: 0 });
        let fwd_chroma = self.chroma_from(&[mv])?;
        Ok(BVopMbDecode {
            mb_type: BVopMbType::Forward,
            prediction_mode: BVopPredictionMode::ForwardOnly,
            cbpb: header.cbpb,
            dbquant_delta: header.dbquant_delta,
            mvs,
            forward_chroma_mv: fwd_chroma,
            backward_chroma_mv: MotionVector { x: 0, y: 0 },
        })
    }

    /// Backward mode (§7.6.9.3). One backward MV, predicted from the
    /// running backward predictor; the predictor is then set to the
    /// decoded vector (§7.6.8 case 2).
    fn decode_backward(
        &mut self,
        br: &mut BitReader<'_>,
        header: &BVopMbHeader,
    ) -> Result<BVopMbDecode, BVopMvDriverError> {
        let bodies = decode_b_vop_mb_motion_vectors(
            br,
            BVopMbType::Backward,
            false,
            self.vop_fcode_forward,
            self.vop_fcode_backward,
        )?;
        let delta = frame_delta(bodies.backward)?;
        let pred = self
            .field_predictor
            .get(crate::bvop_field_predictor::PMV_TOP_BWD);
        let mv = reconstruct_motion_vector(delta, pred.x, pred.y, self.vop_fcode_backward)
            .map_err(BVopMbParseError::Motion)?;
        // Table 7-15: frame backward uses PMV[2], updates PMV[2]/PMV[3].
        self.field_predictor.set_frame_backward(mv);
        let mvs = replicated_pair(MotionVector { x: 0, y: 0 }, mv);
        let bwd_chroma = self.chroma_from(&[mv])?;
        Ok(BVopMbDecode {
            mb_type: BVopMbType::Backward,
            prediction_mode: BVopPredictionMode::BackwardOnly,
            cbpb: header.cbpb,
            dbquant_delta: header.dbquant_delta,
            mvs,
            forward_chroma_mv: MotionVector { x: 0, y: 0 },
            backward_chroma_mv: bwd_chroma,
        })
    }

    /// Bidirectional / interpolated mode (§7.6.9.4). Forward and
    /// backward MVs, each predicted from + then updating its own running
    /// predictor (§7.6.8 case 3).
    fn decode_bidirectional(
        &mut self,
        br: &mut BitReader<'_>,
        header: &BVopMbHeader,
    ) -> Result<BVopMbDecode, BVopMvDriverError> {
        let bodies = decode_b_vop_mb_motion_vectors(
            br,
            BVopMbType::Interpolated,
            false,
            self.vop_fcode_forward,
            self.vop_fcode_backward,
        )?;
        let fwd_delta = frame_delta(bodies.forward)?;
        let bwd_delta = frame_delta(bodies.backward)?;
        let fwd_pred = self
            .field_predictor
            .get(crate::bvop_field_predictor::PMV_TOP_FWD);
        let bwd_pred = self
            .field_predictor
            .get(crate::bvop_field_predictor::PMV_TOP_BWD);
        let fwd_mv =
            reconstruct_motion_vector(fwd_delta, fwd_pred.x, fwd_pred.y, self.vop_fcode_forward)
                .map_err(BVopMbParseError::Motion)?;
        let bwd_mv =
            reconstruct_motion_vector(bwd_delta, bwd_pred.x, bwd_pred.y, self.vop_fcode_backward)
                .map_err(BVopMbParseError::Motion)?;
        // Table 7-15: frame bidirectional uses PMV[0] + PMV[2], updates
        // all four slots (each direction pair takes its frame value).
        self.field_predictor.set_frame_forward(fwd_mv);
        self.field_predictor.set_frame_backward(bwd_mv);
        let mvs = replicated_pair(fwd_mv, bwd_mv);
        let fwd_chroma = self.chroma_from(&[fwd_mv])?;
        let bwd_chroma = self.chroma_from(&[bwd_mv])?;
        Ok(BVopMbDecode {
            mb_type: BVopMbType::Interpolated,
            prediction_mode: BVopPredictionMode::Bidirectional,
            cbpb: header.cbpb,
            dbquant_delta: header.dbquant_delta,
            mvs,
            forward_chroma_mv: fwd_chroma,
            backward_chroma_mv: bwd_chroma,
        })
    }

    /// §7.6.5 chroma reduction on the grid the VOL selects: half-pel
    /// (`sum / 2K` + Tables 7-10..7-13) or quarter-pel (divide by 2
    /// before summation, one table rounding on the doubled grid).
    fn chroma_from(
        &self,
        mvs: &[MotionVector],
    ) -> Result<MotionVector, crate::chroma_mv::ChromaMvError> {
        if self.quarter_sample {
            crate::chroma_mv::chroma_mv_from_luma_blocks_qpel(mvs)
        } else {
            chroma_mv_from_luma_blocks(mvs)
        }
    }

    /// §7.6.9.5.2 direct-mode `(MVF[i], MVB[i])` pairs for the four
    /// luminance sub-blocks, scaling each co-located block vector
    /// `MV[i]` by the §7.6.7 TRB / TRD distances (one shared delta
    /// vector per macroblock). A 1-MV co-located macroblock supplies
    /// four identical vectors; a 4-MV one gives each 8×8 block its own
    /// scaled pair.
    ///
    /// The derivation runs entirely on the VOL's sub-pel grid. In a
    /// `quarter_sample == 1` VOL both operands already share the
    /// quarter-pel grid: the co-located `MV[i]` is a quarter-pel
    /// vector, and `MVD[0]` — decoded with `f_code == 1` like every
    /// other vector of the VOP — is quarter-pel too, so the
    /// §7.6.9.5.2 formulas apply without any unit conversion (the
    /// fourth-paragraph Table 7-13 halving is written for the
    /// hypothetical "in case that … MVDx and MVDy … are given in half
    /// sample units" mismatch, which does not arise). The derived
    /// vectors feed the §7.6.9.5.3 8×8 compensation through the
    /// §7.6.2.2 interpolation with its block-boundary mirroring (the
    /// process §7.6.2 mandates whenever `quarter_sample == 1`; the
    /// §7.6.9.5.3 NOTE calls out the mirroring for exactly this case).
    ///
    /// Black-box-arbitrated: a quarter-sample stream whose direct
    /// macroblocks sit over four-MV co-located anchors is bit-exact
    /// under this reading (`tests/fixtures/qpel_mv4_ipb_64x64.m4v`;
    /// per-sub-block exhaustive search reproduces e.g. co-located
    /// `MV[0] = (1, 1)`, `MVD = (0, 3)`, `TRB/TRD = 1/3` →
    /// `MVF = (0, 3)`, `MVB = (0, 2)` — the unconverted quarter-grid
    /// evaluation with the componentwise `MVD == 0` backward gate),
    /// while both the Table 7-13-halved and the doubled-delta readings
    /// miss by whole quarter steps.
    fn direct_mvs(
        &self,
        co_located_mvs: [DirectCoLocatedMv; MB_SUB_BLOCKS],
        delta: MotionVectorDelta,
    ) -> Result<[BVopMvPair; MB_SUB_BLOCKS], BVopMvDriverError> {
        let zero = MotionVector { x: 0, y: 0 };
        let mut out = [BVopMvPair {
            forward: zero,
            backward: zero,
        }; MB_SUB_BLOCKS];
        for (pair, co_located) in out.iter_mut().zip(co_located_mvs) {
            let DirectModeMv { forward, backward } = direct_mode_motion_vector(
                co_located,
                delta,
                self.trb,
                self.trd,
                DirectMvUnits::Match,
            )?;
            *pair = BVopMvPair { forward, backward };
        }
        Ok(out)
    }
}

/// §7.6.9.5.3 chroma MVs for direct mode: the four luminance forward /
/// backward sub-block vectors are reduced via §7.6.5 `sum / 2K` — on
/// the half-sample grid directly, or with the quarter-sample
/// per-vector `/ 2` pre-halving when `quarter_sample == 1`.
fn direct_chroma_mvs(
    mvs: &[BVopMvPair; MB_SUB_BLOCKS],
    quarter_sample: bool,
) -> Result<(MotionVector, MotionVector), BVopMvDriverError> {
    let fwd: [MotionVector; MB_SUB_BLOCKS] = [
        mvs[0].forward,
        mvs[1].forward,
        mvs[2].forward,
        mvs[3].forward,
    ];
    let bwd: [MotionVector; MB_SUB_BLOCKS] = [
        mvs[0].backward,
        mvs[1].backward,
        mvs[2].backward,
        mvs[3].backward,
    ];
    if quarter_sample {
        Ok((
            crate::chroma_mv::chroma_mv_from_luma_blocks_qpel(&fwd)?,
            crate::chroma_mv::chroma_mv_from_luma_blocks_qpel(&bwd)?,
        ))
    } else {
        Ok((
            chroma_mv_from_luma_blocks(&fwd)?,
            chroma_mv_from_luma_blocks(&bwd)?,
        ))
    }
}

/// Map a decoded §6.2.6.3 `FieldPrediction` to the four
/// `*_field_reference` flags. An absent forward / backward pair (the
/// direction this macroblock does not predict) defaults to
/// [`FieldReference::Top`] — the corresponding direction is never
/// compensated, so the value is unused.
fn field_reference_flags(
    fp: &crate::interlaced_information::FieldPrediction,
) -> FieldReferenceFlags {
    let (forward_top, forward_bottom) = fp
        .forward
        .unwrap_or((FieldReference::Top, FieldReference::Top));
    let (backward_top, backward_bottom) = fp
        .backward
        .unwrap_or((FieldReference::Top, FieldReference::Top));
    FieldReferenceFlags {
        forward_top,
        forward_bottom,
        backward_top,
        backward_bottom,
    }
}

/// Extract the top/bottom field differentials from a §6.2.6 motion-vector
/// body, requiring a field pair (the field-prediction driver path).
fn field_deltas(body: Option<BVopMvBody>) -> Result<FieldMvDeltas, BVopMvDriverError> {
    match body {
        Some(BVopMvBody::Field(pair)) => Ok(FieldMvDeltas {
            top: MotionVector {
                x: pair.top.dx,
                y: pair.top.dy,
            },
            bottom: MotionVector {
                x: pair.bottom.dx,
                y: pair.bottom.dy,
            },
        }),
        // A frame body where a field pair was expected, or an absent
        // direction the mb_type promised — neither is reachable for a
        // correctly-decoded field-predicted macroblock, but stay robust.
        Some(BVopMvBody::Frame(_)) | None => Err(BVopMvDriverError::FieldPredictionUnsupported),
    }
}

/// Extract the frame differential from a §6.2.6 motion-vector body,
/// rejecting a field pair (which this progressive driver does not
/// handle).
fn frame_delta(body: Option<BVopMvBody>) -> Result<MotionVectorDelta, BVopMvDriverError> {
    match body {
        Some(BVopMvBody::Frame(delta)) => Ok(delta),
        Some(BVopMvBody::Field(_)) => Err(BVopMvDriverError::FieldPredictionUnsupported),
        // A direction the mb_type promised should always be present;
        // treat absence as a zero differential to stay robust.
        None => Ok(MotionVectorDelta { dx: 0, dy: 0 }),
    }
}

/// Build the four-sub-block `(MVF, MVB)` array by replicating a single
/// forward + backward MV pair across all four sub-blocks (the §7.6.9.2
/// /.3 /.4 one-MV-per-MB rule).
fn replicated_pair(forward: MotionVector, backward: MotionVector) -> [BVopMvPair; MB_SUB_BLOCKS] {
    [BVopMvPair { forward, backward }; MB_SUB_BLOCKS]
}


