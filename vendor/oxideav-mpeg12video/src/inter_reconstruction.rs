//! §7.6 Motion-compensated macroblock reconstruction per ISO/IEC
//! 13818-2 (ITU-T H.262) / ISO/IEC 11172-2 (MPEG-1) — the picture-level
//! glue that threads the already-landed §7.6.3 reconstructed motion
//! vectors through the §7.6.5 prediction-selection table, the §7.6.4
//! pel reader against a reference frame, the §7.6.7 combine step, and
//! the §7.6.8 add-and-saturate write-out, so a **P** or **B**
//! macroblock reconstructs end-to-end to real pixels.
//!
//! ## Where this sits
//!
//! The lower-level endpoints already exist:
//!
//! * §7.6.3 — [`crate::reconstruct_slice_motion_vectors`] reconstructs
//!   `vector'[r][s][t]` for every coded macroblock of a slice (MPEG-2)
//!   and `crate::mpeg1_reconstruct` does the MPEG-1 equivalent.
//! * §7.6.5 — [`crate::select_predictions`] turns one macroblock
//!   descriptor into the ordered [`crate::PredictionOp`] list.
//! * §7.6.4 — [`crate::predict_block`] reads the half-pel prediction
//!   block from a [`crate::ReferencePlane`].
//! * §7.6.7 — [`crate::average_predictions`] / forward / backward
//!   pass-through combine the up-to-two prediction blocks.
//! * §7.6.8 — [`crate::add_prediction_and_coefficients`] adds the
//!   §A IDCT residual `f[y][x]` and saturates to `[0, 255]`.
//! * §6.1 — [`crate::frame_assembly`] places an 8×8 reconstructed
//!   block into the picture-sized [`FrameBuffer`].
//!
//! This module composes them at the **macroblock** granularity:
//! `reconstruct_inter_macroblock` forms the full per-component
//! prediction plane for one macroblock (16×16 luma + chroma sized by
//! the §6.1.1 sub-sampling), adds the per-block residual for each
//! **coded** block (§6.3.17.4 `pattern_code[]`), and writes the result
//! into the destination [`FrameBuffer`] at the macroblock's
//! `(mb_col, mb_row)` origin with the §6.1.3 frame/field DCT line
//! organisation honoured exactly as the intra path does in
//! [`crate::place_intra_block`].
//!
//! ## Scope of this initial driver
//!
//! The supported prediction modes are the **frame-picture** cases that
//! cover the overwhelming majority of real MPEG-1 / MPEG-2 P- and
//! B-pictures:
//!
//! * Frame-based forward / backward / bidirectional 16×16 prediction
//!   (Table 7-14 `Frame-based` rows) — MPEG-1 always uses this mode.
//! * The §7.6.3.5 implicit-zero-MV skipped-macroblock case (P-picture
//!   `(0,0)` forward; B-picture inherited direction with carried PMVs).
//!
//! In addition, the **frame-picture field-based** prediction (Table
//! 7-14 `Field-based` rows) is now driven by
//! `reconstruct_field_based_macroblock`: each present direction carries
//! a top-field and a bottom-field luminance vector, the top-field vector
//! predicts the macroblock's even (top-field) frame lines from the top
//! reference field and the bottom-field vector its odd (bottom-field)
//! lines from the bottom reference field (via the §7.6.4
//! [`crate::FieldReference`] field view), the two directions combine per
//! §7.6.7.2, and the result writes out through the same residual-add /
//! block placement path as the frame-based driver.
//!
//! The §7.6.4 chrominance prediction uses the §7.6.3.7 scaled vector
//! ([`crate::scale_chroma`]) over the sub-sampled chroma reference
//! plane (per-field for the field-based path). 16×8-MC and dual-prime
//! field-picture predictions are selected by
//! [`crate::select_predictions`] but their per-field reference assembly
//! is a later milestone.
//!
//! Spec citations refer to **ISO/IEC 13818-2 (H.262)** §7.6.4–§7.6.8
//! and **ISO/IEC 11172-2** §2.4.4.2–§2.4.4.3 (MPEG-1 reconstruction).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::add_coefficients::saturate;
use crate::combine_predictions::{PredictionDirection, average_predictions};
use crate::dual_prime::FieldParity;
use crate::forming_predictions::{
    BlockSize, FieldReference, ReferencePlane, predict_block, predict_field_block,
};
use crate::frame_assembly::{FrameBuffer, block_placement};
use crate::mpeg2_block_dc::ColourComponent;
use crate::pmv::scale_chroma;
use crate::sequence_extension::ChromaFormat;

/// A motion vector in half-sample units, as the §7.6.4 pel reader
/// consumes it: `(horizontal, vertical)` = `vector'[r][s][1:0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing (InterError below is the stable type)
pub struct MotionVectorPel {
    /// `vector'[r][s][0]` — horizontal half-sample component.
    pub horizontal: i32,
    /// `vector'[r][s][1]` — vertical half-sample component.
    pub vertical: i32,
}

impl MotionVectorPel {
    /// Construct a `(horizontal, vertical)` half-sample motion vector.
    pub const fn new(horizontal: i32, vertical: i32) -> Self {
        Self {
            horizontal,
            vertical,
        }
    }

    /// Bridge from an MPEG-1 (ISO/IEC 11172-2) reconstructed motion
    /// vector. The §2.4.4.2 `recon_right` / `recon_down` are already in
    /// the same half-sample luminance units the §7.6.4 pel reader
    /// consumes (after the optional `full_pel` left-shift), so the
    /// luminance vector maps straight through; the §7.6.3.7-equivalent
    /// chroma halving ([`scale_chroma`]) reproduces the MPEG-1
    /// `recon_* / 2` chrominance scaling (both are integer division
    /// toward zero) for the 4:2:0 sampling MPEG-1 always uses.
    pub fn from_mpeg1(recon: &crate::mpeg1_reconstruct::Mpeg1ReconstructedMv) -> Self {
        Self {
            horizontal: recon.recon_right,
            vertical: recon.recon_down,
        }
    }
}

/// The reference frame(s) a P/B macroblock predicts from.
///
/// * **P-pictures** read only [`Self::forward`]: the most-recently
///   decoded I- or P-picture.
/// * **B-pictures** read [`Self::forward`] (the past anchor) and
///   [`Self::backward`] (the future anchor). A forward-only or
///   backward-only B macroblock still only needs the one it names.
///
/// Both reference frames must share the destination frame's geometry
/// (`width`, `height`, `chroma_format`); the driver reads the matching
/// component plane from whichever direction a prediction op names.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct ReferenceFrames<'a> {
    /// The forward (past) reference frame. Always present for an inter
    /// macroblock that forms any forward prediction.
    pub forward: Option<&'a FrameBuffer>,
    /// The backward (future) reference frame. Present only in
    /// B-pictures forming a backward prediction.
    pub backward: Option<&'a FrameBuffer>,
}

impl<'a> ReferenceFrames<'a> {
    /// A P-picture reference set: forward only.
    pub fn forward_only(forward: &'a FrameBuffer) -> Self {
        Self {
            forward: Some(forward),
            backward: None,
        }
    }

    /// A B-picture reference set: forward (past) and backward (future).
    pub fn bidirectional(forward: &'a FrameBuffer, backward: &'a FrameBuffer) -> Self {
        Self {
            forward: Some(forward),
            backward: Some(backward),
        }
    }
}

/// Local error type for the inter-reconstruction driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InterError {
    /// A forward prediction was requested but [`ReferenceFrames::forward`]
    /// is `None`.
    MissingForwardReference,
    /// A backward prediction was requested but
    /// [`ReferenceFrames::backward`] is `None`.
    MissingBackwardReference,
    /// The reference frame's geometry (width / height / chroma format)
    /// does not match the destination frame.
    ReferenceGeometryMismatch,
    /// The prediction mode requested is not handled by this driver yet
    /// (field-based / 16×8-MC / dual-prime in field pictures). The
    /// §7.6.4 / §7.6.5 endpoints exist; the per-field reference
    /// assembly is a later milestone.
    UnsupportedPredictionMode,
    /// A residual block carried a `block_index` outside the
    /// `chroma_format`'s valid range.
    InvalidBlockIndex,
}

impl core::fmt::Display for InterError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let msg = match self {
            Self::MissingForwardReference => {
                "forward prediction requested without a forward reference"
            }
            Self::MissingBackwardReference => {
                "backward prediction requested without a backward reference"
            }
            Self::ReferenceGeometryMismatch => {
                "reference frame geometry does not match destination"
            }
            Self::UnsupportedPredictionMode => {
                "field-based / 16x8-MC / dual-prime field-picture prediction not yet driven"
            }
            Self::InvalidBlockIndex => "residual block_index out of range for chroma_format",
        };
        write!(f, "mpeg12video inter-reconstruction: {msg}")
    }
}


/// Local `Result` alias for the inter-reconstruction driver.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub type InterResult<T> = core::result::Result<T, InterError>;

/// The per-direction, per-component motion vectors for one frame-based
/// macroblock, in half-sample luminance units.
///
/// The chroma vectors are derived internally by §7.6.3.7
/// [`scale_chroma`]; the caller supplies only the reconstructed
/// **luminance** vector for each present direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct FrameMotion {
    /// Forward luminance motion vector (`s = 0`), present when the
    /// macroblock forms a forward prediction.
    pub forward: Option<MotionVectorPel>,
    /// Backward luminance motion vector (`s = 1`), present only in
    /// B-pictures forming a backward prediction.
    pub backward: Option<MotionVectorPel>,
}

impl FrameMotion {
    /// A forward-only motion (P macroblock, or forward-only B).
    pub fn forward(mv: MotionVectorPel) -> Self {
        Self {
            forward: Some(mv),
            backward: None,
        }
    }

    /// A backward-only motion (B macroblock).
    pub fn backward(mv: MotionVectorPel) -> Self {
        Self {
            forward: None,
            backward: Some(mv),
        }
    }

    /// A bidirectional motion (B macroblock with both directions).
    pub fn bidirectional(forward: MotionVectorPel, backward: MotionVectorPel) -> Self {
        Self {
            forward: Some(forward),
            backward: Some(backward),
        }
    }

    /// Bridge from MPEG-1 (ISO/IEC 11172-2) reconstructed motion
    /// vectors. `forward` is the §2.4.4.2 forward
    /// [`crate::mpeg1_reconstruct::Mpeg1ReconstructedMv`]; `backward`
    /// is the §2.4.4.3 backward variant (present only in B-pictures).
    /// Each is translated through [`MotionVectorPel::from_mpeg1`].
    pub fn from_mpeg1(
        forward: Option<&crate::mpeg1_reconstruct::Mpeg1ReconstructedMv>,
        backward: Option<&crate::mpeg1_reconstruct::Mpeg1ReconstructedMv>,
    ) -> Self {
        Self {
            forward: forward.map(MotionVectorPel::from_mpeg1),
            backward: backward.map(MotionVectorPel::from_mpeg1),
        }
    }

    /// The §7.6.7 [`PredictionDirection`] this motion set implies.
    /// Both-absent maps to [`PredictionDirection::Skipped`] (the
    /// §7.6.3.5 implicit zero-MV case; the caller is responsible for
    /// having seeded the appropriate `(0,0)` vector or inherited PMV).
    pub fn direction(self) -> PredictionDirection {
        match (self.forward.is_some(), self.backward.is_some()) {
            (true, true) => PredictionDirection::Bidirectional,
            (true, false) => PredictionDirection::Forward,
            (false, true) => PredictionDirection::Backward,
            (false, false) => PredictionDirection::Skipped,
        }
    }
}

/// Read the component plane (`Y` / `Cb` / `Cr`) of a [`FrameBuffer`]
/// as a flat `&[u8]` plus its `(width, height)`, ready to wrap in a
/// [`ReferencePlane`].
fn component_plane(frame: &FrameBuffer, component: ColourComponent) -> (&[u8], usize, usize) {
    let plane = match component {
        ColourComponent::Y => &frame.y,
        ColourComponent::Cb => &frame.cb,
        ColourComponent::Cr => &frame.cr,
    };
    (plane.samples(), plane.width(), plane.height())
}

/// Form the §7.6.4 prediction plane for one component over the whole
/// macroblock region, at the macroblock's top-left component-plane
/// origin `(base_x, base_y)`, for a single direction's motion vector.
///
/// `mv` is already in the component's own sample units — the luminance
/// vector for `Y`, the §7.6.3.7-scaled vector for `Cb` / `Cr`.
/// `(width, height)` is the macroblock's extent in that component's
/// plane (16×16 luma; 8×8 / 8×16 / 16×16 chroma per the sub-sampling).
fn predict_component(
    reference: &FrameBuffer,
    component: ColourComponent,
    base_x: i32,
    base_y: i32,
    width: usize,
    height: usize,
    mv: MotionVectorPel,
) -> Vec<u8> {
    let (data, pw, ph) = component_plane(reference, component);
    // `component_plane` always returns a `width*height`-sized buffer,
    // so the constructor never returns `None`; fall back to an
    // all-zero block defensively rather than panicking.
    let Some(plane) = ReferencePlane::new(data, pw, ph) else {
        return vec![0u8; width * height];
    };
    let size = match BlockSize::new(width, height) {
        Some(s) => s,
        None => return Vec::new(),
    };
    predict_block(plane, base_x, base_y, size, mv.horizontal, mv.vertical)
}

/// The per-component sub-sampling of one macroblock: the chroma extent
/// (in chroma samples) and the chroma motion-vector scaling for a
/// [`ChromaFormat`].
pub(crate) fn chroma_mb_extent(chroma_format: ChromaFormat) -> (usize, usize) {
    match chroma_format {
        // 4:2:0 — chroma is half width, half height: 8×8 per MB.
        ChromaFormat::Yuv420 => (8, 8),
        // 4:2:2 — half width, full height: 8×16 per MB.
        ChromaFormat::Yuv422 => (8, 16),
        // 4:4:4 — full resolution: 16×16 per MB.
        ChromaFormat::Yuv444 => (16, 16),
    }
}

/// Form the full per-component prediction plane for one frame-based
/// macroblock and combine the forward / backward directions per
/// §7.6.7.
///
/// Returns `(luma, cb, cr)` prediction buffers in row-major order:
/// `luma` is 16×16, `cb` / `cr` are sized by [`chroma_mb_extent`].
/// Each combines the present direction(s) with the §7.6.7.1 `// 2`
/// average when both are present.
///
/// # Errors
///
/// * [`InterError::MissingForwardReference`] /
///   [`InterError::MissingBackwardReference`] when a direction is
///   requested but the matching reference is absent.
/// * [`InterError::ReferenceGeometryMismatch`] when the reference
///   geometry differs from `dest`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn predict_frame_macroblock_planes(
    dest: &FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FrameMotion,
) -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let chroma_format = dest.chroma_format;
    let (cw, ch) = chroma_mb_extent(chroma_format);
    let luma_x = (mb_col * 16) as i32;
    let luma_y = (mb_row * 16) as i32;
    let chroma_x = (mb_col * cw) as i32;
    let chroma_y = (mb_row * ch) as i32;

    // Build one (luma, cb, cr) prediction set for a single direction.
    let one_direction = |reference: &FrameBuffer,
                         mv: MotionVectorPel|
     -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        if reference.width != dest.width
            || reference.height != dest.height
            || reference.chroma_format != dest.chroma_format
        {
            return Err(InterError::ReferenceGeometryMismatch);
        }
        let scaled = scale_chroma(mv.horizontal, mv.vertical, chroma_format);
        let luma = predict_component(reference, ColourComponent::Y, luma_x, luma_y, 16, 16, mv);
        let chroma_mv = MotionVectorPel::new(scaled.chroma_horiz, scaled.chroma_vert);
        let cb = predict_component(
            reference,
            ColourComponent::Cb,
            chroma_x,
            chroma_y,
            cw,
            ch,
            chroma_mv,
        );
        let cr = predict_component(
            reference,
            ColourComponent::Cr,
            chroma_x,
            chroma_y,
            cw,
            ch,
            chroma_mv,
        );
        Ok((luma, cb, cr))
    };

    let direction = motion.direction();
    match direction {
        PredictionDirection::Forward | PredictionDirection::Skipped => {
            let reference = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            // For the skipped case the caller seeds a `(0,0)` forward MV.
            let mv = motion.forward.unwrap_or_default();
            one_direction(reference, mv)
        }
        PredictionDirection::Backward => {
            let reference = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let mv = motion.backward.unwrap_or_default();
            one_direction(reference, mv)
        }
        PredictionDirection::Bidirectional => {
            let fwd_ref = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            let bwd_ref = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let fwd_mv = motion.forward.unwrap_or_default();
            let bwd_mv = motion.backward.unwrap_or_default();
            let (fy, fcb, fcr) = one_direction(fwd_ref, fwd_mv)?;
            let (by, bcb, bcr) = one_direction(bwd_ref, bwd_mv)?;
            // §7.6.7.1: per-sample `// 2` average. The lengths always
            // match (same MB geometry), so `average_predictions` never
            // returns `None`.
            let y = average_predictions(&fy, &by).unwrap_or(fy);
            let cb = average_predictions(&fcb, &bcb).unwrap_or(fcb);
            let cr = average_predictions(&fcr, &bcr).unwrap_or(fcr);
            Ok((y, cb, cr))
        }
    }
}

/// One field motion vector together with the reference field it reads.
///
/// §7.6.4: *"In the case of field-based prediction and 16x8 MC an
/// additional bit, motion_vertical_field_select, is encoded to indicate
/// which field to use. If motion_vertical_field_select is zero then the
/// prediction is taken from the top reference field. If
/// motion_vertical_field_select is one then the prediction is taken from
/// the bottom reference field."* The vector's horizontal component is in
/// half-sample luminance units; the vertical component is in
/// **field**-sample half units (the §7.6.3 reconstruction already
/// produces field vectors in those units).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct FieldVector {
    /// The luminance motion vector.
    pub vector: MotionVectorPel,
    /// The reference field the §7.6.4 reader samples
    /// (`motion_vertical_field_select`: `0` → `Top`, `1` → `Bottom`).
    pub reference_field: FieldParity,
}

impl FieldVector {
    /// Bundle a vector with its `motion_vertical_field_select`d
    /// reference field.
    pub fn new(vector: MotionVectorPel, reference_field: FieldParity) -> Self {
        Self {
            vector,
            reference_field,
        }
    }
}

/// The per-field, per-direction luminance motion vectors for one
/// **frame-picture field-based** macroblock (Table 7-14 `Field-based`
/// rows).
///
/// Each present direction carries a [`FieldVector`] predicting the
/// macroblock's top-field (even) frame lines and one predicting its
/// bottom-field (odd) frame lines — the first / second vector of the
/// §7.6.5 bitstream order. Each vector reads the reference field its
/// own §6.3.17.2 `motion_vertical_field_select` flag names (§7.6.4);
/// the destination field does **not** imply the source field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct FieldBasedMotion {
    /// Forward `(top_field_vector, bottom_field_vector)` — present when
    /// the macroblock forms a forward prediction.
    pub forward: Option<(FieldVector, FieldVector)>,
    /// Backward `(top_field_vector, bottom_field_vector)` — present only
    /// in B-pictures forming a backward prediction.
    pub backward: Option<(FieldVector, FieldVector)>,
}

impl FieldBasedMotion {
    /// A forward-only field-based motion.
    pub fn forward(top: FieldVector, bottom: FieldVector) -> Self {
        Self {
            forward: Some((top, bottom)),
            backward: None,
        }
    }

    /// A backward-only field-based motion (B macroblock).
    pub fn backward(top: FieldVector, bottom: FieldVector) -> Self {
        Self {
            forward: None,
            backward: Some((top, bottom)),
        }
    }

    /// A bidirectional field-based motion (B macroblock, both
    /// directions).
    pub fn bidirectional(
        forward_top: FieldVector,
        forward_bottom: FieldVector,
        backward_top: FieldVector,
        backward_bottom: FieldVector,
    ) -> Self {
        Self {
            forward: Some((forward_top, forward_bottom)),
            backward: Some((backward_top, backward_bottom)),
        }
    }

    /// The §7.6.7 [`PredictionDirection`] this field-based motion set
    /// implies (both-absent maps to [`PredictionDirection::Skipped`]).
    pub fn direction(self) -> PredictionDirection {
        match (self.forward.is_some(), self.backward.is_some()) {
            (true, true) => PredictionDirection::Bidirectional,
            (true, false) => PredictionDirection::Forward,
            (false, true) => PredictionDirection::Backward,
            (false, false) => PredictionDirection::Skipped,
        }
    }
}

/// Form one component's full macroblock prediction plane for a
/// **frame-picture field-based** prediction in a single direction.
///
/// The returned buffer is laid out in **frame** order (`height` rows,
/// `width` columns, row-major) so the same residual-add / block-write
/// plumbing the frame-based path uses applies unchanged: even rows are
/// filled from the top reference field using `top_mv`, odd rows from the
/// bottom reference field using `bottom_mv`. Each field block is
/// `width × (height / 2)` and is interleaved back at stride 2.
///
/// `(base_x, base_y)` is the macroblock's top-left **frame** coordinate
/// in this component's plane. The field motion vectors' vertical
/// components are in field-sample units; their horizontal components are
/// shared with the frame grid. The field block's top-left field line is
/// `base_y / 2` (top field) — i.e. the field line co-located with the
/// macroblock's first top-field frame row.
#[allow(clippy::too_many_arguments)]
fn predict_field_component_one_direction(
    reference: &FrameBuffer,
    component: ColourComponent,
    base_x: i32,
    base_y: i32,
    width: usize,
    height: usize,
    top: FieldVector,
    bottom: FieldVector,
) -> Vec<u8> {
    let (data, pw, ph) = component_plane(reference, component);
    let Some(plane) = ReferencePlane::new(data, pw, ph) else {
        return vec![0u8; width * height];
    };
    let half = height / 2;
    let Some(size) = BlockSize::new(width, half) else {
        return vec![0u8; width * height];
    };
    // The macroblock's first top-field frame row is base_y; its field
    // line index is base_y / 2 (base_y is even for a frame-picture
    // macroblock origin, which is a multiple of 16 / chroma height).
    // The co-located field line index is the same in either reference
    // field (the two fields share the field-line coordinate system).
    let field_top_line = base_y / 2;
    let mut out = vec![0u8; width * height];
    for (dest_parity, fv) in [(FieldParity::Top, top), (FieldParity::Bottom, bottom)] {
        // §7.6.4: the *source* field is the one this vector's
        // motion_vertical_field_select names — not the destination
        // field's own parity.
        let Some(field) = FieldReference::new(plane, fv.reference_field.index()) else {
            continue;
        };
        let block = predict_field_block(
            field,
            base_x,
            field_top_line,
            size,
            fv.vector.horizontal,
            fv.vector.vertical,
        );
        // Interleave the field block back into frame rows: field line r
        // of the destination parity maps to frame row 2*r + parity,
        // relative to the macroblock origin that even = top, odd =
        // bottom.
        let row_off = dest_parity.index();
        for r in 0..half {
            let frame_row = 2 * r + row_off;
            let src = &block[r * width..r * width + width];
            let dst = &mut out[frame_row * width..frame_row * width + width];
            dst.copy_from_slice(src);
        }
    }
    out
}

/// Form the full per-component prediction planes (luma, cb, cr) for one
/// **frame-picture field-based** macroblock and combine the
/// forward/backward directions per §7.6.7.2.
///
/// Returns `(luma, cb, cr)` in frame-order row-major layout (16×16
/// luma; chroma sized by [`chroma_mb_extent`]) ready for the same
/// residual-add / block-write path the frame-based driver uses. The
/// chroma field vectors are derived per direction/field by §7.6.3.7
/// [`scale_chroma`].
///
/// # Errors
///
/// Mirrors [`predict_frame_macroblock_planes`]: missing reference for a
/// requested direction, or a reference geometry mismatch.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn predict_field_based_macroblock_planes(
    dest: &FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FieldBasedMotion,
) -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let chroma_format = dest.chroma_format;
    let (cw, ch) = chroma_mb_extent(chroma_format);
    let luma_x = (mb_col * 16) as i32;
    let luma_y = (mb_row * 16) as i32;
    let chroma_x = (mb_col * cw) as i32;
    let chroma_y = (mb_row * ch) as i32;

    let one_direction = |reference: &FrameBuffer,
                         top: FieldVector,
                         bottom: FieldVector|
     -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        if reference.width != dest.width
            || reference.height != dest.height
            || reference.chroma_format != dest.chroma_format
        {
            return Err(InterError::ReferenceGeometryMismatch);
        }
        // §7.6.3.7 chroma scaling is applied to each field vector
        // independently (the horizontal halving / vertical halving of
        // the luminance field vector; the vertical component stays in
        // field-sample units of the chroma field). The chroma
        // prediction reads the same reference field the luminance
        // vector selected.
        let top_chroma = scale_chroma(top.vector.horizontal, top.vector.vertical, chroma_format);
        let bottom_chroma = scale_chroma(
            bottom.vector.horizontal,
            bottom.vector.vertical,
            chroma_format,
        );
        let top_cmv = FieldVector::new(
            MotionVectorPel::new(top_chroma.chroma_horiz, top_chroma.chroma_vert),
            top.reference_field,
        );
        let bottom_cmv = FieldVector::new(
            MotionVectorPel::new(bottom_chroma.chroma_horiz, bottom_chroma.chroma_vert),
            bottom.reference_field,
        );

        let luma = predict_field_component_one_direction(
            reference,
            ColourComponent::Y,
            luma_x,
            luma_y,
            16,
            16,
            top,
            bottom,
        );
        let cb = predict_field_component_one_direction(
            reference,
            ColourComponent::Cb,
            chroma_x,
            chroma_y,
            cw,
            ch,
            top_cmv,
            bottom_cmv,
        );
        let cr = predict_field_component_one_direction(
            reference,
            ColourComponent::Cr,
            chroma_x,
            chroma_y,
            cw,
            ch,
            top_cmv,
            bottom_cmv,
        );
        Ok((luma, cb, cr))
    };

    // Fallback pair for an absent direction: zero vectors reading each
    // destination field's own parity (same-parity `(0, 0)` prediction).
    let zero_pair = (
        FieldVector::new(MotionVectorPel::new(0, 0), FieldParity::Top),
        FieldVector::new(MotionVectorPel::new(0, 0), FieldParity::Bottom),
    );

    match motion.direction() {
        PredictionDirection::Forward | PredictionDirection::Skipped => {
            let reference = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            let (top, bottom) = motion.forward.unwrap_or(zero_pair);
            one_direction(reference, top, bottom)
        }
        PredictionDirection::Backward => {
            let reference = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let (top, bottom) = motion.backward.unwrap_or(zero_pair);
            one_direction(reference, top, bottom)
        }
        PredictionDirection::Bidirectional => {
            let fwd_ref = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            let bwd_ref = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let (ft, fb) = motion.forward.unwrap_or(zero_pair);
            let (bt, bb) = motion.backward.unwrap_or(zero_pair);
            let (fy, fcb, fcr) = one_direction(fwd_ref, ft, fb)?;
            let (by, bcb, bcr) = one_direction(bwd_ref, bt, bb)?;
            let y = average_predictions(&fy, &by).unwrap_or(fy);
            let cb = average_predictions(&fcb, &bcb).unwrap_or(fcb);
            let cr = average_predictions(&fcr, &bcr).unwrap_or(fcr);
            Ok((y, cb, cr))
        }
    }
}

/// Reconstruct one **frame-picture field-based** P/B macroblock
/// end-to-end into `dest`, per the §7.6 pipeline (Table 7-14
/// `Field-based` rows): form the per-field prediction planes
/// ([`predict_field_based_macroblock_planes`]), then add the §A IDCT
/// residual per coded block and write out with the §6.1.3 frame/field
/// DCT line organisation honoured — identical to
/// [`reconstruct_inter_macroblock`] once the prediction planes are
/// formed, because the field-based planes are returned in frame-row
/// order.
///
/// Returns the number of blocks written (`block_count(chroma_format)`).
///
/// # Errors
///
/// Propagates [`predict_field_based_macroblock_planes`] reference / mode
/// errors and rejects an out-of-range residual `block_index`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn reconstruct_field_based_macroblock(
    dest: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    field_dct: bool,
    motion: FieldBasedMotion,
    residuals: &[ResidualBlock<'_>],
) -> InterResult<usize> {
    let chroma_format = dest.chroma_format;
    let (luma_pred, cb_pred, cr_pred) =
        predict_field_based_macroblock_planes(dest, references, mb_col, mb_row, motion)?;

    let block_count = crate::mpeg2_macroblock_blocks::block_count(chroma_format);
    for r in residuals {
        if (r.block_index as usize) >= block_count {
            return Err(InterError::InvalidBlockIndex);
        }
    }

    let mut written = 0usize;
    for i in 0..block_count as u8 {
        let f_pel = residuals
            .iter()
            .find(|r| r.block_index == i)
            .map(|r| r.f_pel);
        write_inter_block(
            dest,
            i,
            chroma_format,
            mb_col,
            mb_row,
            field_dct,
            &luma_pred,
            &cb_pred,
            &cr_pred,
            f_pel,
        )?;
        written += 1;
    }
    Ok(written)
}

/// The per-direction luminance motion vector **and** its selected
/// reference field for one **field-picture** macroblock using simple
/// field prediction (Table 7-13 `Field-based` rows).
///
/// Within a field picture every prediction is a field prediction
/// (§7.6.1): the whole macroblock is a single 16×16 field block read
/// from **one** chosen reference field. The field is selected by the
/// §6.3.17.2 `motion_vertical_field_select` flag carried alongside the
/// vector — `Top` when the flag is `0`, `Bottom` when `1` (§7.6.4).
///
/// The vertical component of [`MotionVectorPel`] is already in
/// field-sample units (the §7.6.3 reconstruction for a field-picture
/// macroblock produces a field vector directly), so the block reads
/// contiguously from the chosen [`FieldReference`] with no interleave —
/// the destination is itself one field of a reconstructed frame
/// (§3-defn "reconstructed picture").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct FieldPictureMotion {
    /// Forward `(luminance_vector, selected_reference_field)` — present
    /// when the macroblock forms a forward prediction.
    pub forward: Option<(MotionVectorPel, FieldParity)>,
    /// Backward `(luminance_vector, selected_reference_field)` — present
    /// only in B-field-pictures forming a backward prediction.
    pub backward: Option<(MotionVectorPel, FieldParity)>,
}

impl FieldPictureMotion {
    /// A forward-only field-picture motion reading reference field
    /// `field`.
    pub fn forward(mv: MotionVectorPel, field: FieldParity) -> Self {
        Self {
            forward: Some((mv, field)),
            backward: None,
        }
    }

    /// A backward-only field-picture motion (B-field-picture).
    pub fn backward(mv: MotionVectorPel, field: FieldParity) -> Self {
        Self {
            forward: None,
            backward: Some((mv, field)),
        }
    }

    /// A bidirectional field-picture motion (B-field-picture, both
    /// directions), each direction selecting its own reference field.
    pub fn bidirectional(
        forward: MotionVectorPel,
        forward_field: FieldParity,
        backward: MotionVectorPel,
        backward_field: FieldParity,
    ) -> Self {
        Self {
            forward: Some((forward, forward_field)),
            backward: Some((backward, backward_field)),
        }
    }

    /// The §7.6.7 [`PredictionDirection`] this motion set implies
    /// (both-absent maps to [`PredictionDirection::Skipped`], the
    /// §7.6.3.5 implicit zero-MV case).
    pub fn direction(self) -> PredictionDirection {
        match (self.forward.is_some(), self.backward.is_some()) {
            (true, true) => PredictionDirection::Bidirectional,
            (true, false) => PredictionDirection::Forward,
            (false, true) => PredictionDirection::Backward,
            (false, false) => PredictionDirection::Skipped,
        }
    }
}

/// Form one component's full macroblock prediction block for a
/// **field-picture** simple field prediction in a single direction.
///
/// `reference` is the most-recently-decoded reference **frame** (top
/// and bottom fields interleaved). `parity` selects which of its two
/// fields the §7.6.4 pel reader samples. `(base_x, base_y)` is the
/// macroblock's top-left coordinate **in field-sample units** of this
/// component's field plane (the destination picture being one field).
///
/// The returned buffer is `width × height` row-major in field order —
/// exactly the macroblock's own footprint in the destination field
/// plane, so the same residual-add / block-write path the frame-based
/// path uses applies unchanged (there is no frame/field DCT interleave
/// inside a field picture, §6.1.3 Table 6-19).
#[allow(clippy::too_many_arguments)]
fn predict_field_picture_component(
    reference: &FrameBuffer,
    component: ColourComponent,
    parity: FieldParity,
    base_x: i32,
    base_y: i32,
    width: usize,
    height: usize,
    mv: MotionVectorPel,
) -> Vec<u8> {
    let (data, pw, ph) = component_plane(reference, component);
    let Some(plane) = ReferencePlane::new(data, pw, ph) else {
        return vec![0u8; width * height];
    };
    let Some(field) = FieldReference::new(plane, parity.index()) else {
        return vec![0u8; width * height];
    };
    let Some(size) = BlockSize::new(width, height) else {
        return vec![0u8; width * height];
    };
    predict_field_block(field, base_x, base_y, size, mv.horizontal, mv.vertical)
}

/// Form the full per-component prediction planes (luma, cb, cr) for one
/// **field-picture** simple-field-prediction macroblock and combine the
/// forward / backward directions per §7.6.7.2 (the `// 2` average).
///
/// `dest` is the destination **field** buffer (one field of a frame;
/// its `height` is the field height). `references` carries the
/// reference **frame(s)** whose individual fields are selected by each
/// direction's [`FieldParity`]. `(mb_col, mb_row)` index the macroblock
/// in the field picture's own macroblock grid.
///
/// Returns `(luma, cb, cr)` in field-order row-major layout (16×16
/// luma; chroma sized by [`chroma_mb_extent`] — in a field picture the
/// per-field chroma block is the full extent per §7.6.7.2) ready for
/// the residual-add / block-write path.
///
/// # Errors
///
/// Mirrors [`predict_frame_macroblock_planes`]: a missing reference for
/// a requested direction. The reference is a full frame, so its height
/// is twice the destination field height — only the chroma format and
/// the field-vs-frame height relationship are validated.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn predict_field_picture_macroblock_planes(
    dest: &FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FieldPictureMotion,
) -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let chroma_format = dest.chroma_format;
    let (cw, ch) = chroma_mb_extent(chroma_format);
    let luma_x = (mb_col * 16) as i32;
    let luma_y = (mb_row * 16) as i32;
    let chroma_x = (mb_col * cw) as i32;
    let chroma_y = (mb_row * ch) as i32;

    let one_direction = |reference: &FrameBuffer,
                         mv: MotionVectorPel,
                         parity: FieldParity|
     -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        // The reference is a full frame; the destination is one field
        // (half its height). Validate the format match and that the
        // reference frame is exactly twice the field height (the field
        // picture's two fields constitute the coded frame, §6.1.1).
        if reference.chroma_format != dest.chroma_format
            || reference.width != dest.width
            || reference.height != dest.height.saturating_mul(2)
        {
            return Err(InterError::ReferenceGeometryMismatch);
        }
        // §7.6.3.7 chroma scaling: the vertical component stays in
        // field-sample units of the chosen chroma field.
        let scaled = scale_chroma(mv.horizontal, mv.vertical, chroma_format);
        let chroma_mv = MotionVectorPel::new(scaled.chroma_horiz, scaled.chroma_vert);
        let luma = predict_field_picture_component(
            reference,
            ColourComponent::Y,
            parity,
            luma_x,
            luma_y,
            16,
            16,
            mv,
        );
        let cb = predict_field_picture_component(
            reference,
            ColourComponent::Cb,
            parity,
            chroma_x,
            chroma_y,
            cw,
            ch,
            chroma_mv,
        );
        let cr = predict_field_picture_component(
            reference,
            ColourComponent::Cr,
            parity,
            chroma_x,
            chroma_y,
            cw,
            ch,
            chroma_mv,
        );
        Ok((luma, cb, cr))
    };

    match motion.direction() {
        PredictionDirection::Forward | PredictionDirection::Skipped => {
            let reference = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            let (mv, parity) = motion
                .forward
                .unwrap_or((MotionVectorPel::default(), FieldParity::Top));
            one_direction(reference, mv, parity)
        }
        PredictionDirection::Backward => {
            let reference = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let (mv, parity) = motion
                .backward
                .unwrap_or((MotionVectorPel::default(), FieldParity::Top));
            one_direction(reference, mv, parity)
        }
        PredictionDirection::Bidirectional => {
            let fwd_ref = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            let bwd_ref = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let (fwd_mv, fwd_parity) = motion
                .forward
                .unwrap_or((MotionVectorPel::default(), FieldParity::Top));
            let (bwd_mv, bwd_parity) = motion
                .backward
                .unwrap_or((MotionVectorPel::default(), FieldParity::Top));
            let (fy, fcb, fcr) = one_direction(fwd_ref, fwd_mv, fwd_parity)?;
            let (by, bcb, bcr) = one_direction(bwd_ref, bwd_mv, bwd_parity)?;
            let y = average_predictions(&fy, &by).unwrap_or(fy);
            let cb = average_predictions(&fcb, &bcb).unwrap_or(fcb);
            let cr = average_predictions(&fcr, &bcr).unwrap_or(fcr);
            Ok((y, cb, cr))
        }
    }
}

/// Reconstruct one **field-picture** simple-field-prediction P/B
/// macroblock end-to-end into `dest` (one field of a frame), per the
/// §7.6 pipeline (Table 7-13 `Field-based` rows): form the per-direction
/// field prediction planes ([`predict_field_picture_macroblock_planes`])
/// then add the §A IDCT residual per coded block and write out.
///
/// There is no frame/field DCT distinction inside a field picture
/// (§6.1.3 Table 6-19), so blocks place contiguously in the field plane;
/// `field_dct` is therefore fixed `false` for the write-out.
///
/// Returns the number of blocks written (`block_count(chroma_format)`).
///
/// # Errors
///
/// Propagates [`predict_field_picture_macroblock_planes`] reference
/// errors and rejects an out-of-range residual `block_index`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn reconstruct_field_picture_macroblock(
    dest: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FieldPictureMotion,
    residuals: &[ResidualBlock<'_>],
) -> InterResult<usize> {
    let chroma_format = dest.chroma_format;
    let (luma_pred, cb_pred, cr_pred) =
        predict_field_picture_macroblock_planes(dest, references, mb_col, mb_row, motion)?;

    let block_count = crate::mpeg2_macroblock_blocks::block_count(chroma_format);
    for r in residuals {
        if (r.block_index as usize) >= block_count {
            return Err(InterError::InvalidBlockIndex);
        }
    }

    let mut written = 0usize;
    for i in 0..block_count as u8 {
        let f_pel = residuals
            .iter()
            .find(|r| r.block_index == i)
            .map(|r| r.f_pel);
        write_inter_block(
            dest,
            i,
            chroma_format,
            mb_col,
            mb_row,
            false,
            &luma_pred,
            &cb_pred,
            &cr_pred,
            f_pel,
        )?;
        written += 1;
    }
    Ok(written)
}

/// The per-region, per-direction luminance motion vectors **and** their
/// selected reference fields for one **field-picture 16×8-MC** macroblock
/// (Table 7-13 `16x8 MC` rows).
///
/// 16×8 motion compensation forms two separate predictions for a
/// macroblock (§7.6.7.3): `vector'[0]` predicts the **upper** 16×8
/// luminance region (the macroblock's top eight lines), `vector'[1]` the
/// **lower** 16×8 region. Each region carries its own §6.3.17.2
/// `motion_vertical_field_select` flag (the §7.6.4 NOTE: *"in the case of
/// field-based prediction and 16x8 MC an additional bit,
/// `motion_vertical_field_select`, is encoded to indicate which field to
/// use"*), so each region's vector reads from its own chosen reference
/// field — `Top` when the flag is `0`, `Bottom` when `1`.
///
/// As in a field picture the destination is one field of a frame, so the
/// reconstructed regions place contiguously with no frame/field
/// interleave (§6.1.3 Table 6-19): the upper region occupies the
/// macroblock's first half of lines, the lower region the second half.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct FieldPicture16x8Motion {
    /// Forward `[(upper_vector, upper_field), (lower_vector,
    /// lower_field)]` — present when the macroblock forms a forward
    /// prediction (`vector'[0][0]` / `vector'[1][0]`).
    pub forward: Option<[(MotionVectorPel, FieldParity); 2]>,
    /// Backward `[(upper_vector, upper_field), (lower_vector,
    /// lower_field)]` — present only in a B-field-picture forming a
    /// backward prediction (`vector'[0][1]` / `vector'[1][1]`).
    pub backward: Option<[(MotionVectorPel, FieldParity); 2]>,
}

impl FieldPicture16x8Motion {
    /// A forward-only 16×8 motion: `upper` predicts the top 16×8 region,
    /// `lower` the bottom 16×8 region.
    pub fn forward(
        upper: (MotionVectorPel, FieldParity),
        lower: (MotionVectorPel, FieldParity),
    ) -> Self {
        Self {
            forward: Some([upper, lower]),
            backward: None,
        }
    }

    /// A backward-only 16×8 motion (B-field-picture).
    pub fn backward(
        upper: (MotionVectorPel, FieldParity),
        lower: (MotionVectorPel, FieldParity),
    ) -> Self {
        Self {
            forward: None,
            backward: Some([upper, lower]),
        }
    }

    /// The §7.6.7 [`PredictionDirection`] this motion set implies
    /// (both-absent maps to [`PredictionDirection::Skipped`]).
    pub fn direction(self) -> PredictionDirection {
        match (self.forward.is_some(), self.backward.is_some()) {
            (true, true) => PredictionDirection::Bidirectional,
            (true, false) => PredictionDirection::Forward,
            (false, true) => PredictionDirection::Backward,
            (false, false) => PredictionDirection::Skipped,
        }
    }
}

/// Form one component's full macroblock prediction block for a
/// **field-picture 16×8-MC** prediction in a single direction.
///
/// The component plane is split horizontally into an upper and a lower
/// 16×8 region (luma; the chroma region is the full component width ×
/// half its height per §7.6.7.3 — 4:2:0 → 8×4, 4:2:2 → 8×8, 4:4:4 →
/// 16×8). Each region is predicted independently: the upper region reads
/// the `upper_field` of `reference` with `upper_mv`, the lower region the
/// `lower_field` with `lower_mv`. The two regions are stacked into the
/// macroblock's `width × height` footprint with no interleave (the
/// destination is one field plane).
///
/// `(base_x, base_y)` is the macroblock's top-left coordinate in
/// field-sample units of this component's field plane; the lower region's
/// field-line origin is `base_y + height/2`.
#[allow(clippy::too_many_arguments)]
fn predict_field_picture_16x8_component(
    reference: &FrameBuffer,
    component: ColourComponent,
    base_x: i32,
    base_y: i32,
    width: usize,
    height: usize,
    upper: (MotionVectorPel, FieldParity),
    lower: (MotionVectorPel, FieldParity),
) -> Vec<u8> {
    let (data, pw, ph) = component_plane(reference, component);
    let Some(plane) = ReferencePlane::new(data, pw, ph) else {
        return vec![0u8; width * height];
    };
    let half = height / 2;
    let Some(size) = BlockSize::new(width, half) else {
        return vec![0u8; width * height];
    };
    let mut out = vec![0u8; width * height];
    // Each region is a `width × half` block read from its chosen field.
    for (region, (mv, parity)) in [upper, lower].into_iter().enumerate() {
        let Some(field) = FieldReference::new(plane, parity.index()) else {
            continue;
        };
        // Upper region occupies field lines [base_y, base_y+half); the
        // lower region [base_y+half, base_y+height).
        let region_top = base_y + (region * half) as i32;
        let block =
            predict_field_block(field, base_x, region_top, size, mv.horizontal, mv.vertical);
        let row_off = region * half;
        for r in 0..half {
            let dst_row = row_off + r;
            let src = &block[r * width..r * width + width];
            let dst = &mut out[dst_row * width..dst_row * width + width];
            dst.copy_from_slice(src);
        }
    }
    out
}

/// Form the full per-component prediction planes (luma, cb, cr) for one
/// **field-picture 16×8-MC** macroblock and combine the forward /
/// backward directions per §7.6.7.2 (the `// 2` average).
///
/// `dest` is the destination **field** buffer (one field of a frame).
/// `references` carries the reference **frame(s)**; each region's
/// [`FieldParity`] selects which of a reference frame's two fields is
/// sampled. Returns `(luma, cb, cr)` in field-order row-major layout
/// ready for the residual-add / block-write path. Chroma vectors are
/// derived per region via §7.6.3.7 [`scale_chroma`].
///
/// # Errors
///
/// Mirrors [`predict_field_picture_macroblock_planes`]: a missing
/// reference for a requested direction or a reference geometry mismatch
/// (the reference frame's height must be twice the field height).
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn predict_field_picture_16x8_macroblock_planes(
    dest: &FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FieldPicture16x8Motion,
) -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let chroma_format = dest.chroma_format;
    let (cw, ch) = chroma_mb_extent(chroma_format);
    let luma_x = (mb_col * 16) as i32;
    let luma_y = (mb_row * 16) as i32;
    let chroma_x = (mb_col * cw) as i32;
    let chroma_y = (mb_row * ch) as i32;

    // §7.6.3.5 fallback for the (unreachable) skipped 16×8 case — a
    // field-picture skip uses simple field prediction, never 16×8, so the
    // `Skipped` arm is defensive only.
    const ZERO_REGIONS: [(MotionVectorPel, FieldParity); 2] = [
        (MotionVectorPel::new(0, 0), FieldParity::Top),
        (MotionVectorPel::new(0, 0), FieldParity::Top),
    ];

    let scale = |mv: MotionVectorPel| -> MotionVectorPel {
        let s = scale_chroma(mv.horizontal, mv.vertical, chroma_format);
        MotionVectorPel::new(s.chroma_horiz, s.chroma_vert)
    };

    let one_direction = |reference: &FrameBuffer,
                         regions: [(MotionVectorPel, FieldParity); 2]|
     -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        if reference.chroma_format != dest.chroma_format
            || reference.width != dest.width
            || reference.height != dest.height.saturating_mul(2)
        {
            return Err(InterError::ReferenceGeometryMismatch);
        }
        let [(up_mv, up_par), (lo_mv, lo_par)] = regions;
        let up_cmv = scale(up_mv);
        let lo_cmv = scale(lo_mv);
        let luma = predict_field_picture_16x8_component(
            reference,
            ColourComponent::Y,
            luma_x,
            luma_y,
            16,
            16,
            (up_mv, up_par),
            (lo_mv, lo_par),
        );
        let cb = predict_field_picture_16x8_component(
            reference,
            ColourComponent::Cb,
            chroma_x,
            chroma_y,
            cw,
            ch,
            (up_cmv, up_par),
            (lo_cmv, lo_par),
        );
        let cr = predict_field_picture_16x8_component(
            reference,
            ColourComponent::Cr,
            chroma_x,
            chroma_y,
            cw,
            ch,
            (up_cmv, up_par),
            (lo_cmv, lo_par),
        );
        Ok((luma, cb, cr))
    };

    match motion.direction() {
        PredictionDirection::Forward | PredictionDirection::Skipped => {
            let reference = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            let regions = motion.forward.unwrap_or(ZERO_REGIONS);
            one_direction(reference, regions)
        }
        PredictionDirection::Backward => {
            let reference = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let regions = motion.backward.unwrap_or(ZERO_REGIONS);
            one_direction(reference, regions)
        }
        PredictionDirection::Bidirectional => {
            let fwd_ref = references
                .forward
                .ok_or(InterError::MissingForwardReference)?;
            let bwd_ref = references
                .backward
                .ok_or(InterError::MissingBackwardReference)?;
            let (fy, fcb, fcr) = one_direction(fwd_ref, motion.forward.unwrap_or(ZERO_REGIONS))?;
            let (by, bcb, bcr) = one_direction(bwd_ref, motion.backward.unwrap_or(ZERO_REGIONS))?;
            let y = average_predictions(&fy, &by).unwrap_or(fy);
            let cb = average_predictions(&fcb, &bcb).unwrap_or(fcb);
            let cr = average_predictions(&fcr, &bcr).unwrap_or(fcr);
            Ok((y, cb, cr))
        }
    }
}

/// Reconstruct one **field-picture 16×8-MC** P/B macroblock end-to-end
/// into `dest` (one field of a frame), per the §7.6 pipeline (Table 7-13
/// `16x8 MC` rows): form the two-region prediction planes
/// ([`predict_field_picture_16x8_macroblock_planes`]), add the §A IDCT
/// residual per coded block, and write out. There is no frame/field DCT
/// distinction inside a field picture (§6.1.3 Table 6-19), so blocks
/// place contiguously (`field_dct` fixed `false`).
///
/// Returns the number of blocks written (`block_count(chroma_format)`).
///
/// # Errors
///
/// Propagates [`predict_field_picture_16x8_macroblock_planes`] reference
/// errors and rejects an out-of-range residual `block_index`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn reconstruct_field_picture_16x8_macroblock(
    dest: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    motion: FieldPicture16x8Motion,
    residuals: &[ResidualBlock<'_>],
) -> InterResult<usize> {
    let chroma_format = dest.chroma_format;
    let (luma_pred, cb_pred, cr_pred) =
        predict_field_picture_16x8_macroblock_planes(dest, references, mb_col, mb_row, motion)?;

    let block_count = crate::mpeg2_macroblock_blocks::block_count(chroma_format);
    for r in residuals {
        if (r.block_index as usize) >= block_count {
            return Err(InterError::InvalidBlockIndex);
        }
    }

    let mut written = 0usize;
    for i in 0..block_count as u8 {
        let f_pel = residuals
            .iter()
            .find(|r| r.block_index == i)
            .map(|r| r.f_pel);
        write_inter_block(
            dest,
            i,
            chroma_format,
            mb_col,
            mb_row,
            false,
            &luma_pred,
            &cb_pred,
            &cr_pred,
            f_pel,
        )?;
        written += 1;
    }
    Ok(written)
}

/// The two same-/opposite-parity luminance motion vectors **and** their
/// selected reference fields for one **field-picture dual-prime**
/// macroblock (Table 7-13 `Dual prime` row).
///
/// In dual-prime prediction only one field motion vector
/// (`vector'[0][0][1:0]`) is decoded from the bitstream; it forms the
/// same-parity prediction, reading the reference field whose parity
/// matches the field being predicted. The §7.6.3.6 arithmetic
/// ([`crate::dual_prime::derive_all`]) derives a second vector
/// (`vector'[2][0][1:0]`) that forms the opposite-parity prediction,
/// reading the reference field of the **opposite** parity. The two
/// predictions are averaged per §7.6.7.4.
///
/// Dual-prime is only ever a **forward** P-picture prediction (§7.6.3.6,
/// Table 7-13), so there is no backward direction. The destination is
/// one field of a frame, so each prediction is a single 16×16 field block
/// read contiguously from its chosen [`FieldReference`] — there is no
/// frame/field interleave (§6.1.3 Table 6-19).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct FieldPictureDualPrimeMotion {
    /// Same-parity luminance vector `vector'[0][0][1:0]` (decoded from
    /// the bitstream), reading the reference field of `same_parity`.
    pub same_parity_vector: MotionVectorPel,
    /// Opposite-parity luminance vector `vector'[2][0][1:0]` (derived by
    /// §7.6.3.6), reading the reference field of the opposite parity.
    pub opposite_parity_vector: MotionVectorPel,
    /// Parity of the reference field the same-parity prediction reads —
    /// equal to the parity of the field being predicted. The opposite-
    /// parity prediction reads `same_parity.opposite()`.
    pub same_parity: FieldParity,
}

impl FieldPictureDualPrimeMotion {
    /// A dual-prime motion predicting a field of parity `same_parity`
    /// from the same-parity reference field (with `same_parity_vector`)
    /// and the opposite-parity reference field (with
    /// `opposite_parity_vector`).
    pub fn new(
        same_parity: FieldParity,
        same_parity_vector: MotionVectorPel,
        opposite_parity_vector: MotionVectorPel,
    ) -> Self {
        Self {
            same_parity_vector,
            opposite_parity_vector,
            same_parity,
        }
    }
}

/// Form the full per-component prediction planes (luma, cb, cr) for one
/// **field-picture dual-prime** macroblock and combine the same-parity
/// and opposite-parity predictions per §7.6.7.4 (the `// 2` average).
///
/// `dest` is the destination **field** buffer (one field of a frame; its
/// `height` is the field height). `reference` is the most-recently
/// decoded reference **frame**, whose two fields are read independently
/// — the same-parity field with `motion.same_parity_vector`, the
/// opposite-parity field with `motion.opposite_parity_vector`. Both
/// predictions are field blocks read contiguously (no frame/field
/// interleave inside a field picture).
///
/// Per §7.6.7.4 the field-picture chroma prediction for each region is
/// the full component extent (8×8 / 8×16 / 16×16 for 4:2:0 / 4:2:2 /
/// 4:4:4), matching [`chroma_mb_extent`].
///
/// # Errors
///
/// [`InterError::ReferenceGeometryMismatch`] when the reference frame's
/// format / width differs from `dest` or its height is not twice the
/// field height (§6.1.1).
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn predict_field_picture_dual_prime_macroblock_planes(
    dest: &FrameBuffer,
    reference: &FrameBuffer,
    mb_col: usize,
    mb_row: usize,
    motion: FieldPictureDualPrimeMotion,
) -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let chroma_format = dest.chroma_format;
    let (cw, ch) = chroma_mb_extent(chroma_format);
    let luma_x = (mb_col * 16) as i32;
    let luma_y = (mb_row * 16) as i32;
    let chroma_x = (mb_col * cw) as i32;
    let chroma_y = (mb_row * ch) as i32;

    if reference.chroma_format != dest.chroma_format
        || reference.width != dest.width
        || reference.height != dest.height.saturating_mul(2)
    {
        return Err(InterError::ReferenceGeometryMismatch);
    }

    // One same-/opposite-parity prediction: a single 16×16 (luma) field
    // block read from `parity`'s reference field with the luma vector,
    // and the §7.6.3.7-scaled chroma blocks.
    let one_field = |parity: FieldParity, mv: MotionVectorPel| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let scaled = scale_chroma(mv.horizontal, mv.vertical, chroma_format);
        let chroma_mv = MotionVectorPel::new(scaled.chroma_horiz, scaled.chroma_vert);
        let luma = predict_field_picture_component(
            reference,
            ColourComponent::Y,
            parity,
            luma_x,
            luma_y,
            16,
            16,
            mv,
        );
        let cb = predict_field_picture_component(
            reference,
            ColourComponent::Cb,
            parity,
            chroma_x,
            chroma_y,
            cw,
            ch,
            chroma_mv,
        );
        let cr = predict_field_picture_component(
            reference,
            ColourComponent::Cr,
            parity,
            chroma_x,
            chroma_y,
            cw,
            ch,
            chroma_mv,
        );
        (luma, cb, cr)
    };

    let (sy, scb, scr) = one_field(motion.same_parity, motion.same_parity_vector);
    let (oy, ocb, ocr) = one_field(motion.same_parity.opposite(), motion.opposite_parity_vector);
    // §7.6.7.4: average the same-parity and opposite-parity predictions.
    let y = average_predictions(&sy, &oy).unwrap_or(sy);
    let cb = average_predictions(&scb, &ocb).unwrap_or(scb);
    let cr = average_predictions(&scr, &ocr).unwrap_or(scr);
    Ok((y, cb, cr))
}

/// Reconstruct one **field-picture dual-prime** P macroblock end-to-end
/// into `dest` (one field of a frame), per the §7.6 pipeline (Table 7-13
/// `Dual prime` row): form the same-/opposite-parity prediction planes
/// ([`predict_field_picture_dual_prime_macroblock_planes`]), then add the
/// §A IDCT residual per coded block and write out.
///
/// There is no frame/field DCT distinction inside a field picture
/// (§6.1.3 Table 6-19), so blocks place contiguously; `field_dct` is
/// therefore fixed `false` for the write-out.
///
/// Returns the number of blocks written (`block_count(chroma_format)`).
///
/// # Errors
///
/// Propagates [`predict_field_picture_dual_prime_macroblock_planes`]
/// reference errors and rejects an out-of-range residual `block_index`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn reconstruct_field_picture_dual_prime_macroblock(
    dest: &mut FrameBuffer,
    reference: &FrameBuffer,
    mb_col: usize,
    mb_row: usize,
    motion: FieldPictureDualPrimeMotion,
    residuals: &[ResidualBlock<'_>],
) -> InterResult<usize> {
    let chroma_format = dest.chroma_format;
    let (luma_pred, cb_pred, cr_pred) = predict_field_picture_dual_prime_macroblock_planes(
        dest, reference, mb_col, mb_row, motion,
    )?;

    let block_count = crate::mpeg2_macroblock_blocks::block_count(chroma_format);
    for r in residuals {
        if (r.block_index as usize) >= block_count {
            return Err(InterError::InvalidBlockIndex);
        }
    }

    let mut written = 0usize;
    for i in 0..block_count as u8 {
        let f_pel = residuals
            .iter()
            .find(|r| r.block_index == i)
            .map(|r| r.f_pel);
        write_inter_block(
            dest,
            i,
            chroma_format,
            mb_col,
            mb_row,
            false,
            &luma_pred,
            &cb_pred,
            &cr_pred,
            f_pel,
        )?;
        written += 1;
    }
    Ok(written)
}

/// The same-/opposite-parity luminance motion vectors for one
/// **frame-picture dual-prime** macroblock (Table 7-14 `Dual prime`
/// row).
///
/// A frame-picture dual-prime macroblock forms **four** field predictions
/// (§7.6.2, §7.6.7.4): the predicted frame's top field is predicted from
/// the top reference field (same parity, `vector'[0][0]`) and the bottom
/// reference field (opposite parity, derived `vector'[2][0]`); the
/// predicted frame's bottom field is predicted from the bottom reference
/// field (same parity, `vector'[0][0]`) and the top reference field
/// (opposite parity, derived `vector'[3][0]`). The two predictions of
/// each field are averaged per §7.6.7.4, then the two fields are
/// interleaved into the frame.
///
/// `vector'[0][0]` is the single decoded vector, shared by both fields'
/// same-parity predictions. `top_field_opposite` is `vector'[2][0]`
/// (derived for the top field's bottom-reference prediction);
/// `bottom_field_opposite` is `vector'[3][0]` (derived for the bottom
/// field's top-reference prediction). All vectors carry their vertical
/// component in field-sample units.
///
/// Dual-prime is forward-only (P-picture), so there is no backward
/// direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct FrameDualPrimeMotion {
    /// The decoded same-parity vector `vector'[0][0][1:0]`, used for both
    /// the top field's top-reference prediction and the bottom field's
    /// bottom-reference prediction.
    pub same_parity_vector: MotionVectorPel,
    /// The §7.6.3.6-derived `vector'[2][0][1:0]` — the top field's
    /// opposite-parity (bottom-reference) prediction.
    pub top_field_opposite_vector: MotionVectorPel,
    /// The §7.6.3.6-derived `vector'[3][0][1:0]` — the bottom field's
    /// opposite-parity (top-reference) prediction.
    pub bottom_field_opposite_vector: MotionVectorPel,
}

impl FrameDualPrimeMotion {
    /// A frame-picture dual-prime motion from the decoded same-parity
    /// vector and the two §7.6.3.6-derived opposite-parity vectors.
    pub fn new(
        same_parity_vector: MotionVectorPel,
        top_field_opposite_vector: MotionVectorPel,
        bottom_field_opposite_vector: MotionVectorPel,
    ) -> Self {
        Self {
            same_parity_vector,
            top_field_opposite_vector,
            bottom_field_opposite_vector,
        }
    }
}

/// Form one component's full macroblock prediction plane for a
/// **frame-picture dual-prime** prediction, in **frame** order.
///
/// Each of the macroblock's two fields is predicted by averaging its
/// same-parity and opposite-parity field predictions (§7.6.7.4), then the
/// two fields are interleaved back into the frame at stride 2 (even rows
/// from the top field, odd rows from the bottom field) exactly as the
/// frame-picture field-based path does.
///
/// `same_mv` is the shared decoded vector; `(top_opp_mv,
/// bottom_opp_mv)` are the derived opposite-parity vectors for the top
/// and bottom predicted fields respectively. The motion vectors are in
/// the component's own sample units (luma for `Y`; §7.6.3.7-scaled for
/// chroma). `(base_x, base_y)` is the macroblock's top-left **frame**
/// coordinate in this component's plane.
#[allow(clippy::too_many_arguments)]
fn predict_frame_dual_prime_component(
    reference: &FrameBuffer,
    component: ColourComponent,
    base_x: i32,
    base_y: i32,
    width: usize,
    height: usize,
    same_mv: MotionVectorPel,
    top_opp_mv: MotionVectorPel,
    bottom_opp_mv: MotionVectorPel,
) -> Vec<u8> {
    let (data, pw, ph) = component_plane(reference, component);
    let Some(plane) = ReferencePlane::new(data, pw, ph) else {
        return vec![0u8; width * height];
    };
    let half = height / 2;
    let Some(size) = BlockSize::new(width, half) else {
        return vec![0u8; width * height];
    };
    let field_top_line = base_y / 2;
    let mut out = vec![0u8; width * height];

    // Read one parity's field block at the macroblock's field origin.
    let read_field = |parity: FieldParity, mv: MotionVectorPel| -> Option<Vec<u8>> {
        let field = FieldReference::new(plane, parity.index())?;
        Some(predict_field_block(
            field,
            base_x,
            field_top_line,
            size,
            mv.horizontal,
            mv.vertical,
        ))
    };

    // Predicted top field (even frame rows): same parity = top reference
    // with the decoded vector, opposite parity = bottom reference with
    // vector'[2]. §7.6.7.4 averages them.
    let top_same = read_field(FieldParity::Top, same_mv);
    let top_opp = read_field(FieldParity::Bottom, top_opp_mv);
    if let (Some(s), Some(o)) = (top_same.as_ref(), top_opp.as_ref()) {
        let avg = average_predictions(s, o);
        let top = avg.as_deref().unwrap_or(s.as_slice());
        for r in 0..half {
            let frame_row = 2 * r;
            out[frame_row * width..frame_row * width + width]
                .copy_from_slice(&top[r * width..r * width + width]);
        }
    }

    // Predicted bottom field (odd frame rows): same parity = bottom
    // reference with the decoded vector, opposite parity = top reference
    // with vector'[3]. §7.6.7.4 averages them.
    let bottom_same = read_field(FieldParity::Bottom, same_mv);
    let bottom_opp = read_field(FieldParity::Top, bottom_opp_mv);
    if let (Some(s), Some(o)) = (bottom_same.as_ref(), bottom_opp.as_ref()) {
        let avg = average_predictions(s, o);
        let bottom = avg.as_deref().unwrap_or(s.as_slice());
        for r in 0..half {
            let frame_row = 2 * r + 1;
            out[frame_row * width..frame_row * width + width]
                .copy_from_slice(&bottom[r * width..r * width + width]);
        }
    }
    out
}

/// Form the full per-component prediction planes (luma, cb, cr) for one
/// **frame-picture dual-prime** macroblock per §7.6.7.4, returned in
/// frame-order row-major layout (16×16 luma; chroma sized by
/// [`chroma_mb_extent`]) ready for the same residual-add / block-write
/// path the frame-based driver uses.
///
/// The §7.6.7.4 frame-picture chroma prediction for each field is the
/// full component width × half height; interleaved over the two fields
/// it fills the [`chroma_mb_extent`] block, so the returned chroma
/// buffers match the frame-based chroma extents and need no special
/// handling downstream.
///
/// # Errors
///
/// [`InterError::ReferenceGeometryMismatch`] when the reference frame's
/// geometry differs from `dest`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn predict_frame_dual_prime_macroblock_planes(
    dest: &FrameBuffer,
    reference: &FrameBuffer,
    mb_col: usize,
    mb_row: usize,
    motion: FrameDualPrimeMotion,
) -> InterResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let chroma_format = dest.chroma_format;
    let (cw, ch) = chroma_mb_extent(chroma_format);
    let luma_x = (mb_col * 16) as i32;
    let luma_y = (mb_row * 16) as i32;
    let chroma_x = (mb_col * cw) as i32;
    let chroma_y = (mb_row * ch) as i32;

    if reference.width != dest.width
        || reference.height != dest.height
        || reference.chroma_format != dest.chroma_format
    {
        return Err(InterError::ReferenceGeometryMismatch);
    }

    // §7.6.3.7 chroma scaling is applied to each field vector
    // independently (the vertical component stays in field-sample units
    // of the chroma field).
    let scale = |mv: MotionVectorPel| {
        let s = scale_chroma(mv.horizontal, mv.vertical, chroma_format);
        MotionVectorPel::new(s.chroma_horiz, s.chroma_vert)
    };
    let same_cmv = scale(motion.same_parity_vector);
    let top_opp_cmv = scale(motion.top_field_opposite_vector);
    let bottom_opp_cmv = scale(motion.bottom_field_opposite_vector);

    let luma = predict_frame_dual_prime_component(
        reference,
        ColourComponent::Y,
        luma_x,
        luma_y,
        16,
        16,
        motion.same_parity_vector,
        motion.top_field_opposite_vector,
        motion.bottom_field_opposite_vector,
    );
    let cb = predict_frame_dual_prime_component(
        reference,
        ColourComponent::Cb,
        chroma_x,
        chroma_y,
        cw,
        ch,
        same_cmv,
        top_opp_cmv,
        bottom_opp_cmv,
    );
    let cr = predict_frame_dual_prime_component(
        reference,
        ColourComponent::Cr,
        chroma_x,
        chroma_y,
        cw,
        ch,
        same_cmv,
        top_opp_cmv,
        bottom_opp_cmv,
    );
    Ok((luma, cb, cr))
}

/// Reconstruct one **frame-picture dual-prime** P macroblock end-to-end
/// into `dest`, per the §7.6 pipeline (Table 7-14 `Dual prime` row): form
/// the four-field-prediction planes
/// ([`predict_frame_dual_prime_macroblock_planes`]), add the §A IDCT
/// residual per coded block, and write out with the §6.1.3 frame/field
/// DCT line organisation honoured (the planes are returned in frame-row
/// order, so `field_dct` threads straight into [`write_inter_block`]).
///
/// Returns the number of blocks written (`block_count(chroma_format)`).
///
/// # Errors
///
/// Propagates [`predict_frame_dual_prime_macroblock_planes`] reference
/// errors and rejects an out-of-range residual `block_index`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn reconstruct_frame_dual_prime_macroblock(
    dest: &mut FrameBuffer,
    reference: &FrameBuffer,
    mb_col: usize,
    mb_row: usize,
    field_dct: bool,
    motion: FrameDualPrimeMotion,
    residuals: &[ResidualBlock<'_>],
) -> InterResult<usize> {
    let chroma_format = dest.chroma_format;
    let (luma_pred, cb_pred, cr_pred) =
        predict_frame_dual_prime_macroblock_planes(dest, reference, mb_col, mb_row, motion)?;

    let block_count = crate::mpeg2_macroblock_blocks::block_count(chroma_format);
    for r in residuals {
        if (r.block_index as usize) >= block_count {
            return Err(InterError::InvalidBlockIndex);
        }
    }

    let mut written = 0usize;
    for i in 0..block_count as u8 {
        let f_pel = residuals
            .iter()
            .find(|r| r.block_index == i)
            .map(|r| r.f_pel);
        write_inter_block(
            dest,
            i,
            chroma_format,
            mb_col,
            mb_row,
            field_dct,
            &luma_pred,
            &cb_pred,
            &cr_pred,
            f_pel,
        )?;
        written += 1;
    }
    Ok(written)
}

/// Resolve, for a §6.1.1.8 `block_index`, the colour component it
/// belongs to and the width (in samples) of the macroblock region in
/// that component's prediction plane (16 for luma; the chroma
/// [`chroma_mb_extent`] width otherwise).
fn block_component_and_mb_width(
    block_index: u8,
    chroma_format: ChromaFormat,
) -> InterResult<(ColourComponent, usize)> {
    let component =
        crate::mpeg2_macroblock_blocks::block_component(block_index as usize, chroma_format)
            .ok_or(InterError::InvalidBlockIndex)?;
    let width = match component {
        ColourComponent::Y => 16,
        ColourComponent::Cb | ColourComponent::Cr => chroma_mb_extent(chroma_format).0,
    };
    Ok((component, width))
}

/// Sample a value out of a row-major macroblock prediction plane at the
/// macroblock-local `(x, y)`, given the plane's per-MB width.
#[inline]
fn mb_local_sample(plane: &[u8], mb_width: usize, x: usize, y: usize) -> u8 {
    plane.get(y * mb_width + x).copied().unwrap_or(0)
}

/// Write one 8×8 reconstructed block — the §7.6.8 `d = saturate(f + p)`
/// of the prediction-plane samples `p` (read from the per-MB component
/// prediction plane at the block's macroblock-local origin) and the
/// optional residual `f_pel` — into `dest`, honouring the §6.1.3
/// frame/field DCT line organisation through [`block_placement`].
///
/// `f_pel` is `Some` for a coded block (the §A IDCT output) and `None`
/// for an uncoded block (the prediction passes through unchanged, i.e.
/// an all-zero residual).
#[allow(clippy::too_many_arguments)]
fn write_inter_block(
    dest: &mut FrameBuffer,
    block_index: u8,
    chroma_format: ChromaFormat,
    mb_col: usize,
    mb_row: usize,
    field_dct: bool,
    luma_pred: &[u8],
    cb_pred: &[u8],
    cr_pred: &[u8],
    f_pel: Option<&[[i16; 8]; 8]>,
) -> InterResult<()> {
    let placement = block_placement(
        block_index as usize,
        chroma_format,
        mb_col,
        mb_row,
        field_dct,
    )
    .ok_or(InterError::InvalidBlockIndex)?;
    let (component, mb_plane_width) = block_component_and_mb_width(block_index, chroma_format)?;
    let pred = match component {
        ColourComponent::Y => luma_pred,
        ColourComponent::Cb => cb_pred,
        ColourComponent::Cr => cr_pred,
    };

    // The block's macroblock-local top-left in this component's plane.
    // `block_placement` returns the *frame*-plane coordinate; subtract
    // the macroblock origin to get the local offset into `pred`.
    let (sx, sy) = crate::frame_assembly::chroma_shift(chroma_format);
    let (mb_origin_x, mb_origin_y) = match component {
        ColourComponent::Y => (mb_col * 16, mb_row * 16),
        ColourComponent::Cb | ColourComponent::Cr => (mb_col * (16 >> sx), mb_row * (16 >> sy)),
    };
    let local_x0 = placement.base_x - mb_origin_x;
    // For a field-DCT block `base_y` is the first frame row the block's
    // row 0 maps to; the macroblock-local prediction plane is laid out
    // in *frame* order, so the same stride logic the writer uses must
    // index `pred`.
    let local_y0 = placement.base_y - mb_origin_y;
    let stride = placement.row_stride();

    let plane = match component {
        ColourComponent::Y => &mut dest.y,
        ColourComponent::Cb => &mut dest.cb,
        ColourComponent::Cr => &mut dest.cr,
    };

    // A row at a time, so the add-and-saturate vectorizes; a prediction
    // plane cut short reads 0 past its end, as `mb_local_sample` does.
    for r in 0..8usize {
        let local_y = local_y0 + r * stride;
        let start = local_y * mb_plane_width + local_x0;
        let mut p = [0u8; 8];
        match pred.get(start..start + 8) {
            Some(row) => p.copy_from_slice(row),
            None => {
                for (c, sample) in p.iter_mut().enumerate() {
                    *sample = mb_local_sample(pred, mb_plane_width, local_x0 + c, local_y);
                }
            }
        }
        let row = plane.row_span_mut(placement.base_x, placement.base_y + r * stride, 8);
        match f_pel {
            Some(f) => {
                for ((d, &p), &f) in row.iter_mut().zip(&p).zip(&f[r]) {
                    *d = saturate(i32::from(f) + i32::from(p));
                }
            }
            None => row.copy_from_slice(&p[..row.len()]),
        }
    }
    Ok(())
}

/// A coded residual block: its §6.1.1.8 `block_index` and the §A IDCT
/// output plane `f[y][x]`.
///
/// Mirrors the `(block_index, f_pel)` carried by the slice walker's
/// [`crate::slice_macroblock_walk::MacroblockRecord::decoded_blocks`]
/// (`DecodedBlock { block_index, decoded: { f_pel, .. } }`); the caller
/// extracts the pair per coded block before invoking the driver.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub struct ResidualBlock<'a> {
    /// §6.1.1.8 block ordering index (`0..block_count(chroma_format)`).
    pub block_index: u8,
    /// The §A IDCT output `f[y][x]` for this coded block.
    pub f_pel: &'a [[i16; 8]; 8],
}

/// Reconstruct one **frame-based** P/B macroblock end-to-end into
/// `dest`, per the §7.6 pipeline:
///
/// 1. §7.6.4 / §7.6.5 / §7.6.7 — form the per-component prediction
///    plane for the macroblock (forward / backward / bidirectional)
///    via [`predict_frame_macroblock_planes`].
/// 2. §7.6.8 / §6.1 — for every block of the macroblock, write
///    `d = saturate(f + p)` into `dest` at the §6.1.1.8 block
///    placement, honouring the §6.1.3 frame/field DCT line
///    organisation. A block listed in `residuals` carries an IDCT
///    residual; every other block of the macroblock writes its
///    prediction unchanged (the §7.6.8 all-zero-residual case for
///    uncoded inter blocks).
///
/// `mb_col` / `mb_row` are the macroblock's raster column / row
/// (`macroblock_address % mb_width` / `… / mb_width`). `field_dct` is
/// the §6.2.5.1 `dct_type` (frame DCT default when the field was
/// absent). `motion` carries the reconstructed luminance motion
/// vector(s) for the present direction(s); a [`FrameMotion`] with both
/// directions absent is the §7.6.3.5 skipped / implicit-zero-MV case,
/// reconstructed against the forward reference.
///
/// Returns the number of blocks written (`block_count(chroma_format)`).
///
/// # Errors
///
/// Propagates the [`predict_frame_macroblock_planes`] reference / mode
/// errors and rejects an out-of-range residual `block_index`.
#[doc(hidden)] // internal: §7.6 reconstruction plumbing
pub fn reconstruct_inter_macroblock(
    dest: &mut FrameBuffer,
    references: ReferenceFrames<'_>,
    mb_col: usize,
    mb_row: usize,
    field_dct: bool,
    motion: FrameMotion,
    residuals: &[ResidualBlock<'_>],
) -> InterResult<usize> {
    let chroma_format = dest.chroma_format;
    let (luma_pred, cb_pred, cr_pred) =
        predict_frame_macroblock_planes(dest, references, mb_col, mb_row, motion)?;

    // Validate residual block indices up-front so a bad index fails the
    // whole macroblock cleanly rather than after a partial write.
    let block_count = crate::mpeg2_macroblock_blocks::block_count(chroma_format);
    for r in residuals {
        if (r.block_index as usize) >= block_count {
            return Err(InterError::InvalidBlockIndex);
        }
    }

    let mut written = 0usize;
    for i in 0..block_count as u8 {
        let f_pel = residuals
            .iter()
            .find(|r| r.block_index == i)
            .map(|r| r.f_pel);
        write_inter_block(
            dest,
            i,
            chroma_format,
            mb_col,
            mb_row,
            field_dct,
            &luma_pred,
            &cb_pred,
            &cr_pred,
            f_pel,
        )?;
        written += 1;
    }
    Ok(written)
}




