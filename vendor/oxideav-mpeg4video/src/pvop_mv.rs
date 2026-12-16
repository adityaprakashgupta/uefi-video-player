//! §7.6 progressive P-VOP macroblock motion-vector decode driver.
//!
//! The lower-level primitives the spec splits §7.6 into are already
//! implemented as composable, independently-tested pieces:
//!
//! * [`crate::motion::decode_motion_vector_delta`] — the §6.2.6.2
//!   `motion_vector(mode)` body (Table B.12 `mv_data` VLC + the
//!   `r_size`-bit residual) reconstructed to a `MotionVectorDelta`
//!   via the §7.6.3 recurrence.
//! * [`crate::mv_predictor_grid::MvGrid::predictor_candidates`] — the
//!   Figure 7-34 candidate gather (`MV1` / `MV2` / `MV3` positions for
//!   each of the four 8×8 luminance blocks) into a
//!   `[Option<MotionVector>; 3]`.
//! * [`crate::motion::predict_motion_vector`] — the §7.6.5 four
//!   validity rules + the component-wise `Median` predictor.
//! * [`crate::motion::reconstruct_motion_vector`] — the predictor add
//!   plus the §7.6.3 / Table 7-9 modulo wrap into `[low:high]`.
//!
//! What this module adds is the **driver** that wires those four stages
//! together in raster order so that each macroblock's just-decoded
//! motion vectors become valid spatial neighbours for the macroblocks
//! decoded after it. That ordering is the whole point of the §7.6.5
//! median predictor: `MV1` (left), `MV2` (above) and `MV3` (above-right)
//! all refer to macroblocks earlier in the raster scan, and the
//! predictor is undefined unless those neighbours were recorded as they
//! were decoded.
//!
//! ## Per-macroblock dispatch (§6.2.6 / Table B.1 `derived_mb_type`)
//!
//! For a progressive P-VOP (`short_video_header == 0`, `interlaced ==
//! 0`) the §6.2.6 macroblock layer decodes, in order:
//!
//! 1. **`not_coded == 1`** — the skipped macroblock. §7.6.2 treats it
//!    as inter-coded with a **zero motion vector**: no `motion_vector()`
//!    body is present, and the predictor for the next macroblock sees
//!    this one as a valid `(0, 0)` neighbour. Recorded as
//!    [`MbMv::OneMv`]`((0, 0))`.
//! 2. **Intra / intra+q** (`derived_mb_type ∈ {3, 4}`) — no motion
//!    vector. The §7.6.5 validity rules treat an intra macroblock the
//!    same as a transparent one: it is **not a valid candidate**.
//!    Recorded as [`MbMv::Absent`] so every sub-block query against it
//!    returns [`None`].
//! 3. **Inter / inter+q** (`derived_mb_type ∈ {0, 1}`) — the 1-MV path.
//!    A single `motion_vector("forward")` body is decoded; its
//!    predictor is the §7.6.5 median for **block 0** (the top-left case,
//!    per the Figure 7-34 "1-MV mode uses the top-left case" rule). The
//!    reconstructed vector is recorded as [`MbMv::OneMv`].
//! 4. **inter4v** (`derived_mb_type == 2`) — the 4-MV path. Four
//!    `motion_vector("forward")` bodies are decoded, one per 8×8
//!    luminance block in Figure 6-8 order. **Each** block's predictor is
//!    the §7.6.5 median gathered for **that** block index, and crucially
//!    the predictor for blocks 1..3 sees the just-decoded vectors of the
//!    earlier blocks **of the same macroblock** (Figure 7-34 places
//!    several of an inter4v block's candidates inside the current MB).
//!    To make those in-MB candidates visible, the grid record is
//!    updated incrementally as each block vector is reconstructed.
//!    Recorded as [`MbMv::FourMv`].
//!
//! ## Predictor reset at row / packet boundaries
//!
//! The §7.6.5 candidate gather already returns [`None`] for any
//! neighbour outside the grid (row `-1`, column `-1`, or past the right
//! edge), so the left/above/above-right macroblocks of the first row and
//! first column are correctly invalid. A video-packet boundary inside a
//! row is signalled to the driver by [`MvDriver::reset_packet`], which
//! marks every macroblock decoded so far in the *current* row as not a
//! valid neighbour for macroblocks after the boundary (the §7.6.5
//! "outside the current video packet → treated as transparent" rule).
//! The caller invokes it immediately after consuming a `resync_marker` +
//! `video_packet_header`.
//!
//! ## Scope
//!
//! This is the **progressive** P-VOP path: `quarter_sample` only changes
//! the *units* of the decoded vector (the Table B.12 / §7.6.3 path is
//! identical — quarter-pel vs half-pel is a downstream interpolation
//! concern), so the driver is unit-agnostic. The interlaced field-MV
//! predictor (§7.7.2.1) and the S(GMC) `mcsel` averaged-vector
//! substitution (§7.8.7.3) have their own gather entry points
//! ([`MvGrid::field_predictor_candidates`] /
//! [`crate::motion::averaged_motion_vector`]) and are driven elsewhere.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::BitReader;
use crate::macroblock::DerivedMbType;
use crate::motion::{
    MotionParseError, MotionVector, MvMode, decode_motion_vector_delta, predict_motion_vector,
    reconstruct_motion_vector,
};
use crate::mv_predictor_grid::{LUMA_BLOCKS_PER_MB, MbMv, MbMvRecord, MvGrid, MvGridError};
use crate::sample::Sample;

/// One decoded P-VOP macroblock's motion-vector outcome, as recorded
/// into the [`MvGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum PvopMbMotion {
    /// Skipped (`not_coded == 1`) — zero motion vector, no bits read.
    Skipped,
    /// Intra / intra+q — no motion vector; recorded as an invalid
    /// ([`MbMv::Absent`]) neighbour.
    Intra,
    /// Inter / inter+q — one reconstructed 16×16 motion vector.
    OneMv(MotionVector),
    /// inter4v — four reconstructed 8×8 motion vectors in Figure 6-8
    /// order.
    FourMv([MotionVector; 4]),
}

impl PvopMbMotion {
    /// The single 16×16 motion vector of an inter / inter+q macroblock,
    /// or `None` for any other variant.
    pub fn one_mv(self) -> Option<MotionVector> {
        match self {
            PvopMbMotion::OneMv(mv) => Some(mv),
            _ => None,
        }
    }

    /// The four 8×8 motion vectors of an inter4v macroblock, or `None`
    /// for any other variant.
    pub fn four_mv(self) -> Option<[MotionVector; 4]> {
        match self {
            PvopMbMotion::FourMv(mvs) => Some(mvs),
            _ => None,
        }
    }
}

/// Errors produced by the P-VOP motion-vector driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PvopMvError {
    /// The motion-vector body failed to decode (Table B.12 VLC miss,
    /// truncation, or an out-of-range `vop_fcode`).
    Motion(MotionParseError),
    /// The grid coordinate / block index was out of range.
    Grid(MvGridError),
}

impl core::fmt::Display for PvopMvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PvopMvError::Motion(e) => write!(f, "p-vop motion-vector decode failed: {e}"),
            PvopMvError::Grid(e) => write!(f, "p-vop mv-grid access failed: {e}"),
        }
    }
}


impl From<MotionParseError> for PvopMvError {
    fn from(e: MotionParseError) -> Self {
        PvopMvError::Motion(e)
    }
}

impl From<MvGridError> for PvopMvError {
    fn from(e: MvGridError) -> Self {
        PvopMvError::Grid(e)
    }
}

/// The §7.6 progressive P-VOP motion-vector decode driver.
///
/// Owns the per-VOP [`MvGrid`] and walks macroblocks in raster order via
/// [`MvDriver::decode_macroblock`]. The `vop_fcode_forward` from the VOP
/// header is fixed for the lifetime of the driver (it does not change
/// within a P-VOP). See the [module docs](self) for the dispatch rules.
#[derive(Debug, Clone)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct MvDriver {
    grid: MvGrid,
    vop_fcode_forward: u8,
}

impl MvDriver {
    /// Create a driver for a `mb_rows × mb_cols` progressive P-VOP with
    /// the given `vop_fcode_forward` (§6.3.5, `1..=7`).
    pub fn new(mb_rows: usize, mb_cols: usize, vop_fcode_forward: u8) -> Self {
        Self {
            grid: MvGrid::new(mb_rows, mb_cols),
            vop_fcode_forward,
        }
    }

    /// Borrow the underlying [`MvGrid`] (e.g. to feed the reconstructed
    /// vectors into the §7.6.2 prediction-block generator).
    pub fn grid(&self) -> &MvGrid {
        &self.grid
    }

    /// Consume the driver and return its [`MvGrid`].
    pub fn into_grid(self) -> MvGrid {
        self.grid
    }

    /// Number of macroblock rows in the VOP.
    pub fn mb_rows(&self) -> usize {
        self.grid.mb_rows()
    }

    /// Number of macroblock columns in the VOP.
    pub fn mb_cols(&self) -> usize {
        self.grid.mb_cols()
    }

    /// §7.6.5 video-packet / GOB boundary: mark every macroblock already
    /// decoded in row `mb_row` strictly **before** column
    /// `boundary_col` as not a valid spatial neighbour for the
    /// macroblocks at or after `boundary_col`.
    ///
    /// The §7.6.5 note treats a candidate predictor in a neighbouring
    /// macroblock "outside the current video packet" (or, for
    /// `short_video_header == 1`, "outside the current GOB") as
    /// transparent → not valid. The first macroblock after a
    /// `resync_marker` therefore predicts as if its left / above-left
    /// neighbours did not exist. The driver models this by recording
    /// those earlier macroblocks of the current row as [`MbMv::Absent`].
    ///
    /// Rows above `mb_row` are left untouched: the spec only resets the
    /// predictors that would cross the packet boundary horizontally —
    /// `MV2` (above) and `MV3` (above-right) of a macroblock that begins
    /// a packet may legitimately fall in a *different* packet of the row
    /// above, and the spec's "current video packet" test is applied
    /// per-candidate by the grid's [`None`] return for out-of-grid
    /// positions plus the per-row reset here.
    pub fn reset_packet(&mut self, mb_row: usize, boundary_col: usize) -> Result<(), PvopMvError> {
        let cols = boundary_col.min(self.grid.mb_cols());
        for col in 0..cols {
            self.grid.record_absent(mb_row, col)?;
        }
        Ok(())
    }

    /// Decode the motion vector(s) of one progressive P-VOP macroblock
    /// at raster position `(mb_row, mb_col)`, threading the result into
    /// the grid so later macroblocks see it as a neighbour.
    ///
    /// * `not_coded` / `mb_type` come from
    ///   [`crate::macroblock::parse_macroblock_header`] (an intra
    ///   `mb_type` need not be supplied for a `not_coded` MB; pass
    ///   `None`).
    /// * `br` is positioned at the start of the macroblock's
    ///   `motion_vector()` body (for inter / inter4v) or is not advanced
    ///   at all (skipped / intra).
    ///
    /// On `Ok` the bit reader sits immediately after the last
    /// `motion_vector()` body consumed (none for skipped / intra).
    pub fn decode_macroblock(
        &mut self,
        br: &mut BitReader<'_>,
        mb_row: usize,
        mb_col: usize,
        not_coded: bool,
        mb_type: Option<DerivedMbType>,
    ) -> Result<PvopMbMotion, PvopMvError> {
        if not_coded {
            // §7.6.2 — a not-coded P-VOP macroblock is inter with a zero
            // motion vector. Record (0, 0) so it is a *valid* neighbour.
            self.grid
                .record_one_mv(mb_row, mb_col, MotionVector { x: 0, y: 0 })?;
            return Ok(PvopMbMotion::Skipped);
        }

        match mb_type {
            Some(DerivedMbType::Intra) | Some(DerivedMbType::IntraQ) | None => {
                // §7.6.5 — the four validity rules invalidate only
                // *transparent* neighbours (and those outside the VOP /
                // video packet / GOB). An intra neighbour is not
                // transparent; it simply carries no vector of its own,
                // so its candidate contribution is the zero vector —
                // mirroring the §7.6.9.5.1 co-located-intra zero
                // fallback and the §6.3.6 not-coded convention.
                // Arbitrated against a conformant black-box stream
                // (tests/conformance.rs interlaced_direct fixture):
                // recording intra as *invalid* mis-predicts every inter
                // MB whose left/above/above-right neighbours include an
                // intra MB next to a moving area.
                self.grid
                    .record_one_mv(mb_row, mb_col, MotionVector { x: 0, y: 0 })?;
                Ok(PvopMbMotion::Intra)
            }
            Some(DerivedMbType::Inter) | Some(DerivedMbType::InterQ) => {
                let mv = self.decode_one_mv(br, mb_row, mb_col)?;
                Ok(PvopMbMotion::OneMv(mv))
            }
            Some(DerivedMbType::Inter4V) => {
                let mvs = self.decode_four_mv(br, mb_row, mb_col)?;
                Ok(PvopMbMotion::FourMv(mvs))
            }
        }
    }

    /// Decode the §7.7.2.1 **field-predicted** macroblock's two field
    /// motion vectors at raster position `(mb_row, mb_col)`.
    ///
    /// The shared predictor `(Px, Py)` is the CASE 1 / 2 / 3 median
    /// over the Figure 7-46 / 7-47 candidates
    /// ([`MvGrid::field_predictor_candidates`] — a field-predicted
    /// neighbour contributes its `Div2Round(MVf1 + MVf2)` average, a
    /// frame-predicted one its block vector). The §6.2.6 bodies carry
    /// the top-field then the bottom-field differential; both fields
    /// share the predictor, with the vertical component reconstructed
    /// on the field grid (`MVy = 2 * (MVDy + Py / 2)`, §7.7.2.1). The
    /// decoded pair is recorded into the grid as a field entry so
    /// later macroblocks' CASE 2 / CASE 3 gathering sees it.
    pub fn decode_field_macroblock(
        &mut self,
        br: &mut BitReader<'_>,
        mb_row: usize,
        mb_col: usize,
    ) -> Result<crate::field_motion::FieldMotionVectors, PvopMvError> {
        let candidates = self.grid.field_predictor_candidates(mb_row, mb_col)?;
        let predictor = crate::motion::predict_field_motion_vector(candidates);
        let pair = crate::motion::decode_field_motion_vector_pair(
            br,
            MvMode::Forward,
            self.vop_fcode_forward,
        )?;
        let mvs = crate::field_motion::reconstruct_field_motion_vectors_wrapped(
            pair,
            predictor.x,
            predictor.y,
            self.vop_fcode_forward,
        );
        self.grid
            .record_field(mb_row, mb_col, mvs.top, mvs.bottom)?;
        Ok(mvs)
    }

    /// §7.8.7.3: record an `mcsel == 1` S(GMC)-VOP macroblock's
    /// **averaged motion vector** into the predictor grid without
    /// consuming any bits.
    ///
    /// A global-motion-compensated macroblock transmits no local motion
    /// vectors, but §7.8.7.3 substitutes the averaged pel-wise warping
    /// vector ([`crate::motion::averaged_motion_vector`]) as the
    /// candidate predictor later macroblocks' §7.6.5 median consults.
    /// The driver records it as the macroblock's single 16×16 vector so
    /// the Figure 7-34 candidate gathering sees a *valid* neighbour.
    pub fn record_gmc_macroblock(
        &mut self,
        mb_row: usize,
        mb_col: usize,
        averaged_mv: MotionVector,
    ) -> Result<(), PvopMvError> {
        self.grid.record_one_mv(mb_row, mb_col, averaged_mv)?;
        Ok(())
    }

    /// 1-MV path (inter / inter+q). The predictor is the §7.6.5 median
    /// for block 0 (the Figure 7-34 "1-MV mode → top-left case" rule).
    fn decode_one_mv(
        &mut self,
        br: &mut BitReader<'_>,
        mb_row: usize,
        mb_col: usize,
    ) -> Result<MotionVector, PvopMvError> {
        let candidates = self.grid.predictor_candidates(mb_row, mb_col, 0)?;
        let predictor = predict_motion_vector(candidates);
        let delta = decode_motion_vector_delta(br, MvMode::Forward, self.vop_fcode_forward)?;
        let mv =
            reconstruct_motion_vector(delta, predictor.x, predictor.y, self.vop_fcode_forward)?;
        self.grid.record_one_mv(mb_row, mb_col, mv)?;
        Ok(mv)
    }

    /// 4-MV path (inter4v). Each block's predictor is gathered *after*
    /// the earlier blocks of the same macroblock have been recorded, so
    /// the in-MB candidates of Figure 7-34 (blocks 2/3/4 referencing
    /// blocks 1/2/3) are visible.
    fn decode_four_mv(
        &mut self,
        br: &mut BitReader<'_>,
        mb_row: usize,
        mb_col: usize,
    ) -> Result<[MotionVector; 4], PvopMvError> {
        let mut mvs = [MotionVector { x: 0, y: 0 }; LUMA_BLOCKS_PER_MB];
        // Seed the cell as a fully-decoded 4-MV macroblock with zero
        // vectors so the incremental in-MB candidate gather has a record
        // to read; each iteration overwrites one block's slot. (A block
        // not yet decoded reads as (0, 0), but Figure 7-34 only ever
        // points an in-MB candidate at an *earlier* block, so no
        // not-yet-decoded slot is ever consulted.)
        self.grid.record_four_mv(mb_row, mb_col, mvs)?;
        for block_index in 0..LUMA_BLOCKS_PER_MB {
            let candidates = self
                .grid
                .predictor_candidates(mb_row, mb_col, block_index)?;
            let predictor = predict_motion_vector(candidates);
            let delta = decode_motion_vector_delta(br, MvMode::Forward, self.vop_fcode_forward)?;
            let mv =
                reconstruct_motion_vector(delta, predictor.x, predictor.y, self.vop_fcode_forward)?;
            mvs[block_index] = mv;
            // Re-record with the freshly-decoded block so the next
            // block's in-MB candidate gather sees it.
            self.grid.record(
                mb_row,
                mb_col,
                MbMvRecord {
                    content: MbMv::FourMv(mvs),
                    transparent: [false; 4],
                },
            )?;
        }
        Ok(mvs)
    }
}

/// Interpolate one `w × h` luminance prediction block on the sub-pel
/// grid `mode` selects: §7.6.2.1 half-sample bilinear or §7.6.2.2
/// quarter-sample FIR + bilinear (with per-block boundary mirroring).
// One argument per §7.6.2 interpolation input, mirroring the two
// wrapped primitives' signatures.
#[allow(clippy::too_many_arguments)]
fn interpolate_luma_block_into<S: Sample>(
    reference: &crate::half_sample::ReferenceVop<'_, S>,
    mv: MotionVector,
    origin_x: i32,
    origin_y: i32,
    w: usize,
    h: usize,
    vop_rounding_type: u8,
    mode: crate::bvop_prediction::BVopSampleMode,
    out: &mut [S],
) {
    match mode {
        crate::bvop_prediction::BVopSampleMode::HalfPel => {
            crate::half_sample::interpolate_block_into(
                reference,
                mv.x,
                mv.y,
                origin_x,
                origin_y,
                w,
                h,
                vop_rounding_type,
                out,
            );
        }
        crate::bvop_prediction::BVopSampleMode::QuarterPel { bits_per_pixel } => {
            crate::quarter_sample::interpolate_block_qpel_into_any(
                reference,
                mv.x,
                mv.y,
                origin_x,
                origin_y,
                w,
                h,
                vop_rounding_type,
                bits_per_pixel,
                out,
            );
        }
    }
}

/// Generate the §7.6.2 16×16 luminance prediction block for one decoded
/// progressive P-VOP macroblock, sub-pel interpolated from a reference
/// plane.
///
/// This is the bridge from the [`MvDriver`]'s decoded motion vector(s)
/// to a concrete predicted block — the §7.6.2.1 half-sample path when
/// `mode` is [`BVopSampleMode::HalfPel`](crate::bvop_prediction::BVopSampleMode::HalfPel),
/// or the §7.6.2.2 quarter-sample path (8-tap FIR + bilinear, per-block
/// boundary mirroring) when the VOL coded `quarter_sample == 1`. It
/// dispatches on the [`PvopMbMotion`] the driver returned:
///
/// * [`PvopMbMotion::Skipped`] → a zero-MV 16×16 block (the §7.6.2
///   skipped-MB copy of the co-located reference samples, MV `(0, 0)`).
/// * [`PvopMbMotion::OneMv`] → one 16×16 interpolation with the
///   single MV.
/// * [`PvopMbMotion::FourMv`] → four 8×8 interpolations, one per
///   Figure 6-8 luminance sub-block, tiled into the 16×16 output. Block
///   `i`'s 8×8 origin is `(mb_x + 8*(i & 1), mb_y + 8*(i >> 1))`.
/// * [`PvopMbMotion::Intra`] → `None`: an intra macroblock carries no
///   motion-compensated prediction (its samples come from the §7.4
///   intra texture path, not §7.6.2).
///
/// `mb_x` / `mb_y` are the macroblock's top-left luma pixel coordinates
/// in the current VOP (`16 * mb_col`, `16 * mb_row`). The MVs are taken
/// in the §7.6.3 unitless-integer representation matching `mode`
/// (half-sample units when `quarter_sample == 0`, quarter-sample units
/// when `quarter_sample == 1`). Returns a row-major `[u8; 256]` 16×16
/// block (length 256), laid out `block[16*j + i]`.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn predict_luma_macroblock<S: Sample>(
    motion: PvopMbMotion,
    reference: &crate::half_sample::ReferenceVop<'_, S>,
    mb_x: i32,
    mb_y: i32,
    vop_rounding_type: u8,
    mode: crate::bvop_prediction::BVopSampleMode,
) -> Option<Vec<S>> {
    match motion {
        PvopMbMotion::Intra => None,
        PvopMbMotion::Skipped => {
            let mut out = vec![S::ZERO; 256];
            interpolate_luma_block_into(
                reference,
                MotionVector { x: 0, y: 0 },
                mb_x,
                mb_y,
                16,
                16,
                vop_rounding_type,
                mode,
                &mut out,
            );
            Some(out)
        }
        PvopMbMotion::OneMv(mv) => {
            let mut out = vec![S::ZERO; 256];
            interpolate_luma_block_into(
                reference,
                mv,
                mb_x,
                mb_y,
                16,
                16,
                vop_rounding_type,
                mode,
                &mut out,
            );
            Some(out)
        }
        PvopMbMotion::FourMv(mvs) => {
            let mut out = vec![S::ZERO; 256];
            let mut tile = vec![S::ZERO; 64];
            for (i, mv) in mvs.iter().enumerate() {
                let bx = mb_x + 8 * (i as i32 & 1);
                let by = mb_y + 8 * (i as i32 >> 1);
                interpolate_luma_block_into(
                    reference,
                    *mv,
                    bx,
                    by,
                    8,
                    8,
                    vop_rounding_type,
                    mode,
                    &mut tile,
                );
                let dst_col = 8 * (i & 1);
                let dst_row = 8 * (i >> 1);
                for r in 0..8 {
                    let dst = (dst_row + r) * 16 + dst_col;
                    out[dst..dst + 8].copy_from_slice(&tile[r * 8..r * 8 + 8]);
                }
            }
            Some(out)
        }
    }
}

/// Derive the §6.1.3.4 / §7.6.5 chrominance motion vector for one
/// decoded progressive P-VOP macroblock from its luminance motion
/// vector(s).
///
/// For 4:2:0 the chroma MV is the §7.6.5 `sum / 2K` reduction of the `K`
/// contributing luminance sub-block vectors
/// ([`chroma_mv_from_luma_blocks`], half-sample units):
///
/// * [`PvopMbMotion::Skipped`] → `(0, 0)` (a skipped MB's chroma is the
///   co-located reference, MV zero).
/// * [`PvopMbMotion::OneMv`] → `K = 1`: the chroma MV is the single luma
///   MV reduced by `sum / 2`.
/// * [`PvopMbMotion::FourMv`] → `K = 4`: the four luma MVs summed and
///   reduced by `sum / 8`.
/// * [`PvopMbMotion::Intra`] → `None`.
///
/// The MVs are taken in the unitless-integer representation matching
/// `mode`. In quarter-sample mode §7.6.5 divides each vector by 2
/// before the summation — the sum then sits on a finer grid, handled
/// by [`crate::chroma_mv::chroma_mv_from_luma_blocks_qpel`] — so the
/// returned chroma MV is **always** in half-sample units, ready for
/// the §7.6.2.1 chroma interpolation (§7.6.2.2 applies to luminance
/// only). Returns `None` for an intra macroblock.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn chroma_mv_for_macroblock(
    motion: PvopMbMotion,
    mode: crate::bvop_prediction::BVopSampleMode,
) -> Option<MotionVector> {
    let derive = |mvs: &[MotionVector]| match mode {
        crate::bvop_prediction::BVopSampleMode::HalfPel => {
            crate::chroma_mv::chroma_mv_from_luma_blocks(mvs).ok()
        }
        crate::bvop_prediction::BVopSampleMode::QuarterPel { .. } => {
            crate::chroma_mv::chroma_mv_from_luma_blocks_qpel(mvs).ok()
        }
    };
    match motion {
        PvopMbMotion::Intra => None,
        PvopMbMotion::Skipped => Some(MotionVector { x: 0, y: 0 }),
        PvopMbMotion::OneMv(mv) => derive(&[mv]),
        PvopMbMotion::FourMv(mvs) => derive(&mvs),
    }
}

/// Generate the §7.6.2 8×8 chrominance prediction block (one of Cb /
/// Cr) for one decoded progressive 4:2:0 P-VOP macroblock, half-sample
/// interpolated from a chroma reference plane.
///
/// The chroma MV is derived from the decoded [`PvopMbMotion`] via
/// [`chroma_mv_for_macroblock`] (§7.6.5 `sum / 2K`), then one 8×8
/// [`interpolate_block`] samples the chroma reference. `cmb_x` / `cmb_y`
/// are the macroblock's top-left **chroma** pixel coordinates (`8 *
/// mb_col`, `8 * mb_row` for 4:2:0). Returns a row-major `[u8; 64]`
/// block, or `None` for an intra macroblock (no §7.6.2 prediction).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn predict_chroma_macroblock<S: Sample>(
    motion: PvopMbMotion,
    reference: &crate::half_sample::ReferenceVop<'_, S>,
    cmb_x: i32,
    cmb_y: i32,
    vop_rounding_type: u8,
    mode: crate::bvop_prediction::BVopSampleMode,
) -> Option<Vec<S>> {
    let mv = chroma_mv_for_macroblock(motion, mode)?;
    Some(crate::half_sample::interpolate_block(
        reference,
        mv.x,
        mv.y,
        cmb_x,
        cmb_y,
        8,
        8,
        vop_rounding_type,
    ))
}

/// Build the §7.6.2 motion-compensated prediction macroblock
/// `p[y][x]` (16×16 luma + 8×8 Cb + 8×8 Cr, 4:2:0) for one decoded
/// progressive P-VOP macroblock, ready as the §7.3 step-2 input to
/// [`crate::reconstruct::reconstruct_inter_macroblock`].
///
/// This is the bridge between the [`MvDriver`]'s decoded
/// [`PvopMbMotion`] and the §7.3 reconstruction layer: where
/// [`predict_luma_macroblock`] / [`predict_chroma_macroblock`] emit
/// flat `Vec<u8>` blocks (useful for direct blit), this function packs
/// the same §7.6.2.1 half-sample interpolation results into the
/// row-major [`InterPredictionMacroblock`] `[[i32; …]; …]` shape that
/// [`reconstruct_inter_macroblock`](crate::reconstruct::reconstruct_inter_macroblock)
/// adds the §7.4 residual to.
///
/// * `luma_ref` is the previous reconstructed VOP's luma plane; `cb_ref`
///   / `cr_ref` are its two 4:2:0 chroma planes.
/// * `mb_x` / `mb_y` are the macroblock's top-left **luma** pixel
///   coordinates in the current VOP (`16 * mb_col`, `16 * mb_row`); the
///   chroma origin is `(mb_x / 2, mb_y / 2)` per §6.1.3.4 4:2:0
///   sub-sampling.
/// * MVs are in half-sample units (the progressive `quarter_sample == 0`
///   path); the chroma MV is the §7.6.5 `sum / 2K` reduction
///   ([`chroma_mv_for_macroblock`]).
///
/// Returns [`None`] for an intra macroblock (it carries no §7.6.2
/// prediction — its samples come from the §7.4 intra texture path).
// The §7.6.2 / §7.3 inputs map one-for-one; see reconstruct_pvop_macroblock.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn predict_inter_macroblock<S: Sample>(
    motion: PvopMbMotion,
    luma_ref: &crate::half_sample::ReferenceVop<'_, S>,
    cb_ref: &crate::half_sample::ReferenceVop<'_, S>,
    cr_ref: &crate::half_sample::ReferenceVop<'_, S>,
    mb_x: i32,
    mb_y: i32,
    vop_rounding_type: u8,
    mode: crate::bvop_prediction::BVopSampleMode,
) -> Option<crate::reconstruct::InterPredictionMacroblock> {
    use crate::reconstruct::{
        InterPredictionMacroblock, MACROBLOCK_CHROMA_SIDE, MACROBLOCK_LUMA_SIDE,
    };

    if matches!(motion, PvopMbMotion::Intra) {
        return None;
    }

    let luma_flat = predict_luma_macroblock(motion, luma_ref, mb_x, mb_y, vop_rounding_type, mode)?;

    let cmb_x = mb_x / 2;
    let cmb_y = mb_y / 2;
    let cb_flat = predict_chroma_macroblock(motion, cb_ref, cmb_x, cmb_y, vop_rounding_type, mode)?;
    let cr_flat = predict_chroma_macroblock(motion, cr_ref, cmb_x, cmb_y, vop_rounding_type, mode)?;

    let mut out = InterPredictionMacroblock::zero();
    for y in 0..MACROBLOCK_LUMA_SIDE {
        for x in 0..MACROBLOCK_LUMA_SIDE {
            out.luma[y][x] = luma_flat[y * MACROBLOCK_LUMA_SIDE + x].working();
        }
    }
    for y in 0..MACROBLOCK_CHROMA_SIDE {
        for x in 0..MACROBLOCK_CHROMA_SIDE {
            out.cb[y][x] = cb_flat[y * MACROBLOCK_CHROMA_SIDE + x].working();
            out.cr[y][x] = cr_flat[y * MACROBLOCK_CHROMA_SIDE + x].working();
        }
    }
    Some(out)
}

/// Fully reconstruct one progressive P-VOP **inter** macroblock
/// end-to-end: §7.6.2 motion-compensated prediction
/// ([`predict_inter_macroblock`]) plus the §7.3 step-2 add of the §7.4
/// residual and the step-3 `[0, 2^bpp - 1]` display clip
/// ([`reconstruct_inter_macroblock`](crate::reconstruct::reconstruct_inter_macroblock)).
///
/// This is the single call that closes the progressive-P-VOP
/// motion-compensation path: given a [`MvDriver`]-decoded
/// [`PvopMbMotion`], the previous reconstructed VOP's three planes, and
/// the macroblock's already-decoded §7.4 residual, it produces the
/// `d[y][x]` [`ReconstructedMacroblock`] ready to blit into the current
/// VOP's frame buffer.
///
/// * `motion` — the driver's per-MB outcome (`OneMv` / `FourMv` /
///   `Skipped`). A `Skipped` MB has a zero residual *and* a zero MV, so
///   the caller passes a zero `residual`; the result is the co-located
///   reference samples.
/// * `residual` — the §7.4 inverse-quantised + inverse-transformed
///   signed residual `f[y][x]` for this macroblock.
/// * `mb_x` / `mb_y` — top-left **luma** pixel coordinates (`16 *
///   mb_col`, `16 * mb_row`).
/// * `bits_per_pixel` — §6.3.3 `bits_per_pixel` (8 unless `not_8_bit`).
///
/// Returns [`None`] for an intra macroblock — an intra MB is
/// reconstructed by the §7.4 intra texture path + the §7.3 step-1
/// `d = f` (see [`reconstruct_intra_macroblock`](crate::reconstruct::reconstruct_intra_macroblock)),
/// not this motion-compensated path.
//
// Each argument is a distinct §7.6.2 / §7.3 input (the decoded motion,
// the three reference planes, the residual, the MB origin pair, plus the
// VOP-level rounding-control bit and bit-depth). Bundling them into a
// struct would add a shim layer without simplifying the call site.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn reconstruct_pvop_macroblock<S: Sample>(
    motion: PvopMbMotion,
    luma_ref: &crate::half_sample::ReferenceVop<'_, S>,
    cb_ref: &crate::half_sample::ReferenceVop<'_, S>,
    cr_ref: &crate::half_sample::ReferenceVop<'_, S>,
    residual: &crate::block::InterMacroblock,
    mb_x: i32,
    mb_y: i32,
    vop_rounding_type: u8,
    mode: crate::bvop_prediction::BVopSampleMode,
    bits_per_pixel: u32,
) -> Option<crate::reconstruct::ReconstructedMacroblock> {
    let prediction = predict_inter_macroblock(
        motion,
        luma_ref,
        cb_ref,
        cr_ref,
        mb_x,
        mb_y,
        vop_rounding_type,
        mode,
    )?;
    Some(crate::reconstruct::reconstruct_inter_macroblock(
        &prediction,
        residual,
        bits_per_pixel,
    ))
}


