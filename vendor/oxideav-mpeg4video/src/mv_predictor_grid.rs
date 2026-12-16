//! §7.6.5 / Figure 7-34 spatial motion-vector predictor candidate
//! gathering.
//!
//! [`crate::motion::predict_motion_vector`] computes the median of three
//! caller-supplied candidate predictors (`MV1`, `MV2`, `MV3`). This
//! module gathers those three candidates from the already-decoded
//! spatial neighbourhood per the per-current-block layout of
//! Figure 7-34.
//!
//! ## Spec references
//!
//! All numeric values, block-position rules, and validity-substitution
//! rules come from ISO/IEC 14496-2:2004 (3rd edition) and the in-repo
//! ASCII transcription of Figure 7-34
//! (`docs/video/mpeg4-visual/figure-7-34-mv-predictor-layout.md`):
//!
//! * §7.6.5 (printed page 283) — the four candidate-validity
//!   substitution rules and the boundary-substitution rule that treats
//!   any neighbour outside the current VOP / video packet / GOB as
//!   transparent.
//! * Figure 7-34 (printed page 284) — the spatial position of `MV1`,
//!   `MV2`, `MV3` for each of the four 8x8 luminance blocks of the
//!   current macroblock.
//! * §6.1.3.4 / Figure 6-8 — the 4-block luminance numbering
//!   (`block 1 = top-left`, `block 2 = top-right`, `block 3 =
//!   bottom-left`, `block 4 = bottom-right`).
//! * §7.6.5 (printed page 283, paragraph above Figure 7-34) — "when
//!   only one motion vector is present for the whole macroblock
//!   ... the top-left case is used for the single MV of the
//!   macroblock."
//!
//! ## Block-position lookup table (Figure 7-34)
//!
//! For each current 8x8 block in macroblock `(R, C)`, the three
//! candidates resolve to the following luminance-sub-block positions in
//! the `(2 * mb_rows) x (2 * mb_cols)` per-block sub-grid:
//!
//! ```text
//! current block  (0-indexed i ∈ 0..=3, Figure 6-8)
//!   |  current sub-grid pos
//!   |    | MV1                | MV2                | MV3                |
//!   +----+--------------------+--------------------+--------------------+
//!   |  0 | (2R   , 2C-1)      | (2R-1, 2C  )       | (2R-1, 2C+2)       |
//!   |  1 | (2R   , 2C  )      | (2R-1, 2C+1)       | (2R-1, 2C+2)       |
//!   |  2 | (2R+1, 2C-1)       | (2R  , 2C  )       | (2R  , 2C+1)       |
//!   |  3 | (2R+1, 2C  )       | (2R  , 2C  )       | (2R  , 2C+1)       |
//! ```
//!
//! Read against the ASCII transcription of Figure 7-34:
//!
//! * Block 1 (`i = 0`, TL of current MB) — MV1 is the top-right
//!   sub-block of the MB to the left, MV2 is the bottom-left sub-block
//!   of the MB above, MV3 is the bottom-left sub-block of the MB
//!   above-right (the second column-step right of MV2 in the figure
//!   moves into the next macroblock).
//! * Block 2 (`i = 1`, TR of current MB) — MV1 is block 1 of the
//!   current MB (the sub-block to its immediate left), MV2 is the
//!   bottom-right sub-block of the MB above (directly above block 2),
//!   MV3 is the bottom-left sub-block of the MB above-right.
//! * Block 3 (`i = 2`, BL of current MB) — MV1 is the bottom-right
//!   sub-block of the MB to the left, MV2 is block 1 of the current MB
//!   (directly above block 3), MV3 is block 2 of the current MB
//!   (above-right of block 3).
//! * Block 4 (`i = 3`, BR of current MB) — all three candidates are
//!   inside the current MB: MV1 = block 3 (left of block 4), MV2 =
//!   block 1, MV3 = block 2. The figure places MV2 at the TL position
//!   and MV3 at the TR position of the current MB; together with MV1
//!   at the BL position they tile the current MB around the BR-corner
//!   current block.
//!
//! ## Validity / substitution
//!
//! After resolving the three sub-grid positions a candidate is
//! `Some(MotionVector)` when its luminance sub-block carries a
//! valid (non-transparent) motion vector inside the current VOP +
//! video packet + GOB, and [`None`] otherwise. The boundary cases
//! collapse into [`None`] via:
//!
//! * a negative sub-grid coordinate (off the top / left of the VOP);
//! * a sub-grid coordinate beyond `2 * mb_rows` / `2 * mb_cols` (off
//!   the bottom / right of the VOP); or
//! * a recorded [`MbMv::Absent`] for the containing macroblock (the
//!   caller's signal for "MB outside the current video packet /
//!   GOB" or "transparent MB"); or
//! * a per-block transparency mask bit set.
//!
//! The §7.6.5 four substitution rules (one invalid → zero, two
//! invalid → the third's value, three invalid → all zero) are applied
//! by [`crate::motion::predict_motion_vector`] on the gathered
//! `[Option<MotionVector>; 3]` triple, so this module's contract is
//! "supply `None` where appropriate, supply `Some(MV)` otherwise."

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::motion::{FieldPredCandidate, MotionVector};

/// `Div2Round(x) = (x >> 1) | (x & 1)` (§7.7.2.1) — the averaging-rounding
/// operator that maps a field-predicted neighbour's two field motion
/// vectors onto a single frame-mode candidate vector for the §7.6.5
/// median predictor (Figure 7-47). Duplicated here so the grid layer has
/// no dependency on the field-MC module, matching the same `const fn` in
/// [`crate::motion`].
const fn div2_round(x: i32) -> i32 {
    (x >> 1) | (x & 1)
}

/// The motion-vector content of one macroblock recorded in
/// [`MvGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum MbMv {
    /// The macroblock is outside the current VOP / video packet / GOB
    /// or is wholly transparent / not-yet-decoded. Every sub-block
    /// query against the four contained positions returns [`None`].
    Absent,
    /// The macroblock has a single 16x16 motion vector — Figure 7-34's
    /// "1-MV" path. The same vector is reported for all four sub-block
    /// positions inside the macroblock.
    OneMv(MotionVector),
    /// The macroblock has four 8x8 motion vectors (inter4v / 4-MV
    /// mode). Indexing follows Figure 6-8: `[block 1 (TL, i=0), block 2
    /// (TR, i=1), block 3 (BL, i=2), block 4 (BR, i=3)]`.
    FourMv([MotionVector; 4]),
    /// The macroblock is field predicted (§7.7.2.1) — it carries a top
    /// (`MV f1`) and a bottom (`MV f2`) field motion vector. When this
    /// macroblock is queried as a §7.6.5 frame-mode neighbour
    /// ([`MvGrid::predictor_candidates`]) the spec maps it to a single
    /// frame vector via `Div2Round(MVf1 + MVf2)` (§7.7.2.1 CASE 2 /
    /// Figure 7-47, also the §7.6.6 OBMC rule for an adjacent
    /// field-predicted MB); when queried by the field-MV predictor
    /// ([`MvGrid::field_predictor_candidates`]) it surfaces both field
    /// vectors so [`crate::motion::predict_field_motion_vector`] can
    /// apply CASE 2 / CASE 3 itself.
    Field {
        /// Top-field motion vector (`MV f1`).
        top: MotionVector,
        /// Bottom-field motion vector (`MV f2`).
        bottom: MotionVector,
    },
}

/// 1-MV vs 4-MV mode plus the per-luma-block transparency mask of a
/// macroblock — what [`MvGrid::record`] needs from the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct MbMvRecord {
    /// The macroblock-level motion-vector content.
    pub content: MbMv,
    /// Per-luma-sub-block transparency mask. A `true` entry marks the
    /// 8x8 block as transparent (and therefore a [`None`] candidate
    /// when queried as MV1 / MV2 / MV3 by a later block's predictor).
    /// Indexing follows Figure 6-8 luminance ordering, matching
    /// [`MbMv::FourMv`].
    pub transparent: [bool; 4],
}

impl MbMvRecord {
    /// Convenience constructor for a 1-MV macroblock with all four
    /// blocks opaque.
    pub fn one_mv(mv: MotionVector) -> Self {
        Self {
            content: MbMv::OneMv(mv),
            transparent: [false; 4],
        }
    }

    /// Convenience constructor for a 4-MV macroblock with all four
    /// blocks opaque.
    pub fn four_mv(mvs: [MotionVector; 4]) -> Self {
        Self {
            content: MbMv::FourMv(mvs),
            transparent: [false; 4],
        }
    }

    /// Convenience constructor for a field-predicted macroblock
    /// (§7.7.2.1) with all four blocks opaque. `top` is the top-field
    /// motion vector (`MV f1`), `bottom` the bottom-field motion vector
    /// (`MV f2`).
    pub fn field(top: MotionVector, bottom: MotionVector) -> Self {
        Self {
            content: MbMv::Field { top, bottom },
            transparent: [false; 4],
        }
    }

    /// Convenience constructor for an [`MbMv::Absent`] macroblock —
    /// e.g. an out-of-VOP boundary fill or a transparent macroblock.
    pub fn absent() -> Self {
        Self {
            content: MbMv::Absent,
            transparent: [true; 4],
        }
    }
}

/// Per-VOP storage of decoded luminance-block motion vectors for the
/// §7.6.5 spatial predictor.
///
/// Sized `mb_rows x mb_cols` macroblocks; each macroblock holds an
/// [`MbMvRecord`]. The `record_*` setters update one macroblock; the
/// `predictor_candidates` query resolves the three Figure 7-34
/// positions for a given current block back into a
/// `[Option<MotionVector>; 3]` ready to feed into
/// [`crate::motion::predict_motion_vector`].
#[derive(Debug, Clone)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct MvGrid {
    mb_rows: usize,
    mb_cols: usize,
    /// Per-macroblock record. Cell `r * mb_cols + c` is MB at
    /// `(r, c)`. Every cell starts [`MbMv::Absent`] so blocks decoded
    /// before any neighbour was recorded see [`None`] across the
    /// board.
    cells: Vec<MbMvRecord>,
}

/// The four §6.1.3.4 / Figure 6-8 luminance sub-blocks per macroblock.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const LUMA_BLOCKS_PER_MB: usize = 4;

/// `MvGrid` errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MvGridError {
    /// `mb_row` was `>= mb_rows`.
    RowOutOfBounds {
        /// The supplied `mb_row`.
        mb_row: usize,
        /// The grid's row count.
        mb_rows: usize,
    },
    /// `mb_col` was `>= mb_cols`.
    ColOutOfBounds {
        /// The supplied `mb_col`.
        mb_col: usize,
        /// The grid's column count.
        mb_cols: usize,
    },
    /// `block_index` was `>= 4`. Only the four Figure 6-8 luminance
    /// sub-block indices `0..=3` are supported.
    InvalidBlockIndex(usize),
}

impl core::fmt::Display for MvGridError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::RowOutOfBounds { mb_row, mb_rows } => write!(
                f,
                "mv-grid row {mb_row} is out of bounds (grid has {mb_rows} rows)"
            ),
            Self::ColOutOfBounds { mb_col, mb_cols } => write!(
                f,
                "mv-grid col {mb_col} is out of bounds (grid has {mb_cols} cols)"
            ),
            Self::InvalidBlockIndex(i) => write!(
                f,
                "block_index {i} is not a Figure 6-8 luminance sub-block (0..=3)"
            ),
        }
    }
}


impl MvGrid {
    /// Allocate an empty grid of `mb_rows x mb_cols` macroblocks.
    /// Every cell starts [`MbMv::Absent`].
    pub fn new(mb_rows: usize, mb_cols: usize) -> Self {
        Self {
            mb_rows,
            mb_cols,
            cells: vec![MbMvRecord::absent(); mb_rows.saturating_mul(mb_cols)],
        }
    }

    /// Number of macroblock rows in the VOP.
    #[inline]
    pub fn mb_rows(&self) -> usize {
        self.mb_rows
    }

    /// Number of macroblock columns in the VOP.
    #[inline]
    pub fn mb_cols(&self) -> usize {
        self.mb_cols
    }

    #[inline]
    fn cell_index(&self, mb_row: usize, mb_col: usize) -> usize {
        mb_row * self.mb_cols + mb_col
    }

    /// Borrow the macroblock record at `(mb_row, mb_col)`. Returns
    /// `None` for out-of-grid coordinates.
    pub fn get(&self, mb_row: usize, mb_col: usize) -> Option<&MbMvRecord> {
        if mb_row >= self.mb_rows || mb_col >= self.mb_cols {
            return None;
        }
        Some(&self.cells[self.cell_index(mb_row, mb_col)])
    }

    /// Record a macroblock's MV content + per-block transparency mask
    /// at `(mb_row, mb_col)`. Subsequent [`predictor_candidates`][Self::predictor_candidates]
    /// queries see this MB as the appropriate `MV1` / `MV2` / `MV3`
    /// neighbour for blocks decoded later in raster order.
    pub fn record(
        &mut self,
        mb_row: usize,
        mb_col: usize,
        record: MbMvRecord,
    ) -> Result<(), MvGridError> {
        if mb_row >= self.mb_rows {
            return Err(MvGridError::RowOutOfBounds {
                mb_row,
                mb_rows: self.mb_rows,
            });
        }
        if mb_col >= self.mb_cols {
            return Err(MvGridError::ColOutOfBounds {
                mb_col,
                mb_cols: self.mb_cols,
            });
        }
        let idx = self.cell_index(mb_row, mb_col);
        self.cells[idx] = record;
        Ok(())
    }

    /// Convenience wrapper for [`Self::record`] with a fully-opaque
    /// 1-MV macroblock.
    pub fn record_one_mv(
        &mut self,
        mb_row: usize,
        mb_col: usize,
        mv: MotionVector,
    ) -> Result<(), MvGridError> {
        self.record(mb_row, mb_col, MbMvRecord::one_mv(mv))
    }

    /// Convenience wrapper for [`Self::record`] with a fully-opaque
    /// 4-MV macroblock. The four sub-block MVs are indexed per
    /// Figure 6-8 (`[TL, TR, BL, BR]`).
    pub fn record_four_mv(
        &mut self,
        mb_row: usize,
        mb_col: usize,
        mvs: [MotionVector; LUMA_BLOCKS_PER_MB],
    ) -> Result<(), MvGridError> {
        self.record(mb_row, mb_col, MbMvRecord::four_mv(mvs))
    }

    /// Convenience wrapper for [`Self::record`] with a fully-opaque
    /// field-predicted macroblock (§7.7.2.1). `top` is the top-field
    /// motion vector (`MV f1`), `bottom` the bottom-field motion vector
    /// (`MV f2`).
    pub fn record_field(
        &mut self,
        mb_row: usize,
        mb_col: usize,
        top: MotionVector,
        bottom: MotionVector,
    ) -> Result<(), MvGridError> {
        self.record(mb_row, mb_col, MbMvRecord::field(top, bottom))
    }

    /// Convenience wrapper for [`Self::record`] writing an
    /// [`MbMv::Absent`] entry — the §7.6.5 "treated as transparent"
    /// boundary substitution for macroblocks outside the current
    /// video packet / GOB.
    pub fn record_absent(&mut self, mb_row: usize, mb_col: usize) -> Result<(), MvGridError> {
        self.record(mb_row, mb_col, MbMvRecord::absent())
    }

    /// Resolve the motion vector at the luminance sub-grid position
    /// `(sub_row, sub_col)` if any.
    ///
    /// Returns [`None`] when the position falls outside the VOP, when
    /// the containing macroblock is [`MbMv::Absent`], or when the
    /// per-block transparency mask marks the position transparent.
    /// The sub-grid is `(2 * mb_rows) x (2 * mb_cols)`; sub-grid
    /// `(0, 0)` is block 1 (TL) of MB `(0, 0)`.
    fn sub_block_mv(&self, sub_row: isize, sub_col: isize) -> Option<MotionVector> {
        if sub_row < 0 || sub_col < 0 {
            return None;
        }
        let sub_row = sub_row as usize;
        let sub_col = sub_col as usize;
        if sub_row >= 2 * self.mb_rows || sub_col >= 2 * self.mb_cols {
            return None;
        }
        let mb_row = sub_row / 2;
        let mb_col = sub_col / 2;
        // sub_row / sub_col bit-0 picks the row / col within the MB.
        // Figure 6-8 numbering: index = 2 * row_bit + col_bit.
        let row_bit = sub_row & 1;
        let col_bit = sub_col & 1;
        let block_idx = 2 * row_bit + col_bit;
        let cell = &self.cells[self.cell_index(mb_row, mb_col)];
        if cell.transparent[block_idx] {
            return None;
        }
        match cell.content {
            MbMv::Absent => None,
            MbMv::OneMv(mv) => Some(mv),
            MbMv::FourMv(mvs) => Some(mvs[block_idx]),
            // §7.7.2.1 CASE 2 / Figure 7-47: when a field-predicted MB
            // is consulted as a frame-mode neighbour, its candidate
            // vector is `Div2Round(MVf1 + MVf2)` per component, mapping
            // both field offsets onto the half-/quarter-pel grid.
            MbMv::Field { top, bottom } => Some(MotionVector {
                x: div2_round(top.x + bottom.x),
                y: div2_round(top.y + bottom.y),
            }),
        }
    }

    /// Resolve the §7.7.2.1 field-MV candidate at luminance sub-grid
    /// position `(sub_row, sub_col)`.
    ///
    /// Unlike [`Self::sub_block_mv`] this preserves a field-predicted
    /// neighbour's two field motion vectors instead of collapsing them
    /// with `Div2Round`: the field-MV predictor
    /// ([`crate::motion::predict_field_motion_vector`]) needs the raw
    /// pair so it can apply the CASE 2 / CASE 3 mapping itself. A
    /// frame-predicted neighbour (`OneMv`, or the per-position sub-block
    /// of a `FourMv`) maps to [`FieldPredCandidate::Frame`]; an absent /
    /// transparent / out-of-VOP neighbour maps to
    /// [`FieldPredCandidate::Invalid`].
    fn field_candidate_at(&self, sub_row: isize, sub_col: isize) -> FieldPredCandidate {
        if sub_row < 0 || sub_col < 0 {
            return FieldPredCandidate::Invalid;
        }
        let sub_row = sub_row as usize;
        let sub_col = sub_col as usize;
        if sub_row >= 2 * self.mb_rows || sub_col >= 2 * self.mb_cols {
            return FieldPredCandidate::Invalid;
        }
        let mb_row = sub_row / 2;
        let mb_col = sub_col / 2;
        let row_bit = sub_row & 1;
        let col_bit = sub_col & 1;
        let block_idx = 2 * row_bit + col_bit;
        let cell = &self.cells[self.cell_index(mb_row, mb_col)];
        if cell.transparent[block_idx] {
            return FieldPredCandidate::Invalid;
        }
        match cell.content {
            MbMv::Absent => FieldPredCandidate::Invalid,
            MbMv::OneMv(mv) => FieldPredCandidate::Frame(mv),
            // §7.7.2.1 CASE 1 / CASE 3: "If the candidate block i is in
            // four MV motion (8x8) mode, the 8x8 block motion vector
            // closest to the upper left block of the current MB is
            // used." The Figure 7-46 sub-grid position already names
            // that sub-block, so the frame vector at this slot is the
            // selected 8x8 vector.
            MbMv::FourMv(mvs) => FieldPredCandidate::Frame(mvs[block_idx]),
            MbMv::Field { top, bottom } => FieldPredCandidate::Field { top, bottom },
        }
    }

    /// Gather the three §7.6.5 / Figure 7-34 candidate predictors for
    /// the current 8x8 block at macroblock `(mb_row, mb_col)` and
    /// luminance-block index `block_index ∈ 0..=3` (Figure 6-8
    /// ordering). Returns a `[Option<MotionVector>; 3]` triple ready
    /// to feed into [`crate::motion::predict_motion_vector`], which
    /// applies the §7.6.5 four substitution rules.
    ///
    /// The "1-MV mode (and always when `short_video_header == 1`)
    /// uses the top-left case for the single MV of the macroblock"
    /// rule is the caller's responsibility — pass
    /// `block_index = 0` for a 1-MV current macroblock. The mapping
    /// is symmetric: a 1-MV neighbouring macroblock contributes the
    /// same MV to every sub-grid query inside it, so no special-casing
    /// is needed on the neighbour side.
    ///
    /// Returns [`MvGridError`] only when `mb_row` / `mb_col` /
    /// `block_index` is out of range; never reads outside the grid.
    pub fn predictor_candidates(
        &self,
        mb_row: usize,
        mb_col: usize,
        block_index: usize,
    ) -> Result<[Option<MotionVector>; 3], MvGridError> {
        if mb_row >= self.mb_rows {
            return Err(MvGridError::RowOutOfBounds {
                mb_row,
                mb_rows: self.mb_rows,
            });
        }
        if mb_col >= self.mb_cols {
            return Err(MvGridError::ColOutOfBounds {
                mb_col,
                mb_cols: self.mb_cols,
            });
        }
        if block_index >= LUMA_BLOCKS_PER_MB {
            return Err(MvGridError::InvalidBlockIndex(block_index));
        }
        let r = mb_row as isize;
        let c = mb_col as isize;
        let (p1, p2, p3) = match block_index {
            // Block 1 (TL, i = 0): MV1 = left-MB's TR sub-block;
            // MV2 = above-MB's BL sub-block; MV3 = above-right MB's
            // BL sub-block.
            0 => (
                (2 * r, 2 * c - 1),
                (2 * r - 1, 2 * c),
                (2 * r - 1, 2 * c + 2),
            ),
            // Block 2 (TR, i = 1): MV1 = current MB's block 1
            // (sub_row = 2r, sub_col = 2c); MV2 = above-MB's BR
            // sub-block (sub_row = 2r-1, sub_col = 2c+1); MV3 =
            // above-right MB's BL sub-block (sub_row = 2r-1,
            // sub_col = 2c+2).
            1 => (
                (2 * r, 2 * c),
                (2 * r - 1, 2 * c + 1),
                (2 * r - 1, 2 * c + 2),
            ),
            // Block 3 (BL, i = 2): MV1 = left-MB's BR sub-block
            // (sub_row = 2r+1, sub_col = 2c-1); MV2 = current MB's
            // block 1 (sub_row = 2r, sub_col = 2c); MV3 = current MB's
            // block 2 (sub_row = 2r, sub_col = 2c+1).
            2 => ((2 * r + 1, 2 * c - 1), (2 * r, 2 * c), (2 * r, 2 * c + 1)),
            // Block 4 (BR, i = 3): MV1 = current MB's block 3
            // (sub_row = 2r+1, sub_col = 2c); MV2 = current MB's
            // block 1 (sub_row = 2r, sub_col = 2c); MV3 = current
            // MB's block 2 (sub_row = 2r, sub_col = 2c+1).
            3 => ((2 * r + 1, 2 * c), (2 * r, 2 * c), (2 * r, 2 * c + 1)),
            _ => unreachable!(),
        };
        Ok([
            self.sub_block_mv(p1.0, p1.1),
            self.sub_block_mv(p2.0, p2.1),
            self.sub_block_mv(p3.0, p3.1),
        ])
    }

    /// Gather the three §7.7.2.1 / Figure 7-46 / Figure 7-47 candidate
    /// predictors for a **field-predicted** current macroblock at
    /// `(mb_row, mb_col)`, classified as [`FieldPredCandidate`]s ready to
    /// feed into [`crate::motion::predict_field_motion_vector`].
    ///
    /// A field-predicted macroblock forms one shared `(Px, Py)` predictor
    /// for both fields, so — unlike the per-8×8-block frame predictor —
    /// the field-MV predictor is queried once per macroblock. Figures
    /// 7-46 / 7-47 place the three candidates at the macroblock-level
    /// `MV1` (left), `MV2` (above), `MV3` (above-right) positions, which
    /// coincide with the §7.6.5 frame-mode layout for the top-left block
    /// (`block_index = 0`): `MV1` is the left MB's right-column sub-block,
    /// `MV2` the above MB's bottom-left sub-block, `MV3` the above-right
    /// MB's bottom-left sub-block (the §7.7.2.1 "8x8 block motion vector
    /// closest to the upper left block of the current MB" rule for a
    /// `FourMv` neighbour). Each resolved neighbour keeps its coding mode:
    ///
    /// * a frame-predicted neighbour (`OneMv`, or the selected 8×8
    ///   sub-block of a `FourMv`) → [`FieldPredCandidate::Frame`]
    ///   (CASE 1 / CASE 3 "frame motion vector for the macroblock");
    /// * a field-predicted neighbour → [`FieldPredCandidate::Field`] so
    ///   the predictor applies `Div2Round(MVf1 + MVf2)` itself
    ///   (CASE 2 / CASE 3);
    /// * an absent / transparent / out-of-VOP neighbour →
    ///   [`FieldPredCandidate::Invalid`] (the §7.6.5 validity rules then
    ///   apply inside [`crate::motion::predict_field_motion_vector`]).
    ///
    /// Whether the result is consumed as CASE 1 (no field neighbour),
    /// CASE 2 (frame-predicted current MB with ≥1 field neighbour) or
    /// CASE 3 (field-predicted current MB with ≥1 field neighbour) is the
    /// caller's dispatch; this query supplies the same classified triple
    /// for all three, and the predictor's mapping is identical across
    /// them.
    ///
    /// Returns [`MvGridError`] only when `mb_row` / `mb_col` is out of
    /// range; never reads outside the grid.
    pub fn field_predictor_candidates(
        &self,
        mb_row: usize,
        mb_col: usize,
    ) -> Result<[FieldPredCandidate; 3], MvGridError> {
        if mb_row >= self.mb_rows {
            return Err(MvGridError::RowOutOfBounds {
                mb_row,
                mb_rows: self.mb_rows,
            });
        }
        if mb_col >= self.mb_cols {
            return Err(MvGridError::ColOutOfBounds {
                mb_col,
                mb_cols: self.mb_cols,
            });
        }
        let r = mb_row as isize;
        let c = mb_col as isize;
        // Figure 7-46 / 7-47 macroblock-level positions — identical to
        // the §7.6.5 frame-mode block-0 (TL) layout: MV1 = left MB's TR
        // sub-block, MV2 = above MB's BL sub-block, MV3 = above-right
        // MB's BL sub-block.
        let p1 = (2 * r, 2 * c - 1);
        let p2 = (2 * r - 1, 2 * c);
        let p3 = (2 * r - 1, 2 * c + 2);
        Ok([
            self.field_candidate_at(p1.0, p1.1),
            self.field_candidate_at(p2.0, p2.1),
            self.field_candidate_at(p3.0, p3.1),
        ])
    }
}

/// Standalone helper: gather the Figure 7-34 candidate predictors for
/// the current block at `(mb_row, mb_col, block_index)` against the
/// supplied [`MvGrid`]. Equivalent to
/// [`MvGrid::predictor_candidates`]; provided for symmetry with the
/// other `*_motion_vector` / `*_motion_vectors` free functions of
/// [`crate::motion`].
///
/// ```
/// use oxideav_mpeg4video::{
///     gather_mv_predictor_candidates, predict_motion_vector, MotionVector, MvGrid,
/// };
///
/// // 2 x 2 macroblocks, all opaque, three 1-MV neighbours around MB (1, 1).
/// let mut grid = MvGrid::new(2, 2);
/// grid.record_one_mv(0, 0, MotionVector { x: 1, y: 2 }).unwrap();   // above-left
/// grid.record_one_mv(0, 1, MotionVector { x: 3, y: 4 }).unwrap();   // above
/// grid.record_one_mv(1, 0, MotionVector { x: 5, y: 6 }).unwrap();   // left
///
/// // We're decoding block 1 (TL) of MB (1, 1). MV3 here is the MB
/// // above-right of (1, 1) — out of the 2x2 grid, so None.
/// let candidates = gather_mv_predictor_candidates(&grid, 1, 1, 0).unwrap();
/// let predictor = predict_motion_vector(candidates);
/// // With one invalid candidate (MV3 = None) the §7.6.5 rule sets it
/// // to zero, and the median over {(5, 6), (3, 4), (0, 0)} → (3, 4).
/// assert_eq!(predictor, MotionVector { x: 3, y: 4 });
/// ```
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn gather_mv_predictor_candidates(
    grid: &MvGrid,
    mb_row: usize,
    mb_col: usize,
    block_index: usize,
) -> Result<[Option<MotionVector>; 3], MvGridError> {
    grid.predictor_candidates(mb_row, mb_col, block_index)
}

/// Standalone helper: gather the §7.7.2.1 / Figure 7-46 / 7-47
/// field-MV candidate predictors for the field-predicted current
/// macroblock at `(mb_row, mb_col)` against the supplied [`MvGrid`].
/// Equivalent to [`MvGrid::field_predictor_candidates`]; provided for
/// symmetry with [`gather_mv_predictor_candidates`].
///
/// ```
/// use oxideav_mpeg4video::{
///     gather_field_mv_predictor_candidates, predict_field_motion_vector,
///     FieldPredCandidate, MotionVector, MvGrid,
/// };
///
/// // 2 x 2 macroblocks: above-left frame, above field-predicted, left
/// // 1-MV; decoding the field-predicted MB at (1, 1).
/// let mut grid = MvGrid::new(2, 2);
/// grid.record_one_mv(1, 0, MotionVector { x: 4, y: 0 }).unwrap(); // left → MV1
/// grid
///     .record_field(
///         0,
///         1,
///         MotionVector { x: 6, y: 4 }, // top field
///         MotionVector { x: 2, y: 4 }, // bottom field
///     )
///     .unwrap(); // above → MV2 (field predicted)
/// // above-right MB (0, 2) is outside the 2x2 grid → MV3 Invalid.
/// let cands = gather_field_mv_predictor_candidates(&grid, 1, 1).unwrap();
/// assert_eq!(cands[0], FieldPredCandidate::Frame(MotionVector { x: 4, y: 0 }));
/// assert!(matches!(cands[1], FieldPredCandidate::Field { .. }));
/// assert_eq!(cands[2], FieldPredCandidate::Invalid);
/// // MV2 maps to (Div2Round(8), Div2Round(8)) = (4, 4); MV3 invalid →
/// // §7.6.5 rule sets it to zero; median over {(4,0), (4,4), (0,0)}.
/// let px_py = predict_field_motion_vector(cands);
/// assert_eq!(px_py, MotionVector { x: 4, y: 0 });
/// ```
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn gather_field_mv_predictor_candidates(
    grid: &MvGrid,
    mb_row: usize,
    mb_col: usize,
) -> Result<[FieldPredCandidate; 3], MvGridError> {
    grid.field_predictor_candidates(mb_row, mb_col)
}


