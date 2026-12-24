//! §7.6.6 Overlapped Motion Compensation (OBMC) for progressive
//! P- and S(GMC)-VOPs.
//!
//! Each pixel `p(i, j)` in an 8×8 luminance prediction block is a
//! weighted sum of three reference-frame fetches, divided by 8 with
//! rounding (§7.6.6 equation):
//!
//! ```text
//! p(i, j) = (q(i, j) * H0(i, j) + r(i, j) * H1(i, j) + s(i, j) * H2(i, j) + 4) // 8
//! ```
//!
//! where
//!
//! * `q(i, j) = p(i + MVx0, j + MVy0)` — the current block's MV (MV0);
//! * `r(i, j) = p(i + MVx1, j + MVy1)` — the "top-or-bottom" remote MV
//!   (MV1, selected per pixel by quadrant);
//! * `s(i, j) = p(i + MVx2, j + MVy2)` — the "left-or-right" remote MV
//!   (MV2, selected per pixel by quadrant).
//!
//! Per the §7.6.6 paragraph following the equation, MV1 is the motion
//! vector of the block above the current block for pixels in the
//! upper half (`j < 4`) and the motion vector of the block below for
//! pixels in the lower half (`j >= 4`); MV2 is the motion vector of
//! the block to the left for pixels in the left half (`i < 4`) and to
//! the right for pixels in the right half (`i >= 4`).
//!
//! The §7.6.6 prose lists four remote-MV substitution rules; see
//! [`RemoteBlockKind`] and `ObmcNeighbourhood::resolved_remote_mv`.
//!
//! H0/H1/H2 are the §7.6.6 weighting matrices transcribed from
//! Figures 7-35, 7-36 and 7-37 of ISO/IEC 14496-2:2004 (3rd edition).
//! Each cell sums `H0 + H1 + H2 = 8`, so flat (`q == r == s == C`)
//! reference samples produce `(8 * C + 4) / 8 == C`.
//!
//! ## Out of scope (this round)
//!
//! * The reference-frame sample fetch itself — the bilinear /
//!   half-sample interpolation of §7.6.2 is the caller's job. This
//!   module receives a sample-provider callback that yields one
//!   `u8` luma sample per `(MV, i, j)` triple.
//! * The §7.6.5 spatial-neighbourhood walk that gathers the four
//!   surrounding 8×8 blocks (above / below / left / right) from
//!   already-decoded MB grid. Figure 7-34 / Figure 6-8 mapping is
//!   the caller's responsibility (and remains a docs gap for the
//!   median-filter predictor — see crate docs).
//! * The 8×8 chrominance prediction. §7.6.6 only specifies OBMC for
//!   the luminance plane; the chrominance MVDCHR derivation and the
//!   Table 7-10..7-13 sub-pel modification belong in a later round.
//! * The S(GMC)-VOP mcsel-boundary disablement note — the caller
//!   passes [`ObmcConfig::enabled = false`] when crossing such a
//!   boundary and [`obmc_predict_block`] returns the bare MV0-only
//!   prediction unchanged.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// `OBMC_H0` / `OBMC_H1` / `OBMC_H2` are matched indexing-wise over
// the four-corner / four-edge / interior structure of an 8×8
// luminance block; index-into-multiple-arrays-by-`(j, i)` is clearer
// than `enumerate()` for the per-cell composition and the matrix
// shape-checks in the unit tests. (Same justification as `idct.rs`.)

/// Weighting matrix `H0` of Figure 7-35 — weights for the current
/// block's motion vector. Indexed as `H0[row][col]` = `H0(j, i)`.
///
/// Note the §7.6.6 equation parameterises the matrices as `H(i, j)`
/// "where `i, j` denote the column and row, respectively" — i.e. the
/// row index is `j` and the column index is `i`. The rust array is
/// laid out row-major in `j` and column-major within each row in
/// `i`, matching the visual layout of Figure 7-35.
pub const OBMC_H0: [[u8; 8]; 8] = [
    [4, 5, 5, 5, 5, 5, 5, 4],
    [5, 5, 5, 5, 5, 5, 5, 5],
    [5, 5, 6, 6, 6, 6, 5, 5],
    [5, 5, 6, 6, 6, 6, 5, 5],
    [5, 5, 6, 6, 6, 6, 5, 5],
    [5, 5, 6, 6, 6, 6, 5, 5],
    [5, 5, 5, 5, 5, 5, 5, 5],
    [4, 5, 5, 5, 5, 5, 5, 4],
];

/// Weighting matrix `H1` of Figure 7-36 — weights for the
/// above-or-below remote MV (`MV1`). Same `(j, i)` indexing as
/// [`OBMC_H0`].
pub const OBMC_H1: [[u8; 8]; 8] = [
    [2, 2, 2, 2, 2, 2, 2, 2],
    [1, 1, 2, 2, 2, 2, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 2, 2, 2, 2, 1, 1],
    [2, 2, 2, 2, 2, 2, 2, 2],
];

/// Weighting matrix `H2` of Figure 7-37 — weights for the
/// left-or-right remote MV (`MV2`). Same `(j, i)` indexing as
/// [`OBMC_H0`].
pub const OBMC_H2: [[u8; 8]; 8] = [
    [2, 1, 1, 1, 1, 1, 1, 2],
    [2, 2, 1, 1, 1, 1, 2, 2],
    [2, 2, 1, 1, 1, 1, 2, 2],
    [2, 2, 1, 1, 1, 1, 2, 2],
    [2, 2, 1, 1, 1, 1, 2, 2],
    [2, 2, 1, 1, 1, 1, 2, 2],
    [2, 2, 1, 1, 1, 1, 2, 2],
    [2, 1, 1, 1, 1, 1, 1, 2],
];

/// Motion-vector pair used as input to the §7.6.6 reference-sample
/// fetch. The components are in the same units as the caller's
/// sample provider expects (typically half-pel or quarter-pel
/// integers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ObmcMv {
    /// Horizontal component of the motion vector.
    pub x: i32,
    /// Vertical component of the motion vector.
    pub y: i32,
}

impl ObmcMv {
    /// Construct a motion-vector pair.
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// The zero motion vector — produced by the §7.6.6
    /// "not-coded surrounding block" substitution rule.
    pub const ZERO: Self = Self { x: 0, y: 0 };
}

/// Status of a remote 8×8 neighbour block as seen from the current
/// block's perspective, governing the §7.6.6 remote-MV substitution
/// rules.
///
/// The four rules in §7.6.6 (paragraph following the equation) are:
///
/// 1. *Not coded*: remote MV → 0.
/// 2. *Intra-coded*: remote MV → current MV.
/// 3. *Absent at VOP/packet border*: remote MV → current MV.
/// 4. *Below-current-MB bottom row*: when the current 8×8 block sits
///    on the bottom row of its macroblock, the below-MB remote MV is
///    replaced by the current MV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteBlockKind {
    /// A regular inter-coded surrounding block; its motion vector is
    /// used verbatim.
    Inter(ObmcMv),
    /// The surrounding block was not coded (skipped / `not_coded`).
    /// Rule 1 → remote MV = 0.
    NotCoded,
    /// The surrounding block was intra-coded. Rule 2 → remote MV =
    /// current MV.
    Intra,
    /// The surrounding block is absent because the current 8×8 block
    /// sits on a VOP / video-packet / GOB border in the relevant
    /// direction. Rule 3 → remote MV = current MV.
    Absent,
}

impl RemoteBlockKind {
    /// Resolve this remote-block kind into the concrete motion vector
    /// that the §7.6.6 reference-sample fetch should use, given the
    /// current block's own motion vector.
    pub fn resolved(self, current_mv: ObmcMv) -> ObmcMv {
        match self {
            Self::Inter(mv) => mv,
            Self::NotCoded => ObmcMv::ZERO,
            Self::Intra => current_mv,
            Self::Absent => current_mv,
        }
    }
}

/// The four remote-block neighbours of an 8×8 luminance block plus
/// the §7.6.6 rule-4 "bottom-of-MB" marker.
///
/// `above` / `below` participate in MV1 selection (per-pixel by
/// `j < 4` vs `j >= 4`); `left` / `right` participate in MV2
/// selection (per-pixel by `i < 4` vs `i >= 4`).
///
/// `current_block_at_mb_bottom` is set by the caller when this 8×8
/// block sits on the bottom row of its 16×16 macroblock (i.e. when
/// the §7.6.6 rule-4 substitution applies to the `below` neighbour
/// because it would otherwise reach into the MB below the current
/// MB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObmcNeighbourhood {
    /// Status of the 8×8 luminance block above the current block.
    pub above: RemoteBlockKind,
    /// Status of the 8×8 luminance block below the current block.
    pub below: RemoteBlockKind,
    /// Status of the 8×8 luminance block to the left of the current
    /// block.
    pub left: RemoteBlockKind,
    /// Status of the 8×8 luminance block to the right of the current
    /// block.
    pub right: RemoteBlockKind,
    /// Whether the current 8×8 block sits on the bottom row of its
    /// 16×16 macroblock — triggers the §7.6.6 rule-4 below-MB
    /// substitution: the `below` neighbour's MV is replaced by the
    /// current block's MV regardless of `below`'s actual kind.
    pub current_block_at_mb_bottom: bool,
}

impl ObmcNeighbourhood {
    /// Resolve the per-pixel MV1 (above-or-below remote) for the
    /// given column / row. Pixels in the upper half (`row < 4`) take
    /// the above neighbour; pixels in the lower half (`row >= 4`)
    /// take the below neighbour, with the §7.6.6 rule-4
    /// "bottom-of-MB" substitution applied when relevant.
    fn mv1_at(&self, row: usize, current_mv: ObmcMv) -> ObmcMv {
        if row < 4 {
            self.above.resolved(current_mv)
        } else if self.current_block_at_mb_bottom {
            // §7.6.6 rule 4: the remote MV for the 8×8 luminance
            // block in the macroblock below the current macroblock
            // is replaced by the current block's MV.
            current_mv
        } else {
            self.below.resolved(current_mv)
        }
    }

    /// Resolve the per-pixel MV2 (left-or-right remote) for the given
    /// column / row. Pixels in the left half (`col < 4`) take the
    /// left neighbour; pixels in the right half (`col >= 4`) take the
    /// right neighbour.
    fn mv2_at(&self, col: usize, current_mv: ObmcMv) -> ObmcMv {
        if col < 4 {
            self.left.resolved(current_mv)
        } else {
            self.right.resolved(current_mv)
        }
    }
}

/// Caller-side knobs for the §7.6.6 process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObmcConfig {
    /// `false` when the caller signals that OBMC is disabled for this
    /// 8×8 block — either because the VOL header carried
    /// `obmc_disable == 1`, or because the §7.6.6 opening paragraph's
    /// S(GMC)-VOP mcsel-boundary rule applies. With `enabled = false`
    /// [`obmc_predict_block`] returns the bare MV0-only prediction
    /// `p(i, j) = q(i, j)` for every pixel.
    pub enabled: bool,
}

impl ObmcConfig {
    /// Default configuration — OBMC enabled.
    pub const fn enabled() -> Self {
        Self { enabled: true }
    }

    /// Convenience constructor for the disabled case.
    pub const fn disabled() -> Self {
        Self { enabled: false }
    }
}

/// Compose the §7.6.6 OBMC prediction for one 8×8 luminance block.
///
/// `current_mv` is the current block's own motion vector (MV0);
/// `neighbours` is the four-neighbour bundle of [`ObmcNeighbourhood`]
/// plus the rule-4 "bottom-of-MB" flag. `cfg.enabled = false`
/// short-circuits to the MV0-only prediction.
///
/// The caller supplies `sample`, a closure that takes
/// `(mv, col, row)` — a motion vector and an in-block pixel
/// coordinate — and returns the corresponding `u8` luminance sample
/// from the reference frame. The closure owns the reference-frame
/// buffer and any §7.6.2 half-sample / §7.6.4 quarter-sample
/// interpolation; OBMC just composes the three samples per the
/// §7.6.6 equation.
///
/// Returns the rounded 8×8 prediction block as
/// `[[u8; 8]; 8]` indexed `block[j][i]` (row-major in `j`, matching
/// the H0/H1/H2 indexing).
///
/// # Panics
///
/// Does not panic on its own; if `sample` panics that propagates.
pub fn obmc_predict_block<P, S>(
    current_mv: ObmcMv,
    neighbours: ObmcNeighbourhood,
    cfg: ObmcConfig,
    mut sample: S,
) -> [[P; 8]; 8]
where
    P: crate::sample::Sample,
    S: FnMut(ObmcMv, usize, usize) -> P,
{
    let mut block = [[P::ZERO; 8]; 8];
    for j in 0..8 {
        for i in 0..8 {
            let q = sample(current_mv, i, j);
            if !cfg.enabled {
                block[j][i] = q;
                continue;
            }
            let mv1 = neighbours.mv1_at(j, current_mv);
            let mv2 = neighbours.mv2_at(i, current_mv);
            let r = sample(mv1, i, j);
            let s = sample(mv2, i, j);
            let h0 = OBMC_H0[j][i] as u32;
            let h1 = OBMC_H1[j][i] as u32;
            let h2 = OBMC_H2[j][i] as u32;
            // §7.6.6 equation: (q*H0 + r*H1 + s*H2 + 4) // 8
            // §3.4 `//` is integer division with rounding to the
            // nearest, ties away from zero; for non-negative
            // numerators that is `(num + denom/2) / denom`. The
            // §7.6.6 equation pre-supplies the `+ 4` rounding term,
            // so plain truncating division on the non-negative
            // weighted sum yields the spec result.
            let weighted = (q.working() as u32) * h0
                + (r.working() as u32) * h1
                + (s.working() as u32) * h2
                + 4;
            block[j][i] = P::narrow((weighted / 8) as i32);
        }
    }
    block
}


