//! Motion-vector reconstruction per ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §7.6.3.1, the §7.6.3.3 inter-vector PMV update table,
//! the §7.6.3.4 reset rules and the §7.6.3.7 chrominance scaling.
//!
//! Round 11 left the macroblock body at "the bits the syntax says are
//! present have been read into typed Option-tagged fields". Round 12
//! tied the parsed `motion_code` / `motion_residual` pairs together
//! with the four motion-vector predictors `PMV[r][s][t]` to compute
//! the reconstructed luminance motion vector `vector'[r][s][t]`
//! (§7.6.3.1) with the spec's wrap-around arithmetic and PMV-update
//! side-effect, and added the §7.6.3.7 chrominance scaling.
//!
//! Round 13 covers **§7.6.3.3** — the "update other motion-vector
//! predictors" table that fires once every macroblock decode and
//! propagates the `[r = 0]` slot into the `[r = 1]` slot (or zeroes
//! every slot) so that the §7.6.3.4 "fresh slot" invariant survives
//! the prediction modes that decoded fewer vectors than the maximum.
//! Table 7-10 covers frame pictures, Table 7-11 covers field pictures;
//! both are implemented here.
//!
//! What this module does **not** cover:
//!
//! * §7.6.3.6 dual-prime additional arithmetic (deriving the
//!   opposite-parity vector from the decoded forward vector). The
//!   bitstream-side `motion_code` / `motion_residual` / `dmvector`
//!   parsing is in round 11; the derived `vector'[r][0][1:0]` for
//!   `r ∈ {2, 3}` is computed by the round-19 [`crate::dual_prime`]
//!   module and does not flow through the PMV slots here (Table 7-7
//!   notes that `r = 2` and `r = 3` do not have PMV storage).
//! * §7.6.3.9 concealment motion vectors (intra macroblocks with the
//!   `concealment_motion_vectors` flag set) — the table accounts for
//!   the concealment-MV flag where Table 7-10/7-11 reference it (the
//!   `◊` and `‡` footnotes), but actually *decoding* a concealment
//!   motion vector from the bitstream is the macroblock-layer round's
//!   responsibility.
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)) §§7.6.3, 7.6.3.1, 7.6.3.3,
//! 7.6.3.4, 7.6.3.7, and Tables 7-7, 7-10, 7-11.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::macroblock_modes::{MvFormat, PredictionType};
use crate::motion_vector::MotionVector;
use crate::picture_header::{PictureCodingType, PictureStructure};
use crate::sequence_extension::ChromaFormat;
use crate::{Error, Result};

/// `t` index per Table 7-7: horizontal (`0`) or vertical (`1`) component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Component {
    /// Horizontal component (`t = 0`).
    Horizontal,
    /// Vertical component (`t = 1`).
    Vertical,
}

impl Component {
    /// `t` index value (`0` or `1`).
    pub fn index(self) -> usize {
        match self {
            Component::Horizontal => 0,
            Component::Vertical => 1,
        }
    }
}

/// `s` index per Table 7-7: forward (`0`) or backward (`1`) prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Forward prediction (`s = 0`).
    Forward,
    /// Backward prediction (`s = 1`). B-pictures only.
    Backward,
}

impl Direction {
    /// `s` index value (`0` or `1`).
    pub fn index(self) -> usize {
        match self {
            Direction::Forward => 0,
            Direction::Backward => 1,
        }
    }
}

/// `r` index per Table 7-7: which of the at most two stored motion
/// vectors per macroblock this is (`0` = first, `1` = second).
///
/// Per the Table 7-7 note, `r` also takes the values `2` and `3` for the
/// derived dual-prime vectors; those are computed by §7.6.3.6 and do not
/// have their own PMV slot, so this enum only carries the two
/// PMV-backed positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorIndex {
    /// First motion vector in macroblock (`r = 0`).
    First,
    /// Second motion vector in macroblock (`r = 1`).
    Second,
}

impl VectorIndex {
    /// `r` index value (`0` or `1`).
    pub fn index(self) -> usize {
        match self {
            VectorIndex::First => 0,
            VectorIndex::Second => 1,
        }
    }
}

/// One reconstructed luminance motion-vector component, plus the PMV
/// slot value that was written back per §7.6.3.1.
///
/// `vector_prime` is `vector'[r][s][t]` — the spec's luminance vector in
/// half-sample units. `new_pmv` is the predictor value the spec assigns
/// to `PMV[r][s][t]` after the reconstruction; for the field-in-frame
/// vertical case (`mv_format == field && t == 1 && picture_structure ==
/// frame picture`) it is `vector_prime * 2`, otherwise it equals
/// `vector_prime`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReconstructedComponent {
    /// `vector'[r][s][t]` — half-sample luminance motion vector for the
    /// macroblock (§7.6.3.1).
    pub vector_prime: i32,
    /// Updated `PMV[r][s][t]` value the spec writes back at the end of
    /// the §7.6.3.1 procedure.
    pub new_pmv: i32,
    /// Cached `delta` (the bitstream-derived increment, post-sign,
    /// pre-prediction). Surfacing this lets callers and tests assert the
    /// half-sample increment without re-running the §7.6.3.1 arithmetic.
    pub delta: i32,
    /// Cached `range` (`32 * f`) for the wrap-around half-range
    /// `[low, high] = [-16*f, 16*f - 1]`. Useful for assertions and for
    /// chaining the §7.6.3.2 range-restriction check.
    pub range: i32,
}

/// The four `PMV[r][s][t]` motion-vector predictors per §7.6.3 (Table
/// 7-7), stored in half-sample units.
///
/// Index order is `[r][s][t]` matching the spec exactly: `r ∈ {0, 1}`,
/// `s ∈ {0, 1}` (forward / backward), `t ∈ {0, 1}` (horizontal /
/// vertical).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pmv {
    /// Raw `[r][s][t]` PMV storage in half-sample units.
    pub values: [[[i32; 2]; 2]; 2],
}

impl Pmv {
    /// Construct a fresh PMV state with every slot zeroed — the value
    /// every PMV slot must hold at the start of a slice per §7.6.3.4 and
    /// at construction time.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read `PMV[r][s][t]`.
    pub fn get(&self, r: VectorIndex, s: Direction, t: Component) -> i32 {
        self.values[r.index()][s.index()][t.index()]
    }

    /// Write `PMV[r][s][t]`.
    pub fn set(&mut self, r: VectorIndex, s: Direction, t: Component, value: i32) {
        self.values[r.index()][s.index()][t.index()] = value;
    }

    /// §7.6.3.4: zero every PMV slot. Fired at the start of each slice,
    /// at every non-concealment intra macroblock, and at the §7.6.3.4
    /// P-picture special cases (handled by the macroblock-loop driver).
    pub fn reset(&mut self) {
        self.values = [[[0i32; 2]; 2]; 2];
    }
}

/// §7.6.3.1: turn a parsed `(motion_code, motion_residual)` pair plus
/// an `f_code[s][t]` value into the per-component `delta` increment, in
/// half-sample units.
///
/// The spec's formula:
///
/// ```text
/// r_size = f_code - 1
/// f      = 1 << r_size
/// if (f == 1 || motion_code == 0)
///     delta = motion_code
/// else {
///     delta = (Abs(motion_code) - 1) * f + motion_residual + 1
///     if (motion_code < 0) delta = -delta
/// }
/// ```
///
/// Errors:
/// * [`Error::InvalidBitstream`] if `f_code` is outside the §6.3.11
///   `1..=9` range (a future scalable extension might extend the range,
///   but the value `15` is the "unused" sentinel and any other value is
///   a violation).
/// * [`Error::InvalidBitstream`] if a `motion_residual` field was
///   required by the formula but `None` was supplied (or the converse:
///   supplied when the formula does not consume it). This catches
///   upstream mis-parsing — the §6.2.5.2.1 syntax is unambiguous about
///   when the residual is present.
pub fn compute_delta(motion_code: i32, motion_residual: Option<u32>, f_code: u8) -> Result<i32> {
    if !(1..=9).contains(&f_code) {
        return Err(Error::InvalidBitstream(
            "compute_delta: f_code outside the §6.3.11 1..=9 range",
        ));
    }
    let r_size = u32::from(f_code - 1);
    let f: i32 = 1i32 << r_size; // r_size <= 8 so 1<<r_size fits i32 easily.

    if f == 1 || motion_code == 0 {
        if motion_residual.is_some() {
            return Err(Error::InvalidBitstream(
                "compute_delta: motion_residual present when §6.2.5.2.1 forbids it (f == 1 or motion_code == 0)",
            ));
        }
        Ok(motion_code)
    } else {
        let residual = motion_residual.ok_or(Error::InvalidBitstream(
            "compute_delta: motion_residual absent when §6.2.5.2.1 requires it (f != 1 && motion_code != 0)",
        ))?;
        let abs_code = motion_code.unsigned_abs() as i32;
        let mag = (abs_code - 1) * f + residual as i32 + 1;
        Ok(if motion_code < 0 { -mag } else { mag })
    }
}

/// The wrap-around half-range `[low, high]` that §7.6.3.1 enforces on
/// the reconstructed `vector'[r][s][t]`.
///
/// ```text
/// f      = 1 << (f_code - 1)
/// high   = 16 * f - 1
/// low    = -16 * f
/// range  = 32 * f
/// ```
///
/// Errors mirror [`compute_delta`].
pub fn vector_range(f_code: u8) -> Result<(i32, i32, i32)> {
    if !(1..=9).contains(&f_code) {
        return Err(Error::InvalidBitstream(
            "vector_range: f_code outside the §6.3.11 1..=9 range",
        ));
    }
    let f = 1i32 << u32::from(f_code - 1);
    let high = 16 * f - 1;
    let low = -16 * f;
    let range = 32 * f;
    Ok((low, high, range))
}

/// Whether the vertical-component half-prediction rule of §7.6.3.1
/// applies. This rule halves the PMV before adding `delta` (and doubles
/// the new vector before writing the PMV back) when the macroblock has
/// a field-format vector in a frame picture and we are reconstructing
/// the vertical component.
fn vertical_half_pred(mv_format: MvFormat, picture: PictureStructure, t: Component) -> bool {
    mv_format == MvFormat::Field && t == Component::Vertical && picture == PictureStructure::Frame
}

/// §7.6.3.1: reconstruct one luminance motion-vector component
/// `vector'[r][s][t]` from `(motion_code, motion_residual)`, the prior
/// `PMV[r][s][t]`, and the macroblock-level `mv_format` /
/// `picture_structure`.
///
/// Returns the spec's `delta`, the wrap-around `range`, the
/// reconstructed `vector'[r][s][t]`, and the value the spec writes back
/// into `PMV[r][s][t]`. The caller is responsible for actually storing
/// the new PMV value — this function is pure.
///
/// Bitstream-conformance check: the spec requires that the reconstructed
/// `delta`, `vector'[r][s][t]`, and `new_pmv` all lie inside
/// `[low, high]`. This function asserts that on the post-wrap value and
/// returns an [`Error::InvalidBitstream`] if the wrap result still lies
/// outside the range (which is impossible for a conforming stream).
pub fn reconstruct_component(
    motion_code: i32,
    motion_residual: Option<u32>,
    f_code: u8,
    prior_pmv: i32,
    mv_format: MvFormat,
    picture: PictureStructure,
    t: Component,
) -> Result<ReconstructedComponent> {
    let delta = compute_delta(motion_code, motion_residual, f_code)?;
    let (low, high, range) = vector_range(f_code)?;

    // §7.6.3.2: delta must lie in [low, high]. The bitstream is
    // non-conforming otherwise.
    if delta < low || delta > high {
        return Err(Error::InvalidBitstream(
            "reconstruct_component: delta outside [low, high] range (§7.6.3.2)",
        ));
    }

    let prediction = if vertical_half_pred(mv_format, picture, t) {
        // The spec's `DIV` is integer division toward negative infinity
        // (§4.3 of 13818-2: `a DIV b = floor(a / b)`). Rust's `i32::div_euclid`
        // matches that for positive divisors, but for `b = 2` it's identical
        // to `i32::div_euclid`.
        prior_pmv.div_euclid(2)
    } else {
        prior_pmv
    };

    let mut vector_prime = prediction + delta;
    if vector_prime < low {
        vector_prime += range;
    }
    if vector_prime > high {
        vector_prime -= range;
    }

    if vector_prime < low || vector_prime > high {
        return Err(Error::InvalidBitstream(
            "reconstruct_component: vector' still outside [low, high] after wrap (§7.6.3.1)",
        ));
    }

    let new_pmv = if vertical_half_pred(mv_format, picture, t) {
        vector_prime * 2
    } else {
        vector_prime
    };

    if new_pmv < low * 2 || new_pmv > high * 2 + 1 {
        // The vertical-half-pred path doubles the PMV, which extends the
        // permitted range; the non-vertical-half-pred path keeps `new_pmv
        // == vector_prime` which we already validated. So the only way
        // to fail this is a runaway doubling — guard defensively.
        return Err(Error::InvalidBitstream(
            "reconstruct_component: new PMV outside expected range",
        ));
    }

    Ok(ReconstructedComponent {
        vector_prime,
        new_pmv,
        delta,
        range,
    })
}

/// §7.6.3.1 per-component entry point with the spec's named arguments
/// (`r`, `s`, `motion_code`, `motion_residual`, `f_code`).
///
/// This is the **component-level** wiring used by the round-238
/// `motion_vectors()` driver to chain the §6.2.5.2.1 wire bits into
/// the §7.6.3.1 reconstruction without forcing callers to spell out
/// every gating field of [`reconstruct_component`]. It assumes the
/// dominant case — no vertical-half-pred (`mv_format == frame` *or*
/// `picture_structure == field picture`) — and stores the resulting
/// PMV value back into `pmv[r][s][t]`. Use [`reconstruct_component`]
/// directly when the `(mv_format, picture_structure, t)` combination
/// requires the §7.6.3.1 vertical-half-pred branch.
///
/// Arguments:
/// * `pmv` — the PMV-slot bank; the function reads `pmv[r][s][t]`,
///   reconstructs `vector'[r][s][t]` per §7.6.3.1, and writes the
///   resulting predictor back into `pmv[r][s][t]`.
/// * `r`, `s`, `t` — Table 7-7 PMV-slot indices the spec's procedure
///   reads / writes.
/// * `motion_code` — the §6.2.5.2.1 `motion_code[r][s][t]` value
///   (range `-16..=16`).
/// * `motion_residual` — the §6.2.5.2.1 `motion_residual[r][s][t]`
///   value when present (`f_code != 1 && motion_code != 0`), else
///   `None`.
/// * `f_code` — `f_code[s][t]` from `picture_coding_extension()`
///   (range `1..=9`).
///
/// Returns the [`ReconstructedComponent`] for the post-wrap
/// `vector'[r][s][t]` and the new PMV value (here equal to
/// `vector_prime` since this entry point excludes the vertical-half-
/// pred path).
///
/// Errors mirror [`reconstruct_component`]; on error the PMV slot is
/// left untouched.
pub fn decode_motion_vector(
    pmv: &mut Pmv,
    r: VectorIndex,
    s: Direction,
    t: Component,
    motion_code: i32,
    motion_residual: Option<u32>,
    f_code: u8,
) -> Result<ReconstructedComponent> {
    // §7.6.3.1: this convenience entry skips the vertical-half-pred
    // branch by construction. The Frame/Frame combination is the only
    // one in which the branch is suppressed for both component
    // indices, so it's the natural placeholder.
    let recon = reconstruct_component(
        motion_code,
        motion_residual,
        f_code,
        pmv.get(r, s, t),
        MvFormat::Frame,
        PictureStructure::Frame,
        t,
    )?;
    pmv.set(r, s, t, recon.new_pmv);
    Ok(recon)
}

/// §7.6.3.1 driven from a parsed [`MotionVector`]: reconstruct both
/// components (`t = 0` and `t = 1`) of one of the macroblock's motion
/// vectors and update the corresponding two PMV slots.
///
/// `r` and `s` pick the PMV slots per Table 7-7. `f_code_horiz` /
/// `f_code_vert` are the relevant `f_code[s][t]` values. `mv_format` and
/// `picture_structure` come from the macroblock and picture headers
/// respectively; together they decide whether the vertical-half-pred
/// rule fires.
///
/// Returns the two reconstructed components in spec `[t = 0, t = 1]`
/// order; on the way back the new PMV values are written into `pmv`.
// §7.6.3.1's procedure is parameterised by exactly these eight pieces of
// state; bundling them into a context struct would just move the
// parameter list one level deeper without changing what the spec
// requires the caller to pass in.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_motion_vector(
    pmv: &mut Pmv,
    mv: &MotionVector,
    r: VectorIndex,
    s: Direction,
    f_code_horiz: u8,
    f_code_vert: u8,
    mv_format: MvFormat,
    picture: PictureStructure,
) -> Result<[ReconstructedComponent; 2]> {
    let horiz = reconstruct_component(
        i32::from(mv.motion_code_horiz),
        mv.motion_residual_horiz.map(u32::from),
        f_code_horiz,
        pmv.get(r, s, Component::Horizontal),
        mv_format,
        picture,
        Component::Horizontal,
    )?;
    pmv.set(r, s, Component::Horizontal, horiz.new_pmv);

    let vert = reconstruct_component(
        i32::from(mv.motion_code_vert),
        mv.motion_residual_vert.map(u32::from),
        f_code_vert,
        pmv.get(r, s, Component::Vertical),
        mv_format,
        picture,
        Component::Vertical,
    )?;
    pmv.set(r, s, Component::Vertical, vert.new_pmv);

    Ok([horiz, vert])
}

/// A reconstructed luminance motion vector, paired with the per-chroma
/// scaling that §7.6.3.7 derives for the surrounding picture's chroma
/// format. `vector_chroma` is `vector[r][s][t]` per Table 7-7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScaledMotionVector {
    /// Luminance vector horizontal component (`vector'[r][s][0]`).
    pub luma_horiz: i32,
    /// Luminance vector vertical component (`vector'[r][s][1]`).
    pub luma_vert: i32,
    /// Chrominance vector horizontal component (`vector[r][s][0]`) after
    /// §7.6.3.7 scaling for the picture's chroma format.
    pub chroma_horiz: i32,
    /// Chrominance vector vertical component (`vector[r][s][1]`) after
    /// §7.6.3.7 scaling.
    pub chroma_vert: i32,
}

/// §7.6.3.7: scale a reconstructed luminance motion vector for the
/// chrominance components according to the picture's sub-sampling
/// structure.
///
/// 4:2:0 halves both components, 4:2:2 halves only the horizontal,
/// 4:4:4 leaves the vector unmodified. The spec writes the division
/// with the usual `/` operator; in 13818-2 §4.3, `/` is integer
/// division toward zero, which is exactly Rust's `i32::div`.
pub fn scale_chroma(luma_horiz: i32, luma_vert: i32, chroma: ChromaFormat) -> ScaledMotionVector {
    let (chroma_horiz, chroma_vert) = match chroma {
        ChromaFormat::Yuv420 => (luma_horiz / 2, luma_vert / 2),
        ChromaFormat::Yuv422 => (luma_horiz / 2, luma_vert),
        ChromaFormat::Yuv444 => (luma_horiz, luma_vert),
    };
    ScaledMotionVector {
        luma_horiz,
        luma_vert,
        chroma_horiz,
        chroma_vert,
    }
}

/// §7.6.3.3: the macroblock-level summary the PMV-update table consumes.
///
/// The table is keyed on:
///
/// * `picture_structure` — frame picture selects Table 7-10, field
///   picture selects Table 7-11. The two tables differ only in the row
///   names (`Frame-based` vs `16x8 MC`); the right-hand "Predictors to
///   Update" column is identical row-for-row.
/// * `prediction_type` — the `frame_motion_type` (frame pictures) or
///   `field_motion_type` (field pictures) the macroblock decoded. When
///   the motion-type code was *absent* from the bitstream this is
///   `None`; the spec's footnote `‡` says the absent value is assumed
///   "Frame-based" in a frame picture and "Field-based" in a field
///   picture, and that the macroblock is necessarily intra (`fwd ==
///   bwd == 0`, `intra == 1`).
/// * `macroblock_motion_forward`, `macroblock_motion_backward`,
///   `macroblock_intra` — the three derived flags from
///   `macroblock_type` (Tables B-2 / B-3 / B-4) that key the three
///   "fwd bwd intra" columns of Tables 7-10 / 7-11.
/// * `concealment_motion_vectors` — gates the `◊` footnote, which
///   says that when `concealment_motion_vectors == 0` the
///   intra-`Frame-based`/`Field-based`‡ row zeroes *every* PMV slot
///   instead of copying `[0][0][1:0]` into `[1][0][1:0]`. The spec
///   directs the all-zero path back to §7.6.3.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PmvUpdateContext {
    /// Picture-level structure (frame / top / bottom), selecting between
    /// Table 7-10 (frame pictures) and Table 7-11 (field pictures).
    pub picture_structure: PictureStructure,
    /// The `frame_motion_type` (frame picture) / `field_motion_type`
    /// (field picture) the macroblock decoded; `None` if the motion-type
    /// code was absent (`‡` row of the table).
    pub prediction_type: Option<PredictionType>,
    /// `macroblock_motion_forward` flag from `macroblock_type`.
    pub macroblock_motion_forward: bool,
    /// `macroblock_motion_backward` flag from `macroblock_type`.
    pub macroblock_motion_backward: bool,
    /// `macroblock_intra` flag from `macroblock_type`.
    pub macroblock_intra: bool,
    /// `concealment_motion_vectors` flag from `picture_coding_extension()`
    /// (§6.3.11). Only consulted when the macroblock is intra.
    pub concealment_motion_vectors: bool,
}

/// Outcome label for §7.6.3.3 update: which row of Table 7-10 / 7-11
/// fired, so callers and tests can confirm the right branch was taken
/// without re-reading the PMV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PmvUpdateOutcome {
    /// Intra macroblock with `concealment_motion_vectors == 1` (the
    /// `◊` footnote *not* firing): `PMV[1][0][1:0] = PMV[0][0][1:0]`.
    IntraConcealmentCopyForwardFirst,
    /// Intra macroblock with `concealment_motion_vectors == 0`: every
    /// PMV slot is reset to zero per the `◊` footnote (which redirects
    /// to §7.6.3.4).
    IntraResetAll,
    /// Frame-based or Field-based non-intra with both forward and
    /// backward motion: copy both `[0][0][1:0]` and `[0][1][1:0]` into
    /// their `[1][.][.]` siblings.
    NonIntraCopyBoth,
    /// Frame-based or Field-based non-intra with forward motion only:
    /// `PMV[1][0][1:0] = PMV[0][0][1:0]`.
    NonIntraCopyForward,
    /// Frame-based or Field-based non-intra with backward motion only:
    /// `PMV[1][1][1:0] = PMV[0][1][1:0]`.
    NonIntraCopyBackward,
    /// Frame-based / Field-based non-intra row with `fwd == bwd == 0`
    /// (the `§` footnote, only reachable in a P-picture): every PMV
    /// slot is reset to zero per §7.6.3.4.
    NonIntraZeroMotionReset,
    /// Field-based (frame picture) / 16x8 MC (field picture) row: the
    /// table prescribes "(none)" — every slot already holds a fresh
    /// value, so no update fires.
    NoUpdate,
    /// Dual-Prime row: `PMV[1][0][1:0] = PMV[0][0][1:0]`. Only the
    /// `fwd == 1, bwd == 0, intra == 0` cell of the dual-prime row is
    /// reachable; the spec marks the other dual-prime cells as
    /// unreachable.
    DualPrimeCopyForward,
}

/// §7.6.3.3: apply the Tables 7-10 / 7-11 "Predictors to Update"
/// column to `pmv` after a macroblock has finished decoding its motion
/// vectors via [`reconstruct_motion_vector`].
///
/// Returns the [`PmvUpdateOutcome`] label describing which row fired,
/// so tests and downstream macroblock-loop code can confirm the right
/// branch was selected.
///
/// Errors:
/// * [`Error::InvalidBitstream`] if the `(prediction_type, fwd, bwd,
///   intra)` combination does not appear in Tables 7-10 / 7-11 — e.g.
///   a `Field-based` row with `fwd == 1, bwd == 1, intra == 1`
///   (intra excludes any motion flag).
pub fn update_predictors(pmv: &mut Pmv, ctx: PmvUpdateContext) -> Result<PmvUpdateOutcome> {
    // The intra path (with or without concealment MVs) is identical in
    // frame and field pictures, so handle it before the structure split.
    if ctx.macroblock_intra {
        if ctx.macroblock_motion_forward || ctx.macroblock_motion_backward {
            return Err(Error::InvalidBitstream(
                "update_predictors: intra macroblock with a motion flag set (excluded by Tables B-2/B-3/B-4)",
            ));
        }
        if ctx.concealment_motion_vectors {
            // `‡`-row of the table: `Frame-based`/`Field-based` intra
            // assumed because `frame_motion_type` / `field_motion_type`
            // is absent from the bitstream for intra macroblocks. The
            // PMV-copy operation is `PMV[1][0][1:0] = PMV[0][0][1:0]`.
            copy_r0_to_r1(pmv, Direction::Forward);
            return Ok(PmvUpdateOutcome::IntraConcealmentCopyForwardFirst);
        } else {
            // `◊` footnote: when concealment_motion_vectors == 0 the
            // entire PMV state is zeroed (§7.6.3.4).
            pmv.reset();
            return Ok(PmvUpdateOutcome::IntraResetAll);
        }
    }

    // Non-intra. The motion-type code must have been present (the `‡`
    // row only applies to intra macroblocks). If it wasn't present the
    // bitstream is malformed.
    let prediction_type = ctx.prediction_type.ok_or(Error::InvalidBitstream(
        "update_predictors: non-intra macroblock with absent motion_type (§6.3.17.1 forbids)",
    ))?;

    let in_frame_picture = ctx.picture_structure == PictureStructure::Frame;

    // Cross-check the prediction_type against the picture structure: the
    // spec partitions the rows by picture type — Frame-based exists only
    // in frame pictures, 16x8 MC only in field pictures.
    match prediction_type {
        PredictionType::FrameBased if !in_frame_picture => {
            return Err(Error::InvalidBitstream(
                "update_predictors: Frame-based motion type in a field picture (Table 7-11 has no such row)",
            ));
        }
        PredictionType::SixteenByEight if in_frame_picture => {
            return Err(Error::InvalidBitstream(
                "update_predictors: 16x8 MC motion type in a frame picture (Table 7-10 has no such row)",
            ));
        }
        _ => {}
    }

    // The Frame-based (frame picture) and Field-based (field picture)
    // rows share the same PMV-update structure; same goes for the
    // Field-based (frame picture) and 16x8 MC (field picture) "(none)"
    // rows. So branch on what the row *prescribes* rather than the
    // motion-type name directly.
    let row_does_copy = matches!(
        (in_frame_picture, prediction_type),
        (true, PredictionType::FrameBased) | (false, PredictionType::FieldBased)
    );
    let row_is_none = matches!(
        (in_frame_picture, prediction_type),
        (true, PredictionType::FieldBased) | (false, PredictionType::SixteenByEight)
    );

    match prediction_type {
        PredictionType::DualPrime => {
            // Dual-Prime row: only the (fwd=1, bwd=0, intra=0) cell is
            // listed; the other dual-prime cells are unreachable.
            if !ctx.macroblock_motion_forward || ctx.macroblock_motion_backward {
                return Err(Error::InvalidBitstream(
                    "update_predictors: Dual-Prime row only accepts (fwd=1, bwd=0) per Tables 7-10/7-11",
                ));
            }
            copy_r0_to_r1(pmv, Direction::Forward);
            Ok(PmvUpdateOutcome::DualPrimeCopyForward)
        }
        _ if row_is_none => {
            // Field-based in a frame picture or 16x8 MC in a field
            // picture: the spec lists "(none)" for every (fwd, bwd)
            // combination — the row needs at least one motion flag set,
            // and beyond that it leaves the PMV alone.
            if !(ctx.macroblock_motion_forward || ctx.macroblock_motion_backward) {
                return Err(Error::InvalidBitstream(
                    "update_predictors: Field-based/16x8 row with both motion flags zero is not listed in Tables 7-10/7-11",
                ));
            }
            Ok(PmvUpdateOutcome::NoUpdate)
        }
        _ if row_does_copy => {
            // Frame-based in a frame picture or Field-based in a field
            // picture: four sub-cases, one per (fwd, bwd) combo.
            match (
                ctx.macroblock_motion_forward,
                ctx.macroblock_motion_backward,
            ) {
                (true, true) => {
                    copy_r0_to_r1(pmv, Direction::Forward);
                    copy_r0_to_r1(pmv, Direction::Backward);
                    Ok(PmvUpdateOutcome::NonIntraCopyBoth)
                }
                (true, false) => {
                    copy_r0_to_r1(pmv, Direction::Forward);
                    Ok(PmvUpdateOutcome::NonIntraCopyForward)
                }
                (false, true) => {
                    copy_r0_to_r1(pmv, Direction::Backward);
                    Ok(PmvUpdateOutcome::NonIntraCopyBackward)
                }
                (false, false) => {
                    // `§` footnote: only reachable in a P-picture. The
                    // spec instructs the entire PMV to be zeroed
                    // (§7.6.3.4 reset).
                    pmv.reset();
                    Ok(PmvUpdateOutcome::NonIntraZeroMotionReset)
                }
            }
        }
        // This arm is unreachable because (in_frame_picture,
        // prediction_type) was either cross-checked above or matched by
        // the `row_does_copy` / `row_is_none` branches.
        _ => unreachable!(
            "update_predictors: (picture_structure, prediction_type) classifier exhausted",
        ),
    }
}

/// Helper: copy `PMV[0][s][1:0]` into `PMV[1][s][1:0]` (both
/// components). The Tables 7-10 / 7-11 shorthand `PMV[r][s][1:0] =
/// PMV[u][v][1:0]` always assigns the full `[t = 0, t = 1]` pair.
fn copy_r0_to_r1(pmv: &mut Pmv, s: Direction) {
    let h = pmv.get(VectorIndex::First, s, Component::Horizontal);
    let v = pmv.get(VectorIndex::First, s, Component::Vertical);
    pmv.set(VectorIndex::Second, s, Component::Horizontal, h);
    pmv.set(VectorIndex::Second, s, Component::Vertical, v);
}

/// §7.7.5.1 "Resetting motion vector predictors" — the
/// spatial-scalability extension to the §7.6.3.4 reset rules.
///
/// The spec states:
///
/// > In addition to the cases identified in 7.6.3.4 the motion vector
/// > predictors shall be reset in the following cases;
/// >
/// > * In a P-picture when a macroblock is purely spatially predicted
/// >   (`spatial_temporal_weight_class == 4`)
/// > * In a B-picture when a macroblock is purely spatially predicted
/// >   (`spatial_temporal_weight_class == 4`)
///
/// A `spatial_temporal_weight_class` of `4` (§7.7.5: *"Class 4
/// indicates spatial-only prediction"*) is signalled by the scalable
/// `macroblock_type` Tables B-5 / B-6 / B-7 (see
/// [`crate::macroblock_type`]); the resolved class is carried by
/// [`crate::macroblock_modes::MacroblockModesContext`] /
/// [`crate::SpatialTemporalWeight`]. When such a macroblock occurs in a
/// predicted (`P`) or interpolated (`B`) picture, no motion vector is
/// present for the macroblock and the running PMV state is zeroed exactly
/// as the §7.6.3.4 [`Pmv::reset`] does — so a subsequent temporally
/// predicted macroblock differentially decodes against a cleared
/// predictor rather than a stale enhancement-layer vector.
///
/// This is independent of (and additive to) the §7.6.3.4 cases already
/// handled by [`update_predictors`] (non-concealment intra reset, the
/// `§`-footnote zero-motion reset) and the §7.6.6 skipped-macroblock
/// reset ([`crate::skipped_macroblock::apply_to_pmv`]): a spatial-only
/// macroblock in a P/B picture takes neither of those paths (it is
/// non-intra and not skipped, yet carries no motion vectors), so its
/// reset would otherwise be missed.
///
/// Returns `true` when the reset fired (and zeroed `pmv`), `false`
/// otherwise (leaving `pmv` untouched) so a macroblock-loop driver can
/// label which side-effect ran. The reset only ever fires for
/// `PictureCodingType::Predictive` / `PictureCodingType::Bidirectional`;
/// an `Intra`-picture spatial-only macroblock (§7.7.4: *"In intra
/// pictures … the prediction is spatial-only"*) is **not** listed by
/// §7.7.5.1 and does not reset here.
pub fn apply_spatial_temporal_reset(
    pmv: &mut Pmv,
    picture_coding_type: PictureCodingType,
    spatial_temporal_weight_class: u8,
) -> bool {
    let spatial_only = spatial_temporal_weight_class == 4;
    let resettable_picture = matches!(
        picture_coding_type,
        PictureCodingType::Predictive | PictureCodingType::Bidirectional
    );
    if spatial_only && resettable_picture {
        pmv.reset();
        true
    } else {
        false
    }
}


