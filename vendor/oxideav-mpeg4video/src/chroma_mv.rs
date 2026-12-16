//! §7.6.5 chrominance motion-vector derivation from `K` luminance
//! block vectors (4:2:0 rectangular VOP).
//!
//! Given `K ∈ {1, 2, 3, 4}` luminance motion vectors that correspond
//! to the `K` non-transparent 8×8 luminance sub-blocks of a 16×16
//! macroblock, this module derives the chrominance MV used for the
//! single 8×8 Cb and 8×8 Cr prediction blocks.
//!
//! ## Algorithm (§7.6.5 paragraph above the tables + §7.6.9.5.3 last
//! paragraph for the B-VOP direct-mode mirror form)
//!
//! 1. Sum the `K` luminance vectors component-wise.
//! 2. Divide each component sum by `2 * K` (using §3.4 integer
//!    division — truncation toward zero / floor as discussed below).
//! 3. Modify the resulting fractional component toward the nearest
//!    half-sample position using one of:
//!    * [`TABLE_7_13`] for `K = 1` ("fourth sample resolution" — same
//!      4-entry mapping that already powers
//!      [`crate::quarter_sample::reduce_qpel_to_half_pel_chroma`]);
//!    * [`TABLE_7_12`] for `K = 2` ("eighth sample resolution");
//!    * [`TABLE_7_11`] for `K = 3` ("twelfth sample resolution");
//!    * [`TABLE_7_10`] for `K = 4` ("sixteenth sample resolution").
//!
//! Each table maps an integer in `0..= (entries - 1)` (the fine-grid
//! residue per integer chroma position) to a value in `{0, 1, 2}` (the
//! count of half-sample offsets to add). An output of `2` means the
//! rounding carries into the next integer chroma position (an output
//! of `2 * 0.5 = 1` full chroma-pel).
//!
//! ## Sign convention
//!
//! The §3.4 spec division `/` truncates toward zero, but the existing
//! [`crate::quarter_sample::reduce_qpel_to_half_pel_chroma`] uses
//! floor (toward `-∞`) so the table-index residue is always
//! non-negative on negative inputs. This module follows the same
//! floor convention (via [`i32::div_euclid`] and [`i32::rem_euclid`])
//! so the K = 1 component-wise result is anti-symmetric around zero
//! (modulo the asymmetry Table 7-13 introduces by rounding every
//! non-zero quarter-residue to `+1` half-sample).
//!
//! ## Pre-reduction in quarter-sample mode
//!
//! §7.6.5 also says: *"in quarter sample mode the vectors are divided
//! by 2 before summation."* The halving is the §4.1 `/` operator
//! (integer, truncating toward zero) applied per vector — §7.6.5 goes
//! on to name only the "sixteenth/twelfth/eighth/fourth sample
//! resolution" grids, which is the half-sample-mode `4K` progression:
//! an algebraic halving would land on thirty-second / twenty-fourth
//! grids for `K = 4 / 3`, for which no table exists. After the
//! per-vector halving the reduction is exactly the half-sample-mode
//! one. Black-box-validated bit-exact on a quarter-sample four-MV
//! stream's P-VOP chrominance (`tests/conformance.rs`); a per-vector
//! Table 7-13 pre-rounding (double rounding) drifts visibly, and an
//! algebraic fold misses the 4-MV chrominance by tens of grey levels.
//! Quarter-sample callers use [`chroma_mv_from_luma_blocks_qpel`].
//!
//! ## What this module does **not** do
//!
//! * Gather the `K` luminance vectors from the §7.6.5 four-MV layout
//!   (i.e. resolve transparency / non-rectangular VOP shape). The
//!   caller decides which sub-blocks contribute. This module accepts
//!   the already-filtered set.
//! * Implement the §7.6.1.6 vector padding. The caller pads first.
//! * Apply the Table 7-9 `[low:high]` modulo wrap. The chroma MV
//!   inherits its valid range from the luminance MVs, all of which
//!   have already passed the Table 7-9 wrap in
//!   [`crate::motion::reconstruct_motion_vector`].
//! * Run the chrominance motion-compensation interpolation. That is
//!   the responsibility of the §7.6.2.1 / §7.6.2.2 routines once a
//!   chroma reference plane wrapper exists.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::motion::MotionVector;

/// Table 7-13 — Modification of fourth sample resolution chrominance
/// vector components.
///
/// Input: fractional position on a `1/4`-sample grid in `0..=3`.
/// Output: number of half-sample offsets in `{0, 1}` to add to the
/// integer chroma position.
///
/// Verbatim transcription from ISO/IEC 14496-2:2004 §7.6.5 Table
/// 7-13.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const TABLE_7_13: [u8; 4] = [0, 1, 1, 1];

/// Table 7-12 — Modification of eighth sample resolution chrominance
/// vector components.
///
/// Input: fractional position on a `1/8`-sample grid in `0..=7`.
/// Output: number of half-sample offsets in `{0, 1, 2}` to add to the
/// integer chroma position. An output of `2` carries one full
/// chroma-pel into the integer part (handled by the caller).
///
/// Verbatim transcription from ISO/IEC 14496-2:2004 §7.6.5 Table
/// 7-12.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const TABLE_7_12: [u8; 8] = [0, 0, 1, 1, 1, 1, 1, 2];

/// Table 7-11 — Modification of twelfth sample resolution chrominance
/// vector components.
///
/// Input: fractional position on a `1/12`-sample grid in `0..=11`.
/// Output: number of half-sample offsets in `{0, 1, 2}` to add to the
/// integer chroma position.
///
/// Verbatim transcription from ISO/IEC 14496-2:2004 §7.6.5 Table
/// 7-11.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const TABLE_7_11: [u8; 12] = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2];

/// Table 7-10 — Modification of sixteenth sample resolution
/// chrominance vector components.
///
/// Input: fractional position on a `1/16`-sample grid in `0..=15`.
/// Output: number of half-sample offsets in `{0, 1, 2}` to add to the
/// integer chroma position.
///
/// Verbatim transcription from ISO/IEC 14496-2:2004 §7.6.5 Table
/// 7-10.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const TABLE_7_10: [u8; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2];

/// Errors raised by [`chroma_mv_from_luma_blocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChromaMvError {
    /// `K` (the number of contributing luminance sub-blocks) was zero
    /// or greater than 4 — §7.6.5 requires `1 <= K <= 4` because the
    /// 4:2:0 macroblock contains four 8×8 luminance sub-blocks.
    InvalidBlockCount(usize),
}

impl core::fmt::Display for ChromaMvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ChromaMvError::InvalidBlockCount(k) => write!(
                f,
                "chroma-MV derivation requires K in 1..=4 luminance blocks (§7.6.5); got K = {k}"
            ),
        }
    }
}


/// Per-component §7.6.5 reduction.
///
/// `sum` is the integer component-sum of the `K` luminance MV
/// components in **half-sample units** (i.e. the bitstream half-pel
/// representation). `k` is `K ∈ {1, 2, 3, 4}`.
///
/// Returns the chroma MV component in half-sample units — the §7.6.5
/// `sum / (2 * K)` integer half-sample part plus the Table-7-{13,12,
/// 11,10} half-sample fractional offset for the residue.
///
/// The integer division and modulo use the [`i32::div_euclid`] /
/// [`i32::rem_euclid`] flavour (floor-toward-`-∞`) so the residue is
/// always non-negative and the function is anti-symmetric around zero
/// (modulo the Table 7-13/12/11/10 rounding).
#[inline]
fn reduce_component_half_pel(sum: i32, k: usize) -> i32 {
    // §7.6.5: the chroma displacement is `sum / (2K)` in half-sample
    // units, i.e. `sum / (4K)` in full chroma pels. Decompose against
    // the *whole-pel* boundary: the quotient `sum div 4K` is the
    // integer chroma-pel part (worth two half-sample units each), and
    // the residue `sum mod 4K` is exactly the Table 7-10/7-11/7-12/
    // 7-13 "sixteenth / twelfth / eighth / fourth sample" position —
    // each table has `4K` entries mapping that position to its
    // nearest-half-sample offset in `{0, 1, 2}` (an output of `2`
    // carries into the next whole pel).
    //
    // Floor division (`div_euclid` / `rem_euclid`) keeps the residue
    // non-negative for negative sums, matching the tables' one-sided
    // domain.
    let four_k = 4 * (k as i32);
    let whole_pels = sum.div_euclid(four_k);
    let table_index = sum.rem_euclid(four_k) as usize;
    2 * whole_pels + i32::from(lookup_table(k, table_index))
}

#[inline]
fn lookup_table(k: usize, index: usize) -> u8 {
    match k {
        1 => TABLE_7_13[index],
        2 => TABLE_7_12[index],
        3 => TABLE_7_11[index],
        4 => TABLE_7_10[index],
        _ => 0, // Unreachable — `chroma_mv_from_luma_blocks` validates K first.
    }
}

/// Derive the §7.6.5 chrominance motion vector `MVDCHR` from the
/// `K` contributing luminance sub-block motion vectors of one
/// macroblock (`K ∈ {1, 2, 3, 4}`).
///
/// `luma_mvs` are the K luminance MVs **in half-sample units** (the
/// natural bitstream representation in half-pel mode). Each MV
/// corresponds to one 8×8 luminance sub-block that is non-transparent
/// (the spec excludes transparent / out-of-shape sub-blocks from the
/// sum). The order of the slice does not affect the result — only the
/// componentwise sum and count matter.
///
/// The returned chroma MV is also in half-sample units, ready to feed
/// the §7.6.2.1 bilinear chrominance interpolation primitives once
/// they wire up.
///
/// Quarter-sample mode callers must pre-reduce each luminance MV via
/// [`crate::quarter_sample::reduce_qpel_to_half_pel_chroma`] before
/// invoking this function — the §7.6.5 "divided by 2 before
/// summation" step. See the module-level docs for the rationale.
///
/// # Examples
///
/// ```
/// use oxideav_mpeg4video::chroma_mv::chroma_mv_from_luma_blocks;
/// use oxideav_mpeg4video::motion::MotionVector;
///
/// // K = 1: a single MV `(4, -2)` half-sample units (= (2.0, -1.0)
/// // luma-pel) yields chroma MV `(2, -1)` half-sample units (= (1.0,
/// // -0.5) luma-pel) per the §7.6.5 `sum / 2K` rule.
/// let chroma = chroma_mv_from_luma_blocks(&[MotionVector { x: 4, y: -2 }]).unwrap();
/// assert_eq!(chroma, MotionVector { x: 2, y: -1 });
///
/// // K = 4: four identical MVs `(4, 4)` half-sample sum to `(16,
/// // 16)`, divided by 2*4 = 8 yields the chroma MV `(2, 2)`
/// // half-sample (= (1.0, 1.0) luma-pel — half of the average luma
/// // displacement after subsampling).
/// let chroma = chroma_mv_from_luma_blocks(&[
///     MotionVector { x: 4, y: 4 },
///     MotionVector { x: 4, y: 4 },
///     MotionVector { x: 4, y: 4 },
///     MotionVector { x: 4, y: 4 },
/// ]).unwrap();
/// assert_eq!(chroma, MotionVector { x: 2, y: 2 });
/// ```
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn chroma_mv_from_luma_blocks(
    luma_mvs: &[MotionVector],
) -> Result<MotionVector, ChromaMvError> {
    let k = luma_mvs.len();
    if !(1..=4).contains(&k) {
        return Err(ChromaMvError::InvalidBlockCount(k));
    }
    let sum_x: i32 = luma_mvs.iter().map(|m| m.x).sum();
    let sum_y: i32 = luma_mvs.iter().map(|m| m.y).sum();
    Ok(MotionVector {
        x: reduce_component_half_pel(sum_x, k),
        y: reduce_component_half_pel(sum_y, k),
    })
}

/// Derive the §7.6.5 chrominance motion vector from `K` luminance
/// sub-block vectors given in **quarter-sample units**
/// (`quarter_sample == 1`).
///
/// §7.6.5: *"in quarter sample mode the vectors are divided by 2
/// before summation"* — the per-vector halving is the §4.1 `/`
/// operator (integer division truncating toward zero), so each halved
/// vector is an integer in half-sample units and the summed result
/// lands on exactly the same "sixteenth/twelfth/eighth/fourth sample
/// resolution" grids §7.6.5 names for `K = 4/3/2/1` — the sentence
/// only lists those four resolutions, which rules out an algebraic
/// halving (that would produce thirty-second/twenty-fourth grids for
/// `K = 4/3`, for which §7.6.5 provides no table). After the halving
/// the reduction is identical to the half-sample-mode case:
/// `sum / 2K` decomposed into whole chroma pels plus the Table
/// 7-10/7-11/7-12/7-13 residue rounding.
///
/// Black-box validation: a quarter-sample four-MV (`inter4v`) stream's
/// P-VOP chrominance is bit-exact under this reading and diverges by
/// tens of grey levels under an algebraic-halving fold
/// (`tests/fixtures/qpel_mv4_ipb_64x64.m4v`); the `K = 1` streams
/// (`qpel_ip` / `qpel_ipb`) are bit-exact under both readings.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn chroma_mv_from_luma_blocks_qpel(
    luma_mvs: &[MotionVector],
) -> Result<MotionVector, ChromaMvError> {
    let k = luma_mvs.len();
    if !(1..=4).contains(&k) {
        return Err(ChromaMvError::InvalidBlockCount(k));
    }
    // §4.1 truncating halving per vector, then the §7.6.5 half-mode
    // reduction on the halved (half-sample-unit) sum.
    let sum_x: i32 = luma_mvs.iter().map(|m| m.x / 2).sum();
    let sum_y: i32 = luma_mvs.iter().map(|m| m.y / 2).sum();
    Ok(MotionVector {
        x: reduce_component_half_pel(sum_x, k),
        y: reduce_component_half_pel(sum_y, k),
    })
}


