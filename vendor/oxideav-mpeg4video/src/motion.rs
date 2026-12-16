//! §6.2.6.2 `motion_vector(mode)` bitstream decode plus the §7.6.3
//! general motion-vector decoding process (differential-MV
//! reconstruction + predictor add + modulo wrap).
//!
//! Round 6 stopped at the end of the B-VOP macroblock header prefix —
//! `dbquant` — leaving the bit reader positioned at the start of the
//! `motion_vector("…")` body. This module decodes that body for the
//! `"forward"` / `"backward"` / `"direct"` modes and reconstructs the
//! final motion-vector component from a caller-supplied predictor.
//!
//! ## Spec references
//!
//! All numbers come from ISO/IEC 14496-2:2004 (3rd edition), read by
//! the agent from
//! `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`:
//!
//! * §6.2.6.2 `motion_vector(mode)` syntax — `horizontal_mv_data` /
//!   `horizontal_mv_residual` / `vertical_mv_data` /
//!   `vertical_mv_residual`, with the residuals gated on
//!   `(vop_fcode != 1) && (mv_data != 0)`.
//! * §6.3.6.2 — `horizontal_mv_data` / `vertical_mv_data` are VLC codes
//!   from Table B.12; `*_mv_residual` are `r_size`-bit unsigned
//!   integers with `r_size = vop_fcode - 1`.
//! * §7.6.3 General motion vector decoding process — the
//!   `r_size`/`f`/`high`/`low`/`range` recurrence, the
//!   `MVD = (Abs(mv_data) - 1) * f + residual + 1` reconstruction, the
//!   predictor add `MVx = Px + MVDx`, and the modulo wrap into
//!   `[low:high]`. Per the §7.6.3 note the `mv_data` value is **two
//!   times** the "vector differences" column of Table B.12.
//! * Table B.12 — VLC table for MVD (65 rows, "vector differences"
//!   −16 … +16 in half-pel steps; the on-wire `mv_data` is the doubled
//!   integer −32 … +32). The +32 (`16`) row "shall not be used when
//!   vop_fcode == 1".
//! * Table 7-9 — `[low:high]` range per `vop_fcode` (a cross-check on
//!   the `f`-derived bounds).
//! * §7.6.5 Vector decoding processing in progressive P-/S(GMC)-VOP —
//!   the median-filter predictor. The three candidate predictors
//!   (`MV1`, `MV2`, `MV3`) are resolved by the four validity rules of
//!   §7.6.5 and combined component-wise with `Px = Median(MV1x, MV2x,
//!   MV3x)` / `Py = Median(MV1y, MV2y, MV3y)`. The worked example in
//!   the spec — `MV1=(-2,3)`, `MV2=(1,5)`, `MV3=(-1,7)` → `Px=-1`,
//!   `Py=5` — pins the `Median(a, b, c)` definition as the middle of
//!   three (the §4.1 operator clause does not list `Median`). The
//!   resolved `(Px, Py)` feeds straight into
//!   [`reconstruct_motion_vector`].
//!
//! ## Out of scope (this round)
//!
//! * **Gathering** the candidate predictors from the spatial
//!   neighbourhood is owned by [`crate::mv_predictor_grid`] (the
//!   `MV1`/`MV2`/`MV3` block positions of Figure 7-34 and the four-MV
//!   vs single-MV cases); this module resolves and medians candidates
//!   the caller has already gathered, marking transparent / out-of-VOP
//!   / out-of-packet neighbours as `None`. The S(GMC)-VOP
//!   `mcsel == '1'` averaged-vector substitution of §7.8.7.3 is
//!   handled by [`averaged_motion_vector`].
//! * The "direct" mode's predictor scaling from the co-located P-VOP MV
//!   (§7.6.6) — `"direct"` here decodes only its `mv_data` pair (no
//!   residuals, exactly as the §6.2.6.2 syntax shows) and reconstructs
//!   the *delta* via §7.6.3 with `Px = Py = 0`; the scaled-predictor
//!   combination is a later round.
//! * The four-MV (`inter4v`) per-block decode loop — the caller invokes
//!   `decode_motion_vector` once per block.
//! * Interlaced field motion vectors (`field_prediction`) and the
//!   half-precision vertical adjustment of §7.6.3's closing paragraph.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::{BitReader, BitReaderError};

/// Prediction mode passed to [`decode_motion_vector`], matching the
/// `mode` argument of the §6.2.6.2 `motion_vector(mode)` syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum MvMode {
    /// `"direct"` — both components are a bare `mv_data` VLC with no
    /// residual (the §6.2.6.2 `if (mode == "direct")` branch).
    Direct,
    /// `"forward"` — each component is `mv_data` plus an optional
    /// `r_size`-bit residual, gated on `vop_fcode_forward`.
    Forward,
    /// `"backward"` — same shape as forward but gated on
    /// `vop_fcode_backward`.
    Backward,
}

/// Errors produced by the motion-vector decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MotionParseError {
    /// The supplied bit reader ran out mid-field.
    Truncated,
    /// The leading bits did not match any code in Table B.12. The
    /// next-13-bits window we tried to match is reported for
    /// diagnostics.
    InvalidMvData {
        /// The next-13-bits window (right-aligned) we tried to match.
        window: u16,
    },
    /// `vop_fcode` was outside the valid `1..=7` range (Table 7-9). A
    /// value of `0` is forbidden by §6.3.5; values above `7` exceed the
    /// table.
    InvalidFcode(u8),
    /// `field_prediction == 1` was supplied in a context the §6.2.6 /
    /// §6.2.6.3 syntax cannot produce — a direct-mode body (the
    /// §6.2.6.3 `mb_type != "1"` clause keeps the bit from ever being
    /// coded for a direct macroblock and the §6.2.6 direct line has no
    /// second invocation), a four-MV `inter4v` macroblock, or an intra
    /// macroblock (the §6.2.6.3 outer guard requires
    /// `derived_mb_type < 2`).
    InvalidFieldPredictionContext,
}

impl core::fmt::Display for MotionParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            MotionParseError::Truncated => write!(f, "motion vector field truncated"),
            MotionParseError::InvalidMvData { window } => {
                write!(f, "invalid mv_data prefix (next-13-bits = 0b{window:013b})")
            }
            MotionParseError::InvalidFcode(c) => {
                write!(f, "vop_fcode {c} outside valid range 1..=7")
            }
            MotionParseError::InvalidFieldPredictionContext => {
                write!(
                    f,
                    "field_prediction set in a context §6.2.6/§6.2.6.3 cannot produce"
                )
            }
        }
    }
}


impl From<BitReaderError> for MotionParseError {
    fn from(_: BitReaderError) -> Self {
        MotionParseError::Truncated
    }
}

/// A reconstructed differential motion vector (the §7.6.3 `MVDx`,
/// `MVDy`), in half-sample units when `quarter_sample == 0` or
/// quarter-sample units when `quarter_sample == 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct MotionVectorDelta {
    /// Reconstructed horizontal differential component (`MVDx`).
    pub dx: i32,
    /// Reconstructed vertical differential component (`MVDy`).
    pub dy: i32,
}

/// A reconstructed (final) motion vector — the §7.6.3 `MVx`, `MVy`
/// after the predictor add and the modulo wrap into `[low:high]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct MotionVector {
    /// Reconstructed horizontal component (`MVx`).
    pub x: i32,
    /// Reconstructed vertical component (`MVy`).
    pub y: i32,
}

// ---------------------------------------------------------------------------
// Table B.12 — VLC table for MVD (ISO/IEC 14496-2:2004 §B.1.3).
//
// Each entry is `(code_bits, code_len, mv_data)` where `mv_data` is the
// **doubled** integer the §7.6.3 note specifies: `mv_data = 2 * (vector
// differences column)`. The "vector differences" run from −16 to +16 in
// 0.5 steps, so the on-wire `mv_data` runs from −32 to +32.
//
// The table is symmetric in length but not bit-pattern, so it is
// transcribed in full. A 13-bit window is enough to disambiguate every
// row (the longest codes are 13 bits).
// ---------------------------------------------------------------------------

/// One Table B.12 row: `(code_bits, code_len, mv_data)`.
///
/// The binary literals are written with no digit grouping: the codes
/// are variable-length VLC prefixes (1..13 bits), so uniform 4-bit
/// nibble grouping would misrepresent the bit boundaries. The authentic
/// nibble layout from the spec table is reproduced in the trailing
/// `// "bits" → half-pel` comment on each row.
#[rustfmt::skip]
const MVD_TABLE: &[(u16, u8, i32)] = &[
    // Negative half — "vector differences" −16 … −0.5.
    (0b0000000000101, 13, -32), // 0000 0000 0010 1 → -16
    (0b0000000000111, 13, -31), // 0000 0000 0011 1 → -15.5
    (0b000000000101,  12, -30), // 0000 0000 0101   → -15
    (0b000000000111,  12, -29), // 0000 0000 0111   → -14.5
    (0b000000001001,  12, -28), // 0000 0000 1001   → -14
    (0b000000001011,  12, -27), // 0000 0000 1011   → -13.5
    (0b000000001101,  12, -26), // 0000 0000 1101   → -13
    (0b000000001111,  12, -25), // 0000 0000 1111   → -12.5
    (0b00000001001,   11, -24), // 0000 0001 001    → -12
    (0b00000001011,   11, -23), // 0000 0001 011    → -11.5
    (0b00000001101,   11, -22), // 0000 0001 101    → -11
    (0b00000001111,   11, -21), // 0000 0001 111    → -10.5
    (0b00000010001,   11, -20), // 0000 0010 001    → -10
    (0b00000010011,   11, -19), // 0000 0010 011    → -9.5
    (0b00000010101,   11, -18), // 0000 0010 101    → -9
    (0b00000010111,   11, -17), // 0000 0010 111    → -8.5
    (0b00000011001,   11, -16), // 0000 0011 001    → -8
    (0b00000011011,   11, -15), // 0000 0011 011    → -7.5
    (0b00000011101,   11, -14), // 0000 0011 101    → -7
    (0b00000011111,   11, -13), // 0000 0011 111    → -6.5
    (0b00000100001,   11, -12), // 0000 0100 001    → -6
    (0b00000100011,   11, -11), // 0000 0100 011    → -5.5
    (0b0000010011,    10, -10), // 0000 0100 11     → -5
    (0b0000010101,    10, -9),  // 0000 0101 01     → -4.5
    (0b0000010111,    10, -8),  // 0000 0101 11     → -4
    (0b00000111,      8,  -7),  // 0000 0111        → -3.5
    (0b00001001,      8,  -6),  // 0000 1001        → -3
    (0b00001011,      8,  -5),  // 0000 1011        → -2.5
    (0b0000111,       7,  -4),  // 0000 111         → -2
    (0b00011,         5,  -3),  // 0001 1           → -1.5
    (0b0011,          4,  -2),  // 0011             → -1
    (0b011,           3,  -1),  // 011              → -0.5
    // Zero.
    (0b1,             1,  0),   // 1                → 0
    // Positive half — "vector differences" +0.5 … +16.
    (0b010,           3,  1),   // 010              → 0.5
    (0b0010,          4,  2),   // 0010             → 1
    (0b00010,         5,  3),   // 0001 0           → 1.5
    (0b0000110,       7,  4),   // 0000 110         → 2
    (0b00001010,      8,  5),   // 0000 1010        → 2.5
    (0b00001000,      8,  6),   // 0000 1000        → 3
    (0b00000110,      8,  7),   // 0000 0110        → 3.5
    (0b0000010110,    10, 8),   // 0000 0101 10     → 4
    (0b0000010100,    10, 9),   // 0000 0101 00     → 4.5
    (0b0000010010,    10, 10),  // 0000 0100 10     → 5
    (0b00000100010,   11, 11),  // 0000 0100 010    → 5.5
    (0b00000100000,   11, 12),  // 0000 0100 000    → 6
    (0b00000011110,   11, 13),  // 0000 0011 110    → 6.5
    (0b00000011100,   11, 14),  // 0000 0011 100    → 7
    (0b00000011010,   11, 15),  // 0000 0011 010    → 7.5
    (0b00000011000,   11, 16),  // 0000 0011 000    → 8
    (0b00000010110,   11, 17),  // 0000 0010 110    → 8.5
    (0b00000010100,   11, 18),  // 0000 0010 100    → 9
    (0b00000010010,   11, 19),  // 0000 0010 010    → 9.5
    (0b00000010000,   11, 20),  // 0000 0010 000    → 10
    (0b00000001110,   11, 21),  // 0000 0001 110    → 10.5
    (0b00000001100,   11, 22),  // 0000 0001 100    → 11
    (0b00000001010,   11, 23),  // 0000 0001 010    → 11.5
    (0b00000001000,   11, 24),  // 0000 0001 000    → 12
    (0b000000001110,  12, 25),  // 0000 0000 1110   → 12.5
    (0b000000001100,  12, 26),  // 0000 0000 1100   → 13
    (0b000000001010,  12, 27),  // 0000 0000 1010   → 13.5
    (0b000000001000,  12, 28),  // 0000 0000 1000   → 14
    (0b000000000110,  12, 29),  // 0000 0000 0110   → 14.5
    (0b000000000100,  12, 30),  // 0000 0000 0100   → 15
    (0b0000000000110, 13, 31),  // 0000 0000 0011 0 → 15.5
    (0b0000000000100, 13, 32),  // 0000 0000 0010 0 → 16 (forbidden when vop_fcode==1)
];

/// The widest Table B.12 code is 13 bits.
const MVD_MAX_CODE_LEN: usize = 13;

/// Encoder-side view of the Table B.12 `mv_data` VLC list
/// (`(code_bits, code_len, mv_data)` rows), used by
/// [`crate::vlc_encode`] to build its reverse lookup.
pub(crate) fn mvd_table() -> &'static [(u16, u8, i32)] {
    MVD_TABLE
}

/// Decode one `mv_data` VLC (Table B.12) from `br`. Returns the doubled
/// integer `mv_data` value (`= 2 * vector_differences`).
fn decode_mv_data(br: &mut BitReader<'_>) -> Result<i32, MotionParseError> {
    let remaining = br.remaining_bits().min(MVD_MAX_CODE_LEN);
    if remaining == 0 {
        return Err(MotionParseError::Truncated);
    }
    let window = br.next_bits(remaining)? as u16;
    let window_len = remaining as u8;
    for &(code, len, mv_data) in MVD_TABLE {
        if (len as usize) <= remaining {
            let shift = window_len - len;
            if (window >> shift) == code {
                br.skip_bits(len as usize)?;
                return Ok(mv_data);
            }
        }
    }
    Err(MotionParseError::InvalidMvData { window })
}

/// Reconstruct one differential component from a decoded `mv_data` and
/// its (optional) residual, per the §7.6.3 recurrence.
///
/// `f = 1 << (vop_fcode - 1)`. When `f == 1` or `mv_data == 0` the
/// component is `mv_data` itself; otherwise it is
/// `(Abs(mv_data) - 1) * f + residual + 1`, negated when `mv_data < 0`.
fn reconstruct_component(mv_data: i32, residual: i32, f: i32) -> i32 {
    if f == 1 || mv_data == 0 {
        mv_data
    } else {
        let magnitude = (mv_data.abs() - 1) * f + residual + 1;
        if mv_data < 0 { -magnitude } else { magnitude }
    }
}

/// `f`, `low`, `high`, `range` for a given `vop_fcode` (§7.6.3).
///
/// Returns `Err(InvalidFcode)` when `vop_fcode` is outside `1..=7`.
fn fcode_bounds(vop_fcode: u8) -> Result<(i32, i32, i32, i32), MotionParseError> {
    if !(1..=7).contains(&vop_fcode) {
        return Err(MotionParseError::InvalidFcode(vop_fcode));
    }
    let r_size = i32::from(vop_fcode) - 1;
    let f = 1i32 << r_size;
    let high = 32 * f - 1;
    let low = -32 * f;
    let range = 64 * f;
    Ok((f, low, high, range))
}

/// Decode one `motion_vector(mode)` body and reconstruct its
/// differential motion vector (`MVDx`, `MVDy`) per §6.2.6.2 + §7.6.3.
///
/// `vop_fcode` is `vop_fcode_forward` for [`MvMode::Forward`] /
/// [`MvMode::Direct`] and `vop_fcode_backward` for
/// [`MvMode::Backward`]; the caller picks the right one from the VOP
/// header. The residuals are read only when `vop_fcode != 1 && mv_data
/// != 0`, exactly as the §6.2.6.2 syntax gates them. The `"direct"`
/// branch never reads residuals.
///
/// On return the bit reader is positioned immediately after the
/// (last) component's residual / `mv_data`.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_motion_vector_delta(
    br: &mut BitReader<'_>,
    mode: MvMode,
    vop_fcode: u8,
) -> Result<MotionVectorDelta, MotionParseError> {
    let (f, _low, _high, _range) = fcode_bounds(vop_fcode)?;
    // §7.6.9.5.2 / §7.7.2.2: the direct-mode delta "is decoded assuming
    // f_code == 1 regardless of the number in VOP header" — no residual
    // bits are read AND the reconstruction scale is 1 (MVD == mv_data),
    // whatever the VOP's fcode says.
    let f = if mode == MvMode::Direct { 1 } else { f };
    let reads_residual = f != 1;

    let h_data = decode_mv_data(br)?;
    let h_residual = if reads_residual && h_data != 0 {
        br.read_bits(r_size_bits(vop_fcode))? as i32
    } else {
        0
    };
    let v_data = decode_mv_data(br)?;
    let v_residual = if reads_residual && v_data != 0 {
        br.read_bits(r_size_bits(vop_fcode))? as i32
    } else {
        0
    };

    Ok(MotionVectorDelta {
        dx: reconstruct_component(h_data, h_residual, f),
        dy: reconstruct_component(v_data, v_residual, f),
    })
}

/// `r_size = vop_fcode - 1`, the residual width in bits (§6.3.6.2).
fn r_size_bits(vop_fcode: u8) -> usize {
    usize::from(vop_fcode.saturating_sub(1))
}

/// Combine a reconstructed differential MV with a predictor `(px, py)`
/// and apply the §7.6.3 modulo wrap into the `[low:high]` range
/// (Table 7-9), producing the final `(MVx, MVy)`.
///
/// `vop_fcode` selects the wrap range. The predictor itself is the
/// caller's responsibility (median of neighbouring block vectors,
/// §7.6.5) and is out of scope for this module.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn reconstruct_motion_vector(
    delta: MotionVectorDelta,
    px: i32,
    py: i32,
    vop_fcode: u8,
) -> Result<MotionVector, MotionParseError> {
    let (_f, low, high, range) = fcode_bounds(vop_fcode)?;
    Ok(MotionVector {
        x: wrap_component(px + delta.dx, low, high, range),
        y: wrap_component(py + delta.dy, low, high, range),
    })
}

/// The §7.6.3 modulo wrap: add `range` once if below `low`, subtract
/// `range` once if above `high`.
fn wrap_component(mut value: i32, low: i32, high: i32, range: i32) -> i32 {
    if value < low {
        value += range;
    }
    if value > high {
        value -= range;
    }
    value
}

// ---------------------------------------------------------------------------
// §7.6.5 — median-filter motion-vector predictor (progressive P-/S(GMC)-VOP).
// ---------------------------------------------------------------------------

/// `Median(a, b, c)` — the middle value of three integers (§7.6.5).
///
/// The §4.1 arithmetic-operator clause does not define `Median`; the
/// §7.6.5 worked example (`Median(-2, 1, -1) = -1`,
/// `Median(3, 5, 7) = 5`) fixes it as the order statistic that discards
/// the smallest and the largest of the three.
fn median3(a: i32, b: i32, c: i32) -> i32 {
    // max(min(a,b), min(max(a,b), c)) — the middle of three.
    a.max(b).min(a.min(b).max(c))
}

/// Resolve the three §7.6.5 candidate predictors into concrete vectors.
///
/// Each input slot is `Some(vector)` when the corresponding spatial
/// neighbour block vector is **valid** (the neighbour exists, is
/// non-transparent, and is inside the current VOP / video packet /
/// GOB), or `None` when it is **not valid** (transparent neighbour,
/// transparent block of the current MB, or a neighbour outside the
/// current VOP / video packet / GOB — all "treated as transparent" per
/// the §7.6.5 note).
///
/// The four §7.6.5 decision rules are then applied:
///
/// 1. A valid candidate keeps its block vector.
/// 2. If exactly **one** candidate is not valid, it is set to zero.
/// 3. If exactly **two** candidates are not valid, they are set to the
///    one remaining valid candidate.
/// 4. If **all three** candidates are not valid, they are set to zero.
///
/// Returns the resolved `[MV1, MV2, MV3]` triple.
fn resolve_candidates(candidates: [Option<MotionVector>; 3]) -> [MotionVector; 3] {
    let zero = MotionVector { x: 0, y: 0 };
    let valid_count = candidates.iter().filter(|c| c.is_some()).count();

    match valid_count {
        // Rule 4: all three invalid → all zero.
        0 => [zero, zero, zero],
        // Rule 3: exactly two invalid → the invalid pair takes the one
        // remaining valid candidate.
        1 => {
            let only = candidates
                .iter()
                .find_map(|c| *c)
                .expect("valid_count == 1 implies a Some");
            [only, only, only]
        }
        // Rule 2: exactly one invalid → that one becomes zero; the two
        // valid candidates keep their vectors. (Rule 1 for the valid
        // ones is the `unwrap_or(zero)` identity here.)
        // Rule 1 (all valid, valid_count == 3) also flows through this
        // arm: every slot is `Some`, so each keeps its block vector.
        _ => [
            candidates[0].unwrap_or(zero),
            candidates[1].unwrap_or(zero),
            candidates[2].unwrap_or(zero),
        ],
    }
}

/// Compute the §7.6.5 motion-vector predictor `(Px, Py)` from the three
/// spatial candidate predictors.
///
/// The candidates are first resolved by the four §7.6.5 validity rules
/// (see [`resolve_candidates`] — `None` marks an invalid / transparent
/// neighbour), then combined component-wise:
///
/// ```text
/// Px = Median(MV1x, MV2x, MV3x)
/// Py = Median(MV1y, MV2y, MV3y)
/// ```
///
/// The returned vector is the `(Px, Py)` predictor that
/// [`reconstruct_motion_vector`] adds to the decoded differential MV.
/// Gather the candidates from the spatial neighbourhood via
/// [`crate::mv_predictor_grid::MvGrid::predictor_candidates`].
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn predict_motion_vector(candidates: [Option<MotionVector>; 3]) -> MotionVector {
    let [mv1, mv2, mv3] = resolve_candidates(candidates);
    MotionVector {
        x: median3(mv1.x, mv2.x, mv3.x),
        y: median3(mv1.y, mv2.y, mv3.y),
    }
}

// ---------------------------------------------------------------------------
// §7.7.2.1 — field-MV predictor (interlaced P-/S(GMC)-VOP, CASE 1/2/3).
//
// When either the current macroblock or one of its three §7.6.5 spatial
// neighbour candidates is field predicted, the candidate vector each
// neighbour contributes to the `Median` depends on how that neighbour is
// itself coded:
//
//   * A frame-predicted neighbour (1-MV, or — for an `inter4v` neighbour —
//     the 8×8 block vector closest to the current MB's upper-left block,
//     already selected by the caller before reaching this layer)
//     contributes its frame motion vector unchanged.
//   * A field-predicted neighbour contributes the average of its two
//     field motion vectors, with `Div2Round(MVf1 + MVf2)` applied
//     component-wise so all fractional-pel offsets collapse onto the
//     half- or quarter-pel grid (§7.7.2.1 CASE 2 / CASE 3; Figure 7-47).
//
// The three resolved candidates are then medianed component-wise exactly
// as in the progressive predictor — `Px = Median(MV1x, MV2x, MV3x)`,
// `Py = Median(MV1y, MV2y, MV3y)`. The §7.6.5 validity rules (a `None`
// slot marks a transparent / out-of-VOP neighbour) are applied first,
// identically to [`predict_motion_vector`].
//
// CASE 1 (current field-predicted, no field-predicted neighbour) is the
// degenerate form where every neighbour is `Frame`, so this layer reduces
// to the progressive `Median`; the case distinction in the spec governs
// only how the resulting `(Px, Py)` is *applied* — a field-predicted
// current MB reconstructs both fields via
// [`crate::field_motion::reconstruct_field_motion_vectors`]
// (`MVx fi = MVDx fi + Px`, `MVy fi = 2*(MVDy fi + Py/2)`), while a
// frame-predicted current MB (CASE 2) uses the plain
// `MVx = MVDx + Px` / `MVy = MVDy + Py` of [`reconstruct_motion_vector`].
// ---------------------------------------------------------------------------

/// `Div2Round(x) = (x >> 1) | (x & 1)` (§7.7.2.1) — the averaging-rounding
/// operator the field-MV candidate mapping shares with
/// [`crate::field_motion::div2_round`], duplicated here so the predictor
/// layer has no dependency on the field-MC module.
const fn div2_round(x: i32) -> i32 {
    (x >> 1) | (x & 1)
}

/// One §7.7.2.1 spatial-neighbour candidate for the field-MV predictor.
///
/// The caller classifies each of the three §7.6.5 neighbour slots:
///
/// * [`FieldPredCandidate::Frame`] — a frame-predicted (or already-
///   block-selected `inter4v`) neighbour; its frame motion vector is the
///   candidate verbatim.
/// * [`FieldPredCandidate::Field`] — a field-predicted neighbour; its two
///   field motion vectors (top `MV f1`, bottom `MV f2`, in that order)
///   are averaged with `Div2Round` per component to form the candidate.
/// * [`FieldPredCandidate::Invalid`] — a transparent / out-of-VOP /
///   out-of-video-packet neighbour ("treated as transparent" per §7.6.5),
///   equivalent to `None` in [`predict_motion_vector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum FieldPredCandidate {
    /// Frame-predicted neighbour — frame MV used directly.
    Frame(MotionVector),
    /// Field-predicted neighbour — top (`MV f1`) then bottom (`MV f2`)
    /// field MV, averaged via `Div2Round(MVf1 + MVf2)` per component.
    Field {
        /// Top-field motion vector (`MV f1`).
        top: MotionVector,
        /// Bottom-field motion vector (`MV f2`).
        bottom: MotionVector,
    },
    /// Transparent / out-of-VOP neighbour (`None` equivalent).
    Invalid,
}

impl FieldPredCandidate {
    /// Map this neighbour to its §7.7.2.1 candidate vector, or `None`
    /// when the neighbour is invalid (so the §7.6.5 validity rules in
    /// [`resolve_candidates`] still apply).
    fn to_candidate_vector(self) -> Option<MotionVector> {
        match self {
            FieldPredCandidate::Frame(mv) => Some(mv),
            // CASE 2 / CASE 3: a field-predicted neighbour contributes
            // `Div2Round(MVf1 + MVf2)` component-wise (Figure 7-47).
            FieldPredCandidate::Field { top, bottom } => Some(MotionVector {
                x: div2_round(top.x + bottom.x),
                y: div2_round(top.y + bottom.y),
            }),
            FieldPredCandidate::Invalid => None,
        }
    }
}

/// Compute the §7.7.2.1 field-MV predictor `(Px, Py)` from the three
/// classified spatial neighbour candidates (CASE 1 / CASE 2 / CASE 3).
///
/// Each [`FieldPredCandidate`] is first mapped to its candidate vector —
/// a frame neighbour contributes its frame MV, a field neighbour the
/// `Div2Round`-averaged pair, an invalid neighbour `None` — then the
/// §7.6.5 validity rules (a single invalid → zero; two invalid → the one
/// valid; all invalid → zero) are applied and the surviving triple is
/// medianed component-wise:
///
/// ```text
/// Px = Median(MV1x, MV2x, MV3x)
/// Py = Median(MV1y, MV2y, MV3y)
/// ```
///
/// The returned `(Px, Py)` is the **shared** predictor both fields of a
/// field-predicted current macroblock add to their differentials via
/// [`crate::field_motion::reconstruct_field_motion_vectors`] (CASE 1 /
/// CASE 3), or that a frame-predicted current macroblock adds once via
/// [`reconstruct_motion_vector`] (CASE 2).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn predict_field_motion_vector(candidates: [FieldPredCandidate; 3]) -> MotionVector {
    let mapped = [
        candidates[0].to_candidate_vector(),
        candidates[1].to_candidate_vector(),
        candidates[2].to_candidate_vector(),
    ];
    predict_motion_vector(mapped)
}

// ---------------------------------------------------------------------------
// §7.8.7.3 — S(GMC)-VOP averaged-vector substitution.
//
// Macroblocks with `mcsel == 1` do not carry their own block motion vector;
// pel-wise motion vectors are produced by sprite warping (§7.8.5). When such
// a macroblock is referenced as a neighbour for the §7.6.5 median predictor
// (or as the co-located reference for B-VOP direct mode, §7.6.6), the spec
// substitutes the per-pixel-averaged motion vector
//
//     AMVx = (Σ MVx(x,y)) // Nb           AMVy = (Σ MVy(x,y)) // Nb
//
// with `Nb = 256` (all 16×16 luminance pixels). The averaged value is then
// quantised to the target sub-pel grid (half-pel when `quarter_sample == 0`,
// quarter-pel when `quarter_sample == 1`) and clipped to the Table 7-9
// `[low:high]` range for the supplied `vop_fcode`.
//
// The spec's `//` operator (§3.4) is integer division with rounding to the
// nearest integer; half-integer values are rounded **away from zero**. The
// pel-wise input MVs arrive in a caller-defined fixed-point unit; the
// `pel_denominator` parameter tells this function what fraction of a pel one
// integer step represents.
// ---------------------------------------------------------------------------

/// The §7.8.7.3 luminance-block pixel count (`Nb = 256`, all 16×16 pixels
/// of one macroblock).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const AMV_PIXEL_COUNT: usize = 256;

/// Integer division with rounding to the nearest integer, ties **away
/// from zero** (the spec's `//` operator, §3.4). `denom` must be positive.
fn rdiv_away(num: i64, denom: i64) -> i64 {
    debug_assert!(denom > 0);
    let half = denom / 2;
    if num >= 0 {
        (num + half) / denom
    } else {
        -((-num + half) / denom)
    }
}

/// Compute the §7.8.7.3 averaged motion vector for one S(GMC)-VOP
/// `mcsel == 1` macroblock and quantise it to the target sub-pel grid.
///
/// `pel_mvs_x` / `pel_mvs_y` are the 16×16 = 256 luminance pel-wise motion
/// vectors produced by sprite warping (§7.8.5), each measured in
/// `1 / pel_denominator` of a pel. `pel_denominator` is the caller's
/// fixed-point grid (`1` for integer pel, `2` for half-pel input,
/// `4` for quarter-pel input, `16` for the sixteenth-pel grid used by
/// the §7.8.5 sub-pel warping pipeline, etc.) and must be non-zero;
/// any positive value yields well-defined integer arithmetic via the
/// spec's `//` rounding.
///
/// The returned [`MotionVector`] is the candidate predictor in
/// **half-pel units** when `quarter_sample == false` or **quarter-pel
/// units** when `quarter_sample == true` — the same unit the rest of
/// this module uses for `MotionVector` values, and the unit the
/// Table 7-9 `[low:high]` range applies to. Out-of-range values are
/// clipped per the §7.8.7.3 final sentence ("If the quantised AMV is
/// outside the motion vector range specified by f_code, it is clipped
/// in the range").
///
/// Returns [`MotionParseError::InvalidFcode`] when `vop_fcode` is
/// outside `1..=7` and [`MotionParseError::Truncated`] (re-used as a
/// generic "bad-input" sentinel) when `pel_denominator` is zero.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn averaged_motion_vector(
    pel_mvs_x: &[i64; AMV_PIXEL_COUNT],
    pel_mvs_y: &[i64; AMV_PIXEL_COUNT],
    pel_denominator: u32,
    quarter_sample: bool,
    vop_fcode: u8,
) -> Result<MotionVector, MotionParseError> {
    let (_f, low, high, _range) = fcode_bounds(vop_fcode)?;
    if pel_denominator == 0 {
        return Err(MotionParseError::Truncated);
    }
    // Real AMV = sum / (Nb * pel_denominator) pels.
    // Output integer in `1 / out_unit`-pel units is
    //     (out_unit * sum) // (Nb * pel_denominator)
    // with `//` the §3.4 round-half-away-from-zero division.
    let nb = AMV_PIXEL_COUNT as i64;
    let out_unit: i64 = if quarter_sample { 4 } else { 2 };
    let denom_out: i64 = nb * i64::from(pel_denominator);
    let sum_x: i64 = pel_mvs_x.iter().copied().sum();
    let sum_y: i64 = pel_mvs_y.iter().copied().sum();
    let mut amv_x = rdiv_away(out_unit * sum_x, denom_out);
    let mut amv_y = rdiv_away(out_unit * sum_y, denom_out);
    let low = i64::from(low);
    let high = i64::from(high);
    amv_x = amv_x.clamp(low, high);
    amv_y = amv_y.clamp(low, high);
    Ok(MotionVector {
        x: amv_x as i32,
        y: amv_y as i32,
    })
}

// ---------------------------------------------------------------------------
// §7.6.9.5.2 — Direct-mode forward + backward motion-vector derivation
// (ISO/IEC 14496-2:2004 third edition).
//
// A direct-mode B-VOP macroblock does not carry its own forward / backward
// MV pair on the wire. Instead, the spec linearly scales the motion vector
// `MV` of the co-located macroblock in the temporally next anchor VOP
// (the most recent I-, P-, or S(GMC)-VOP) by the §7.6.7 temporal-reference
// difference `TRB / TRD`, then applies a single delta vector `MVD`
// (decoded via `decode_motion_vector_delta` with `MvMode::Direct`):
//
//     MVF = (TRB * MV) / TRD + MVD
//     MVB = (MVD == 0) ? ((TRB - TRD) * MV) / TRD
//                      : MVF - MV
//
// where the division `/` is the §3.4 truncation-toward-zero integer
// division (matching Rust's `i32::Div` semantics on signed operands).
//
// `MV` is the co-located block vector after §7.6.1.6 vector padding,
// applied independently to each of the four luminance blocks
// `i = 0,1,2,3` (Figure 6-8 sub-block order). When the co-located
// macroblock is part of an S(GMC)-VOP with `mcsel == 1` the spec
// substitutes the §7.8.7.3 averaged motion vector for `MV` (the caller
// already produces that via `averaged_motion_vector`). When the
// co-located macroblock is transparent or the slot is otherwise
// unavailable, the spec falls back to `MV = (0, 0)` and direct mode
// stays enabled (§7.6.9.5.1 final sentence).
//
// `TRB` is the temporal-reference difference between the current B-VOP
// and the previous (forward) anchor VOP; `TRD` is the temporal-reference
// difference between the temporally next (backward) anchor and the
// previous anchor — `TRD` is therefore the full inter-anchor span and
// is strictly positive whenever direct mode applies (the §7.6.7
// numbering convention places consecutive B-VOPs strictly between two
// anchors, so the next anchor's `modulo_time_base`-extended TR is
// strictly greater than the previous anchor's).
//
// Quarter-sample handling (§7.6.9.5.2 fourth paragraph): when `MV` is
// in quarter-pel units and `MVD` is in half-pel units, `MV` is first
// halved component-wise and rounded to the nearest half-pel position
// via Table 7-13 — exactly the same reduction
// `quarter_sample::reduce_qpel_to_half_pel_chroma` performs for
// chrominance MV reduction. The conversion happens **before** the
// `TRB * MV / TRD` multiplication so the entire formula runs in a
// single, consistent sub-pel grid.
//
// This module does not gather `MV` from the reference VOP's macroblock
// grid (that bookkeeping is the caller's responsibility, alongside the
// §7.6.1.6 vector padding); it expects a resolved `MV` and produces the
// `(MVF, MVB)` pair the §7.6.9.5.3 prediction-block generator consumes.
// ---------------------------------------------------------------------------

/// Whether the supplied co-located MV is already on the same sub-pel
/// grid as the delta MV, or needs the §7.6.9.5.2 quarter-to-half-pel
/// conversion described in the fourth paragraph of the subclause.
///
/// `Match` covers the two homogeneous cases (`MV` and `MVD` both in
/// half-pel units when `quarter_sample == 0`, or both in quarter-pel
/// units when `quarter_sample == 1`). `QpelMvToHalfPel` covers the
/// fourth-paragraph mismatch ("MV components of the co-located macroblock
/// are given in quarter sample units and the components MVDx and MVDy of
/// the delta vector are given in half sample units"), in which case
/// `MV` is divided by 2 and rounded via Table 7-13 before the linear
/// scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum DirectMvUnits {
    /// The co-located MV and the delta MV share the same sub-pel grid;
    /// no pre-scaling conversion is needed.
    Match,
    /// The co-located MV is in quarter-pel units but the delta MV is
    /// in half-pel units; halve `MV` componentwise via Table 7-13
    /// before the `TRB * MV / TRD` linear scaling.
    QpelMvToHalfPel,
}

/// Co-located reference-MV state for the §7.6.9.5.2 direct-mode
/// derivation.
///
/// `Mv` carries the resolved block vector after the §7.6.1.6 vector
/// padding step (or the §7.8.7.3 averaged MV for the
/// co-located-`mcsel == 1` S(GMC)-VOP case — the caller decides which
/// substitution applies and passes the resolved vector in).
///
/// `TransparentOrAbsent` covers the §7.6.9.5.1 final-sentence fallback:
/// "If the co-located macroblock is transparent and thus the MVs are
/// not available, the direct mode is still enabled by setting MV
/// vectors to zero vectors." The caller uses this variant when the
/// reference grid slot is transparent / out-of-bounds / unavailable;
/// the derivation then runs with `MV = (0, 0)`, the delta MVD passing
/// through unchanged into both `MVF` and `MVB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum DirectCoLocatedMv {
    /// A resolved (and §7.6.1.6-padded) reference-block motion vector.
    Mv(MotionVector),
    /// The co-located block is transparent or otherwise unavailable;
    /// substitute `MV = (0, 0)` per §7.6.9.5.1's final sentence.
    TransparentOrAbsent,
}

/// Errors specific to the §7.6.9.5.2 direct-mode MV derivation.
///
/// Generic motion-vector parse errors (out-of-range `vop_fcode`,
/// truncated bit stream) keep flowing through [`MotionParseError`];
/// `DirectMvError` extends the surface with the temporal-reference
/// preconditions §7.6.7 imposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DirectMvError {
    /// `trd` was zero (or non-positive). §7.6.7 places the next
    /// anchor strictly after the previous anchor whenever direct mode
    /// applies, so a `TRD` of zero indicates a stream-level error
    /// (two consecutive anchors with identical extended TR).
    InvalidTrd(i32),
    /// `trb` was outside `0..=trd`. The B-VOP lies temporally between
    /// the two anchors, so `0 <= trb <= trd` always holds — a
    /// violation indicates a malformed temporal-reference sequence.
    TrbOutOfRange {
        /// The supplied `TRB` value.
        trb: i32,
        /// The supplied `TRD` value (the upper bound for `TRB`).
        trd: i32,
    },
}

impl core::fmt::Display for DirectMvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DirectMvError::InvalidTrd(v) => write!(
                f,
                "direct-mode TRD must be positive (§7.6.7), got TRD = {v}"
            ),
            DirectMvError::TrbOutOfRange { trb, trd } => write!(
                f,
                "direct-mode TRB must satisfy 0 <= TRB <= TRD, got TRB = {trb}, TRD = {trd}"
            ),
        }
    }
}


/// Resolved §7.6.9.5.2 direct-mode (`MVF`, `MVB`) pair for one
/// luminance sub-block.
///
/// `forward` is the forward motion vector `MVF` (predicted from the
/// previous anchor); `backward` is `MVB` (predicted from the temporally
/// next anchor). Units match the input delta MV's units (half-pel when
/// `quarter_sample == 0`, quarter-pel when `quarter_sample == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct DirectModeMv {
    /// The forward motion vector `MVF` per §7.6.9.5.2.
    pub forward: MotionVector,
    /// The backward motion vector `MVB` per §7.6.9.5.2.
    pub backward: MotionVector,
}

/// §7.6.9.5.2 fourth-paragraph quarter→half-pel reduction.
///
/// Halves each component of `mv` (truncating toward `-∞` to match the
/// spec's `/ 2` on a quarter-pel grid) and applies Table 7-13's
/// fractional rounding via
/// [`crate::quarter_sample::reduce_qpel_to_half_pel_chroma`]. Public
/// so callers can pre-apply the reduction once per macroblock (e.g.
/// when the reference is four block-vectors and the delta `MVD` is
/// half-pel) and pass an already-converted `MV` directly into
/// [`direct_mode_motion_vector`] with [`DirectMvUnits::Match`].
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn direct_mode_reduce_qpel_to_half_pel(mv: MotionVector) -> MotionVector {
    use crate::quarter_sample::reduce_qpel_to_half_pel_chroma;
    MotionVector {
        x: reduce_qpel_to_half_pel_chroma(mv.x),
        y: reduce_qpel_to_half_pel_chroma(mv.y),
    }
}

/// Derive the §7.6.9.5.2 direct-mode forward + backward motion vectors
/// for one luminance sub-block.
///
/// `co_located` is the resolved reference-MV state (a §7.6.1.6-padded
/// block vector, the §7.8.7.3 averaged MV, or the transparent/absent
/// zero-MV fallback). `mvd` is the single shared delta motion vector
/// decoded via [`decode_motion_vector_delta`] with [`MvMode::Direct`].
/// `trb` and `trd` are the §7.6.7 temporal-reference distances
/// (`TRB`: current B-VOP to previous anchor; `TRD`: temporally next
/// anchor to previous anchor — see §7.6.9.5.2 paragraph 3).
///
/// `units` selects the §7.6.9.5.2 fourth-paragraph quarter→half-pel
/// reduction. Pass [`DirectMvUnits::Match`] when both `MV` and `MVD`
/// share a sub-pel grid; pass [`DirectMvUnits::QpelMvToHalfPel`] when
/// the bitstream is `quarter_sample == 1` but the delta MV is
/// half-pel.
///
/// The result is **not** clipped to the Table 7-9 `[low:high]` range —
/// the §7.6.9.5.2 formulas operate algebraically and rely on the
/// linear-scaling factor `TRB / TRD ∈ [0, 1]` to keep the magnitude
/// bounded relative to `MV`; the prediction-block-generator step that
/// follows (§7.6.9.5.3) consumes the algebraic value directly.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn direct_mode_motion_vector(
    co_located: DirectCoLocatedMv,
    mvd: MotionVectorDelta,
    trb: i32,
    trd: i32,
    units: DirectMvUnits,
) -> Result<DirectModeMv, DirectMvError> {
    if trd <= 0 {
        return Err(DirectMvError::InvalidTrd(trd));
    }
    if trb < 0 || trb > trd {
        return Err(DirectMvError::TrbOutOfRange { trb, trd });
    }

    // §7.6.9.5.1 final sentence: transparent / absent co-located block
    // → MV = (0, 0). Direct mode stays enabled; delta passes through.
    let mv = match co_located {
        DirectCoLocatedMv::Mv(v) => v,
        DirectCoLocatedMv::TransparentOrAbsent => MotionVector { x: 0, y: 0 },
    };

    // §7.6.9.5.2 fourth-paragraph quarter→half-pel reduction: when the
    // co-located MV is in quarter-pel units and the delta is in
    // half-pel units, MV is divided by 2 and rounded via Table 7-13
    // before the linear scaling. The zero MV from the transparent-or-
    // absent fallback is invariant under the reduction.
    let mv = match units {
        DirectMvUnits::Match => mv,
        DirectMvUnits::QpelMvToHalfPel => direct_mode_reduce_qpel_to_half_pel(mv),
    };

    // The §7.6.9.5.2 linear-scaling formulas, in 64-bit signed
    // arithmetic to keep the intermediate `TRB * MV` product safe for
    // any combination of `vop_fcode <= 7` magnitudes and the largest
    // permissible TR difference. The §3.4 `/` operator is integer
    // division with truncation toward zero, matching Rust's `i32::Div`
    // (and therefore `i64::Div`) on signed operands.
    let trb_i = i64::from(trb);
    let trd_i = i64::from(trd);
    let mvx = i64::from(mv.x);
    let mvy = i64::from(mv.y);
    let mvdx = i64::from(mvd.dx);
    let mvdy = i64::from(mvd.dy);

    let mvfx = (trb_i * mvx) / trd_i + mvdx;
    let mvfy = (trb_i * mvy) / trd_i + mvdy;

    let mvbx = if mvdx == 0 {
        ((trb_i - trd_i) * mvx) / trd_i
    } else {
        mvfx - mvx
    };
    let mvby = if mvdy == 0 {
        ((trb_i - trd_i) * mvy) / trd_i
    } else {
        mvfy - mvy
    };

    // The four scaled components stay representable in i32: the
    // unscaled MV is already bounded by Table 7-9's [-2048, 2047]
    // half-pel range (worst case at `vop_fcode == 7`), `TRB <= TRD`
    // keeps the multiply-and-divide factor in `[0, 1]`, and the delta
    // MVD shares the same Table 7-9 range. Their algebraic sum sits
    // comfortably inside i32 even at the worst-case extremes.
    Ok(DirectModeMv {
        forward: MotionVector {
            x: mvfx as i32,
            y: mvfy as i32,
        },
        backward: MotionVector {
            x: mvbx as i32,
            y: mvby as i32,
        },
    })
}

// ---------------------------------------------------------------------------
// §6.2.5 `motion_coding(mode, type_of_mb)` / §6.2.6 P-VOP MB-level MV-body driver
// ---------------------------------------------------------------------------
//
// The §6.2.5 `motion_coding(mode, type_of_mb)` syntax wraps one or four
// invocations of the §6.2.6.2 `motion_vector(mode)` body. The §6.2.6 P-VOP
// macroblock-layer text inlines the same pattern:
//
//   if ((derived_mb_type == 0 || derived_mb_type == 1)
//       && (vop_coding_type == "P" || (vop_coding_type == "S" && !mcsel))) {
//         motion_vector("forward")
//         // [interlaced field_prediction repeat — later round]
//   }
//   if (derived_mb_type == 2) {
//         for (j = 0; j < 4; j++)
//             if (!transparent_block(j))
//                   motion_vector("forward")
//   }
//
// This module decodes that block list. For the rectangular shape the
// transparency mask is statically all-opaque (§6.2.6 + §6.1.3.4 NOTE 2 — every
// 8x8 sub-block is opaque), so the §6.2.6 "if (!transparent_block(j))" guard
// always evaluates true; binary-shape transparent-sub-block elision is later-
// round work.

/// One macroblock's worth of decoded `motion_vector(mode)` bodies, after
/// §7.6.3 differential-component reconstruction. The number of populated
/// slots is the §6.2.5 `type_of_mb`-1 cardinality: one for 1-MV macroblocks
/// (`derived_mb_type == 0 / 1`), four for the `inter4v` case
/// (`derived_mb_type == 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum MotionCodingDeltas {
    /// `type_of_mb == 1` — the per-macroblock single `MotionVectorDelta`.
    OneMv(MotionVectorDelta),
    /// `type_of_mb == 2` — four 8x8 per-sub-block `MotionVectorDelta`s in
    /// Figure 6-8 raster order (`0 = TL`, `1 = TR`, `2 = BL`, `3 = BR`).
    FourMv([MotionVectorDelta; 4]),
}

impl MotionCodingDeltas {
    /// Return the deltas as a slice (1 or 4 entries) regardless of variant.
    pub fn as_slice(&self) -> &[MotionVectorDelta] {
        match self {
            MotionCodingDeltas::OneMv(d) => core::slice::from_ref(d),
            MotionCodingDeltas::FourMv(arr) => arr,
        }
    }
}

/// `type_of_mb` argument for [`motion_coding`] — the §6.2.5 cardinality.
///
/// The numeric value matches the spec's `type_of_mb` integer, where the
/// `type_of_mb == 2` branch fires four `motion_vector(mode)` invocations
/// per the §6.2.5 syntax `if (type_of_mb == 2) for (i = 0; i < 3; i++)
/// motion_vector(mode)` (the unconditional opening call counts as the
/// first, the loop adds three more for a total of four).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum TypeOfMb {
    /// `type_of_mb == 1` — one `motion_vector(mode)` invocation.
    One,
    /// `type_of_mb == 2` — four `motion_vector(mode)` invocations.
    Four,
}

/// Decode the §6.2.5 `motion_coding(mode, type_of_mb)` body — one (or four)
/// `motion_vector(mode)` invocations, each producing a reconstructed
/// `MotionVectorDelta` per §6.2.6.2 + §7.6.3.
///
/// `vop_fcode` is `vop_fcode_forward` for [`MvMode::Forward`] /
/// [`MvMode::Direct`] and `vop_fcode_backward` for [`MvMode::Backward`];
/// the caller picks the right one from the VOP header. The deltas are not
/// added to a predictor here — the caller pairs each delta with the right
/// §7.6.5 predictor via [`reconstruct_motion_vector`] (the predictor is a
/// block-level concept and the per-block predictor depends on previously-
/// decoded MBs, which is out of scope for the syntax-walk this function
/// performs).
///
/// On return the bit reader is positioned immediately after the last
/// component's residual / `mv_data`.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn motion_coding(
    br: &mut BitReader<'_>,
    mode: MvMode,
    type_of_mb: TypeOfMb,
    vop_fcode: u8,
) -> Result<MotionCodingDeltas, MotionParseError> {
    // The first invocation always fires (§6.2.5 unconditional opening call).
    let first = decode_motion_vector_delta(br, mode, vop_fcode)?;
    match type_of_mb {
        TypeOfMb::One => Ok(MotionCodingDeltas::OneMv(first)),
        TypeOfMb::Four => {
            let second = decode_motion_vector_delta(br, mode, vop_fcode)?;
            let third = decode_motion_vector_delta(br, mode, vop_fcode)?;
            let fourth = decode_motion_vector_delta(br, mode, vop_fcode)?;
            Ok(MotionCodingDeltas::FourMv([first, second, third, fourth]))
        }
    }
}

/// Decode the §6.2.6 P-VOP macroblock-level motion-vector body for a
/// non-interlaced rectangular-shape macroblock, dispatching on
/// `derived_mb_type` per the §6.2.6 syntax:
///
/// * `Inter` / `InterQ` (`derived_mb_type == 0 || 1`) → one
///   `motion_vector("forward")` body.
/// * `Inter4V` (`derived_mb_type == 2`) → four `motion_vector("forward")`
///   bodies (one per 8x8 luma sub-block).
/// * `Intra` / `IntraQ` → no MV body; returns `None`.
///
/// Intra macroblocks carry no motion vectors per §6.2.6 (the
/// `(derived_mb_type == 0 || derived_mb_type == 1)` and
/// `(derived_mb_type == 2)` gates exclude the intra branches), so the
/// function returns `Ok(None)` for them — the caller skips straight to the
/// `for (i = 0; i < block_count; i++) block(i)` loop.
///
/// `vop_fcode` is `vop_fcode_forward` from the VOP header (the §6.2.6
/// P-VOP MB-level MV body is always forward).
///
/// **Out of scope (this round):**
/// * Interlaced `field_prediction` — the §6.2.6 line
///   `if (interlaced && field_prediction) motion_vector("forward")` fires
///   a second invocation per field; this driver assumes
///   `interlaced == false` and returns the frame-mode result.
/// * S(GMC)-VOP `mcsel == 1` macroblocks — the §6.2.6 outer gate
///   `(vop_coding_type == "S" && !mcsel)` excludes them; the caller must
///   check `mcsel` and route the macroblock to the §7.8.5 sprite-warping
///   path instead of invoking this function.
/// * Binary-shape `transparent_block(j)` elision — rectangular shape
///   guarantees every sub-block is opaque (§6.1.3.4 NOTE 2 / §6.2.6
///   rectangular branch).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_p_macroblock_motion_vectors(
    br: &mut BitReader<'_>,
    derived_mb_type: crate::macroblock::DerivedMbType,
    vop_fcode_forward: u8,
) -> Result<Option<MotionCodingDeltas>, MotionParseError> {
    use crate::macroblock::DerivedMbType;
    let type_of_mb = match derived_mb_type {
        DerivedMbType::Inter | DerivedMbType::InterQ => TypeOfMb::One,
        DerivedMbType::Inter4V => TypeOfMb::Four,
        DerivedMbType::Intra | DerivedMbType::IntraQ => return Ok(None),
    };
    let deltas = motion_coding(br, MvMode::Forward, type_of_mb, vop_fcode_forward)?;
    Ok(Some(deltas))
}

// ---------------------------------------------------------------------------
// §6.2.6 binary-shape `transparent_block(j)` elision for the four-MV branch
// ---------------------------------------------------------------------------
//
// §6.2.6 P-VOP / S(GMC)-VOP macroblock-layer text spells the `inter4v`
// branch (`derived_mb_type == 2`) as:
//
//   if (derived_mb_type == 2) {
//         for (j = 0; j < 4; j++)
//             if (!transparent_block(j))
//                   motion_vector("forward")
//   }
//
// The §5.2.7 definition of `transparent_block(j)` returns 1 when the j-th
// 8x8 sub-block consists only of transparent pixels (the §6.1.3.4 binary-
// shape grid spells the per-block opacity from the decimated luma shape).
// When the shape is rectangular, every j is opaque and the loop fires four
// `motion_vector("forward")` invocations — exactly the existing
// [`decode_p_macroblock_motion_vectors`] / [`motion_coding`] behaviour for
// [`TypeOfMb::Four`].
//
// For binary-shape VOPs some sub-blocks can be transparent, and the
// bitstream omits the `motion_vector("forward")` body for those sub-blocks
// entirely. The §6.2.5 `motion_coding(mode, type_of_mb)` syntax is *not*
// what fires for the four-MV inter4v case under binary shape — §6.2.6
// inlines the `if (!transparent_block(j))` guard directly, so the four
// sub-block bodies are not bundled into a single `motion_coding` call.
//
// This module exposes the per-sub-block guard. The 8x8 block index `j`
// follows the §6.2.6 / Figure 6-8 raster order (`0 = TL`, `1 = TR`,
// `2 = BL`, `3 = BR`) — the same convention used by
// [`MotionCodingDeltas::FourMv`] and by [`crate::scan`] / Figure 6-8.

/// Per-sub-block opacity mask for the §6.2.6 four-MV inter4v branch.
///
/// Each entry corresponds to one 8x8 luma sub-block of the §6.2.6
/// macroblock in Figure 6-8 raster order (`0 = TL`, `1 = TR`, `2 = BL`,
/// `3 = BR`). The boolean encodes the §5.2.7 `transparent_block(j)`
/// **negation** — `opaque[j] == true` means "block j carries at least one
/// opaque pixel" (`!transparent_block(j)`).
///
/// Rectangular-shape VOPs always pass `[true; 4]` (§6.1.3.4 NOTE 2 —
/// every sub-block of a rectangular-shape macroblock is opaque); binary-
/// shape VOPs derive the four flags from the §6.1.3.4 decoded binary
/// shape (one entry per 8x8 luma quadrant — opaque if any of the 64
/// shape samples is opaque).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BinaryShapeBlockOpacity {
    /// Figure 6-8 raster-order opacity flags (`!transparent_block(j)`).
    pub opaque: [bool; 4],
}

impl BinaryShapeBlockOpacity {
    /// All four sub-blocks opaque — the §6.1.3.4 NOTE 2 rectangular case.
    /// Equivalent to passing this mask through
    /// [`decode_p_macroblock_motion_vectors_with_shape`] and producing
    /// four `motion_vector("forward")` bodies, matching the existing
    /// [`decode_p_macroblock_motion_vectors`] behaviour for
    /// [`crate::macroblock::DerivedMbType::Inter4V`].
    pub const ALL_OPAQUE: Self = Self { opaque: [true; 4] };

    /// Build from a per-sub-block opacity array. `opaque[j] == true`
    /// means sub-block `j` (Figure 6-8 raster order) carries at least
    /// one opaque pixel.
    pub const fn new(opaque: [bool; 4]) -> Self {
        Self { opaque }
    }

    /// Number of `motion_vector("forward")` bodies the §6.2.6 inter4v
    /// branch will decode under this opacity mask. Equals
    /// `opaque.iter().filter(|o| **o).count()` — zero through four.
    pub const fn motion_vector_invocation_count(self) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < 4 {
            if self.opaque[i] {
                n += 1;
            }
            i += 1;
        }
        n
    }
}

/// Per-sub-block decoded motion-vector deltas for the §6.2.6 four-MV
/// inter4v branch under binary-shape `transparent_block(j)` elision.
///
/// Each slot corresponds to one 8x8 luma sub-block in Figure 6-8 raster
/// order (`0 = TL`, `1 = TR`, `2 = BL`, `3 = BR`). A `Some` entry holds
/// the §7.6.3 reconstructed [`MotionVectorDelta`]; a `None` entry means
/// the §6.2.6 `if (!transparent_block(j))` guard suppressed the
/// `motion_vector("forward")` body for that sub-block (no bits were read
/// from the bitstream for it).
///
/// For a fully-opaque mask (rectangular shape or
/// [`BinaryShapeBlockOpacity::ALL_OPAQUE`]) this is the same four
/// `MotionVectorDelta`s as
/// [`MotionCodingDeltas::FourMv`] — converted via
/// [`BinaryShapeFourMv::to_motion_coding_deltas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BinaryShapeFourMv {
    /// Optional per-sub-block delta in Figure 6-8 raster order.
    pub deltas: [Option<MotionVectorDelta>; 4],
}

impl BinaryShapeFourMv {
    /// Iterate over the populated `(j, delta)` pairs (`j` in Figure 6-8
    /// raster order).
    pub fn iter_present(&self) -> impl Iterator<Item = (usize, MotionVectorDelta)> + '_ {
        self.deltas
            .iter()
            .enumerate()
            .filter_map(|(j, d)| d.map(|d| (j, d)))
    }

    /// Convert to a [`MotionCodingDeltas::FourMv`] view when **all four
    /// slots are populated**. Returns `None` when any sub-block was
    /// elided by `transparent_block(j) == 1`.
    ///
    /// Use this on the rectangular-shape / all-opaque path to share the
    /// downstream reconstruction logic with
    /// [`decode_p_macroblock_motion_vectors`] (§6.1.3.4 NOTE 2).
    pub fn to_motion_coding_deltas(&self) -> Option<MotionCodingDeltas> {
        match self.deltas {
            [Some(a), Some(b), Some(c), Some(d)] => Some(MotionCodingDeltas::FourMv([a, b, c, d])),
            _ => None,
        }
    }
}

/// Binary-shape-aware variant of [`decode_p_macroblock_motion_vectors`]
/// for the §6.2.6 four-MV inter4v branch.
///
/// This implements the §6.2.6 line `for (j = 0; j < 4; j++) if
/// (!transparent_block(j)) motion_vector("forward")` directly: the
/// caller supplies the four-block opacity mask derived from the
/// §6.1.3.4 decoded binary shape (or
/// [`BinaryShapeBlockOpacity::ALL_OPAQUE`] for rectangular VOPs), and
/// this routine reads one `motion_vector("forward")` body per opaque
/// sub-block, skipping transparent ones outright (no bits are consumed
/// for elided sub-blocks).
///
/// `derived_mb_type` is from the §6.2.6 / §7.4.4 macroblock layer.
///
/// * [`crate::macroblock::DerivedMbType::Inter4V`] — fires the
///   §6.2.6 `if (derived_mb_type == 2)` loop, returning
///   `Ok(Some(BinaryShapeFourMv))` with one delta per opaque
///   sub-block.
/// * [`crate::macroblock::DerivedMbType::Inter`] /
///   [`crate::macroblock::DerivedMbType::InterQ`] — the single-MV
///   branch; this variant is **not** the right routine (the
///   single-MV macroblock-level body has no per-sub-block
///   `transparent_block` gate per §6.2.6, just the macroblock-level
///   `transparent_mb()` gate handled by the macroblock-layer
///   walker). Callers must route these through
///   [`decode_p_macroblock_motion_vectors`] /
///   [`motion_coding`] with [`TypeOfMb::One`]; this function returns
///   `Ok(None)` so the caller can detect the misroute.
/// * [`crate::macroblock::DerivedMbType::Intra`] /
///   [`crate::macroblock::DerivedMbType::IntraQ`] — no MV body per
///   §6.2.6; returns `Ok(None)`.
///
/// **Out of scope (this round):**
/// * Interlaced `field_prediction` — the §6.2.6 inter4v branch is the
///   non-interlaced four-MV path; the `if (interlaced && field_prediction)`
///   line follows the §6.2.6 single-MV branch instead and is later-round
///   work.
/// * S(GMC)-VOP `mcsel == 1` macroblocks — gated out the same way as
///   in [`decode_p_macroblock_motion_vectors`]; the caller must check
///   `mcsel` first.
/// * Computing the opacity mask from the decoded binary shape — this
///   function takes the mask as input. The §6.1.3.4 binary-shape
///   decoder and the §6.2.6 mapping to per-sub-block opacity are
///   later-round work; [`crate::chroma_shape`] handles the related
///   luma-to-chroma shape decimation but not the luma-to-block
///   `transparent_block(j)` derivation.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_p_macroblock_motion_vectors_with_shape(
    br: &mut BitReader<'_>,
    derived_mb_type: crate::macroblock::DerivedMbType,
    vop_fcode_forward: u8,
    opacity: BinaryShapeBlockOpacity,
) -> Result<Option<BinaryShapeFourMv>, MotionParseError> {
    use crate::macroblock::DerivedMbType;
    match derived_mb_type {
        DerivedMbType::Inter4V => {
            let mut deltas: [Option<MotionVectorDelta>; 4] = [None; 4];
            for (j, slot) in deltas.iter_mut().enumerate() {
                if opacity.opaque[j] {
                    *slot = Some(decode_motion_vector_delta(
                        br,
                        MvMode::Forward,
                        vop_fcode_forward,
                    )?);
                }
            }
            Ok(Some(BinaryShapeFourMv { deltas }))
        }
        DerivedMbType::Inter
        | DerivedMbType::InterQ
        | DerivedMbType::Intra
        | DerivedMbType::IntraQ => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// §6.2.6 interlaced field-prediction second `motion_vector(mode)` invocation
// ---------------------------------------------------------------------------
//
// The §6.2.6 macroblock syntax fires a second body right after the first
// whenever the macroblock is field predicted:
//
//   motion_vector("forward")
//   if (interlaced && field_prediction)
//         motion_vector("forward")
//
// (P-VOP / S(GMC)-VOP 1-MV branch; the B-VOP branch has the analogous
// forward and backward pairs). §7.7.2.1 fixes the pair's order: the
// decoder "shall first extract the differential motion vectors
// ((MVDx f1, MVDy f1) and (MVDx f2, MVDy f2) for top and bottom fields of
// a field predicted macroblock, respectively)" — the first body is the
// top-field differential, the second the bottom-field differential.
// Table 7-14 and the §7.7.2.2 field-mode pseudo code (`MVD[0]` updates
// `PMV[0]` = top field forward, `MVD[1]` updates `PMV[1]` = bottom field
// forward; backward uses `PMV[2]`/`PMV[3]` in the same top-then-bottom
// order, and the field-bidirectional loop walks `MVD[0..3]` as forward
// top, forward bottom, backward top, backward bottom) confirm the same
// ordering for B-VOPs.
//
// Both invocations of a pair share the direction's single fcode
// (`vop_fcode_forward` for the forward pair, `vop_fcode_backward` for the
// backward pair) — the §6.2.6.2 residual gating depends only on `mode`.
//
// Semantics deferred to a later round: the §7.7.2.1 reconstruction
// `MVx fi = MVDx fi + Px` / `MVy fi = 2 * (MVDy fi + (Py / 2))` (both
// fields share one predictor; the vertical differential is coded in
// field coordinates and the reconstructed vertical component is always
// an even frame-coordinate integer) and the §7.7.2 field motion
// compensation itself.

/// The two §6.2.6.2 bodies of one field-predicted prediction direction,
/// in bitstream order — §7.7.2.1: first body = top-field differential
/// (`MVD f1`), second body = bottom-field differential (`MVD f2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct FieldMvPair {
    /// Top-field differential (`MVDx f1`, `MVDy f1`) — the first body.
    pub top: MotionVectorDelta,
    /// Bottom-field differential (`MVDx f2`, `MVDy f2`) — the second
    /// body.
    pub bottom: MotionVectorDelta,
}

/// Decode the §6.2.6 field-predicted pair of `motion_vector(mode)`
/// bodies — the unconditional first invocation plus the `if (interlaced
/// && field_prediction)` second one — assigning top/bottom per §7.7.2.1.
///
/// `mode` must be [`MvMode::Forward`] or [`MvMode::Backward`]; the
/// §6.2.6 direct line has no second invocation and §6.2.6.3's
/// `mb_type != "1"` clause keeps `field_prediction` from ever being
/// coded for a direct macroblock, so [`MvMode::Direct`] yields
/// [`MotionParseError::InvalidFieldPredictionContext`] without
/// consuming bits.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_field_motion_vector_pair(
    br: &mut BitReader<'_>,
    mode: MvMode,
    vop_fcode: u8,
) -> Result<FieldMvPair, MotionParseError> {
    if mode == MvMode::Direct {
        return Err(MotionParseError::InvalidFieldPredictionContext);
    }
    let top = decode_motion_vector_delta(br, mode, vop_fcode)?;
    let bottom = decode_motion_vector_delta(br, mode, vop_fcode)?;
    Ok(FieldMvPair { top, bottom })
}

/// A P-VOP macroblock's decoded MV bodies, frame- or field-predicted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum PMbMotionVectors {
    /// Frame prediction (`field_prediction == 0`, or a progressive
    /// VOL) — the one-or-four delta view of [`MotionCodingDeltas`].
    Frame(MotionCodingDeltas),
    /// Field prediction (`field_prediction == 1`) — one forward
    /// differential per field, top then bottom (§7.7.2.1).
    Field(FieldMvPair),
}

/// Decode the §6.2.6 P-VOP macroblock-level motion-vector body for a
/// rectangular-shape macroblock in an interlaced VOL, honouring the
/// `if (interlaced && field_prediction) motion_vector("forward")`
/// second invocation.
///
/// `field_prediction` is the §6.2.6.3 bit the caller obtained from the
/// macroblock header's `interlaced_information()` body
/// (`InterlacedInformation::field_prediction.is_some()`); passing
/// `false` reproduces [`decode_p_macroblock_motion_vectors`] exactly
/// (the second invocation never fires). Since §6.2.6.3 only codes the
/// bit when `derived_mb_type < 2`, a `true` flag combined with an
/// `inter4v` or intra `derived_mb_type` is rejected with
/// [`MotionParseError::InvalidFieldPredictionContext`] before any bit
/// is consumed.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_p_macroblock_motion_vectors_interlaced(
    br: &mut BitReader<'_>,
    derived_mb_type: crate::macroblock::DerivedMbType,
    vop_fcode_forward: u8,
    field_prediction: bool,
) -> Result<Option<PMbMotionVectors>, MotionParseError> {
    use crate::macroblock::DerivedMbType;
    match derived_mb_type {
        DerivedMbType::Inter | DerivedMbType::InterQ => {
            if field_prediction {
                let pair = decode_field_motion_vector_pair(br, MvMode::Forward, vop_fcode_forward)?;
                Ok(Some(PMbMotionVectors::Field(pair)))
            } else {
                let delta = decode_motion_vector_delta(br, MvMode::Forward, vop_fcode_forward)?;
                Ok(Some(PMbMotionVectors::Frame(MotionCodingDeltas::OneMv(
                    delta,
                ))))
            }
        }
        DerivedMbType::Inter4V => {
            if field_prediction {
                return Err(MotionParseError::InvalidFieldPredictionContext);
            }
            let deltas = motion_coding(br, MvMode::Forward, TypeOfMb::Four, vop_fcode_forward)?;
            Ok(Some(PMbMotionVectors::Frame(deltas)))
        }
        DerivedMbType::Intra | DerivedMbType::IntraQ => {
            if field_prediction {
                return Err(MotionParseError::InvalidFieldPredictionContext);
            }
            Ok(None)
        }
    }
}


