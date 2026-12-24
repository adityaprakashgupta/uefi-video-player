//! Motion-vector entropy decoding (RFC 6386 §17).
//!
//! A VP8 motion vector is a pair of independently coded signed components,
//! **row (vertical) first, then column (horizontal)** (rfc6386.txt line 6031:
//! "Each vector has two pieces: a vertical component (row) followed by a
//! horizontal component (column)"; the two components use separate
//! probability sets, held as `mvc[2]`, "always row, then column", line 6213).
//!
//! # Unit convention (read this before using [`MotionVector`])
//!
//! There are two different units in play and confusing them is the classic
//! VP8 motion-compensation bug:
//!
//! - The unit **on the wire**. A decoded component is "a signed integer V
//!   representing a vertical or horizontal luma displacement of V
//!   quarter-pixels (and a chroma displacement of V eighth-pixels)", with
//!   `-1023 <= V <= 1023` (rfc6386.txt lines 6037-6041). This is what
//!   [`read_mv_component`] returns.
//! - The unit **in storage**, which is what [`MotionVector`] holds. Because
//!   chroma vectors are averages of four luma vectors and therefore have
//!   1/8-pixel resolution, the synthetic-pixel calculation uses eighth-pel
//!   resolution for luma as well; "In accordance, the stored luma motion
//!   vectors are all doubled, each component of each luma vector becoming an
//!   even integer in the range -2046 to +2046, inclusive" (rfc6386.txt lines
//!   6306-6311).
//!
//! [`read_mv`] performs that ×2, so **every [`MotionVector`] in this decoder
//! is numerically in 1/8-pel units**: the integer pixel offset is `v >> 3`
//! and the interpolation-filter phase is `v & 7` (rfc6386.txt line 6424:
//! "an integer between 0 and 7, representing a forward displacement in
//! eighths of a pixel"; dixie `predict.c`, rfc6386.txt lines 12062-12064:
//! `mx = mv->d.x & 7; my = mv->d.y & 7; reference += ((mv->d.y >> 3) *
//! stride) + (mv->d.x >> 3);`). Luma vectors are always even, so their phase
//! is always one of 0, 2, 4, 6 -- i.e. quarter-pel -- while chroma vectors,
//! derived later by averaging, may take any phase 0..=7.
//!
//! The frozen `vp8/motion.rs` seed uses `>> 2` / `& 3` (quarter-pel storage);
//! that is *not* this format's convention and this module is its replacement.
//! Nothing is imported from it.
//!
//! Note on where the ×2 lives: dixie folds it into the component reader
//! (`return x << 1;`, rfc6386.txt line 10090) while §17.2's abridged
//! pseudo-code omits the scaling entirely (lines 6227-6232). This module
//! follows libvpx's shape -- component reader returns the raw wire value,
//! `read_mv` scales -- so that [`read_mv_component`] can be tested directly
//! against the RFC's own `-1023..=1023` range statement.

#[allow(unused_imports)]
use alloc::{borrow::ToOwned, format, string::{String, ToString}, vec, vec::Vec};
use super::bool_decoder::BoolDecoder;
use super::tables_inter::{
    MVLONG_WIDTH, MVPBITS, MVPIS_SHORT, MVPSHORT, MVPSIGN, MV_PROB_CNT, SMALL_MVTREE,
};
use crate::error::CodecResult;

/// A motion vector in **1/8-pel numeric units** (see the module
/// documentation).
///
/// `row` is the vertical displacement, `col` the horizontal one; both are
/// stored doubled with respect to the wire value, so a luma component is
/// always even and lies in `-2046..=2046` (rfc6386.txt lines 6306-6311).
///
/// Consumers split the components themselves, `v >> 3` for the whole-pixel
/// displacement and `v & 7` for the eighth-pel interpolation phase (an
/// arithmetic shift, so a negative component rounds *down* and pairs with a
/// non-negative phase); [`super::mc`] does exactly that, once, in its
/// prediction core. Convenience accessors for the same split live in this
/// module's test module, which pins the negative-vector behaviour against
/// dixie's `reference += (mv->d.y >> 3) * stride` (rfc6386.txt line 12064).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(super) struct MotionVector {
    /// Vertical displacement, eighth-pels.
    pub row: i16,
    /// Horizontal displacement, eighth-pels.
    pub col: i16,
}

/// Reads one motion-vector component at the current decoder position
/// (RFC 6386 §17.2 `read_mvcomponent`, rfc6386.txt lines 6100-6138; dixie
/// `read_mv_component`, lines 10054-10091).
///
/// `probs` is one 19-entry `MV_CONTEXT` row, indexed with the `MVP*` offsets
/// from `tables_inter`. The returned value is the **raw wire component** in
/// luma quarter-pels, `-1023..=1023` (rfc6386.txt lines 6037-6041); the ×2
/// conversion to this module's 1/8-pel storage unit is [`read_mv`]'s job.
///
/// The coding is:
///
/// 1. One bool against `probs[MVPIS_SHORT]`. Despite the RFC's
///    `mvpis_short` name, *true* selects the **long** form: the branch is
///    annotated `/* 8 <= A <= 1023 */` (line 6113) and dixie labels it
///    `/* Large */` (line 10062).
/// 2. Short form (`false`): the magnitude 0..=7 is read from
///    [`SMALL_MVTREE`] with the 7 internal-node probabilities starting at
///    `MVPSHORT` (line 6135).
/// 3. Long form (`true`): bits 0, 1, 2 ascending (lines 6115-6119), then
///    bits 9, 8, 7, 6, 5, 4 descending (lines 6121-6125), each with its own
///    probability `probs[MVPBITS + i]`. Bit 3 is read **only if some higher
///    bit is set**; otherwise the magnitude is known to be in 8..=15, so
///    bit 3 must be 1 and is not transmitted (lines 6127-6132:
///    `if (!(A & 0xfff0) || read_bool(d, p[MVPbits + 3])) A += 8;` -- the C
///    `||` short-circuits, and so does Rust's, which is what makes the bit
///    conditional rather than merely ignored).
/// 4. A sign bool against `probs[MVPSIGN]`, read **only** for a non-zero
///    magnitude (line 6137: `return A && read_bool(r, p[MVPsign]) ? -A : A`).
///
/// # Errors
///
/// Never fails in practice, and the `CodecResult` is for uniformity with the
/// rest of the decode path: [`BoolDecoder`] is infallible (it reads defined
/// zero bits past the end of a partition), and the long form is a bijection
/// onto exactly `8..=1023` by construction -- the maximum is `7` (bits 0-2)
/// `+ 1008` (bits 4-9) `+ 8` (bit 3) `= 1023`, and the minimum is `0 + 0 + 8
/// = 8` -- so no out-of-range magnitude can be produced to reject.
pub(super) fn read_mv_component(
    d: &mut BoolDecoder,
    probs: &[u8; MV_PROB_CNT],
) -> CodecResult<i32> {
    let mut a: i32;

    if d.get_bool(probs[MVPIS_SHORT]) {
        // Long form: 8 <= A <= 1023 (rfc6386.txt lines 6113-6132).
        a = 0;
        // Bits 0, 1, 2.
        for i in 0..3 {
            a += i32::from(d.get_bool(probs[MVPBITS + i])) << i;
        }
        // Bits 9, 8, 7, 6, 5, 4 (bit 3 deliberately skipped here).
        for i in (4..MVLONG_WIDTH).rev() {
            a += i32::from(d.get_bool(probs[MVPBITS + i])) << i;
        }
        // "We know that A >= 8 because it is coded long, so if A <= 15,
        // bit 3 is one and is not explicitly coded." (lines 6127-6129)
        if (a & 0xfff0) == 0 || d.get_bool(probs[MVPBITS + 3]) {
            a += 8;
        }
    } else {
        // Short form: 0 <= A <= 7, tree-coded (line 6135).
        a = d.read_tree(&SMALL_MVTREE, &probs[MVPSHORT..]);
    }

    // Zero has no sign bit (line 6137).
    if a != 0 && d.get_bool(probs[MVPSIGN]) {
        a = -a;
    }

    Ok(a)
}

/// Reads a complete motion vector (RFC 6386 §17.2 `read_mv`, rfc6386.txt
/// lines 6227-6232; dixie `read_mv`, lines 10174-10181).
///
/// `mvc` holds the two component probability rows, "always row, then column"
/// (line 6213); the row component is read first (line 6230, and dixie's
/// `mv->d.y = read_mv_component(bool, mvc[0]); mv->d.x =
/// read_mv_component(bool, mvc[1]);` at lines 10179-10180).
///
/// Each raw component is doubled into the 1/8-pel storage unit described in
/// the module documentation (rfc6386.txt lines 6306-6311). The product is in
/// `-2046..=2046`, so it always fits the `i16` fields.
///
/// # Errors
///
/// Propagates [`read_mv_component`]'s (currently unreachable) error.
pub(super) fn read_mv(
    d: &mut BoolDecoder,
    mvc: &[[u8; MV_PROB_CNT]; 2],
) -> CodecResult<MotionVector> {
    let row = read_mv_component(d, &mvc[0])?;
    let col = read_mv_component(d, &mvc[1])?;
    Ok(MotionVector {
        row: (row * 2) as i16,
        col: (col * 2) as i16,
    })
}

/// Clamps a motion vector to the "unrestricted motion vector" border
/// (RFC 6386 §16.3 `vp8_clamp_mv`, rfc6386.txt lines 5609-5620; dixie
/// `clamp_mv`, lines 9863-9877).
///
/// # Units and who computes the bounds
///
/// All four bounds are **inclusive limits in the same 1/8-pel units as
/// [`MotionVector`]** and are expected to arrive with the UMV border
/// **already folded in** -- they are dixie's `struct mv_clamp_rect`
/// (rfc6386.txt lines 9838-9841), not libvpx's raw `mb_to_*_edge` (where the
/// `LEFT_TOP_MARGIN` / `RIGHT_BOTTOM_MARGIN` adjustment is applied at the
/// clamp site instead, lines 5611-5620). The two formulations are the same
/// clamp; this one keeps the margin arithmetic in one place, at the caller.
///
/// The caller (the per-macroblock mode/MV reader) computes them once per
/// macroblock row and slides them across the row, using a one-macroblock
/// border (rfc6386.txt lines 10605-10609 and 10636-10637; `<< 7` is
/// `16 pixels << 3` eighth-pels):
///
/// ```text
/// to_left   = -((col + 1)      << 7)      // mb_to_left
/// to_right  =  ((mb_cols - col) << 7)     // mb_to_right
/// to_top    = -((row + 1)      << 7)      // mb_to_top
/// to_bottom =  ((mb_rows - row) << 7)     // mb_to_bottom
/// ```
///
/// # Where it is applied
///
/// The near-MV search clamps NEAREST, NEAR and BEST (rfc6386.txt lines
/// 5759-5761), and NEWMV adds its decoded delta to the *clamped* BEST
/// predictor without re-clamping the sum (lines 10507-10511) -- so this is a
/// predictor clamp, not a final-vector clamp.
pub(super) fn clamp_mv(
    mv: MotionVector,
    mb_to_left: i32,
    mb_to_right: i32,
    mb_to_top: i32,
    mb_to_bottom: i32,
) -> MotionVector {
    MotionVector {
        row: clamp_component(mv.row, mb_to_top, mb_to_bottom),
        col: clamp_component(mv.col, mb_to_left, mb_to_right),
    }
}

/// One axis of [`clamp_mv`].
///
/// dixie writes the second test against the *unclamped* input
/// (`newmv.d.x = (raw.d.x > bounds->to_right) ? bounds->to_right :
/// newmv.d.x;`, rfc6386.txt lines 9870-9871), which is equivalent to the
/// `if / else if` chain of libvpx's `vp8_clamp_mv` (lines 5611-5620) because
/// the bounds always satisfy `low <= -128 < 128 <= high` (see [`clamp_mv`]'s
/// formulas). The `if / else if` form is used here as the clearer of the two.
fn clamp_component(v: i16, low: i32, high: i32) -> i16 {
    let x = i32::from(v);
    let clamped = if x < low {
        low
    } else if x > high {
        high
    } else {
        x
    };
    match i16::try_from(clamped) {
        Ok(c) => c,
        // Unreachable while `v` is a real motion vector: the clamp only
        // bites when `v` is outside the bounds, and `v` is an `i16`, so a
        // bound beyond `i16` range can never be selected. Saturate rather
        // than wrap if a caller ever passes nonsense.
        Err(_) => {
            if clamped < 0 {
                i16::MIN
            } else {
                i16::MAX
            }
        }
    }
}


