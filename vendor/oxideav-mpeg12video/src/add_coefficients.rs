//! §7.6.8 Adding prediction and coefficient data per ISO/IEC 13818-2
//! (Recommendation ITU-T H.262), page 106 of the 1995 base text — the
//! final reconstruction step that adds the IDCT output `f[y][x]` to the
//! prediction-block plane `p[y][x]` and saturates the result to
//! 8-bit unsigned range.
//!
//! ## What §7.6.8 specifies
//!
//! After §7.6.7 has produced the final per-component prediction sample
//! plane `p[y][x]` (reorganised to match the field/frame structure of
//! the transform data — see §7.6.7.1 and the `dct_type` flag), and
//! after §7.6.5 / §A.1 has produced the inverse-DCT output `f[y][x]`,
//! the decoder forms the final 8×8 decoded-sample block by the loop:
//!
//! ```text
//! for (y = 0; y < 8; y++) {
//!     for (x = 0; x < 8; x++) {
//!         d[y][x] = f[y][x] + p[y][x];
//!         if (d[y][x] < 0)   d[y][x] = 0;
//!         if (d[y][x] > 255) d[y][x] = 255;
//!     }
//! }
//! ```
//!
//! The spec writes the loop over an 8×8 block (the IDCT transform
//! size); the operation is intrinsically pointwise, so a `width ×
//! height` driver folds out to the same arithmetic without
//! restricting the geometry — every prediction block emitted by
//! §7.6.4 / §7.6.7 has a matching transform plane that pairs into it
//! sample-by-sample.
//!
//! `f[y][x]` is the §A.1 IDCT output — an `i16`-range signed
//! integer; §A.1 page 195 bounds the IDCT output to `[-256, 255]` for
//! intra blocks and `[-256, 256]` for non-intra blocks, but the
//! arithmetic here is independent of that bound. `p[y][x]` is the
//! §7.6.7 prediction sample — a `u8`. `d[y][x]` is the final
//! reconstructed sample — clamped to `[0, 255]` per the spec's two
//! `if` clauses.
//!
//! ## What this module provides
//!
//! * [`saturate`] — clamp a single `i32` sum to `[0, 255]`, returning
//!   a `u8`. The arithmetic is the same as the spec's two `if`
//!   clauses, factored out for reuse.
//! * [`add_prediction_and_coefficients`] — pointwise
//!   `d[i] = saturate(f[i] + p[i])` across two equal-length input
//!   slices. Returns the result in a fresh `Vec<u8>`.
//! * [`add_prediction_and_coefficients_in_place`] — the same
//!   operation, writing the result back into the prediction buffer.
//! * [`add_intra_block`] — the spec's intra-macroblock shortcut: when
//!   the macroblock is `macroblock_intra == 1`, no prediction step
//!   has run, so the prediction is conceptually all-zero and the
//!   final samples are the saturated IDCT output. Returns
//!   `saturate(f[i])` across the input slice.
//!
//! All helpers refuse a length mismatch between the IDCT and the
//! prediction slices — that would imply a caller bug, since the
//! §7.6.4 / §7.6.5 prediction-block geometry is identical to the
//! §A.1 transform-block geometry by construction.
//!
//! Spec citations refer to **ISO/IEC 13818-2 (H.262) §7.6.8**.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
/// Saturate a single `i32` sum to the 8-bit unsigned range per the
/// two `if` clauses of **§7.6.8** page 106:
///
/// ```text
/// if (d < 0)   d = 0;
/// if (d > 255) d = 255;
/// ```
///
/// Implemented via `i32::clamp` which is bit-equivalent to the
/// spec's two-branch form for any integer input.
#[inline]
pub fn saturate(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// Pointwise add the IDCT output `f` and the prediction `p`, then
/// saturate each sample to `[0, 255]` per **§7.6.8**.
///
/// Returns the `width * height`-shaped final-decoded-sample buffer as
/// a fresh `Vec<u8>` of the same length as both inputs. Returns
/// `None` if the two inputs are of different lengths.
///
/// The function is geometry-agnostic — the spec writes the loop over
/// 8×8, but the operation is intrinsically pointwise and the
/// signature works for any block size the §7.6.5 / §A.1 chain
/// produces (8×8 transform blocks are the standard case; the chroma
/// scaling in §7.6.3.7 / §7.6.7 produces matching transforms).
pub fn add_prediction_and_coefficients(transform: &[i16], prediction: &[u8]) -> Option<Vec<u8>> {
    if transform.len() != prediction.len() {
        return None;
    }
    let mut out = Vec::with_capacity(transform.len());
    for (f, p) in transform.iter().zip(prediction.iter()) {
        let sum = *f as i32 + *p as i32;
        out.push(saturate(sum));
    }
    Some(out)
}

/// In-place variant of [`add_prediction_and_coefficients`]: overwrite
/// the `prediction` buffer with the per-sample saturated sum of the
/// IDCT output `transform` and the prediction. Returns `false` and
/// leaves the buffer unchanged if the inputs are of different lengths.
pub fn add_prediction_and_coefficients_in_place(prediction: &mut [u8], transform: &[i16]) -> bool {
    if prediction.len() != transform.len() {
        return false;
    }
    for (p, f) in prediction.iter_mut().zip(transform.iter()) {
        let sum = *f as i32 + *p as i32;
        *p = saturate(sum);
    }
    true
}

/// Intra-macroblock shortcut: no prediction step has run for an
/// intra macroblock (`macroblock_intra == 1`), so the final
/// reconstructed samples are simply the §A.1 IDCT output saturated
/// to `[0, 255]`.
///
/// Mathematically this is equivalent to
/// [`add_prediction_and_coefficients`] with an all-zero prediction
/// buffer; the dedicated entry point lets the caller skip allocating
/// a zero buffer in the common intra path.
///
/// Note: the §A.1 IDCT output for an intra block is conventionally in
/// `[-256, 255]`, well inside the `i16` range used here.
pub fn add_intra_block(transform: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(transform.len());
    for f in transform.iter() {
        out.push(saturate(*f as i32));
    }
    out
}


