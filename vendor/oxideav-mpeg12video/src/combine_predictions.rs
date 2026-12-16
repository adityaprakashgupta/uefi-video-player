//! §7.6.7 Combining predictions per ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262), pages 104–105 of the 1995 base text — the bidirectional
//! averaging step that combines the up-to-four §7.6.4 prediction blocks
//! produced for a single macroblock into the final per-component
//! prediction sample plane.
//!
//! ## What §7.6.7 specifies
//!
//! After §7.6.4 has formed each individual reference read (forward,
//! backward, top-parity, bottom-parity, dual-prime same-parity,
//! dual-prime opposite-parity) into its own `pel_pred[y][x]` block,
//! the decoder combines them. The base text enumerates four cases —
//! §7.6.7.1 (simple frame), §7.6.7.2 (simple field), §7.6.7.3 (16x8
//! MC), §7.6.7.4 (dual prime) — and in all of them the only
//! operation needed for the **bi-directional** case is the same
//! `// 2` average of two prediction samples:
//!
//! ```text
//! pel_pred[y][x] = (pel_pred_forward[y][x] + pel_pred_backward[y][x]) // 2;
//! ```
//!
//! (For dual prime the same formula is written as
//! `(pel_pred_same_parity[y][x] + pel_pred_opposite_parity[y][x]) // 2`
//! per §7.6.7.4; the arithmetic is identical.)
//!
//! The `//` operator is §4.1 integer division with rounding toward the
//! nearest integer (half-integer values rounded **away** from zero —
//! `3//2 = 2`, `-3//2 = -2`). For a sum of two unsigned-8-bit
//! prediction samples the result is in `[0, 510]` and the `// 2`
//! collapses to the canonical `(sum + 1) >> 1` rounded-up form.
//!
//! In the **forward-only** or **backward-only** B-frame cases (Tables
//! 7-13 / 7-14, second-and-third rows) only one of the two predictions
//! exists and the final block is that single prediction unchanged —
//! no averaging step is needed.
//!
//! In the **field-based-but-`(0, 0)` direction-flag** zero-MV case
//! (Tables 7-13 / 7-14 last `Field-based`/`Frame-based` row) the
//! macroblock's prediction is the implicit forward prediction at
//! `(0, 0)` per §7.6.3.5; this is again a single prediction with no
//! combination step.
//!
//! ## What this module provides
//!
//! * [`average_predictions`] — combine two equal-shape `Vec<u8>`
//!   prediction blocks into a third using the `// 2` operator. Both
//!   inputs must be the same length; the output has the same length.
//! * [`average_predictions_in_place`] — the same operation, writing
//!   the result back into the forward buffer.
//! * [`PredictionDirection`] — which subset of `(forward, backward)`
//!   is present for a given block, driven by the
//!   `macroblock_motion_forward` / `macroblock_motion_backward` flags
//!   of §6.3.17.1.
//! * [`combine_directional_predictions`] — convenience driver that
//!   takes the four §7.6.5 cases (forward-only, backward-only,
//!   bidirectional, none) and returns the combined block, mirroring
//!   the Tables 7-13 / 7-14 selection.
//!
//! `combine_directional_predictions` does **not** attempt to enforce
//! the macroblock-type semantic constraints (e.g. "both flags off
//! plus `macroblock_intra == 0` only occurs in the `Field-based` /
//! `Frame-based` implicit-zero-MV case"); the caller is expected to
//! map the parsed `macroblock_type` and `frame_motion_type` /
//! `field_motion_type` to the correct `(forward, backward)` block
//! pair before calling this layer.
//!
//! Spec citations refer to **ISO/IEC 13818-2 (H.262) §7.6.7.1**
//! through **§7.6.7.4** plus the §4.1 arithmetic operators (`//`).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
/// Average two `u8` samples with the §4.1 `// 2` operator.
///
/// The sum of two unsigned-8-bit values is in `[0, 510]`, well inside
/// `u16`. The `// 2` operator rounds half-integer values away from
/// zero, which on a non-negative sum is identical to "add half the
/// divisor before truncating", i.e. `(sum + 1) >> 1`.
#[inline]
fn avg2(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

/// Combine `forward` and `backward` prediction blocks into a single
/// per-sample average per **§7.6.7.1** page 105:
///
/// ```text
/// pel_pred[y][x] = (pel_pred_forward[y][x] + pel_pred_backward[y][x]) // 2
/// ```
///
/// Both inputs must have the same length (typically `block_width *
/// block_height` from the §7.6.4 [`crate::forming_predictions::predict_block`]
/// call). The output is allocated fresh and has the same length.
///
/// Returns `None` if the two inputs are of different lengths — that
/// would imply a caller bug, since the §7.6.5 prediction-block
/// geometry is identical for both directions.
pub fn average_predictions(forward: &[u8], backward: &[u8]) -> Option<Vec<u8>> {
    if forward.len() != backward.len() {
        return None;
    }
    let mut out = Vec::with_capacity(forward.len());
    for (f, b) in forward.iter().zip(backward.iter()) {
        out.push(avg2(*f, *b));
    }
    Some(out)
}

/// In-place variant of [`average_predictions`] that overwrites the
/// `forward` buffer with the per-sample average of `forward` and
/// `backward` per §7.6.7.1. Returns `false` and leaves the buffer
/// unchanged if the inputs are of different lengths.
pub fn average_predictions_in_place(forward: &mut [u8], backward: &[u8]) -> bool {
    if forward.len() != backward.len() {
        return false;
    }
    for (f, b) in forward.iter_mut().zip(backward.iter()) {
        *f = avg2(*f, *b);
    }
    true
}

/// Which subset of `(forward, backward)` predictions is present for a
/// macroblock, per **§7.6.5 Tables 7-13 / 7-14** and the §6.3.17.1
/// `macroblock_motion_forward` / `macroblock_motion_backward` flags.
///
/// The `Skipped` variant covers the implicit-zero-MV case where
/// neither flag is set on a non-intra macroblock (Tables 7-13 / 7-14
/// last `Field-based`/`Frame-based` row, §7.6.3.5): the prediction is
/// taken as the implicit forward zero-MV block — i.e. a single
/// forward prediction was still formed by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionDirection {
    /// `(forward, backward) = (1, 0)` — single forward prediction.
    /// Tables 7-13 / 7-14 forward-only rows. Output is the forward
    /// block unchanged.
    Forward,
    /// `(forward, backward) = (0, 1)` — single backward prediction.
    /// Tables 7-13 / 7-14 backward-only rows. Output is the backward
    /// block unchanged.
    Backward,
    /// `(forward, backward) = (1, 1)` — both predictions present.
    /// §7.6.7.1 page 105 averaging applies.
    Bidirectional,
    /// `(forward, backward) = (0, 0)` on a non-intra macroblock —
    /// the §7.6.3.5 implicit forward zero-MV prediction. The caller
    /// passes the formed-from-`(0,0)`-vector block as the `forward`
    /// argument; the backward argument is ignored.
    Skipped,
}

/// Combine the up-to-two §7.6.4 prediction blocks of a macroblock
/// into the final per-component prediction sample plane per **§7.6.7.1**.
///
/// Behaviour by [`PredictionDirection`]:
///
/// * [`PredictionDirection::Forward`] — return `forward.to_vec()`.
///   The `backward` argument is ignored (a caller may pass any
///   buffer, e.g. `&[]`).
/// * [`PredictionDirection::Backward`] — return `backward.to_vec()`.
///   The `forward` argument is ignored.
/// * [`PredictionDirection::Bidirectional`] — return the
///   [`average_predictions`] of the two inputs (both inputs must be
///   the same length).
/// * [`PredictionDirection::Skipped`] — return `forward.to_vec()`
///   (the caller is expected to have built the §7.6.3.5 implicit
///   zero-MV block into the `forward` slot).
///
/// Returns `None` only when the bidirectional case is selected and
/// the two inputs differ in length.
pub fn combine_directional_predictions(
    direction: PredictionDirection,
    forward: &[u8],
    backward: &[u8],
) -> Option<Vec<u8>> {
    match direction {
        PredictionDirection::Forward => Some(forward.to_vec()),
        PredictionDirection::Backward => Some(backward.to_vec()),
        PredictionDirection::Bidirectional => average_predictions(forward, backward),
        PredictionDirection::Skipped => Some(forward.to_vec()),
    }
}

/// Dual-prime alias for [`average_predictions`] that matches the
/// **§7.6.7.4** spelling
/// `pel_pred[y][x] = (pel_pred_same_parity[y][x] +
/// pel_pred_opposite_parity[y][x]) // 2`.
///
/// The arithmetic is identical to the bidirectional `(forward,
/// backward)` average — the spec gives the formula twice with the
/// only change being the operand labels. This helper exists for
/// caller readability when wiring the §7.6.3.6 dual-prime
/// opposite-parity vectors from
/// [`crate::dual_prime::derive_opposite_parity_vector`] through the
/// §7.6.4 reader and into the final prediction.
pub fn average_dual_prime_predictions(
    same_parity: &[u8],
    opposite_parity: &[u8],
) -> Option<Vec<u8>> {
    average_predictions(same_parity, opposite_parity)
}


