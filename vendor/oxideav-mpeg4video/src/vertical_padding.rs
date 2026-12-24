//! §7.6.1.2 vertical repetitive padding — the second pass of the
//! §7.6.1 reference-VOP padding pipeline.
//!
//! The §7.6.1.1 horizontal pass (`crate::sample_padding`) fills the
//! transparent samples on every row that contains at least one opaque
//! sample, leaving rows with no opaque sample untouched (their
//! `s'[y][x]` stays at 0). The §7.6.1.2 vertical pass takes the
//! `(hor_pad, s')` output and operates column-by-column, filling the
//! remaining transparent samples by replicating the nearest sample
//! above or below — treating samples already filled by §7.6.1.1 as if
//! they were inside the VOP for the purpose of this pass.
//!
//! ## Algorithm (verbatim from ISO/IEC 14496-2:2004 §7.6.1.2)
//!
//! ```text
//! for (y = 0; y < M; y++) {
//!     if (s'[y][x] == 1) {
//!         hv_pad[y][x] = hor_pad[y][x];
//!     } else {
//!         if (s'[y'][x] == 1 && s'[y''][x] == 1)
//!             hv_pad[y][x] = (hor_pad[y'][x] + hor_pad[y''][x]) // 2;
//!         else if (s'[y'][x] == 1)
//!             hv_pad[y][x] = hor_pad[y'][x];
//!         else if (s'[y''][x] == 1)
//!             hv_pad[y][x] = hor_pad[y''][x];
//!     }
//! }
//! ```
//!
//! where `y'` is the nearest valid sample (`s'[y'][x] == 1`) above the
//! current location `y`, `y''` is the nearest boundary sample below
//! `y`, and `M` is the number of samples of a column in a macroblock
//! (16 for luminance, 8 for each chrominance block per §7.6.1.4). The
//! `//` operator is §3.4 integer division with truncation toward zero.
//!
//! ## Column-level outcome
//!
//! Three cases arise per column once both passes complete:
//!
//! * **At least one `s'[y][x] == 1` in the column.** Every transparent
//!   position is filled from the nearest above/below opaque sample (or
//!   the average of the two when both exist); every output position is
//!   marked opaque in the §7.6.1.2 sentinel `s''[y][x]`.
//! * **The column has no `s'[y][x] == 1`.** The §7.6.1.2 algorithm's
//!   inner branches all fail and `hv_pad[y][x]` is left undefined by
//!   the spec for the column. The §7.6.1 framing places such columns
//!   inside fully-transparent macroblocks; the §7.6.1.3 extended
//!   padding pass routes those macroblocks differently and the
//!   §7.6.1.2 pass is not the one that fills them. This module
//!   surfaces the case via [`ColumnState::FullyTransparent`] so the
//!   caller can route the macroblock to §7.6.1.3 instead.
//!
//! ## What this module does **not** do
//!
//! * Decide whether the macroblock is a boundary or exterior
//!   macroblock — that branch selector lives in the caller (which has
//!   access to the full VOP shape grid) and is the same caller-side
//!   routing as §7.6.1.1.
//! * Apply the §7.6.1.3 extended-padding pass for exterior
//!   macroblocks — exterior macroblocks immediately next to boundary
//!   macroblocks copy the boundary's edge row/column, and the
//!   remaining exterior macroblocks are filled with the
//!   `2^(bits_per_pixel - 1)` mid-grey value. Both are later-round
//!   work.
//! * Decimate the luminance shape mask into the §7.6.1.4 chroma shape.
//!   The chroma shape comes from §6.1.3.6 subsampling and is the
//!   caller's responsibility; the [`vertical_repetitive_padding_luma`]
//!   / [`vertical_repetitive_padding_chroma`] entry points operate on
//!   whichever side length the caller supplies (via the per-side
//!   constants exported by the §7.6.1.1 module).
//! * Cover the §7.6.1.5 interlaced per-field vertical padding.
//!   Interlaced padding splits the macroblock into two 16×8 fields and
//!   applies §7.6.1.1..§7.6.1.3 to each independently; the vertical
//!   pass is structurally identical to the progressive case so a
//!   future interlaced entry point can re-use this module against
//!   per-field slices.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};

use crate::sample_padding::{CHROMA_SIDE, LUMA_SIDE, SamplePresence, ShapeRowState};

/// Per-column §7.6.1.2 outcome, returned alongside the padded column.
///
/// `FullyFilled` indicates the column had at least one `s'[y][x] == 1`
/// sample and the §7.6.1.2 pass filled every remaining transparent
/// sample from an above- or below-neighbour. `FullyTransparent`
/// indicates the column had no opaque sample after the §7.6.1.1 pass
/// (the §7.6.1.2 inner branches all fail); the §7.6.1 framing routes
/// such columns to §7.6.1.3 extended padding instead, so the caller
/// should not rely on the corresponding output samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnState {
    /// The column had at least one `s'[y][x] == 1` sample and every
    /// position is filled (`s''[y][x] == 1` for every `y`).
    FullyFilled,
    /// The column had no `s'[y][x] == 1` sample after §7.6.1.1; the
    /// §7.6.1.2 pass leaves the column unchanged and the caller must
    /// route the macroblock to §7.6.1.3 extended padding.
    FullyTransparent,
}

/// §7.6.1.2 vertical repetitive padding for one column.
///
/// `hor_pad` is the column of `hor_pad[y][x]` produced by the §7.6.1.1
/// horizontal pass; `s_prime` is the matching column of `s'[y][x]`.
/// On return:
///
/// * `out` holds `hv_pad[y][x]`. Positions whose `s'[y][x] == Opaque`
///   are copied straight from `hor_pad`; positions whose
///   `s'[y][x] == Transparent` are filled by replicating the
///   above/below neighbour or by averaging them when both exist.
///   Transparent positions in a fully-transparent column are left at
///   their input value (the caller routes the macroblock to §7.6.1.3).
/// * `s_double_prime` holds the §7.6.1.2 fill sentinel `s''[y][x]`:
///   `Opaque` for every position that was either already opaque
///   (`s'[y][x] == 1`) or filled by this pass, `Transparent` only when
///   the entire column had no opaque sample (the §7.6.1.2 inner
///   branches all fail; the caller routes the column to §7.6.1.3).
/// * The returned [`ColumnState`] reports whether the column was
///   filled or skipped.
///
/// Arithmetic note: the spec's `(hor_pad[y'][x] + hor_pad[y''][x])
/// // 2` is the §3.4 `//` operator (truncation toward zero). The
/// implementation uses `i32::div_euclid` against `2`, which matches
/// `//` for the non-negative `hor_pad` values in the §7.3 step-3
/// display range `[0, 2^bits_per_pixel - 1]`.
pub fn vertical_repetitive_padding_column<const M: usize>(
    hor_pad: &[i32; M],
    s_prime: &[SamplePresence; M],
    out: &mut [i32; M],
    s_double_prime: &mut [SamplePresence; M],
) -> ColumnState {
    // §7.6.1.2: every position whose s'[y][x] == 1 maps unchanged into
    // hv_pad and s''[y][x]; transparent positions await fill.
    *s_double_prime = [SamplePresence::Transparent; M];

    // Column-guard: a column with no §7.6.1.1-opaque sample falls
    // through every inner branch of §7.6.1.2. The §7.6.1 framing
    // places such columns inside exterior macroblocks (or — for a
    // boundary macroblock — inside a column-wide all-transparent
    // strip the §7.6.1.3 pass would normally fill from a neighbour
    // boundary MB). Either way the §7.6.1.2 pass is not the one that
    // fills them; report the case so the caller can route the
    // macroblock.
    if s_prime.iter().all(|s| s.is_transparent()) {
        // Copy hor_pad into out unchanged so the column is a defined
        // tensor.
        *out = *hor_pad;
        return ColumnState::FullyTransparent;
    }

    // Precompute the per-position `y'` (nearest opaque at-or-above y
    // — both passes treat the current position as a valid neighbour
    // when it is itself opaque, but the spec's outer-if has already
    // short-circuited that case, so for the fill branches `y' <= y`
    // with strict inequality when y itself is transparent) and `y''`
    // (nearest opaque strictly below y). The "strictly below" on `y''`
    // matches the spec text "the nearest boundary sample below" and
    // yields the (y', y'') ordering the averaging branch requires
    // when the current sample is itself transparent.
    let mut nearest_above: [Option<usize>; M] = [None; M];
    let mut nearest_below: [Option<usize>; M] = [None; M];
    let mut last_opaque: Option<usize> = None;
    for y in 0..M {
        if s_prime[y].is_opaque() {
            last_opaque = Some(y);
        }
        nearest_above[y] = last_opaque;
    }
    let mut next_opaque: Option<usize> = None;
    for y in (0..M).rev() {
        nearest_below[y] = next_opaque;
        if s_prime[y].is_opaque() {
            next_opaque = Some(y);
        }
    }

    for y in 0..M {
        if s_prime[y].is_opaque() {
            out[y] = hor_pad[y];
            s_double_prime[y] = SamplePresence::Opaque;
        } else {
            match (nearest_above[y], nearest_below[y]) {
                (Some(y_above), Some(y_below)) => {
                    // §7.6.1.2 averaging branch: (hor_pad[y'] + hor_pad[y'']) // 2.
                    let sum = hor_pad[y_above] + hor_pad[y_below];
                    out[y] = sum.div_euclid(2);
                    s_double_prime[y] = SamplePresence::Opaque;
                }
                (Some(y_above), None) => {
                    // Only the above-boundary sample exists in this column.
                    out[y] = hor_pad[y_above];
                    s_double_prime[y] = SamplePresence::Opaque;
                }
                (None, Some(y_below)) => {
                    // Only the below-boundary sample exists in this column.
                    out[y] = hor_pad[y_below];
                    s_double_prime[y] = SamplePresence::Opaque;
                }
                (None, None) => {
                    // Unreachable: the column-guard above has already
                    // returned `FullyTransparent` for columns with no
                    // opaque sample.
                    unreachable!(
                        "vertical_repetitive_padding_column: column with no opaque sample reached the inner loop"
                    );
                }
            }
        }
    }

    ColumnState::FullyFilled
}

/// §7.6.1.2 vertical repetitive padding for one 4:2:0 luminance
/// macroblock.
///
/// `hor_pad[y][x]` is the row-major 16×16 output of §7.6.1.1;
/// `s_prime[y][x]` is the matching `s'[y][x]` sentinel; `row_states`
/// is the per-row outcome from §7.6.1.1 (currently used only for the
/// post-condition that every fully-transparent row's column will get
/// filled by §7.6.1.2 — kept as a parameter so the caller can wire
/// the §7.6.1.1 output triple through unchanged). The returned
/// `(hv_pad, s_double_prime, column_states)` triple is the §7.6.1.2
/// output: per-pixel padded macroblock, per-pixel `s''[y][x]` sentinel,
/// and per-column [`ColumnState`] indicating whether each column was
/// filled or left for §7.6.1.3.
pub fn vertical_repetitive_padding_luma(
    hor_pad: &[[i32; LUMA_SIDE]; LUMA_SIDE],
    s_prime: &[[SamplePresence; LUMA_SIDE]; LUMA_SIDE],
    _row_states: &[ShapeRowState; LUMA_SIDE],
) -> (
    [[i32; LUMA_SIDE]; LUMA_SIDE],
    [[SamplePresence; LUMA_SIDE]; LUMA_SIDE],
    [ColumnState; LUMA_SIDE],
) {
    vertical_repetitive_padding_impl::<LUMA_SIDE>(hor_pad, s_prime)
}

/// §7.6.1.2 vertical repetitive padding for one 4:2:0 chrominance
/// block (Cb or Cr, 8×8 samples per §7.6.1.4).
///
/// Same shape as [`vertical_repetitive_padding_luma`] but the side
/// length is 8 to match the §6.1.3.4 chroma format. The decimated
/// chroma shape comes from §6.1.3.6 — out of scope for this module.
pub fn vertical_repetitive_padding_chroma(
    hor_pad: &[[i32; CHROMA_SIDE]; CHROMA_SIDE],
    s_prime: &[[SamplePresence; CHROMA_SIDE]; CHROMA_SIDE],
    _row_states: &[ShapeRowState; CHROMA_SIDE],
) -> (
    [[i32; CHROMA_SIDE]; CHROMA_SIDE],
    [[SamplePresence; CHROMA_SIDE]; CHROMA_SIDE],
    [ColumnState; CHROMA_SIDE],
) {
    vertical_repetitive_padding_impl::<CHROMA_SIDE>(hor_pad, s_prime)
}

/// Inner const-generic implementation shared by the luma / chroma
/// entry points. The §7.6.1.2 column loop reads one row-major column
/// at a time, so we materialise the column slices on the stack before
/// calling [`vertical_repetitive_padding_column`].
fn vertical_repetitive_padding_impl<const N: usize>(
    hor_pad: &[[i32; N]; N],
    s_prime: &[[SamplePresence; N]; N],
) -> ([[i32; N]; N], [[SamplePresence; N]; N], [ColumnState; N]) {
    let mut out = [[0i32; N]; N];
    let mut s_double_prime = [[SamplePresence::Transparent; N]; N];
    let mut column_states = [ColumnState::FullyTransparent; N];
    for x in 0..N {
        let mut column_in = [0i32; N];
        let mut column_s = [SamplePresence::Transparent; N];
        for y in 0..N {
            column_in[y] = hor_pad[y][x];
            column_s[y] = s_prime[y][x];
        }
        let mut column_out = [0i32; N];
        let mut column_sdp = [SamplePresence::Transparent; N];
        column_states[x] = vertical_repetitive_padding_column(
            &column_in,
            &column_s,
            &mut column_out,
            &mut column_sdp,
        );
        for y in 0..N {
            out[y][x] = column_out[y];
            s_double_prime[y][x] = column_sdp[y];
        }
    }
    (out, s_double_prime, column_states)
}


