//! §7.6.1.5 padding of interlaced macroblocks — luminance boundary path.
//!
//! The §7.6.1 reference-VOP padding pipeline already covers progressive
//! macroblocks (the §7.6.1.1 horizontal pass in [`crate::sample_padding`],
//! the §7.6.1.2 vertical pass in [`crate::vertical_padding`], and the
//! §7.6.1.3 extended pass for exterior macroblocks in
//! [`crate::extended_padding`]). The §7.6.1.5 subclause adds an
//! interlaced (`interlaced == 1`) carve-out to that pipeline:
//!
//! > Macroblocks of interlaced VOP (`interlaced = 1`) are padded
//! > according to subclauses 7.6.1.1 through 7.6.1.3. The vertical
//! > padding of the luminance component, however, is performed for each
//! > field independently. A sample outside of a VOP is therefore filled
//! > with the value of the nearest boundary sample of the same field.
//! > Completely transparent blocks are padded with
//! > `2 ^ (bits_per_pixel - 1)`. Chrominance components of interlaced
//! > VOP are padded according to subclause 7.6.1.4, however, based on
//! > fields to enhance subjective quality of display in 4:2:0 format.
//! > The padding method described in this subclause is not used outside
//! > the bounding rectangle of the VOP.
//! >
//! > — ISO/IEC 14496-2:2004(E) §7.6.1.5 (`docs/video/mpeg4-visual/
//! > ISO_IEC_14496-2-2004-3rd-edition.txt`, lines 19190..19198).
//!
//! ## Scope of this module
//!
//! This module covers the **luminance boundary macroblock** path of
//! §7.6.1.5: the §7.6.1.1 horizontal pass runs over the whole 16×16
//! frame macroblock (the §7.6.1.5 carve-out names only the vertical
//! pass), then the §7.6.1.2 vertical pass runs **per field
//! independently** on the post-§7.6.1.1 16×16 grid (top field = rows
//! `0, 2, …, 14`; bottom field = rows `1, 3, …, 15`), then the two
//! per-field 16×8 outputs are re-interleaved back into a 16×16 frame.
//!
//! The "of the same field" rule the spec text quotes is the §7.6.1.2
//! per-field vertical scan's `y'` (nearest opaque above in the same
//! field) and `y''` (nearest opaque below in the same field): once the
//! frame macroblock is split into two field views, the existing
//! §7.6.1.2 column pass already implements that nearest-in-field
//! semantics — every neighbour candidate it considers lives in the
//! field it was given.
//!
//! ## What this module does **not** do
//!
//! * The §7.6.1.5 chrominance carve-out ("based on fields"). The
//!   chrominance per-field padding is structurally analogous — the
//!   §6.1.3.7.1 interlaced rule already decimates a per-field 8×16
//!   luma shape into a per-field 4×8 chroma shape via
//!   [`crate::chroma_shape::decimate_chroma_shape_interlaced_field`],
//!   and the §7.6.1.4 horizontal+vertical pipeline runs over each
//!   per-field 4×8 chroma block. The chroma wrapper is a separate
//!   later-round entry point.
//! * The §7.6.1.3 extended-padding pass for exterior macroblocks under
//!   `interlaced == 1`. The §7.6.1.5 text routes exterior macroblocks
//!   through §7.6.1.3 unchanged in the frame-mode sense (with the
//!   carve-out replacing the §7.6.1.3 mid-grey fallback by the
//!   `2 ^ (bits_per_pixel - 1)` fill *only* for completely-transparent
//!   macroblocks — which is the §7.6.1.3 mid-grey case verbatim). The
//!   exterior wrapper is a separate later-round entry point.
//! * The "completely transparent" fill rule. A completely-transparent
//!   macroblock has no opaque sample in either field, so the §7.6.1.1
//!   horizontal pass leaves every row `FullyTransparent` and the
//!   §7.6.1.2 per-field vertical pass reports every column
//!   `FullyTransparent`. The caller routes the macroblock to the
//!   §7.6.1.3 mid-grey fill via [`crate::extended_padding`] in that
//!   case — this module's
//!   [`InterlacedBoundaryOutcome::CompletelyTransparent`] surfaces the
//!   case so the caller can route accordingly.
//! * The shape decimation for the §7.6.1.4 chroma routing. The
//!   §6.1.3.7.1 / §7.6.1.5 chroma shape comes from
//!   [`crate::chroma_shape`].

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};

use crate::sample_padding::{
    LUMA_SIDE, SamplePresence, ShapeRowState, horizontal_repetitive_padding_luma,
};
use crate::vertical_padding::{ColumnState, vertical_repetitive_padding_column};

/// Number of luma rows per field in a 4:2:0 interlaced macroblock.
///
/// Each field carries 8 of the macroblock's 16 luma rows — the top
/// field collects rows `0, 2, 4, …, 14` and the bottom field collects
/// rows `1, 3, 5, …, 15` per the spec's frame/field interleaving
/// convention.
pub const LUMA_FIELD_LINES: usize = LUMA_SIDE / 2;

/// Per-macroblock outcome of the §7.6.1.5 luminance boundary
/// interlaced-padding pass.
///
/// * [`InterlacedBoundaryOutcome::Padded`] — at least one field had an
///   opaque sample after §7.6.1.1 and was filled by the per-field
///   §7.6.1.2 pass. The two `ColumnState` arrays attached to this
///   variant report whether each column of each field was filled or
///   left at its §7.6.1.1 input (a fully-transparent column inside a
///   boundary macroblock is the §7.6.1.2 `FullyTransparent` case —
///   §7.6.1.5 does not change that wiring, the column is left for the
///   caller to route to §7.6.1.3).
/// * [`InterlacedBoundaryOutcome::CompletelyTransparent`] — every row
///   of the macroblock was `FullyTransparent` after the §7.6.1.1
///   horizontal pass. The §7.6.1.5 text routes such macroblocks to
///   the `2 ^ (bits_per_pixel - 1)` fill — the caller wires that via
///   [`crate::extended_padding`] (no fill is performed inside this
///   module).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterlacedBoundaryOutcome {
    /// At least one row had an opaque sample. The per-field column
    /// states are reported for caller-side routing.
    Padded {
        /// Per-column outcome on the top field (rows `0, 2, …, 14`).
        top_column_states: [ColumnState; LUMA_SIDE],
        /// Per-column outcome on the bottom field (rows `1, 3, …, 15`).
        bottom_column_states: [ColumnState; LUMA_SIDE],
    },
    /// Every row was fully transparent — the macroblock is
    /// completely transparent. The caller fills it with
    /// `2 ^ (bits_per_pixel - 1)` per the §7.6.1.5 carve-out (which is
    /// the §7.6.1.3 mid-grey case).
    CompletelyTransparent,
}

/// Split a 16×16 frame-mode `i32` sample buffer into a `(top, bottom)`
/// pair of 16×8 field views by row parity.
///
/// `top[f]` is `frame[2 * f]` (rows `0, 2, …, 14`); `bottom[f]` is
/// `frame[2 * f + 1]` (rows `1, 3, …, 15`). The split matches the
/// §6.1.3.7.1 interlaced rule's "of the same field" semantics — each
/// field's row index `f` maps back to frame row `2 * f` (top) or
/// `2 * f + 1` (bottom).
fn split_samples_into_fields(
    frame: &[[i32; LUMA_SIDE]; LUMA_SIDE],
) -> (
    [[i32; LUMA_SIDE]; LUMA_FIELD_LINES],
    [[i32; LUMA_SIDE]; LUMA_FIELD_LINES],
) {
    let mut top = [[0i32; LUMA_SIDE]; LUMA_FIELD_LINES];
    let mut bottom = [[0i32; LUMA_SIDE]; LUMA_FIELD_LINES];
    for f in 0..LUMA_FIELD_LINES {
        top[f] = frame[2 * f];
        bottom[f] = frame[2 * f + 1];
    }
    (top, bottom)
}

/// Split a 16×16 frame-mode [`SamplePresence`] sentinel buffer into a
/// `(top, bottom)` pair of 16×8 field views by row parity. Same row-
/// parity rule as [`split_samples_into_fields`].
fn split_sentinel_into_fields(
    frame: &[[SamplePresence; LUMA_SIDE]; LUMA_SIDE],
) -> (
    [[SamplePresence; LUMA_SIDE]; LUMA_FIELD_LINES],
    [[SamplePresence; LUMA_SIDE]; LUMA_FIELD_LINES],
) {
    let mut top = [[SamplePresence::Transparent; LUMA_SIDE]; LUMA_FIELD_LINES];
    let mut bottom = [[SamplePresence::Transparent; LUMA_SIDE]; LUMA_FIELD_LINES];
    for f in 0..LUMA_FIELD_LINES {
        top[f] = frame[2 * f];
        bottom[f] = frame[2 * f + 1];
    }
    (top, bottom)
}

/// Re-interleave a `(top, bottom)` pair of 16×8 `i32` field views back
/// into a 16×16 frame-mode buffer.
///
/// `frame[2 * f]` is `top[f]`; `frame[2 * f + 1]` is `bottom[f]`. The
/// inverse of [`split_samples_into_fields`].
fn stack_samples_into_frame(
    top: &[[i32; LUMA_SIDE]; LUMA_FIELD_LINES],
    bottom: &[[i32; LUMA_SIDE]; LUMA_FIELD_LINES],
) -> [[i32; LUMA_SIDE]; LUMA_SIDE] {
    let mut frame = [[0i32; LUMA_SIDE]; LUMA_SIDE];
    for f in 0..LUMA_FIELD_LINES {
        frame[2 * f] = top[f];
        frame[2 * f + 1] = bottom[f];
    }
    frame
}

/// Re-interleave a `(top, bottom)` pair of 16×8 [`SamplePresence`]
/// sentinel field views back into a 16×16 frame-mode buffer. Same row-
/// parity rule as [`stack_samples_into_frame`].
fn stack_sentinel_into_frame(
    top: &[[SamplePresence; LUMA_SIDE]; LUMA_FIELD_LINES],
    bottom: &[[SamplePresence; LUMA_SIDE]; LUMA_FIELD_LINES],
) -> [[SamplePresence; LUMA_SIDE]; LUMA_SIDE] {
    let mut frame = [[SamplePresence::Transparent; LUMA_SIDE]; LUMA_SIDE];
    for f in 0..LUMA_FIELD_LINES {
        frame[2 * f] = top[f];
        frame[2 * f + 1] = bottom[f];
    }
    frame
}

/// Return tuple of [`per_field_vertical_padding_luma`]: the
/// re-interleaved frame-mode 16×16 sample buffer, the re-interleaved
/// 16×16 §7.6.1.2 sentinel buffer, the top-field per-column outcome,
/// and the bottom-field per-column outcome.
pub type PerFieldVerticalPaddingResult = (
    [[i32; LUMA_SIDE]; LUMA_SIDE],
    [[SamplePresence; LUMA_SIDE]; LUMA_SIDE],
    [ColumnState; LUMA_SIDE],
    [ColumnState; LUMA_SIDE],
);

/// §7.6.1.5 per-field §7.6.1.2 vertical pass on a 16×16 luminance
/// boundary macroblock.
///
/// Given a 16×16 §7.6.1.1 output `hor_pad` and the matching §7.6.1.1
/// sentinel `s_prime`, this function:
///
/// 1. Splits both buffers into top/bottom field views by row parity.
/// 2. Runs [`vertical_repetitive_padding_column`] on each 8-row column
///    of each field independently — the column scan therefore picks
///    its `y'` / `y''` from within the same field, matching the
///    §7.6.1.5 "of the same field" rule.
/// 3. Re-interleaves the two per-field outputs back into a 16×16
///    frame-mode `(hv_pad, s_double_prime)` pair.
///
/// The returned `column_states` arrays are the per-field [`ColumnState`]
/// reports — `top_column_states[x]` is the outcome of the top field's
/// column `x` (rows `0, 2, …, 14`), `bottom_column_states[x]` is the
/// outcome of the bottom field's column `x` (rows `1, 3, …, 15`).
pub fn per_field_vertical_padding_luma(
    hor_pad: &[[i32; LUMA_SIDE]; LUMA_SIDE],
    s_prime: &[[SamplePresence; LUMA_SIDE]; LUMA_SIDE],
) -> PerFieldVerticalPaddingResult {
    // §7.6.1.5: split the frame-mode payload into top + bottom 16×8
    // field views by row parity.
    let (top_hp, bottom_hp) = split_samples_into_fields(hor_pad);
    let (top_sp, bottom_sp) = split_sentinel_into_fields(s_prime);

    // Run §7.6.1.2 column scan on each per-field 16×8 buffer. The
    // §7.6.1.2 `vertical_repetitive_padding_column` operates on a
    // single column slice and is therefore field-agnostic — feeding it
    // a per-field 8-row column directly enforces the "same field"
    // nearest-neighbour rule.
    let (top_hv, top_sdp, top_col_states) = per_field_vertical_pass(&top_hp, &top_sp);
    let (bottom_hv, bottom_sdp, bottom_col_states) =
        per_field_vertical_pass(&bottom_hp, &bottom_sp);

    // Re-interleave the per-field outputs back into a 16×16 frame view.
    let hv_pad = stack_samples_into_frame(&top_hv, &bottom_hv);
    let s_double_prime = stack_sentinel_into_frame(&top_sdp, &bottom_sdp);

    (hv_pad, s_double_prime, top_col_states, bottom_col_states)
}

/// Run §7.6.1.2 on a single 16×8 field view.
fn per_field_vertical_pass(
    field_hp: &[[i32; LUMA_SIDE]; LUMA_FIELD_LINES],
    field_sp: &[[SamplePresence; LUMA_SIDE]; LUMA_FIELD_LINES],
) -> (
    [[i32; LUMA_SIDE]; LUMA_FIELD_LINES],
    [[SamplePresence; LUMA_SIDE]; LUMA_FIELD_LINES],
    [ColumnState; LUMA_SIDE],
) {
    let mut out = [[0i32; LUMA_SIDE]; LUMA_FIELD_LINES];
    let mut s_double_prime = [[SamplePresence::Transparent; LUMA_SIDE]; LUMA_FIELD_LINES];
    let mut column_states = [ColumnState::FullyTransparent; LUMA_SIDE];
    for x in 0..LUMA_SIDE {
        let mut column_in = [0i32; LUMA_FIELD_LINES];
        let mut column_s = [SamplePresence::Transparent; LUMA_FIELD_LINES];
        for y in 0..LUMA_FIELD_LINES {
            column_in[y] = field_hp[y][x];
            column_s[y] = field_sp[y][x];
        }
        let mut column_out = [0i32; LUMA_FIELD_LINES];
        let mut column_sdp = [SamplePresence::Transparent; LUMA_FIELD_LINES];
        column_states[x] = vertical_repetitive_padding_column(
            &column_in,
            &column_s,
            &mut column_out,
            &mut column_sdp,
        );
        for y in 0..LUMA_FIELD_LINES {
            out[y][x] = column_out[y];
            s_double_prime[y][x] = column_sdp[y];
        }
    }
    (out, s_double_prime, column_states)
}

/// §7.6.1.5 interlaced boundary-macroblock padding for the luminance
/// component — the end-to-end §7.6.1.1 (frame-mode horizontal) +
/// §7.6.1.2 (per-field vertical) pipeline on a 16×16 luma boundary
/// macroblock.
///
/// `decoded[y][x]` is the §7.3 step-3-clipped 16×16 macroblock of
/// `d[y][x]`; `shape[y][x]` is the matching 16×16 row-major shape
/// mask. The returned tuple is:
///
/// * `padded` — the post-§7.6.1.5 16×16 luminance macroblock. Inside a
///   `Padded` outcome every column whose state is `FullyFilled` has
///   every sample set; columns whose state is `FullyTransparent` (the
///   §7.6.1.2 inner-branch fall-through inside a per-field column with
///   no opaque sample) carry the §7.6.1.1 horizontal-pass output
///   unchanged on those positions, and the caller routes the macroblock
///   to the §7.6.1.3 mid-grey / neighbour-replication pass per §7.6.1.5.
/// * `outcome` — the [`InterlacedBoundaryOutcome`] discrimination plus
///   the per-field column states.
///
/// **Boundary classification.** This entry point is the §7.6.1.5
/// boundary-MB path. The §7.6.1 framing places the boundary/exterior
/// branch selector in the caller (it has access to the full VOP shape
/// grid). Calling this function on an exterior macroblock (every
/// sample transparent) yields
/// [`InterlacedBoundaryOutcome::CompletelyTransparent`] and the
/// `padded` buffer carries the input `decoded` straight through — the
/// caller routes the macroblock to [`crate::extended_padding`] per the
/// §7.6.1.5 carve-out ("Completely transparent blocks are padded with
/// `2 ^ (bits_per_pixel - 1)`").
pub fn interlaced_boundary_padding_luma(
    decoded: &[[i32; LUMA_SIDE]; LUMA_SIDE],
    shape: &[[SamplePresence; LUMA_SIDE]; LUMA_SIDE],
) -> ([[i32; LUMA_SIDE]; LUMA_SIDE], InterlacedBoundaryOutcome) {
    // §7.6.1.5: §7.6.1.1 horizontal pass runs over the whole 16×16
    // frame macroblock — the per-field carve-out names only the
    // vertical pass.
    let (hor_pad, s_prime, row_states) = horizontal_repetitive_padding_luma(decoded, shape);

    // Completely-transparent short-circuit: every row was
    // `FullyTransparent`, so the §7.6.1.5 text routes the macroblock
    // to the `2 ^ (bits_per_pixel - 1)` fill. This module hands the
    // caller the original `decoded` payload back unchanged so the
    // caller can pass it (or any other input) into
    // [`crate::extended_padding::extended_padding_macroblock`] without
    // an intermediate copy.
    if row_states
        .iter()
        .all(|s| matches!(s, ShapeRowState::FullyTransparent))
    {
        return (*decoded, InterlacedBoundaryOutcome::CompletelyTransparent);
    }

    // §7.6.1.5: §7.6.1.2 vertical pass runs per-field on the
    // post-§7.6.1.1 grid. The per-field column scan picks `y'` / `y''`
    // from within the same field, matching the "of the same field"
    // rule.
    let (hv_pad, _s_double_prime, top_col_states, bottom_col_states) =
        per_field_vertical_padding_luma(&hor_pad, &s_prime);

    (
        hv_pad,
        InterlacedBoundaryOutcome::Padded {
            top_column_states: top_col_states,
            bottom_column_states: bottom_col_states,
        },
    )
}


