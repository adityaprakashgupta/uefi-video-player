//! MPEG-2 §7.3 inverse-scan tables per **ISO/IEC 13818-2:1995
//! (Recommendation ITU-T H.262)** — the two `scan[alternate_scan][v][u]`
//! patterns that map the zig-zag-ordered transform coefficient list
//! `QFS[n]` (output of the §7.2.2 residual VLC walker) back to the
//! two-dimensional block `QF[v][u]` consumed by the §7.4
//! inverse-quantisation pipeline.
//!
//! ## Scope
//!
//! ISO/IEC 13818-2 §7.3 defines two scans selected by the
//! `alternate_scan` flag carried in the picture coding extension
//! (`picture_header::PictureCodingExtension::alternate_scan`):
//!
//! * **Figure 7-2 — `scan[0][v][u]`** (zig-zag scan). The reference
//!   spec page prints the matrix with `v` the vertical (row) index
//!   and `u` the horizontal (column) index. This pattern is
//!   identical, cell-for-cell, to the MPEG-1 §2.4.4.1 `scan[m][n]`
//!   matrix already encoded in [`crate::block_dc::SCAN`]; we
//!   intentionally do not re-encode the bytes here — the table is
//!   re-exported from `block_dc` and a unit test in
//!   `tests/mpeg2_inverse_scan_synthetic.rs` asserts the equality so
//!   any future drift on one side trips a regression immediately.
//!
//! * **Figure 7-3 — `scan[1][v][u]`** (alternate scan). Distinct
//!   from Figure 7-2; this module is the only place it appears in
//!   the crate. The matrix walks down column 0 first
//!   (`scan[1][0..=3][0] = {0, 1, 2, 3}` and
//!   `scan[1][4..=7][0] = {10, 11, 12, 13}`) — the contrasting
//!   "across-then-down" shape of Figure 7-2's first column
//!   (`scan[0][0..=7][0] = {0, 2, 3, 9, 10, 20, 21, 35}`) makes
//!   the two scans visually obvious at a glance.
//!
//! Per §7.3, the inverse scan body is:
//!
//! ```text
//! for (v = 0; v < 8; v++)
//!     for (u = 0; u < 8; u++)
//!         QF[v][u] = QFS[scan[alternate_scan][v][u]]
//! ```
//!
//! [`place_coefficient`] is the per-coefficient counterpart used by
//! the §7.2.2 walker: each `RunLevel` symbol emitted by
//! [`crate::mpeg2_dct_coeff::DctCoeffStep`] advances a `QFS[n]`
//! cursor, and [`place_coefficient`] writes the level into
//! `QF[v][u]` at the `(v, u)` named by `scan[alternate_scan][n]`.
//!
//! §7.3.1 ("Inverse scan for matrix download") fixes
//! `alternate_scan = 0` for quantisation-matrix downloads regardless
//! of the picture-coding-extension flag; callers handling matrix
//! download should pass `false` rather than the picture-extension
//! bit.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// The spec body of §7.3 is written as `for (v) for (u) QF[v][u] =
// QFS[scan[…][v][u]]`. The Rust transliteration preserves that
// shape on purpose — `for v in 0..8 { for u in 0..8 { … } }` reads
// one-for-one against the printed pseudo-code and the §7.3 tests
// pin spec-named cells via the same indices. Rewriting these as
// `iter().enumerate()` loops would obscure the spec correspondence
// without changing the generated code, so the relevant
// `needless_range_loop` suggestion is disabled at module scope.

use crate::block_dc::SCAN;

// =============================================================
// §7.3 Figure 7-3 — scan[1][v][u] (alternate scan)
// =============================================================

/// `scan[1][v][u]` per **ISO/IEC 13818-2:1995 §7.3 Figure 7-3** —
/// the alternate scan selected when `alternate_scan = 1`.
///
/// Stored row-major: `ALTERNATE_SCAN[v][u]` is the spec's
/// `scan[1][v][u]` with `v` the vertical index and `u` the
/// horizontal index.
///
/// The matrix maps a position `(v, u)` of the 8×8 block to its
/// zig-zag-ordered index in the one-dimensional `QFS[n]` list.
/// The companion zig-zag scan (`alternate_scan = 0`) is the
/// MPEG-1 §2.4.4.1 matrix in [`crate::block_dc::SCAN`]; see
/// [`scan_table`] for selection by flag.
pub const ALTERNATE_SCAN: [[u8; 8]; 8] = [
    [0, 4, 6, 20, 22, 36, 38, 52],
    [1, 5, 7, 21, 23, 37, 39, 53],
    [2, 8, 19, 24, 34, 40, 50, 54],
    [3, 9, 18, 25, 35, 41, 51, 55],
    [10, 17, 26, 30, 42, 46, 56, 60],
    [11, 16, 27, 31, 43, 47, 57, 61],
    [12, 15, 28, 32, 44, 48, 58, 62],
    [13, 14, 29, 33, 45, 49, 59, 63],
];

/// Inverse of [`ALTERNATE_SCAN`]: maps a zig-zag *index* `n` in
/// `0..=63` to the `(v, u)` cell in the raster matrix it loads.
///
/// Indexed as `ALTERNATE_INVERSE_SCAN[n] = (v, u)`.
pub const ALTERNATE_INVERSE_SCAN: [(u8, u8); 64] = build_alternate_inverse_scan();

const fn build_alternate_inverse_scan() -> [(u8, u8); 64] {
    let mut out = [(0u8, 0u8); 64];
    let mut v = 0usize;
    while v < 8 {
        let mut u = 0usize;
        while u < 8 {
            let i = ALTERNATE_SCAN[v][u] as usize;
            out[i] = (v as u8, u as u8);
            u += 1;
        }
        v += 1;
    }
    out
}

// =============================================================
// §7.3 scan selector
// =============================================================

/// Returns the §7.3 `scan[alternate_scan][v][u]` matrix selected
/// by the `alternate_scan` flag.
///
/// * `false` → [`crate::block_dc::SCAN`] (Figure 7-2, zig-zag).
/// * `true`  → [`ALTERNATE_SCAN`] (Figure 7-3, alternate scan).
///
/// Per §7.3.1 the matrix-download path always uses the
/// Figure 7-2 scan; pass `false` explicitly for that codepath
/// regardless of the picture-coding-extension flag.
#[inline]
pub fn scan_table(alternate_scan: bool) -> &'static [[u8; 8]; 8] {
    if alternate_scan {
        &ALTERNATE_SCAN
    } else {
        &SCAN
    }
}

/// Returns the inverse mapping for the §7.3 scan selected by
/// `alternate_scan` — i.e. zig-zag index `n` → block cell
/// `(v, u)`.
///
/// The result of `inverse_scan_table(false)` is derived from
/// [`crate::block_dc::INVERSE_SCAN`] (identical contents, same
/// `[(u8, u8); 64]` layout); `inverse_scan_table(true)` returns
/// [`ALTERNATE_INVERSE_SCAN`].
#[inline]
pub fn inverse_scan_table(alternate_scan: bool) -> &'static [(u8, u8); 64] {
    if alternate_scan {
        &ALTERNATE_INVERSE_SCAN
    } else {
        &ZIGZAG_INVERSE_SCAN
    }
}

/// Inverse of [`crate::block_dc::SCAN`] expressed in §7.3 spelling
/// (`(v, u)` rather than `(m, n)` — semantically identical).
///
/// Co-defined here so [`inverse_scan_table`] can return a
/// `&'static [(u8, u8); 64]` for either branch without a runtime
/// branch on the array shape. The derivation walks
/// [`crate::block_dc::SCAN`] at compile time and the
/// `inverse_scan_zigzag_matches_block_dc` unit test asserts the
/// match against [`crate::block_dc::INVERSE_SCAN`].
pub const ZIGZAG_INVERSE_SCAN: [(u8, u8); 64] = build_zigzag_inverse_scan();

const fn build_zigzag_inverse_scan() -> [(u8, u8); 64] {
    let mut out = [(0u8, 0u8); 64];
    let mut v = 0usize;
    while v < 8 {
        let mut u = 0usize;
        while u < 8 {
            let i = SCAN[v][u] as usize;
            out[i] = (v as u8, u as u8);
            u += 1;
        }
        v += 1;
    }
    out
}

// =============================================================
// §7.3 per-coefficient placement
// =============================================================

/// Writes a single coefficient `value` into `qf[v][u]` at the
/// `(v, u)` cell named by `scan[alternate_scan][index]`, per the
/// §7.3 inverse-scan body.
///
/// This is the per-`RunLevel` counterpart of the full §7.3
/// `for (v) for (u) QF[v][u] = QFS[scan[…][v][u]]` loop: when a
/// caller is walking the §7.2.2 residual VLC one symbol at a
/// time, it knows the next `n` (the cursor advanced by
/// `1 + run`) and the `signed_level`; this helper does the
/// scan-table lookup and the store.
///
/// # Panics
///
/// Panics if `index >= 64`. The §7.2.2.4 walker bounds the
/// cursor at 63, so any caller that propagates the walker's
/// `position` field is safe.
#[inline]
pub fn place_coefficient(qf: &mut [[i16; 8]; 8], index: usize, value: i16, alternate_scan: bool) {
    assert!(
        index < 64,
        "MPEG-2 §7.3 inverse-scan index must be < 64, got {index}",
    );
    let (v, u) = inverse_scan_table(alternate_scan)[index];
    qf[v as usize][u as usize] = value;
}

/// Materialises the §7.3 inverse-scan as the full loop body,
/// converting the linear `qfs[0..64]` list into the
/// two-dimensional `qf[v][u]` block.
///
/// This is the direct transliteration of the §7.3 pseudo-code:
///
/// ```text
/// for (v = 0; v < 8; v++)
///     for (u = 0; u < 8; u++)
///         QF[v][u] = QFS[scan[alternate_scan][v][u]]
/// ```
///
/// Callers that have already accumulated a 64-entry coefficient
/// list (e.g. an encoder running the §7.3 forward pass, or a
/// trace tool flattening a decoder fixture) use this entry
/// point; callers walking one `RunLevel` at a time use
/// [`place_coefficient`].
#[inline]
pub fn apply_inverse_scan(qfs: &[i16; 64], alternate_scan: bool) -> [[i16; 8]; 8] {
    let mut qf = [[0i16; 8]; 8];
    let scan = scan_table(alternate_scan);
    for v in 0..8 {
        for u in 0..8 {
            qf[v][u] = qfs[scan[v][u] as usize];
        }
    }
    qf
}


