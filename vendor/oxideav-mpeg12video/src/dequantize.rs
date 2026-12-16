//! MPEG-1 §2.4.4.1 intra-block and §2.4.4.2 non-intra-block
//! dequantiser per **ISO/IEC 11172-2:1993** (MPEG-1 Video).
//!
//! Round 17 landed the `dct_coeff_first` / `dct_coeff_next` walker
//! that emits a stream of `(run, signed_level)` pairs into the
//! zig-zag-scanned coefficient array `dct_zz[]`. This module is the
//! next pure-math stage: it takes that fully-populated `dct_zz[]`
//! array together with the active `quantizer_scale`, the
//! sequence-header quantiser matrix (`intra_quant[m][n]` or
//! `non_intra_quant[m][n]`), and — for intra blocks — the
//! `dct_dc_*_past` predictor chain, and computes the reconstructed
//! `dct_recon[m][n]` matrix that feeds the §A.1 IDCT.
//!
//! The spec defines four nearly-identical loops (page 32):
//!
//! * the first luminance block of an intra macroblock, which resets
//!   the DC predictor against `past_intra_address`;
//! * subsequent luminance blocks of the same intra macroblock, which
//!   read `dct_dc_y_past` directly;
//! * the chrominance Cb block — same `past_intra_address` reset, but
//!   driven by `dct_dc_cb_past`;
//! * the chrominance Cr block — same again, driven by
//!   `dct_dc_cr_past`.
//!
//! The arithmetic body is shared:
//!
//! ```text
//! for (m = 0; m < 8; m++) for (n = 0; n < 8; n++) {
//!     i = scan[m][n];
//!     dct_recon[m][n] = (2 * dct_zz[i] * quantizer_scale
//!                            * intra_quant[m][n]) / 16;
//!     if ((dct_recon[m][n] & 1) == 0)
//!         dct_recon[m][n] -= Sign(dct_recon[m][n]);   // even -> mismatch
//!     if (dct_recon[m][n] >  2047) dct_recon[m][n] =  2047;
//!     if (dct_recon[m][n] < -2048) dct_recon[m][n] = -2048;
//! }
//! ```
//!
//! and the DC element `dct_recon[0][0]` is then overwritten per
//! block-kind:
//!
//! ```text
//! dct_recon[0][0] = dct_zz[0] * 8;                       // first luma / Cb / Cr
//! if ((macroblock_address - past_intra_address) > 1)
//!     dct_recon[0][0] += 128 * 8;                        // 1024
//! else
//!     dct_recon[0][0] += dct_dc_<comp>_past;
//! dct_dc_<comp>_past = dct_recon[0][0];
//! ```
//!
//! and, for subsequent luminance blocks of the same macroblock,
//!
//! ```text
//! dct_recon[0][0] = dct_dc_y_past + dct_zz[0] * 8;
//! dct_dc_y_past   = dct_recon[0][0];
//! ```
//!
//! At the end of an intra macroblock the spec sets
//! `past_intra_address = macroblock_address`.
//!
//! For non-intra (§2.4.4.2 page 35) the inner body changes to
//!
//! ```text
//! dct_recon[m][n] = ((2 * dct_zz[i] + Sign(dct_zz[i]))
//!                        * quantizer_scale
//!                        * non_intra_quant[m][n]) / 16;
//! ```
//!
//! followed by the same even-mismatch correction and saturation, and
//! a final `if (dct_zz[i] == 0) dct_recon[m][n] = 0;` zeroing pass.
//!
//! Spec citations refer to **ISO/IEC 11172-2:1993** (MPEG-1 Video)
//! §2.4.4.1 (page 32), §2.4.4.2 (page 35), and §2.4.3.2 for the
//! default intra / non-intra quantiser matrices (page 25). The
//! companion MPEG-2 dequantiser (ISO/IEC 13818-2 §7.4.2) uses
//! different arithmetic and is intentionally out of scope for this
//! round.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::block_dc::SCAN;
use crate::{Error, Result};

// =============================================================
// §2.4.3.2 — default quantiser matrices (page 25)
// =============================================================

/// Default `intra_quant[m][n]` used when the sequence header sets
/// `load_intra_quantizer_matrix == 0` (§2.4.3.2 page 25). The
/// matrix is printed there in raster order; we store it row-major.
pub const DEFAULT_INTRA_QUANT: [[u8; 8]; 8] = [
    [8, 16, 19, 22, 26, 27, 29, 34],
    [16, 16, 22, 24, 27, 29, 34, 37],
    [19, 22, 26, 27, 29, 34, 34, 38],
    [22, 22, 26, 27, 29, 34, 37, 40],
    [22, 26, 27, 29, 32, 35, 40, 48],
    [26, 27, 29, 32, 35, 40, 48, 58],
    [26, 27, 29, 34, 38, 46, 56, 69],
    [27, 29, 35, 38, 46, 56, 69, 83],
];

/// Default `non_intra_quant[m][n]` used when the sequence header
/// sets `load_non_intra_quantizer_matrix == 0` (§2.4.3.2 page 25).
/// Every entry is 16.
pub const DEFAULT_NON_INTRA_QUANT: [[u8; 8]; 8] = [[16; 8]; 8];

/// The §2.4.4.1 / §2.4.4.2 saturation upper bound on `dct_recon`.
pub const DCT_RECON_MAX: i32 = 2047;

/// The §2.4.4.1 / §2.4.4.2 saturation lower bound on `dct_recon`.
pub const DCT_RECON_MIN: i32 = -2048;

/// The DC predictor reset value `128 * 8 = 1024` used at the start
/// of a slice and at non-intra-coded macroblocks per §2.4.4.1.
pub const DC_PREDICTOR_RESET: i32 = 128 * 8;

// =============================================================
// Per-block kind selector
// =============================================================

/// Which of the four §2.4.4.1 intra-block loops the caller is
/// invoking. The arithmetic body is identical; the only difference
/// is which DC predictor is touched and whether the
/// `past_intra_address` reset rule applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntraBlockKind {
    /// First luminance block of the macroblock. The DC is built
    /// from `dct_dc_y_past` if
    /// `(macroblock_address - past_intra_address) == 1`; otherwise
    /// the spec's `(128 * 8)` reset is used.
    LuminanceFirst,
    /// Subsequent luminance block (pattern positions 1..=3) of the
    /// same macroblock. The DC is always `dct_dc_y_past +
    /// dct_zz[0] * 8` — no `past_intra_address` test.
    LuminanceSubsequent,
    /// Chrominance Cb block. Same `past_intra_address` reset as
    /// `LuminanceFirst`, driven by `dct_dc_cb_past`.
    ChrominanceCb,
    /// Chrominance Cr block. Same `past_intra_address` reset as
    /// `LuminanceFirst`, driven by `dct_dc_cr_past`.
    ChrominanceCr,
}

// =============================================================
// Intra-block DC predictor chain (§2.4.4.1)
// =============================================================

/// The §2.4.4.1 intra-block DC predictor state.
///
/// `dct_dc_*_past` are the `dct_recon[0][0]` values of the most
/// recently decoded intra-coded Y / Cb / Cr blocks; they shall be
/// reset to `128 * 8 = 1024` at the start of a slice and at every
/// non-intra-coded macroblock (including skipped macroblocks).
///
/// `past_intra_address` is the `macroblock_address` of the most
/// recently retrieved intra-coded macroblock within the slice and
/// shall be reset to `-2` at the beginning of each slice; this
/// crate stores the reset value as the sentinel
/// [`IntraDcPredictors::SLICE_START_PAST_INTRA_ADDRESS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntraDcPredictors {
    /// `dct_dc_y_past` (most recent intra Y block's `dct_recon[0][0]`).
    pub y_past: i32,
    /// `dct_dc_cb_past`.
    pub cb_past: i32,
    /// `dct_dc_cr_past`.
    pub cr_past: i32,
    /// `past_intra_address` — the most recent intra macroblock's
    /// `macroblock_address`. Held as a signed integer so the
    /// spec's `-2` slice-start sentinel fits without an extra flag.
    pub past_intra_address: i32,
}

impl IntraDcPredictors {
    /// `past_intra_address` value the spec demands at slice start
    /// (§2.4.4.1 page 32: *"It shall be reset to -2 at the
    /// beginning of each slice."*).
    pub const SLICE_START_PAST_INTRA_ADDRESS: i32 = -2;

    /// Construct the predictor chain in its slice-start state per
    /// §2.4.4.1: all three `dct_dc_*_past` equal `128 * 8`, and
    /// `past_intra_address == -2`.
    pub fn at_slice_start() -> Self {
        Self {
            y_past: DC_PREDICTOR_RESET,
            cb_past: DC_PREDICTOR_RESET,
            cr_past: DC_PREDICTOR_RESET,
            past_intra_address: Self::SLICE_START_PAST_INTRA_ADDRESS,
        }
    }

    /// Reset the three `dct_dc_*_past` fields back to `128 * 8`
    /// without touching `past_intra_address`. This is the
    /// per-non-intra-macroblock reset of §2.4.4.1: *"The predictors
    /// dct_dc_y_past, dct_dc_cb_past and dct_dc_cr_past shall all
    /// be reset … at non-intra-coded macroblocks (including
    /// skipped macroblocks) to the value 1 024 (128 * 8)."*
    pub fn reset_dc_to_default(&mut self) {
        self.y_past = DC_PREDICTOR_RESET;
        self.cb_past = DC_PREDICTOR_RESET;
        self.cr_past = DC_PREDICTOR_RESET;
    }
}

// =============================================================
// Arithmetic helpers (shared body)
// =============================================================

/// `Sign(x)` per the §2.4.4.1 footnote: returns `-1`, `0`, `+1`.
#[inline]
fn sign(x: i32) -> i32 {
    match x.cmp(&0) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

/// Saturate to `[DCT_RECON_MIN, DCT_RECON_MAX]` per the §2.4.4.1
/// / §2.4.4.2 saturating clip. Spec form is two cascaded if /
/// if statements; this is the same semantics via `i32::clamp`.
#[inline]
fn saturate_dct_recon(v: i32) -> i32 {
    v.clamp(DCT_RECON_MIN, DCT_RECON_MAX)
}

/// Apply the even-value mismatch-prevention rule.
///
/// Quoting §2.4.4.1 directly: *"if ( ( dct_recon[m][n] & 1 ) == 0 )
/// dct_recon[m][n] = dct_recon[m][n] - Sign(dct_recon[m][n]) ;"*
/// followed by *"Note that this process disallows even valued
/// numbers. This has been found to prevent accumulation of mismatch
/// errors."*
///
/// Bit semantics: `& 1` of a two's-complement signed integer is the
/// LSB; `0` for even, `1` for odd. Equivalent to `v.rem_euclid(2)
/// == 0`. The original AND form is preserved here so a reader can
/// match it line-by-line against the spec.
#[inline]
fn apply_mismatch_prevention(v: i32) -> i32 {
    if (v & 1) == 0 { v - sign(v) } else { v }
}

// =============================================================
// Intra-block dequantiser (§2.4.4.1)
// =============================================================

/// Dequantise one intra block per **ISO/IEC 11172-2:1993 §2.4.4.1**
/// (page 32).
///
/// Inputs:
/// * `dct_zz` — the 64 zig-zag-ordered quantised DCT coefficients
///   the §2.4.3.7 walker emitted into the block. Element 0 is the
///   DC differential reconstruction from §2.4.3.7
///   ([`crate::block_dc::DcCoefficient::dct_zz_0`]); elements
///   1..=63 are the run-level body. Out-of-range elements that the
///   walker never wrote remain `0`.
/// * `quantizer_scale` — the active `quantizer_scale` in `1..=31`
///   (§2.4.3.6). Zero is forbidden upstream; this routine rejects
///   it as a defensive guard.
/// * `intra_quant` — the 8x8 `intra_quant[m][n]` matrix from the
///   sequence header (either [`DEFAULT_INTRA_QUANT`] when
///   `load_intra_quantizer_matrix == 0`, or the loaded matrix).
///   Per §2.4.3.2 the value `0` is forbidden. The spec note about
///   `intra_quant[0][0]` is observed: the value used in the
///   per-coefficient loop is overwritten by the subsequent DC
///   computation, so `intra_quant[0][0]` need not be 8 in this
///   function — but the sequence-header parser enforces 8.
/// * `kind` — which of the four §2.4.4.1 block loops to run.
/// * `predictors` — the live `IntraDcPredictors` chain. Mutated:
///   the matching `dct_dc_<comp>_past` field is set to the new
///   `dct_recon[0][0]`.
/// * `macroblock_address` — the spec's `macroblock_address` for
///   the macroblock containing this block. Used by every block
///   except `LuminanceSubsequent` to evaluate the
///   `(macroblock_address - past_intra_address) > 1` reset test.
///   Caller is responsible for invoking [`finalise_intra_macroblock`]
///   once per macroblock to update `past_intra_address`.
///
/// Returns the 8x8 `dct_recon[m][n]` matrix in raster order, with
/// every element saturated to `[-2048, 2047]` and the DC
/// post-overwrite already applied.
pub fn dequantize_intra_block(
    dct_zz: &[i32; 64],
    quantizer_scale: u8,
    intra_quant: &[[u8; 8]; 8],
    kind: IntraBlockKind,
    predictors: &mut IntraDcPredictors,
    macroblock_address: i32,
) -> Result<[[i32; 8]; 8]> {
    if quantizer_scale == 0 {
        return Err(Error::InvalidBitstream(
            "dequantize_intra_block: quantizer_scale = 0 is forbidden (§2.4.3.6)",
        ));
    }
    if quantizer_scale > 31 {
        return Err(Error::InvalidBitstream(
            "dequantize_intra_block: quantizer_scale > 31 is impossible (§2.4.3.6)",
        ));
    }

    // Shared body: AC + tentative DC (the DC is overwritten right
    // after the loop per §2.4.4.1).
    let qs = i32::from(quantizer_scale);
    let mut dct_recon = [[0i32; 8]; 8];
    for (m, row) in dct_recon.iter_mut().enumerate() {
        for (n, cell) in row.iter_mut().enumerate() {
            let i = SCAN[m][n] as usize;
            let q = i32::from(intra_quant[m][n]);
            if q == 0 {
                return Err(Error::InvalidBitstream(
                    "dequantize_intra_block: intra_quant entry = 0 is forbidden (§2.4.3.2)",
                ));
            }
            let raw = (2 * dct_zz[i] * qs * q) / 16;
            let mismatch_fixed = apply_mismatch_prevention(raw);
            *cell = saturate_dct_recon(mismatch_fixed);
        }
    }

    // DC overwrite per §2.4.4.1, branching on block kind.
    let dc = dct_zz[0] * 8;
    let new_dc = match kind {
        IntraBlockKind::LuminanceFirst => {
            if (macroblock_address - predictors.past_intra_address) > 1 {
                DC_PREDICTOR_RESET + dc
            } else {
                predictors.y_past + dc
            }
        }
        IntraBlockKind::LuminanceSubsequent => predictors.y_past + dc,
        IntraBlockKind::ChrominanceCb => {
            if (macroblock_address - predictors.past_intra_address) > 1 {
                DC_PREDICTOR_RESET + dc
            } else {
                predictors.cb_past + dc
            }
        }
        IntraBlockKind::ChrominanceCr => {
            if (macroblock_address - predictors.past_intra_address) > 1 {
                DC_PREDICTOR_RESET + dc
            } else {
                predictors.cr_past + dc
            }
        }
    };
    dct_recon[0][0] = new_dc;

    // The per-component predictor advances to the new DC value
    // *after* the overwrite (§2.4.4.1: `dct_dc_<comp>_past =
    // dct_recon[0][0];` at the end of every block).
    match kind {
        IntraBlockKind::LuminanceFirst | IntraBlockKind::LuminanceSubsequent => {
            predictors.y_past = new_dc;
        }
        IntraBlockKind::ChrominanceCb => predictors.cb_past = new_dc,
        IntraBlockKind::ChrominanceCr => predictors.cr_past = new_dc,
    }

    Ok(dct_recon)
}

/// Per-macroblock close-out for the §2.4.4.1 intra path:
///
/// *"After all the blocks in the macroblock are processed:
/// `past_intra_address = macroblock_address ;`."*
///
/// Call this once per intra macroblock, after every block has gone
/// through [`dequantize_intra_block`].
pub fn finalise_intra_macroblock(predictors: &mut IntraDcPredictors, macroblock_address: i32) {
    predictors.past_intra_address = macroblock_address;
}

// =============================================================
// Non-intra-block dequantiser (§2.4.4.2 page 35)
// =============================================================

/// Dequantise one non-intra block per **ISO/IEC 11172-2:1993
/// §2.4.4.2** (page 35).
///
/// Differences from the intra path:
/// * The inner numerator is `(2 * dct_zz[i] + Sign(dct_zz[i])) *
///   quantizer_scale * non_intra_quant[m][n]`; the `+ Sign(...)`
///   term is the dead-zone restoration that compensates for the
///   non-intra encoder's signed truncation. For `dct_zz[i] == 0`
///   the term is `0` and the post-saturation zeroing pass below
///   makes the contribution `0` regardless.
/// * The DC element is *not* a separate predictor update — there
///   is no `dct_dc_*_past` chain for non-intra blocks. `dct_zz[0]`
///   goes through the same per-coefficient arithmetic as every
///   other element.
/// * A final zeroing pass: *"if ( `dct_zz[i]` == 0 ) `dct_recon[m][n]`
///   = 0 ;"* — this forces a zero coefficient through to zero even
///   if the `+ Sign(0) = 0` arithmetic and the mismatch-prevention
///   rule produced a non-zero `dct_recon[m][n]`. The spec lists
///   this *after* the saturation; it is therefore the last write.
///
/// `dct_recon[m][n] = 0` for all `m, n` for skipped macroblocks
/// and when `pattern[i] == 0` — both of those are caller
/// responsibilities; this routine only runs when the caller has
/// already determined the block is present.
pub fn dequantize_non_intra_block(
    dct_zz: &[i32; 64],
    quantizer_scale: u8,
    non_intra_quant: &[[u8; 8]; 8],
) -> Result<[[i32; 8]; 8]> {
    if quantizer_scale == 0 {
        return Err(Error::InvalidBitstream(
            "dequantize_non_intra_block: quantizer_scale = 0 is forbidden (§2.4.3.6)",
        ));
    }
    if quantizer_scale > 31 {
        return Err(Error::InvalidBitstream(
            "dequantize_non_intra_block: quantizer_scale > 31 is impossible (§2.4.3.6)",
        ));
    }

    let qs = i32::from(quantizer_scale);
    let mut dct_recon = [[0i32; 8]; 8];
    for (m, row) in dct_recon.iter_mut().enumerate() {
        for (n, cell) in row.iter_mut().enumerate() {
            let i = SCAN[m][n] as usize;
            let q = i32::from(non_intra_quant[m][n]);
            if q == 0 {
                return Err(Error::InvalidBitstream(
                    "dequantize_non_intra_block: non_intra_quant entry = 0 is forbidden (§2.4.3.2)",
                ));
            }
            let z = dct_zz[i];
            let raw = ((2 * z + sign(z)) * qs * q) / 16;
            let mismatch_fixed = apply_mismatch_prevention(raw);
            let saturated = saturate_dct_recon(mismatch_fixed);
            // §2.4.4.2 final zeroing pass.
            *cell = if z == 0 { 0 } else { saturated };
        }
    }

    Ok(dct_recon)
}


