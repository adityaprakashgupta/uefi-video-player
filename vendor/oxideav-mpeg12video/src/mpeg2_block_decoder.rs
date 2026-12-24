//! MPEG-2 §6.2.6 `block(i)` driver per **ISO/IEC 13818-2 (ITU-T
//! H.262) §6.2.6** — the per-block syntax that chains the
//! already-landed §7.2.1 DC prelude (intra blocks only), §7.2.2
//! residual VLC walker, §7.3 inverse scan, §7.4 inverse
//! quantisation, and §A 8×8 IDCT into a single
//! "bitstream → `f[y][x]` plane ready for §7.6.8 add-and-saturate"
//! entry point.
//!
//! ## What §6.2.6 specifies
//!
//! Page 53 of ISO/IEC 13818-2:1995 gives the wire-level grammar:
//!
//! ```text
//! block(i) {
//!     if (pattern_code[i]) {
//!         if (macroblock_intra) {
//!             if (cc == 0)            // Y component
//!                 dct_dc_size_luminance    // Table B-12
//!                 if (dct_dc_size_luminance != 0)
//!                     dc_dct_differential  // dct_dc_size bits
//!             else                    // Cb / Cr
//!                 dct_dc_size_chrominance  // Table B-13
//!                 if (dct_dc_size_chrominance != 0)
//!                     dc_dct_differential  // dct_dc_size bits
//!         } else {
//!             dct_coeff_first          // Tables B-14 / B-15 (FIRST)
//!         }
//!         while (nextbits() != End-of-block) {
//!             dct_coeff_next           // Tables B-14 / B-15 (NEXT)
//!         }
//!         end_of_block                 // Table-dependent EOB code
//!     }
//! }
//! ```
//!
//! The §6.2.6 driver this module exposes does five back-to-back
//! steps, each delegating to its already-landed sibling:
//!
//! 1. **§7.2.1 DC prelude** (intra blocks only) — via
//!    [`crate::mpeg2_block_dc::decode_dc_block`].
//! 2. **§7.2.2 residual walker** — repeated calls to
//!    [`crate::mpeg2_dct_coeff::DctCoeffStep::parse`] until
//!    `end_of_block`, with the §7.2.2.2 NOTE 2 / NOTE 3 FIRST /
//!    NEXT alternation: for an intra block the first call after
//!    the §7.2.1 DC is `Position::Next` (because the DC already
//!    consumed the §7.2.2 "first" slot at zig-zag index 0); for a
//!    non-intra block the very first call is `Position::First`.
//! 3. **§7.3 inverse scan** — runs the §7.3
//!    `for (v) for (u) QF[v][u] = QFS[scan[alternate_scan][v][u]]`
//!    loop via [`crate::mpeg2_inverse_scan::apply_inverse_scan`]
//!    after the walker fills `QFS[0..64]`.
//! 4. **§7.4 inverse quantisation** — via
//!    [`crate::mpeg2_dequantize::inverse_quantise_block`].
//! 5. **§A 8×8 IDCT** — via [`crate::idct::idct_8x8_from_i32`],
//!    producing the 9-bit signed pel plane `[-256, +255]` ready
//!    to be combined with the §7.6.4 prediction by §7.6.8
//!    add-and-saturate.
//!
//! Each step's spec citation is named at the call site so an audit
//! trail walks straight from the wire to the §6.2.6 step number
//! and from there to the relevant sub-section.
//!
//! ## What this driver does NOT do
//!
//! * It does **not** wrap the §7.6 macroblock pipeline (which
//!   already exists at [`crate::macroblock_pipeline`]). This is the
//!   block-level entry point; the macroblock-level driver dispatches
//!   to it once per coded block according to `pattern_code[12]`.
//! * It does **not** perform the §7.4.4 MPEG-2 mismatch control as
//!   a separate step — that's already inside
//!   [`crate::mpeg2_dequantize::inverse_quantise_block`].
//! * It does **not** handle MPEG-1 streams. The MPEG-1 §2.4.2 / §2.4.3
//!   syntax uses different VLC tables (B.5a..f vs B-12 / B-13 /
//!   B-14 / B-15 / B-16) and is the subject of a separate driver.
//! * It does **not** advance any caller-held position state besides
//!   the [`crate::core_shim::bits::BitReader`] cursor and the DC
//!   predictor.
//!
//! Spec citations refer to **ISO/IEC 13818-2:1995** (Recommendation
//! ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::idct::idct_8x8_from_i32;
use crate::mpeg2_block_dc::{ColourComponent, DcPredictors, decode_dc_block};
use crate::mpeg2_dct_coeff::{
    CoefficientPosition, DctCoeff, DctCoeffStep, MAX_RUN, TableSelection,
};
use crate::mpeg2_dequantize::{BlockCoding, Component as DequantComponent, inverse_quantise_block};
use crate::mpeg2_inverse_scan::apply_inverse_scan;
use crate::{Error, Result};

/// Bit position of `QFS[0]` (the DC slot) — the start of the
/// 64-entry coefficient array filled by the §7.3 inverse scan.
const QFS_DC_INDEX: usize = 0;

/// Total number of coefficients in an 8×8 block (`QFS[0..64]`).
const QFS_LEN: usize = 64;

/// Inputs that don't change across all blocks of a macroblock —
/// the picture-coding-extension flags plus the per-macroblock
/// quantiser scale and the per-block weighting matrix.
///
/// Groups together the parameters that are constant across a
/// macroblock's up-to-12 blocks: `intra_vlc_format`,
/// `alternate_scan`, `q_scale_type`, `quantiser_scale_code`, and
/// `intra_dc_precision`. Per-block fields
/// (`macroblock_intra`, `component`, `weight`) move with the
/// block.
#[derive(Debug, Clone, Copy)]
pub struct BlockContext {
    /// `intra_vlc_format` from `picture_coding_extension()`.
    /// Selects Table B-14 vs Table B-15 for intra blocks per
    /// §7.2.2.1 Table 7-3.
    pub intra_vlc_format: bool,
    /// `alternate_scan` from `picture_coding_extension()`. Selects
    /// Figure 7-2 vs Figure 7-3 in §7.3.
    pub alternate_scan: bool,
    /// `intra_dc_precision` from `picture_coding_extension()`.
    /// Drives Table 7-2 (DC predictor reset value) and
    /// `intra_dc_mult` (Table 7-4). Must be in `0..=3`.
    pub intra_dc_precision: u8,
    /// `quantiser_scale_value` resolved from
    /// `quantiser_scale_code` + `q_scale_type` per §7.4.2.2 (Table
    /// 7-6). Must be in `1..=112` (it is the resolved value, not
    /// the code).
    pub quantiser_scale_value: u8,
}

/// `intra_dc_mult` per Table 7-4 — `8 >> intra_dc_precision`. Local
/// helper that returns the value for the block at hand; intentionally
/// duplicates the spec arithmetic so this module is self-contained
/// for audit. The [`crate::mpeg2_dequantize::intra_dc_mult`] entry
/// point provides the validated form used at the public API surface.
fn intra_dc_mult_local(intra_dc_precision: u8) -> Result<i32> {
    match intra_dc_precision {
        0 => Ok(8),
        1 => Ok(4),
        2 => Ok(2),
        3 => Ok(1),
        _ => Err(Error::InvalidBitstream(
            "intra_dc_precision: only 0..=3 are defined (Table 6-13)",
        )),
    }
}

/// Decoded output of one §6.2.6 `block(i)` call.
///
/// Carries the post-IDCT pel plane `f[y][x]` (the entry point for
/// §7.6.8 add-and-saturate) plus the four intermediate planes a
/// caller might want for tracing/verification:
///
/// * [`Self::qfs`] — the `QFS[0..64]` array right after the §7.2.2
///   walker.
/// * [`Self::qf`] — the `QF[v][u]` matrix after the §7.3 inverse
///   scan.
/// * [`Self::f_quant`] — the `F[v][u]` matrix after the §7.4
///   inverse-quantisation pipeline (saturation + §7.4.4 mismatch
///   control included).
/// * [`Self::f_pel`] — the `f[y][x]` IDCT output in the §7.5
///   9-bit signed pel range `[-256, +255]`.
/// * [`Self::end_of_block_bit_position`] — bit cursor after the
///   EOB codeword was consumed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedBlock {
    /// The §7.2.2 walker output, in zig-zag order.
    pub qfs: [i32; QFS_LEN],
    /// The §7.3 inverse-scan output `QF[v][u]`.
    pub qf: [[i32; 8]; 8],
    /// The §7.4 inverse-quantisation output `F[v][u]`.
    pub f_quant: [[i32; 8]; 8],
    /// The §A IDCT output `f[y][x]`.
    pub f_pel: [[i16; 8]; 8],
    /// Bit position after `end_of_block` was consumed.
    pub end_of_block_bit_position: u64,
}

/// Decode one §6.2.6 `block(i)` from the bitstream cursor `br` into
/// a fully reconstructed `f[y][x]` plane.
///
/// `ctx` carries the constant macroblock-level parameters
/// ([`BlockContext`]); `dc_predictors` is the per-component DC
/// predictor state ([`DcPredictors`]); `component` is the colour
/// component (`Y` / `Cb` / `Cr`) per Table 7-1; `macroblock_intra`
/// is the §6.3.17.1 flag; `weight` is the 8×8 weighting matrix
/// `W[w][v][u]` selected by §7.4.2.1
/// ([`crate::mpeg2_dequantize::select_weighting_matrix_index`] is
/// the canonical resolver).
///
/// On success the cursor has been advanced past the
/// `end_of_block` codeword and `dc_predictors` is updated (intra
/// path only).
///
/// # Errors
///
/// Propagates the underlying VLC walker errors:
///
/// * [`Error::ShortHeader`] — the bitstream ended before the
///   driver had read every demanded bit.
/// * [`Error::InvalidBitstream`] — any §7.2.1 / §7.2.2 / §7.2.2.3
///   spec constraint was violated (wrong DC range, forbidden
///   escape level, FIRST/NEXT mismatch, run + position exceeded
///   63, etc.).
#[allow(clippy::too_many_arguments)]
pub fn decode_block(
    br: &mut BitReader<'_>,
    ctx: &BlockContext,
    dc_predictors: &mut DcPredictors,
    component: ColourComponent,
    macroblock_intra: bool,
    weight: &[[u8; 8]; 8],
) -> Result<DecodedBlock> {
    // ----- Step 0: validate the macroblock-level constants. ---------
    if ctx.intra_dc_precision > 3 {
        return Err(Error::InvalidBitstream(
            "intra_dc_precision: only 0..=3 are defined (Table 6-13)",
        ));
    }
    if ctx.quantiser_scale_value == 0 {
        return Err(Error::InvalidBitstream(
            "quantiser_scale_value: 0 is forbidden (Table 7-6 entry)",
        ));
    }
    if dc_predictors.intra_dc_precision != ctx.intra_dc_precision {
        return Err(Error::InvalidBitstream(
            "DcPredictors.intra_dc_precision must match BlockContext.intra_dc_precision (§7.2.1)",
        ));
    }

    // ----- Step 1: §7.2.1 DC prelude (intra blocks only). -----------
    //
    // For an intra block the DC coefficient `QFS[0]` is signalled
    // by `dct_dc_size_*` (Table B-12 / B-13) + an optional
    // `dc_dct_differential` field, added to the per-component
    // DC predictor `dc_dct_pred[cc]`.
    //
    // For a non-intra block there is no DC prelude — the §7.2.2
    // walker starts from `dct_coeff_first` at `QFS[0]`.
    let mut qfs = [0i32; QFS_LEN];
    let mut walker_index: usize;
    let mut walker_position: CoefficientPosition;

    if macroblock_intra {
        let dc = decode_dc_block(br, dc_predictors, component)?;
        qfs[QFS_DC_INDEX] = dc.qfs_zero;
        // The §7.2.2 walker advances past `QFS[0]`; the next
        // coefficient lives at zig-zag index 1 and (per §7.2.2.2)
        // is read with `Position::Next`.
        walker_index = 1;
        walker_position = CoefficientPosition::Next;
    } else {
        walker_index = 0;
        walker_position = CoefficientPosition::First;
    }

    // ----- Step 2: §7.2.2 residual walker. --------------------------
    //
    // Each iteration consumes one `dct_coeff_*` codeword, places
    // the resulting (run, signed_level) pair into `QFS[]`, and
    // advances `walker_index`. The loop terminates on
    // `end_of_block`.
    let table = TableSelection::from_context(ctx.intra_vlc_format, macroblock_intra);
    let end_of_block_bit_position: u64 = loop {
        let step = DctCoeffStep::parse(br, table, walker_position)?;
        match step.symbol {
            DctCoeff::RunLevel {
                run, signed_level, ..
            } => {
                // §7.2.2.4 cursor update: skip `run` zeros, then
                // place the next non-zero coefficient. The §7.2.2.3
                // wire range bounds `run` to `0..=63` already, but
                // a wire-legal `(run, position)` pair can still
                // overflow `QFS[0..64]` if the encoder mis-coded the
                // block; we reject that as a §7.2.2 spec violation
                // (catches the spec's "the position of the
                // coefficient ... shall not exceed 63" constraint).
                debug_assert!(run <= MAX_RUN);
                let target_index =
                    walker_index
                        .checked_add(run as usize)
                        .ok_or(Error::InvalidBitstream(
                            "§7.2.2: run + walker position overflowed usize",
                        ))?;
                if target_index >= QFS_LEN {
                    return Err(Error::InvalidBitstream(
                        "§7.2.2: walker position + run exceeded 63",
                    ));
                }
                qfs[target_index] = i32::from(signed_level);
                walker_index = target_index + 1;
                walker_position = CoefficientPosition::Next;
            }
            DctCoeff::EndOfBlock => {
                break step.bit_position_after;
            }
        }
        if walker_index > QFS_LEN {
            // Defensive: this branch is unreachable because the
            // `target_index >= QFS_LEN` check above catches the
            // exact-boundary case (target_index == 63 leaves
            // walker_index == 64, which is allowed only because
            // the very next iteration must be EOB; if it isn't,
            // the next `RunLevel` arrival will hit the overflow
            // check on its own `target_index >= QFS_LEN`).
            return Err(Error::InvalidBitstream(
                "§7.2.2: walker advanced past zig-zag index 63 without end_of_block",
            ));
        }
    };

    // ----- Step 3: §7.3 inverse scan. -------------------------------
    //
    // `apply_inverse_scan` takes the 64-entry `QFS[]` and places
    // each entry at its `(v, u)` cell per Figure 7-2 (zig-zag) or
    // Figure 7-3 (alternate), keyed off `alternate_scan`.
    // `apply_inverse_scan` is written for `i16`, so we narrow
    // each entry here. The §7.2.2 walker bounds signed_level into
    // the i16 range and the §7.2.1 DC reconstruction is bounded
    // by `qfs_zero_max(3) == 2047`, both of which fit in i16.
    let mut qfs_narrow = [0i16; QFS_LEN];
    for (dst, &src) in qfs_narrow.iter_mut().zip(qfs.iter()) {
        // Saturating-cast is a defensive no-op here; both inputs
        // are already in-range and the cast is identity. The
        // alternative (`as i16` with overflow on out-of-range
        // values) would silently wrap on the QFS[0] = 2048 corner
        // case (which is itself rejected upstream by §7.2.1's
        // qfs_zero_max check) — saturate keeps the invariant
        // explicit at the type level.
        *dst = src.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    }
    let qf_narrow = apply_inverse_scan(&qfs_narrow, ctx.alternate_scan);
    let mut qf = [[0i32; 8]; 8];
    for v in 0..8 {
        for u in 0..8 {
            qf[v][u] = i32::from(qf_narrow[v][u]);
        }
    }

    // ----- Step 4: §7.4 inverse quantisation. -----------------------
    //
    // The dequantiser folds §7.4.2.3 reconstruction, §7.4.3
    // saturation to `[-2048, 2047]`, and §7.4.4 sum-parity
    // mismatch control on `F[7][7]` into one call.
    let coding = if macroblock_intra {
        BlockCoding::Intra
    } else {
        BlockCoding::NonIntra
    };
    // §7.4.1 intra DC multiplier: only consulted for intra blocks
    // but always available since it's a 0..=3 → 8/4/2/1 lookup.
    let intra_dc_mult_value = intra_dc_mult_local(ctx.intra_dc_precision)?;
    let _ = DequantComponent::Luminance; // documentation-only — caller selected `weight` for us
    let f_quant = inverse_quantise_block(
        &qf,
        coding,
        weight,
        ctx.quantiser_scale_value,
        intra_dc_mult_value,
    );

    // ----- Step 5: §A 8×8 IDCT. -------------------------------------
    //
    // The IDCT consumes `F[v][u]` in `[-2048, +2047]` and returns
    // `f[y][x]` saturated to the 9-bit signed pel range
    // `[-256, +255]` per §7.5.
    let f_pel = idct_8x8_from_i32(&f_quant);

    Ok(DecodedBlock {
        qfs,
        qf,
        f_quant,
        f_pel,
        end_of_block_bit_position,
    })
}


