//! MPEG-2 §6.2.5 / §6.2.6 macroblock-level block-stream driver per
//! **ISO/IEC 13818-2 (ITU-T H.262)** — the wrapper that walks a
//! macroblock's `pattern_code[12]` array and dispatches the §6.2.6
//! `block(i)` driver
//! ([`crate::mpeg2_block_decoder::decode_block`]) once per coded
//! slot, returning a `Vec` of decoded blocks paired with their
//! §6.1.1.8 block-index position.
//!
//! ## What §6.2.5 / §6.2.6 specifies (driver shape)
//!
//! Page 53 of ISO/IEC 13818-2:1995 gives the macroblock-level loop:
//!
//! ```text
//! macroblock() {
//!     ...
//!     coded_block_pattern()   // derives pattern_code[12]
//!     for (i = 0; i < block_count; i++) {
//!         block(i)             // §6.2.6 — gated by pattern_code[i]
//!     }
//! }
//! ```
//!
//! Per **§6.1.1.8** the `block_count` per macroblock depends on the
//! [`crate::sequence_extension::ChromaFormat`] of the active
//! sequence:
//!
//! * **4:2:0** — 6 blocks. Figure 6-10 numbers them
//!   Y0=0, Y1=1, Y2=2, Y3=3, Cb=4, Cr=5.
//! * **4:2:2** — 8 blocks. Figure 6-11 numbers them
//!   Y0=0, Y1=1, Y2=2, Y3=3, Cb0=4, Cb1=5, Cr0=6, Cr1=7.
//! * **4:4:4** — 12 blocks. Figure 6-12 numbers them
//!   Y0=0, Y1=1, Y2=2, Y3=3, Cb0=4, Cb1=5, Cb2=6, Cb3=7,
//!   Cr0=8, Cr1=9, Cr2=10, Cr3=11.
//!
//! The figure-driven `i → component` mapping is exactly the one
//! [`block_component`] encodes; the same mapping bounds the choice
//! of Table B-12 vs Table B-13 in §7.2.1 (luma vs chroma) and the
//! §7.4.2.1 / Table 7-5 weighting-matrix selection (luma vs chroma
//! weighting matrix for 4:2:2 / 4:4:4).
//!
//! ## What this driver does NOT do
//!
//! * It does **not** parse the macroblock header bits
//!   (`macroblock_address_increment`, `macroblock_type`,
//!   `quantiser_scale_code`, motion vectors,
//!   `coded_block_pattern()`). Those already live in their own
//!   modules; this driver consumes the parsed `pattern_code[12]`
//!   bitmap and the per-macroblock flags.
//! * It does **not** run the §7.6.4 forming-predictions step or the
//!   §7.6.7 / §7.6.8 prediction-combine / add-and-saturate steps.
//!   The result of *this* driver is the post-IDCT `f[y][x]` plane
//!   per coded slot (the entry point for §7.6.8 add-and-saturate).
//!   Stitching the per-block `f[y][x]` into a full prediction +
//!   reconstruct pipeline is the next layer up — see
//!   [`crate::macroblock_pipeline`].
//! * It does **not** model `dct_type` (frame vs field DCT). The
//!   inverse-scan / inverse-quant / IDCT pipeline operates on an
//!   8×8 block in the same way for either DCT type; `dct_type` only
//!   affects how the sample plane is laid out in the macroblock,
//!   which is a higher-layer concern.
//! * It does **not** decode MPEG-1 streams. The MPEG-1 macroblock /
//!   block syntax uses different VLC tables and predictor reset
//!   semantics and is the subject of a separate driver.
//!
//! Spec citations refer to **ISO/IEC 13818-2:1995** (Recommendation
//! ITU-T H.262 (1995 E)) §6.1.1.8 (block ordering), §6.2.5 /
//! §6.2.6 (`macroblock()` / `block(i)` syntax), §6.3.17.4
//! (`pattern_code[12]` derivation), §7.2.1 / §7.2.2 / §7.3 / §7.4
//! / §A (the per-block reconstruction chain composed by
//! [`crate::mpeg2_block_decoder::decode_block`]).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::coded_block_pattern::CodedBlockPattern;
use crate::macroblock_type::MacroblockType;
use crate::mpeg2_block_dc::{ColourComponent, DcPredictors};
use crate::mpeg2_block_decoder::{
    BlockContext, DecodedBlock as InnerDecodedBlock, decode_block as decode_block_inner,
};
use crate::mpeg2_dequantize::{
    BlockCoding, Component as DequantComponent, DEFAULT_INTRA_WEIGHT, DEFAULT_NON_INTRA_WEIGHT,
    select_weighting_matrix_index,
};
use crate::sequence_extension::ChromaFormat;
use crate::{Error, Result};

/// Per-macroblock block count per **§6.1.1.8** (Figures 6-10 /
/// 6-11 / 6-12).
///
/// * `Yuv420` → 6 blocks.
/// * `Yuv422` → 8 blocks.
/// * `Yuv444` → 12 blocks.
///
/// Matches [`crate::macroblock_pipeline::blocks_per_macroblock`]
/// — repeated here so this driver is self-contained for audit and
/// callers depending on this module don't have to import the
/// §7.6 macroblock-pipeline module too.
pub const fn block_count(chroma: ChromaFormat) -> usize {
    match chroma {
        ChromaFormat::Yuv420 => 6,
        ChromaFormat::Yuv422 => 8,
        ChromaFormat::Yuv444 => 12,
    }
}

/// Map a §6.1.1.8 block index to its colour component per
/// Figure 6-10 / Figure 6-11 / Figure 6-12.
///
/// * `i ∈ 0..=3` → [`ColourComponent::Y`] for every chroma format.
/// * `i ∈ 4..block_count(chroma)` → Cb or Cr per the figures. The
///   chroma block indices **interleave** the two components — even
///   index = Cb, odd index = Cr:
///   * **4:2:0** (Figure 6-10) — index 4 = Cb, index 5 = Cr.
///   * **4:2:2** (Figure 6-11) — indices 4, 6 = Cb; indices 5, 7 = Cr.
///   * **4:4:4** (Figure 6-12) — indices 4, 6, 8, 10 = Cb;
///     indices 5, 7, 9, 11 = Cr.
///
/// Returns `None` for `i >= block_count(chroma)` (the trailing
/// `pattern_code[]` slots that don't exist in the current chroma
/// format).
pub fn block_component(i: usize, chroma: ChromaFormat) -> Option<ColourComponent> {
    if i >= block_count(chroma) {
        return None;
    }
    if i < 4 {
        return Some(ColourComponent::Y);
    }
    // Figures 6-10 / 6-11 / 6-12: the chroma block numbering
    // alternates Cb (even index) / Cr (odd index) in every chroma
    // format.
    if i.is_multiple_of(2) {
        Some(ColourComponent::Cb)
    } else {
        Some(ColourComponent::Cr)
    }
}

/// Macroblock-level constants this driver consumes once per
/// macroblock — the §6.2.5 / §6.3.17 parsed fields plus the
/// picture-coding-extension flags from §6.2.3.1.
///
/// Per-block fields (`component`, `macroblock_intra`, `weight`)
/// are derived per slot inside the driver from the parsed
/// [`MacroblockType`], the [`ChromaFormat`], and Table 7-5 via
/// [`select_weighting_matrix_index`].
///
/// `weight_matrices` carries the four §6.3.7 / §6.3.11.1
/// weighting matrices (`w ∈ {0, 1, 2, 3}` per Table 7-5). For
/// 4:2:0 only `w ∈ {0, 1}` are consulted (chroma shares the luma
/// matrix); for 4:2:2 / 4:4:4 all four are consulted. The default
/// matrices from §6.3.7 are exposed by
/// [`Self::with_default_weight_matrices`].
#[derive(Debug, Clone, Copy)]
pub struct MacroblockBlockContext<'w> {
    /// `intra_vlc_format` from `picture_coding_extension()` §6.2.3.1.
    /// Drives §7.2.2.1 Table 7-3 (B-14 vs B-15).
    pub intra_vlc_format: bool,
    /// `alternate_scan` from `picture_coding_extension()` §6.2.3.1.
    /// Drives §7.3 Figure 7-2 vs Figure 7-3.
    pub alternate_scan: bool,
    /// `intra_dc_precision` from `picture_coding_extension()`
    /// §6.2.3.1. Table 6-13 value, `0..=3`. Drives Table 7-2 (DC
    /// predictor reset) and Table 7-4 (`intra_dc_mult`).
    pub intra_dc_precision: u8,
    /// `quantiser_scale_value` — the resolved §7.4.2.2 Table 7-6
    /// value (post-lookup against `quantiser_scale_code` +
    /// `q_scale_type`). Must be in `1..=112`.
    pub quantiser_scale_value: u8,
    /// `chroma_format` from `sequence_extension()` §6.2.2.3. Bounds
    /// the block walk and drives Table 7-5 indexing.
    pub chroma_format: ChromaFormat,
    /// Four 8×8 weighting matrices, indexed by Table 7-5 `w`:
    /// `[0]` = intra luma, `[1]` = non-intra luma, `[2]` = intra
    /// chroma, `[3]` = non-intra chroma. The §6.3.7 defaults are
    /// the right thing for `Self::with_default_weight_matrices`.
    pub weight_matrices: &'w [[[u8; 8]; 8]; 4],
}

/// The default §6.3.7 weighting-matrix table (`w ∈ {0, 1, 2, 3}`)
/// in the order Table 7-5 indexes them: intra luma, non-intra luma,
/// intra chroma, non-intra chroma. All four chroma cells share the
/// same default matrix as their luma counterpart; encoders may
/// download the chroma matrices independently per §6.2.2.4 /
/// §6.3.11.1.
pub const DEFAULT_WEIGHT_MATRICES: [[[u8; 8]; 8]; 4] = [
    DEFAULT_INTRA_WEIGHT,
    DEFAULT_NON_INTRA_WEIGHT,
    DEFAULT_INTRA_WEIGHT,
    DEFAULT_NON_INTRA_WEIGHT,
];

impl<'w> MacroblockBlockContext<'w> {
    /// Construct a [`MacroblockBlockContext`] with the §6.3.7
    /// default weighting matrices. The static
    /// [`DEFAULT_WEIGHT_MATRICES`] table is referenced so the
    /// returned value's lifetime is `'static`.
    pub fn with_default_weight_matrices(
        intra_vlc_format: bool,
        alternate_scan: bool,
        intra_dc_precision: u8,
        quantiser_scale_value: u8,
        chroma_format: ChromaFormat,
    ) -> MacroblockBlockContext<'static> {
        MacroblockBlockContext {
            intra_vlc_format,
            alternate_scan,
            intra_dc_precision,
            quantiser_scale_value,
            chroma_format,
            weight_matrices: &DEFAULT_WEIGHT_MATRICES,
        }
    }
}

/// One decoded block plus its §6.1.1.8 position.
///
/// `block_index` is `0..=block_count(chroma_format) - 1` and maps
/// per [`block_component`] to a colour component (Y / Cb / Cr).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedBlock {
    /// Position of this block per Figures 6-10 / 6-11 / 6-12.
    pub block_index: u8,
    /// Colour component per [`block_component`].
    pub component: ColourComponent,
    /// Inner driver output: `QFS[]`, `QF[v][u]`, `F[v][u]`,
    /// `f[y][x]`, plus the post-EOB bit cursor.
    pub decoded: InnerDecodedBlock,
}

/// Drive the §6.2.5 / §6.2.6 macroblock-block loop from a
/// `BitReader` cursor positioned at the first block's syntax start.
///
/// The driver:
///
/// 1. Computes `pattern_code[12]` from `cbp.pattern_code(intra,
///    macroblock_pattern)`.
/// 2. Walks `i ∈ 0..block_count(chroma_format)`.
/// 3. For each `i` where `pattern_code[i] == true`:
///    * Derives the colour component `cc` per
///      [`block_component`] (Figures 6-10 / 6-11 / 6-12).
///    * Selects the §7.4.2.1 weighting matrix index `w` per
///      Table 7-5 via [`select_weighting_matrix_index`].
///    * Calls [`crate::mpeg2_block_decoder::decode_block`] to
///      consume one §6.2.6 `block(i)` from the bitstream cursor.
///    * Pushes a [`DecodedBlock`] with the block_index, component,
///      and the inner driver output.
///
/// Uncoded slots (`pattern_code[i] == false`) are not consumed
/// from the bitstream — their §6.2.6 body is empty per the
/// `if (pattern_code[i])` gate.
///
/// Per §7.2.1 (page 71) the DC predictors are reset:
///
/// * Before the first macroblock of a slice — the caller of this
///   driver handles that (this is a per-macroblock driver, so it
///   never crosses a slice boundary on its own).
/// * On every non-intra macroblock (i.e. when `mt.macroblock_intra
///   == false`) — the driver does this here, before walking any
///   blocks.
/// * On every skipped macroblock — also handled by the slice-layer
///   driver, not here (skipped MBs have no `macroblock()` syntax
///   to walk and thus never reach this entry point).
///
/// # Errors
///
/// * Propagates every [`Error::ShortHeader`] / [`Error::InvalidBitstream`]
///   raised by [`crate::mpeg2_block_decoder::decode_block`] on the
///   first failing coded block — no further blocks are walked.
/// * [`Error::InvalidBitstream`] if the caller passed
///   `dc_predictors.intra_dc_precision != intra_dc_precision`
///   (the inner driver validates this too, but failing fast at
///   the macroblock-block driver makes the call site obvious).
/// * [`Error::InvalidBitstream`] if `intra_dc_precision > 3` or
///   `quantiser_scale_value == 0` (Table 6-13 / Table 7-6
///   forbidden values).
pub fn decode_macroblock_blocks(
    br: &mut BitReader<'_>,
    ctx: &MacroblockBlockContext<'_>,
    dc_predictors: &mut DcPredictors,
    mt: &MacroblockType,
    cbp: &CodedBlockPattern,
) -> Result<Vec<DecodedBlock>> {
    // §7.2.1: validate macroblock-level constants up-front. The
    // inner driver re-validates these per block but failing fast
    // here points the diagnostic at the macroblock-block driver
    // call site (not the deeper §6.2.6 stack frame).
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
            "DcPredictors.intra_dc_precision must match MacroblockBlockContext.intra_dc_precision (§7.2.1)",
        ));
    }

    // §7.2.1: reset the DC predictors on every non-intra
    // macroblock. The slice-layer caller is responsible for the
    // "start of slice" and "skipped macroblock" resets — those
    // are events that happen outside the `macroblock()` syntax.
    if !mt.macroblock_intra {
        dc_predictors.reset();
    }

    let pattern_code = cbp.pattern_code(mt.macroblock_intra, mt.macroblock_pattern);
    let blocks = block_count(ctx.chroma_format);

    // Build the per-block context once; only the per-block
    // `(component, macroblock_intra, weight)` triplet changes
    // across the loop.
    let inner_ctx = BlockContext {
        intra_vlc_format: ctx.intra_vlc_format,
        alternate_scan: ctx.alternate_scan,
        intra_dc_precision: ctx.intra_dc_precision,
        quantiser_scale_value: ctx.quantiser_scale_value,
    };

    let coding = if mt.macroblock_intra {
        BlockCoding::Intra
    } else {
        BlockCoding::NonIntra
    };

    let mut out: Vec<DecodedBlock> = Vec::new();
    for (i, &coded) in pattern_code.iter().enumerate().take(blocks) {
        if !coded {
            continue;
        }
        // §6.1.1.8: block_index → colour component. block_count
        // guards the slice so block_component cannot fail here,
        // but unwrap is documented as defensive.
        let component = block_component(i, ctx.chroma_format).ok_or(Error::InvalidBitstream(
            "block_component: block_index out of range for chroma_format (§6.1.1.8)",
        ))?;
        // §7.4.2.1 Table 7-5: select the weighting matrix `w` from
        // (coding, component, chroma_format).
        let dequant_component = match component {
            ColourComponent::Y => DequantComponent::Luminance,
            ColourComponent::Cb | ColourComponent::Cr => DequantComponent::Chrominance,
        };
        let w = select_weighting_matrix_index(coding, dequant_component, ctx.chroma_format);
        let weight = &ctx.weight_matrices[w as usize];

        let decoded = decode_block_inner(
            br,
            &inner_ctx,
            dc_predictors,
            component,
            mt.macroblock_intra,
            weight,
        )?;
        out.push(DecodedBlock {
            block_index: i as u8,
            component,
            decoded,
        });
    }
    Ok(out)
}


