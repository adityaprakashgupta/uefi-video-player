//! §6.2.7 `block(i)` macroblock-level texture assembly for I- and
//! inter-coded macroblocks.
//!
//! Rounds 9..14 built every stage of the §7.4.x intra texture pipeline
//! as standalone functions: §7.4.1.1 intra-DC decode, §7.4.1.2 AC EVENT
//! decode, §7.4.2 inverse scan, §7.4.3 spatial DC/AC predictor, §7.4.4
//! inverse quantisation, and §7.4.5 + Annex A inverse DCT. This module
//! is the per-macroblock driver that wires those stages together: for an
//! intra macroblock it walks the §6.1.3.9 / Figure 6-8 block ordering
//! (4 luminance + 2 chrominance blocks in 4:2:0), runs each block's
//! `block(i)` syntax of §6.2.7 through the §7.4.x chain, and assembles
//! the reconstructed 16×16 luminance + 8×8 Cb / 8×8 Cr macroblock.
//!
//! Round 21 (this round) adds the **inter** half of the §6.2.7 driver:
//! [`decode_inter_block`] runs the `if (pattern_code[i]) while (!last)
//! DCT coefficient` branch of the §6.2.7 syntax table — the entire
//! intra-DC prologue is gated out for inter `derived_mb_type` values, so
//! an inter block carries no DC coefficient at all (§6.2.7 line "if
//! (!data_partitioned && (derived_mb_type == 3 || derived_mb_type == 4))
//! { intra-DC … }"), no spatial predictor add (§7.4.3 is intra-only),
//! and always uses [`crate::scan::ScanType::Zigzag`] (§7.4.2 "Non-intra
//! blocks → zigzag"). The IDCT output `f[y][x]` is the §7.3 step-2
//! *residual* — it is NOT clipped to `[0, 2^bpp − 1]` because the §7.3
//! step-3 display clip happens after `d[y][x] = p[y][x] + f[y][x]`. The
//! per-block residual stays in `[−2^bpp, 2^bpp − 1]` from §7.4.5.
//! [`decode_inter_macroblock`] assembles a [`InterMacroblock`] of 16×16
//! luma + 8×8 Cb / 8×8 Cr signed-residual planes for any
//! `derived_mb_type ∈ {Inter, InterQ, Inter4V}` macroblock. The
//! caller's motion-compensation stage adds the prediction and applies
//! the §7.3 step-3 display clip.
//!
//! ## §6.2.7 `block(i)` syntax (intra branch)
//!
//! For an intra macroblock (`derived_mb_type == 3 || == 4`) with
//! `data_partitioned == 0` and `short_video_header == 0`, each block's
//! texture is:
//!
//! ```text
//! block(i) {
//!     last = 0
//!     if (use_intra_dc_vlc == 1) {
//!         if (i < 4) dct_dc_size_luminance + dct_dc_differential + marker
//!         else       dct_dc_size_chrominance + dct_dc_differential + marker
//!     }
//!     if (pattern_code[i])
//!         while (!last) DCT coefficient
//! }
//! ```
//!
//! The differential intra-DC ([`crate::texture::decode_intra_dc`]) is
//! always present for blocks of an intra macroblock when
//! `use_intra_dc_vlc == 1`; the §7.4.1.2 AC EVENT loop
//! ([`crate::texture::decode_ac_events`]) runs only when
//! `pattern_code[i] == 1`.
//!
//! ## `pattern_code[i]` (§6.3.7 / §6.2.7)
//!
//! `pattern_code[i]` is the per-block "this block has at least one
//! coded AC coefficient" flag. For the 4:2:0 macroblock it is assembled
//! from the macroblock header's `cbpy` (the four luminance blocks,
//! Table B.8) and `cbpc` (the two chrominance blocks, carried in
//! `mcbpc`, Tables B.6 / B.7), per the §6.3.7 semantics — `cbpy`
//! "represents a pattern of non-transparent luminance blocks with at
//! least one non intra DC transform coefficient", and `cbpc` the
//! chrominance equivalent. The bit-to-block mapping follows
//! Figure 6-8's block order and the existing macroblock-header field
//! conventions:
//!
//! * `cbpy` bit 3 → block 0 (luma top-left), bit 2 → block 1 (top-
//!   right), bit 1 → block 2 (bottom-left), bit 0 → block 3 (bottom-
//!   right).
//! * `cbpc` bit 1 → block 4 (Cb), bit 0 → block 5 (Cr).
//!
//! This is identical to the §6.2.7 pattern-derivation
//! `if (cbp & (1 << (5 - i))) pattern_code[i] = 1` with
//! `cbp = (cbpy << 2) | cbpc` (block 0 at bit 5 down to block 5 at
//! bit 0).
//!
//! ## The §7.4.x chain per block
//!
//! 1. **Read coefficients.** [`crate::texture::decode_intra_dc`] for the
//!    differential DC, then [`crate::texture::decode_ac_events`] for the
//!    AC EVENTs when `pattern_code[i]`.
//! 2. **Expand to `QFS[64]`** ([`crate::scan::events_to_qfs`]) with the
//!    differential DC at scan position 0, then convert to the 2-D
//!    `PQF[v][u]` block via the §7.4.2 inverse scan
//!    ([`crate::scan::inverse_scan`]) under the §7.4.2-selected scan
//!    pattern ([`crate::scan::select_scan_type`]).
//! 3. **Spatial predictor** (§7.4.3): add the §7.4.3.2 DC predictor and
//!    the §7.4.3.3 AC predictors (gated by `ac_pred_flag`) to obtain the
//!    quantised `QF[v][u]`, then §7.4.3.4-saturate to `[-2048, 2047]`.
//! 4. **Inverse quantisation** (§7.4.4): method 1 (`quant_type == 1`,
//!    with the `W[0]` intra matrix) or method 2 (`quant_type == 0`),
//!    yielding the reconstructed `F[v][u]`.
//! 5. **Inverse DCT** (§7.4.5 + Annex A): [`crate::idct::idct_8x8`]
//!    produces the spatial samples `f[y][x]`, saturated to
//!    `[-2^bpp, 2^bpp - 1]`.
//! 6. **Final clip** (§6.3.2 / the §7.6 reconstruction): for an intra
//!    block there is no prediction to add, so the reconstructed sample
//!    is the IDCT output clipped to the display range
//!    `[0, 2^bpp - 1]`.
//!
//! ## Predictor neighbours this round
//!
//! Gathering the §7.4.3 predictor candidates from a concrete block grid
//! (the Figure 7-5 walk over neighbouring macroblocks) is a separate
//! task. This module accepts the predictor neighbourhood as an explicit
//! [`BlockPredictors`] argument — its
//! [`outside`][`BlockPredictors::outside`] constructor is the
//! §7.4.3.1 / §7.4.3.3 "neighbour outside the VOP / video packet" case
//! (default DC of `2^(bpp+2)`, all AC prediction coefficients zero),
//! which is exactly the predictor state for the first intra macroblock
//! of a VOP. A caller that has gathered neighbours threads them in per
//! block.
//!
//! ## Out of scope (this round)
//!
//! * Motion compensation and inter / B-VOP reconstruction.
//! * The Figure 7-5 predictor-candidate gathering over a block grid.
//! * The `short_video_header == 1` fixed-8-bit DC path and the
//!   `data_partitioned == 1` reordering.
//! * Non-rectangular shape (`transparent_block(i)`), 4:2:2 / 4:4:4
//!   chroma formats, and the SA-DCT path.
//!
//! ## Spec references
//!
//! All numbers come from ISO/IEC 14496-2:2004 (3rd edition), read by the
//! agent from
//! `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`:
//!
//! * §6.1.3.9 / Figure 6-8 — 4:2:0 macroblock block ordering
//!   (0,1 / 2,3 luminance; 4 Cb; 5 Cr).
//! * §6.2.6 macroblock() — the `for (i = 0; i < block_count; i++)
//!   block(i)` loop (block_count = 6 for 4:2:0).
//! * §6.2.7 block(i) — the intra-DC branch and the
//!   `if (pattern_code[i]) while (!last) DCT coefficient` loop.
//! * §6.3.7 — `cbpy` / `cbpc` semantics; `pattern_code[i]` is set to 1
//!   when the block has one or more coded AC coefficients.
//! * §6.3.3 — the default intra / non-intra quantisation matrices used
//!   when no matrix was loaded (`quant_type == 1`).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::BitReader;
use crate::inverse_quant::{InverseQuantContext, inverse_quant_method1, inverse_quant_method2};
use crate::macroblock::{DerivedMbType, MacroblockHeader};
use crate::predictor::{
    dc_scaler, default_neighbour_dc, predict_intra_ac_column, predict_intra_ac_row,
    predict_intra_dc, saturate_block, select_dc_direction,
};
use crate::scan::{events_to_qfs, inverse_scan, select_scan_type};
use crate::texture::{
    DcComponent, TcoefTable, TextureParseError, decode_ac_events, decode_intra_dc,
};
use crate::vol::VolHeader;

/// The §6.3.3 default intra-block quantisation matrix `W[0]`, in raster
/// (`[row][col]`) order, transcribed verbatim from the table in
/// §6.3.3. Used when `quant_type == 1` and no `intra_quant_mat` was
/// loaded.
#[rustfmt::skip]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const DEFAULT_INTRA_QUANT_MATRIX: [[u8; 8]; 8] = [
    [ 8, 17, 18, 19, 21, 23, 25, 27],
    [17, 18, 19, 21, 23, 25, 27, 28],
    [20, 21, 22, 23, 24, 26, 28, 30],
    [21, 22, 23, 24, 26, 28, 30, 32],
    [22, 23, 24, 26, 28, 30, 32, 35],
    [23, 24, 26, 28, 30, 32, 35, 38],
    [25, 26, 28, 30, 32, 35, 38, 41],
    [27, 28, 30, 32, 35, 38, 41, 45],
];

/// The §6.3.3 default non-intra-block quantisation matrix `W[1]`, in
/// raster (`[row][col]`) order, transcribed verbatim from the table in
/// §6.3.3.
#[rustfmt::skip]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const DEFAULT_NONINTRA_QUANT_MATRIX: [[u8; 8]; 8] = [
    [16, 17, 18, 19, 20, 21, 22, 23],
    [17, 18, 19, 20, 21, 22, 23, 24],
    [18, 19, 20, 21, 22, 23, 24, 25],
    [19, 20, 21, 22, 23, 24, 26, 27],
    [20, 21, 22, 23, 25, 26, 27, 28],
    [21, 22, 23, 24, 26, 27, 28, 30],
    [22, 23, 24, 26, 27, 28, 30, 31],
    [23, 24, 25, 27, 28, 30, 31, 33],
];

/// Errors produced while assembling a `block(i)` / macroblock.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockAssemblyError {
    /// The supplied macroblock header is not an intra macroblock; this
    /// driver only handles the intra `block(i)` assembly so far.
    NotIntra,
    /// The supplied macroblock header is not an inter macroblock — i.e.
    /// it was passed to [`decode_inter_macroblock`] but
    /// `derived_mb_type ∉ {Inter, InterQ, Inter4V}`.
    NotInter,
    /// The macroblock header carried `not_coded == true` (a skipped
    /// P-VOP MB), which has no texture to assemble.
    NotCoded,
    /// A `block(i)` texture decode (DC or AC EVENT) failed. See
    /// [`TextureParseError`].
    Texture(TextureParseError),
    /// A §7.4.2 inverse-scan expansion failed (a malformed AC EVENT
    /// stream walked past coefficient 63).
    InverseScan(crate::scan::InverseScanError),
}

impl core::fmt::Display for BlockAssemblyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BlockAssemblyError::NotIntra => {
                write!(f, "block(i) assembly requires an intra macroblock")
            }
            BlockAssemblyError::NotInter => {
                write!(f, "block(i) assembly requires an inter macroblock")
            }
            BlockAssemblyError::NotCoded => {
                write!(f, "macroblock is not_coded; no texture to assemble")
            }
            BlockAssemblyError::Texture(err) => {
                write!(f, "block(i) texture decode failed: {err}")
            }
            BlockAssemblyError::InverseScan(err) => {
                write!(f, "block(i) inverse scan failed: {err}")
            }
        }
    }
}


impl From<TextureParseError> for BlockAssemblyError {
    fn from(err: TextureParseError) -> Self {
        BlockAssemblyError::Texture(err)
    }
}

impl From<crate::scan::InverseScanError> for BlockAssemblyError {
    fn from(err: crate::scan::InverseScanError) -> Self {
        BlockAssemblyError::InverseScan(err)
    }
}

/// The §7.4.3 predictor neighbourhood for one block.
///
/// The three §7.4.3.1 DC predictor candidates `FA` (left, block A),
/// `FB` (above-left, block B), `FC` (above, block C) are the inverse-
/// quantised DC values of the neighbouring blocks; `qp_a` / `qp_c` are
/// their quantiser scales (needed by the §7.4.3.3 AC scaling). The
/// first-row (block C) and first-column (block A) AC coefficient arrays
/// are `None` when the neighbour is outside the VOP / video packet,
/// matching the §7.4.3.3 "all the prediction coefficients of that block
/// are assumed to be zero" rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BlockPredictors {
    /// `FA[0][0]` — inverse-quantised DC of the left (A) neighbour.
    pub fa_dc: i32,
    /// `FB[0][0]` — inverse-quantised DC of the above-left (B) neighbour.
    pub fb_dc: i32,
    /// `FC[0][0]` — inverse-quantised DC of the above (C) neighbour.
    pub fc_dc: i32,
    /// Quantiser scale `QpA` of the left neighbour (block A).
    pub qp_a: u32,
    /// Quantiser scale `QpC` of the above neighbour (block C).
    pub qp_c: u32,
    /// `QFA[1..=7][0]` — the left neighbour's first column. `None` ⇒
    /// out of VOP.
    pub a_first_column: Option<[i32; 7]>,
    /// `QFC[0][1..=7]` — the above neighbour's first row. `None` ⇒ out
    /// of VOP.
    pub c_first_row: Option<[i32; 7]>,
}

impl BlockPredictors {
    /// The §7.4.3.1 / §7.4.3.3 "all neighbours outside the VOP / video
    /// packet" state for the given `bits_per_pixel`: every DC takes the
    /// default `2^(bpp + 2)`, every AC prediction coefficient is zero
    /// (`None`), and the neighbour quantiser scales mirror the current
    /// block's (they are unused once the AC arrays are `None`).
    pub fn outside(bits_per_pixel: u32, quantiser_scale: u32) -> Self {
        let dc = default_neighbour_dc(bits_per_pixel);
        Self {
            fa_dc: dc,
            fb_dc: dc,
            fc_dc: dc,
            qp_a: quantiser_scale,
            qp_c: quantiser_scale,
            a_first_column: None,
            c_first_row: None,
        }
    }
}

/// Per-macroblock decode parameters threaded into the `block(i)` driver,
/// resolved from the VOL / VOP headers and the macroblock header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct MacroblockTextureContext {
    /// `quantiser_scale` after `dquant`, the §6.2.5 `vop_quant` adjusted
    /// by the macroblock's `dquant_delta`. Range `1..=2^precision - 1`.
    pub quantiser_scale: u32,
    /// `bits_per_pixel` from §6.3.3 (default 8).
    pub bits_per_pixel: u32,
    /// `quant_type` from the VOL header: `true` selects §7.4.4.1 method 1
    /// (with a quantisation matrix), `false` selects §7.4.4.2 method 2.
    pub quant_type: bool,
    /// `ac_pred_flag` from the macroblock header — gates the §7.4.3.3 AC
    /// prediction and the §7.4.2 alternate-scan selection.
    pub ac_pred_flag: bool,
    /// §6.3.5 `alternate_vertical_scan_flag` from the VOP header of an
    /// interlaced VOL: when set, the Figure 7-4 (b) alternate-vertical
    /// inverse scan is used for the VOP's blocks, overriding the
    /// §7.4.2 per-block selection. Always `false` for progressive
    /// VOLs.
    pub alternate_vertical_scan: bool,
    /// Ecosystem-compat switch (see [`crate::compat`]): when `true`,
    /// **intra** blocks skip the §7.4.4.5 method-1 mismatch toggle
    /// (the black-box-observed ecosystem behaviour); when `false` (the
    /// spec default) every method-1 block applies it. Never consulted
    /// on the non-intra decode paths or under method 2
    /// (`quant_type == false`).
    pub intra_mismatch_exempt: bool,
    /// Which §7.4.5 inverse transform reconstructs the block
    /// ([`crate::idct::BlockTransform`]): the exact Annex A transform
    /// with its half-integer rule (ecosystem-compat selects `ToEven`,
    /// the default `AwayFromZero`) or the integer row–column variant.
    /// Applies to intra and inter blocks alike.
    pub transform: crate::idct::BlockTransform,
}

/// A reconstructed intra 4:2:0 macroblock: a 16×16 luminance plane plus
/// two 8×8 chrominance planes, all in pixel-space `[0, 2^bpp - 1]`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct IntraMacroblock {
    /// Reconstructed luminance samples, `luma[row][col]`, 16×16.
    pub luma: [[i32; 16]; 16],
    /// Reconstructed Cb samples, `cb[row][col]`, 8×8 (Figure 6-8 block 4).
    pub cb: [[i32; 8]; 8],
    /// Reconstructed Cr samples, `cr[row][col]`, 8×8 (Figure 6-8 block 5).
    pub cr: [[i32; 8]; 8],
}

/// A decoded inter 4:2:0 macroblock's **residual** (`f[y][x]` of §7.3
/// step 2): a 16×16 luminance plane plus two 8×8 chrominance planes,
/// each in `[-2^bpp, 2^bpp - 1]` per the §7.4.5 / Annex A IDCT
/// saturation. The §7.3 step-2 sum with the motion-compensated
/// prediction `p[y][x]` and the §7.3 step-3 `[0, 2^bpp - 1]` clip happen
/// in the caller's motion-compensation stage.
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct InterMacroblock {
    /// Residual luminance samples, `luma[row][col]`, 16×16.
    pub luma: [[i32; 16]; 16],
    /// Residual Cb samples, `cb[row][col]`, 8×8 (Figure 6-8 block 4).
    pub cb: [[i32; 8]; 8],
    /// Residual Cr samples, `cr[row][col]`, 8×8 (Figure 6-8 block 5).
    pub cr: [[i32; 8]; 8],
}

impl InterMacroblock {
    /// An all-zero residual — the §7.4 result for a macroblock whose
    /// coded-block pattern is empty (`cbp == 0`). Added to a
    /// motion-compensated prediction in the §7.3 step-2 sum it is the
    /// identity, so the reconstruction is a pure motion-compensated copy.
    pub fn zero() -> Self {
        Self {
            luma: [[0i32; 16]; 16],
            cb: [[0i32; 8]; 8],
            cr: [[0i32; 8]; 8],
        }
    }
}

/// Derive the six `pattern_code[i]` flags from the macroblock header's
/// `cbpy` (luminance, blocks 0..=3) and `cbpc` (chrominance, blocks
/// 4..=5), per §6.3.7 / §6.2.7.
///
/// Index `i` follows Figure 6-8: 0..=3 luminance, 4 = Cb, 5 = Cr. See
/// the module docs for the bit-to-block mapping.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn pattern_code(cbpy: u8, cbpc: u8) -> [bool; 6] {
    [
        cbpy & 0b1000 != 0, // block 0 — luma top-left
        cbpy & 0b0100 != 0, // block 1 — luma top-right
        cbpy & 0b0010 != 0, // block 2 — luma bottom-left
        cbpy & 0b0001 != 0, // block 3 — luma bottom-right
        cbpc & 0b10 != 0,   // block 4 — Cb
        cbpc & 0b01 != 0,   // block 5 — Cr
    ]
}

/// Derive the six `coded[i]` flags from a B-VOP macroblock's 6-bit
/// `cbpb`, per §6.3.7 / §6.2.6.
///
/// Unlike a P-VOP (where the coded pattern is split across `cbpy`
/// luminance + `cbpc` chrominance fields), a B-VOP carries a single
/// `cbpb` field whose bits run **leftmost = top-left block**: for a
/// 4:2:0 rectangular macroblock the 6 bits map MSB→block 0 …
/// LSB→block 5 (block 4 = Cb, block 5 = Cr), matching the §6.2.6
/// `NOTE` `block_count == 6`. `cbpb == None` (the `modb` indicated no
/// `cbpb`) means no block is coded.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn cbpb_pattern_code(cbpb: Option<u8>) -> [bool; 6] {
    let bits = cbpb.unwrap_or(0);
    [
        bits & 0b10_0000 != 0, // block 0 — luma top-left
        bits & 0b01_0000 != 0, // block 1 — luma top-right
        bits & 0b00_1000 != 0, // block 2 — luma bottom-left
        bits & 0b00_0100 != 0, // block 3 — luma bottom-right
        bits & 0b00_0010 != 0, // block 4 — Cb
        bits & 0b00_0001 != 0, // block 5 — Cr
    ]
}

/// The §6.1.3 / Figure 6-8 component of block `i` in a 4:2:0 macroblock.
#[inline]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn block_component(i: usize) -> DcComponent {
    DcComponent::from_block_index(i)
}

/// One intra `block(i)` decode with its §7.4.3 predictor by-products.
///
/// [`decode_intra_block_full`] returns not just the reconstructed
/// spatial samples but also the two values the §7.4.3 predictor
/// neighbourhood of *later* blocks needs from this block:
///
/// * `qf` — the quantised coefficient block after the §7.4.3.2 /
///   §7.4.3.3 prediction adds and the §7.4.3.4 saturation. Its first
///   row / first column are what a neighbouring block's §7.4.3.3 AC
///   prediction reads (see
///   [`BlockNeighbour::from_qf`](crate::neighbour::BlockNeighbour::from_qf)).
/// * `dc` — the inverse-quantised DC `F[0][0]` (§7.4.4.1.1), the value
///   the §7.4.3.1 `|FA − FB| < |FB − FC|` direction rule compares.
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct IntraBlockDecode {
    /// Reconstructed spatial samples, clipped to `[0, 2^bpp - 1]`.
    pub spatial: [[i32; 8]; 8],
    /// Quantised coefficients after prediction add + §7.4.3.4 saturate.
    pub qf: [[i32; 8]; 8],
    /// Inverse-quantised DC `F[0][0]` (§7.4.4.1.1).
    pub dc: i32,
}

/// Run the §6.2.7 `block(i)` intra texture syntax for one block and the
/// full §7.4.x reconstruction chain, returning the reconstructed
/// spatial 8×8 block clipped to the display range `[0, 2^bpp - 1]`.
///
/// `i` is the Figure 6-8 block index (0..=5). `coded` is
/// `pattern_code[i]` — when `false` the §7.4.1.2 AC EVENT loop is
/// skipped and only the intra DC contributes. `predictors` supplies the
/// §7.4.3 neighbourhood (use [`BlockPredictors::outside`] for an
/// isolated macroblock). `quant_matrix` is the raster-order `W[0]` intra
/// matrix used when `ctx.quant_type == true` (method 1); it is ignored
/// for method 2.
///
/// This entry decodes the `use_intra_dc_vlc == 1` path (differential
/// intra DC coded with the Table B.13 / B.14 DC VLCs). For the Table
/// 6-25 `use_intra_dc_vlc == 0` path (DC coded as an AC coefficient)
/// use [`decode_intra_block_full`].
#[allow(clippy::too_many_arguments)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_intra_block(
    br: &mut BitReader<'_>,
    i: usize,
    coded: bool,
    ctx: MacroblockTextureContext,
    predictors: BlockPredictors,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<[[i32; 8]; 8], BlockAssemblyError> {
    decode_intra_block_full(br, i, coded, true, ctx, predictors, quant_matrix)
        .map(|full| full.spatial)
}

/// [`decode_intra_block`] with the §6.3.5 / Table 6-25
/// `use_intra_dc_vlc` selection and the §7.4.3 predictor by-products.
///
/// * `use_intra_dc_vlc == true` — the §6.2.7 intra-DC prologue is
///   present: `dct_dc_size_*` + `dct_dc_differential` (Tables B.13 /
///   B.14 / B.15) code the differential DC, and the AC EVENT loop
///   (when `coded`) fills scan positions 1..=63.
/// * `use_intra_dc_vlc == false` — no DC prologue; the differential DC
///   is coded **as an AC coefficient** (§6.3.5 intra_dc_vlc_thr /
///   Table 6-25 "intra AC VLC" rows), i.e. the EVENT loop fills scan
///   positions 0..=63 and `QFS[0]` carries the differential DC. When
///   `coded == false` no bits are consumed at all and the differential
///   DC is zero.
///
/// In both cases the §7.4.3 spatial DC/AC prediction, §7.4.4 inverse
/// quantisation, and §7.4.5 IDCT run identically — the threshold only
/// moves *where* the differential DC sits in the bitstream.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_intra_block_full(
    br: &mut BitReader<'_>,
    i: usize,
    coded: bool,
    use_intra_dc_vlc: bool,
    ctx: MacroblockTextureContext,
    predictors: BlockPredictors,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<IntraBlockDecode, BlockAssemblyError> {
    let component = block_component(i);

    // §6.2.7 — differential intra DC prologue, present only when
    // use_intra_dc_vlc == 1 (Table 6-25).
    let intra_dc = if use_intra_dc_vlc {
        Some(decode_intra_dc(br, component)?.differential)
    } else {
        None
    };

    decode_intra_block_tail(br, coded, intra_dc, false, i, ctx, predictors, quant_matrix)
}

/// §6.2.5.3 data-partitioned sibling of [`decode_intra_block_full`]:
/// the differential intra DC (when `use_intra_dc_vlc`) was already
/// decoded from the header partition (I-VOP partition 1 / P-VOP
/// partition 2) and is passed in as `supplied_dc`; the reader sits
/// inside the *texture* partition, which carries only the AC EVENT
/// loop for this block (`supplied_dc == None` reproduces the
/// DC-coded-as-AC layout, where the EVENT loop fills scan position 0
/// too). `reversible_vlc` selects the §6.3.3 RVLC Tcoef table
/// (Table B.23) for the EVENT loop, as coded in the texture partition
/// of a `reversible_vlc == 1` VOL.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_intra_block_partitioned(
    br: &mut BitReader<'_>,
    i: usize,
    coded: bool,
    supplied_dc: Option<i32>,
    reversible_vlc: bool,
    ctx: MacroblockTextureContext,
    predictors: BlockPredictors,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<IntraBlockDecode, BlockAssemblyError> {
    decode_intra_block_tail(
        br,
        coded,
        supplied_dc,
        reversible_vlc,
        i,
        ctx,
        predictors,
        quant_matrix,
    )
}

/// Shared §7.4.x reconstruction tail: AC EVENT loop (standard Tcoef or
/// Table B.23 RVLC) + inverse scan + §7.4.3 prediction + §7.4.4 / 7.4.5.
#[allow(clippy::too_many_arguments)]
fn decode_intra_block_tail(
    br: &mut BitReader<'_>,
    coded: bool,
    intra_dc: Option<i32>,
    reversible_vlc: bool,
    i: usize,
    ctx: MacroblockTextureContext,
    predictors: BlockPredictors,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<IntraBlockDecode, BlockAssemblyError> {
    let component = block_component(i);

    // §6.2.7 — the AC EVENT loop runs only when pattern_code[i] == 1.
    let events = if !coded {
        Vec::new()
    } else if reversible_vlc {
        crate::texture::decode_ac_events_rvlc(br, TcoefTable::Intra)?
    } else {
        decode_ac_events(br, TcoefTable::Intra)?
    };

    // §7.4.1 / §7.4.2 — assemble the one-dimensional QFS[64]. With the
    // DC VLC the differential DC occupies scan position 0 and the
    // EVENTs fill 1..; without it the EVENTs fill from position 0 (the
    // first EVENT's run counts from QFS[0], which carries the DC).
    let qfs = events_to_qfs(&events, intra_dc)?;

    // §7.4.3.1 — pick the DC prediction direction from the neighbour DCs.
    let direction = select_dc_direction(predictors.fa_dc, predictors.fb_dc, predictors.fc_dc);
    // §6.3.5 alternate_vertical_scan_flag (interlaced VOPs) overrides
    // the §7.4.2 per-block selection.
    let scan_type = if ctx.alternate_vertical_scan {
        crate::scan::ScanType::AlternateVertical
    } else {
        select_scan_type(true, ctx.ac_pred_flag, direction)
    };

    // §7.4.2 — 1-D QFS into the 2-D PQF block.
    let pqf = inverse_scan(&qfs, scan_type);

    // §7.4.3 — spatial DC/AC predictor add → quantised QF[v][u].
    let mut qf = [[0i32; 8]; 8];
    let scaler = dc_scaler(component, ctx.quantiser_scale);
    // §7.4.3.2 DC reconstruction.
    qf[0][0] = predict_intra_dc(
        pqf[0][0],
        direction,
        predictors.fa_dc,
        predictors.fc_dc,
        scaler,
    );

    // Copy the remaining decoded coefficients, then overlay the §7.4.3.3
    // AC predictors on the first row / column when ac_pred_flag is set.
    for v in 0..8 {
        for u in 0..8 {
            if v == 0 && u == 0 {
                continue;
            }
            qf[v][u] = pqf[v][u];
        }
    }

    if ctx.ac_pred_flag {
        match direction {
            crate::scan::DcPredictionDirection::FromLeft => {
                // §7.4.3.3 first column QFX[1..=7][0].
                let mut pqfx_col = [0i32; 7];
                for v in 1..8 {
                    pqfx_col[v - 1] = pqf[v][0];
                }
                let col = predict_intra_ac_column(
                    pqfx_col,
                    predictors.a_first_column,
                    predictors.qp_a,
                    ctx.quantiser_scale,
                );
                for v in 1..8 {
                    qf[v][0] = col[v - 1];
                }
            }
            crate::scan::DcPredictionDirection::FromAbove => {
                // §7.4.3.3 first row QFX[0][1..=7].
                let mut pqfx_row = [0i32; 7];
                pqfx_row.copy_from_slice(&pqf[0][1..8]);
                let row = predict_intra_ac_row(
                    pqfx_row,
                    predictors.c_first_row,
                    predictors.qp_c,
                    ctx.quantiser_scale,
                );
                qf[0][1..8].copy_from_slice(&row);
            }
        }
    }

    // §7.4.3.4 — saturate the quantised coefficients to [-2048, 2047].
    saturate_block(&mut qf);

    // §7.4.4 — inverse quantisation → reconstructed F[v][u].
    let iq_ctx = InverseQuantContext {
        macroblock_intra: true,
        component,
        quantiser_scale: ctx.quantiser_scale,
        bits_per_pixel: ctx.bits_per_pixel,
        short_video_header: false,
    };
    let f = if ctx.quant_type {
        if ctx.intra_mismatch_exempt {
            // Ecosystem-compat (see `crate::compat`): observed
            // reference decodes skip the §7.4.4.5 toggle on intra
            // blocks.
            crate::inverse_quant::inverse_quant_method1_no_mismatch(&qf, quant_matrix, iq_ctx)
        } else {
            inverse_quant_method1(&qf, quant_matrix, iq_ctx)
        }
    } else {
        inverse_quant_method2(&qf, iq_ctx)
    };

    // §7.4.5 + Annex A — inverse DCT (output saturated to
    // [-2^bpp, 2^bpp - 1]).
    let spatial = ctx.transform.apply(&f, ctx.bits_per_pixel);

    // §6.3.2 / §7.6 — for an intra block there is no prediction to add,
    // so the reconstructed sample is the IDCT output clipped to the
    // display range [0, 2^bpp - 1].
    let hi = (1i32 << ctx.bits_per_pixel) - 1;
    let mut out = [[0i32; 8]; 8];
    for y in 0..8 {
        for x in 0..8 {
            out[y][x] = spatial[y][x].clamp(0, hi);
        }
    }
    Ok(IntraBlockDecode {
        spatial: out,
        qf,
        dc: f[0][0],
    })
}

/// Resolve the raster-order `W[0]` intra quantisation matrix for the
/// given VOL header: the loaded `intra_quant_mat` (de-zigzagged) when
/// present, else the §6.3.3 default intra matrix.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn intra_quant_matrix(vol: &VolHeader) -> [[u8; 8]; 8] {
    match vol.intra_quant_mat {
        Some(zigzag) => de_zigzag(&zigzag),
        None => DEFAULT_INTRA_QUANT_MATRIX,
    }
}

/// Resolve the raster-order `W[1]` non-intra quantisation matrix for
/// the given VOL header: the loaded `nonintra_quant_mat` (de-zigzagged)
/// when present, else the §6.3.3 default non-intra matrix.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn nonintra_quant_matrix(vol: &VolHeader) -> [[u8; 8]; 8] {
    match vol.nonintra_quant_mat {
        Some(zigzag) => de_zigzag(&zigzag),
        None => DEFAULT_NONINTRA_QUANT_MATRIX,
    }
}

/// Convert a §6.2.3.3 zigzag-ordered 64-entry quantiser matrix into the
/// raster-order `[row][col]` matrix the §7.4.4 method-1 reconstruction
/// reads. The §6.3.3 list is in the same zigzag order as the
/// Figure 7-4 (c) scan; we re-use that table to place each value.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn de_zigzag(zigzag: &[u8; 64]) -> [[u8; 8]; 8] {
    // The Figure 7-4 (c) zigzag grid maps (row, col) → scan index n;
    // inverse: raster[row][col] = zigzag[ scan_index(row, col) ].
    const ZIGZAG: [[u8; 8]; 8] = [
        [0, 1, 5, 6, 14, 15, 27, 28],
        [2, 4, 7, 13, 16, 26, 29, 42],
        [3, 8, 12, 17, 25, 30, 41, 43],
        [9, 11, 18, 24, 31, 40, 44, 53],
        [10, 19, 23, 32, 39, 45, 52, 54],
        [20, 22, 33, 38, 46, 51, 55, 60],
        [21, 34, 37, 47, 50, 56, 59, 61],
        [35, 36, 48, 49, 57, 58, 62, 63],
    ];
    let mut raster = [[0u8; 8]; 8];
    for row in 0..8 {
        for col in 0..8 {
            raster[row][col] = zigzag[ZIGZAG[row][col] as usize];
        }
    }
    raster
}

/// Decode and reconstruct one intra 4:2:0 macroblock from the texture
/// bitstream that follows the §6.2.6 macroblock header.
///
/// `br` must be positioned at the first `block(0)` of the macroblock
/// (i.e. immediately after the header — including `dquant` — that
/// produced `header`). `header` must be an intra macroblock
/// (`derived_mb_type == 3 || == 4`). `ctx` carries the resolved
/// per-macroblock parameters (`quantiser_scale`, `bits_per_pixel`,
/// `quant_type`, `ac_pred_flag`). `predictors` is the §7.4.3
/// neighbourhood for *every* block; pass [`BlockPredictors::outside`]
/// for an isolated macroblock.
///
/// The six blocks are decoded in Figure 6-8 order (0,1 / 2,3 luminance;
/// 4 Cb; 5 Cr) and assembled into the [`IntraMacroblock`]:
///
/// ```text
///   luma[0..8][0..8]   ← block 0     luma[0..8][8..16]  ← block 1
///   luma[8..16][0..8]  ← block 2     luma[8..16][8..16] ← block 3
///   cb                 ← block 4     cr                 ← block 5
/// ```
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_intra_macroblock(
    br: &mut BitReader<'_>,
    header: &MacroblockHeader,
    ctx: MacroblockTextureContext,
    predictors: BlockPredictors,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<IntraMacroblock, BlockAssemblyError> {
    if header.not_coded {
        return Err(BlockAssemblyError::NotCoded);
    }
    match header.mb_type {
        Some(DerivedMbType::Intra) | Some(DerivedMbType::IntraQ) => {}
        _ => return Err(BlockAssemblyError::NotIntra),
    }

    let coded = pattern_code(header.cbpy, header.cbpc);

    // Decode the six blocks in Figure 6-8 order.
    let mut blocks: [[[i32; 8]; 8]; 6] = [[[0i32; 8]; 8]; 6];
    for (i, block) in blocks.iter_mut().enumerate() {
        *block = decode_intra_block(br, i, coded[i], ctx, predictors, quant_matrix)?;
    }

    // Assemble the 16×16 luminance plane from the four 8×8 luma blocks.
    let mut luma = [[0i32; 16]; 16];
    // Block 0 → top-left, 1 → top-right, 2 → bottom-left, 3 → bottom-right.
    const LUMA_OFFSETS: [(usize, usize); 4] = [(0, 0), (0, 8), (8, 0), (8, 8)];
    for (b, &(row_off, col_off)) in LUMA_OFFSETS.iter().enumerate() {
        for y in 0..8 {
            for x in 0..8 {
                luma[row_off + y][col_off + x] = blocks[b][y][x];
            }
        }
    }

    Ok(IntraMacroblock {
        luma,
        cb: blocks[4],
        cr: blocks[5],
    })
}

/// Decode one §6.2.7 `block(i)` for a **non-intra** macroblock and run
/// the §7.4.x reconstruction chain, returning the signed residual 8×8
/// block in `[-2^bpp, 2^bpp - 1]` (the §7.4.5 IDCT saturation range).
///
/// The §6.2.7 syntax table gates the entire intra-DC prologue on
/// `(derived_mb_type == 3 || derived_mb_type == 4)`, so an inter
/// `block(i)` is just:
///
/// ```text
/// block(i) {
///     last = 0
///     if (pattern_code[i])
///         while (!last) DCT coefficient
/// }
/// ```
///
/// When `coded == false` (`pattern_code[i] == 0`) no bits are consumed
/// and the residual is the all-zero block. When `coded == true` the
/// §7.4.1.2 AC EVENT loop runs against [`TcoefTable::Inter`] (Table
/// B.17 / Tables B.20 / B.22) — the §7.4.1.3 escape modes are handled
/// inside [`decode_ac_events`]. The decoded EVENTs are placed into
/// `QFS[0..=63]` (no DC at position 0 — there is no intra-DC for inter
/// blocks; the differential-DC bits and §7.4.3 spatial DC/AC predictor
/// are intra-only per §7.4.3). The §7.4.2 inverse scan uses the
/// [`ScanType::Zigzag`][crate::scan::ScanType::Zigzag] table (§7.4.2
/// "Non-intra blocks → zigzag"). The §7.4.4 inverse quant runs with
/// `macroblock_intra == false` (method 1 with the `W[1]` non-intra
/// matrix when `ctx.quant_type == true`, else method 2 with the
/// `(2*|QF| + 1) * qs` formula and the §7.4.4.2 sign-incorporation).
/// The §7.4.5 + Annex A IDCT produces the residual `f[y][x]`, already
/// saturated to `[-2^bpp, 2^bpp - 1]` by [`crate::idct::idct_8x8`].
///
/// Per §7.3 step-2 the caller adds `p[y][x]` from motion compensation
/// and clips the resulting `d[y][x]` to `[0, 2^bpp - 1]` (the §7.3
/// step-3 display saturation). That happens outside this driver.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_inter_block(
    br: &mut BitReader<'_>,
    i: usize,
    coded: bool,
    ctx: MacroblockTextureContext,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<[[i32; 8]; 8], BlockAssemblyError> {
    let component = block_component(i);

    decode_inter_block_events(br, i, coded, false, ctx, quant_matrix, component)
}

/// §6.2.5.3 data-partitioned sibling of [`decode_inter_block`]: the
/// reader sits inside the texture partition and `reversible_vlc`
/// selects the Table B.23 RVLC Tcoef table for the AC EVENT loop
/// (`reversible_vlc == 1` VOLs code the texture partition with the
/// reversible VLC; the combined syntax never does).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_inter_block_partitioned(
    br: &mut BitReader<'_>,
    i: usize,
    coded: bool,
    reversible_vlc: bool,
    ctx: MacroblockTextureContext,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<[[i32; 8]; 8], BlockAssemblyError> {
    let component = block_component(i);
    decode_inter_block_events(br, i, coded, reversible_vlc, ctx, quant_matrix, component)
}

/// Shared inter-block tail: AC EVENT loop (standard or RVLC) + inverse
/// scan + §7.4.4 inverse quantisation + §7.4.5 IDCT.
#[allow(clippy::too_many_arguments)]
fn decode_inter_block_events(
    br: &mut BitReader<'_>,
    i: usize,
    coded: bool,
    reversible_vlc: bool,
    ctx: MacroblockTextureContext,
    quant_matrix: &[[u8; 8]; 8],
    component: crate::texture::DcComponent,
) -> Result<[[i32; 8]; 8], BlockAssemblyError> {
    let _ = i;
    if !coded {
        // §6.2.7 — no AC EVENT loop, no DC for inter; the residual is
        // the all-zero block.
        return Ok([[0i32; 8]; 8]);
    }

    // §6.2.7 — `while (!last) DCT coefficient` against the inter
    // Tcoef tables.
    let events = if reversible_vlc {
        crate::texture::decode_ac_events_rvlc(br, TcoefTable::Inter)?
    } else {
        decode_ac_events(br, TcoefTable::Inter)?
    };
    inter_block_from_events(&events, ctx, quant_matrix, component)
}

/// §7.4 reconstruction of one **inter** block from an already-decoded
/// AC EVENT run: §7.4.2 expansion + inverse scan, §7.4.3.4 saturation,
/// §7.4.4 inverse quantisation, and the §7.4.5 IDCT. This is the tail
/// shared by the bit-reading inter decoders and the §E.1.4.4 RVLC
/// recovery path (whose EVENTs come from
/// [`crate::rvlc_recovery::recover_video_packet_dct`] rather than a
/// live reader).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn inter_block_from_events(
    events: &[crate::texture::AcEvent],
    ctx: MacroblockTextureContext,
    quant_matrix: &[[u8; 8]; 8],
    component: crate::texture::DcComponent,
) -> Result<[[i32; 8]; 8], BlockAssemblyError> {
    // §7.4.2 — expand to QFS[0..=63] (no DC: pass `None` for the
    // §7.4.1.1 intra-DC slot) then 1-D → 2-D under the zigzag scan.
    let qfs = events_to_qfs(events, None)?;
    let inter_scan = if ctx.alternate_vertical_scan {
        // §6.3.5 alternate_vertical_scan_flag: the interlaced VOP's
        // blocks use the Figure 7-4 (b) scan.
        crate::scan::ScanType::AlternateVertical
    } else {
        crate::scan::ScanType::Zigzag
    };
    let pqf = inverse_scan(&qfs, inter_scan);

    // For an inter block PQF[v][u] = QF[v][u] directly (§7.4.3 spatial
    // DC/AC prediction is intra-only). Saturate to [-2048, 2047] per
    // §7.4.3.4 (the §7.4.3.4 clause applies to "the QF values" — it is
    // not gated on intra; method 2's §7.4.4.4 saturation re-clamps to
    // the wider `[-2^(bpp+3), 2^(bpp+3) - 1]` range later anyway, but
    // running §7.4.3.4 first matches the Figure 7-3 pipeline order).
    let mut qf = pqf;
    saturate_block(&mut qf);

    // §7.4.4 — inverse quantisation → reconstructed F[v][u] (non-intra
    // path: method 1 with W[1], or method 2 with the `(2*|QF| + 1) * qs`
    // formula).
    let iq_ctx = InverseQuantContext {
        macroblock_intra: false,
        component,
        quantiser_scale: ctx.quantiser_scale,
        bits_per_pixel: ctx.bits_per_pixel,
        short_video_header: false,
    };
    let f = if ctx.quant_type {
        inverse_quant_method1(&qf, quant_matrix, iq_ctx)
    } else {
        inverse_quant_method2(&qf, iq_ctx)
    };

    // §7.4.5 + Annex A — inverse DCT. The transform already saturates to
    // [-2^bpp, 2^bpp - 1]; the result is the §7.3 step-2 residual.
    Ok(ctx.transform.apply(&f, ctx.bits_per_pixel))
}

/// Decode and reconstruct one inter 4:2:0 macroblock's signed-residual
/// 16×16 luma + 8×8 Cb / 8×8 Cr planes from the texture bitstream that
/// follows the §6.2.6 macroblock header.
///
/// `br` must be positioned at the first `block(0)` of the macroblock
/// (i.e. immediately after `dquant` for an `InterQ` block, or
/// immediately after `cbpy` for an `Inter` / `Inter4V` block). `header`
/// must be an inter macroblock (`derived_mb_type ∈ {Inter, InterQ,
/// Inter4V}`). `ctx` carries the resolved per-macroblock parameters
/// (`quantiser_scale`, `bits_per_pixel`, `quant_type`); `ac_pred_flag`
/// is ignored on the inter path. `quant_matrix` is the raster-order
/// `W[1]` non-intra matrix used when `ctx.quant_type == true`
/// (method 1); it is ignored for method 2.
///
/// For a `not_coded` macroblock (P-VOP skipped MB) the caller should
/// short-circuit to the §7.5 zero-MV / zero-residual reconstruction
/// rather than calling this driver; the function returns
/// [`BlockAssemblyError::NotCoded`] in that case.
///
/// The six blocks are decoded in Figure 6-8 order (0,1 / 2,3 luminance;
/// 4 Cb; 5 Cr) and assembled into the [`InterMacroblock`]:
///
/// ```text
///   luma[0..8][0..8]   ← block 0     luma[0..8][8..16]  ← block 1
///   luma[8..16][0..8]  ← block 2     luma[8..16][8..16] ← block 3
///   cb                 ← block 4     cr                 ← block 5
/// ```
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_inter_macroblock(
    br: &mut BitReader<'_>,
    header: &MacroblockHeader,
    ctx: MacroblockTextureContext,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<InterMacroblock, BlockAssemblyError> {
    if header.not_coded {
        return Err(BlockAssemblyError::NotCoded);
    }
    match header.mb_type {
        Some(DerivedMbType::Inter) | Some(DerivedMbType::InterQ) | Some(DerivedMbType::Inter4V) => {
        }
        _ => return Err(BlockAssemblyError::NotInter),
    }

    let coded = pattern_code(header.cbpy, header.cbpc);

    // Decode the six blocks in Figure 6-8 order.
    let mut blocks: [[[i32; 8]; 8]; 6] = [[[0i32; 8]; 8]; 6];
    for (i, block) in blocks.iter_mut().enumerate() {
        *block = decode_inter_block(br, i, coded[i], ctx, quant_matrix)?;
    }

    // Assemble the 16×16 luminance residual plane from the four 8×8
    // luma blocks.
    let mut luma = [[0i32; 16]; 16];
    // Block 0 → top-left, 1 → top-right, 2 → bottom-left, 3 → bottom-right.
    const LUMA_OFFSETS: [(usize, usize); 4] = [(0, 0), (0, 8), (8, 0), (8, 8)];
    for (b, &(row_off, col_off)) in LUMA_OFFSETS.iter().enumerate() {
        for y in 0..8 {
            for x in 0..8 {
                luma[row_off + y][col_off + x] = blocks[b][y][x];
            }
        }
    }

    Ok(InterMacroblock {
        luma,
        cb: blocks[4],
        cr: blocks[5],
    })
}

/// Decode and reconstruct a **B-VOP** inter macroblock's signed-residual
/// 16×16 luma + 8×8 Cb / 8×8 Cr planes from the texture bitstream that
/// follows the §6.2.6 motion-vector bodies.
///
/// `br` must be positioned at the first coded `block(i)` (i.e.
/// immediately after the last motion-vector body the macroblock's
/// `mb_type` codes). `cbpb` is the macroblock header's coded-block
/// pattern (`None` when `modb` indicated no `cbpb`, i.e. every block is
/// uncoded → a wholly-zero residual). `ctx` carries the resolved
/// per-macroblock parameters (`quantiser_scale` after any `dbquant`,
/// `bits_per_pixel`, `quant_type`); `ac_pred_flag` is ignored on the
/// inter path. `quant_matrix` is the raster-order non-intra `W[1]`
/// matrix used when `ctx.quant_type == true` (method 1); it is ignored
/// for method 2.
///
/// The B-VOP residual is always an *inter* residual — B-VOPs carry no
/// intra macroblocks (§7.6.9), so every coded block runs the §6.2.7
/// inter texture syntax (no DC, inter Tcoef tables). The six blocks are
/// decoded in Figure 6-8 order (0,1 / 2,3 luminance; 4 Cb; 5 Cr), gated
/// by [`cbpb_pattern_code`], and assembled into the [`InterMacroblock`]
/// with the same plane layout as [`decode_inter_macroblock`].
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_b_vop_inter_macroblock(
    br: &mut BitReader<'_>,
    cbpb: Option<u8>,
    ctx: MacroblockTextureContext,
    quant_matrix: &[[u8; 8]; 8],
) -> Result<InterMacroblock, BlockAssemblyError> {
    let coded = cbpb_pattern_code(cbpb);

    // Decode the six blocks in Figure 6-8 order.
    let mut blocks: [[[i32; 8]; 8]; 6] = [[[0i32; 8]; 8]; 6];
    for (i, block) in blocks.iter_mut().enumerate() {
        *block = decode_inter_block(br, i, coded[i], ctx, quant_matrix)?;
    }

    // Assemble the 16×16 luminance residual plane from the four 8×8
    // luma blocks (Figure 6-8: 0 → top-left, 1 → top-right, 2 →
    // bottom-left, 3 → bottom-right).
    let mut luma = [[0i32; 16]; 16];
    const LUMA_OFFSETS: [(usize, usize); 4] = [(0, 0), (0, 8), (8, 0), (8, 8)];
    for (b, &(row_off, col_off)) in LUMA_OFFSETS.iter().enumerate() {
        for y in 0..8 {
            for x in 0..8 {
                luma[row_off + y][col_off + x] = blocks[b][y][x];
            }
        }
    }

    Ok(InterMacroblock {
        luma,
        cb: blocks[4],
        cr: blocks[5],
    })
}


