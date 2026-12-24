//! §7.3 VOP reconstruction — the per-pixel
//! `d[y][x] = p[y][x] + f[y][x]` step-2 sum plus the step-3
//! `[0, 2^bits_per_pixel - 1]` display-range saturation that closes the
//! decoder pipeline.
//!
//! Each prior round produced one half of the equation:
//!
//! * The §7.4.x texture chain (rounds 9..15 for intra, round 21 for inter)
//!   delivers `f[y][x]` — either the reconstructed sample (intra) or the
//!   signed residual (inter), in the §7.4.5 saturation range
//!   `[-2^bpp, 2^bpp - 1]`.
//! * The §7.6 motion-compensation chain (rounds 19, 22..30) delivers
//!   `p[y][x]` — the §7.6.2.1 half-sample / §7.6.2.2 quarter-sample
//!   interpolated prediction macroblock from one or two anchor VOPs,
//!   in the display range `[0, 2^bpp - 1]`.
//!
//! §7.3 of ISO/IEC 14496-2:2004 specifies the three reconstruction
//! steps verbatim:
//!
//! 1. **Intra macroblocks.** "The luminance and chrominance values
//!    `f[y][x]` from the decoded texture data form the luminance and
//!    chrominance values of the VOP: `d[y][x] = f[y][x]`." Intra blocks
//!    carry no `p[y][x]`; the texture chain's output is the sample.
//! 2. **Inter macroblocks.** "First the prediction values `p[y][x]` are
//!    calculated using the decoded motion vector information and the
//!    texture information of the respective reference VOPs. Then, the
//!    decoded texture data `f[y][x]` is added to the prediction values,
//!    resulting in the final luminance and chrominance values of the
//!    VOP: `d[y][x] = p[y][x] + f[y][x]`."
//! 3. **Final clip.** "Finally, the calculated luminance and chrominance
//!    values of the reconstructed VOP are saturated so that
//!    `d[y][x] = 2^bits_per_pixel - 1` when `d[y][x] > 2^bits_per_pixel - 1`, `d[y][x]` when `0 <= d[y][x] <= 2^bits_per_pixel - 1`, and
//!    `0` when `d[y][x] < 0`."
//!
//! The §7.3 step-3 clip is the same shape as the §7.4.5 saturation
//! used inside the IDCT, but anchored at `[0, 2^bpp - 1]` (the display
//! range) rather than `[-2^bpp, 2^bpp - 1]` (the signed-residual
//! range). [`clip_display_sample`] is the per-sample primitive.
//!
//! ## Block / macroblock shapes
//!
//! The four entry points operate at three granularities:
//!
//! * [`reconstruct_inter_block_8x8`] / [`reconstruct_inter_block_8x8_into`]
//!   — one 8×8 block, the per-§6.2.7 `block(i)` shape. Useful as a
//!   primitive for callers that already iterate blocks themselves
//!   (e.g. a future encoder rate-distortion loop).
//! * [`reconstruct_inter_macroblock`] /
//!   [`reconstruct_inter_macroblock_into`] — one 4:2:0 inter
//!   macroblock: a 16×16 luminance plane plus 8×8 Cb / Cr planes,
//!   matching the [`crate::block::InterMacroblock`] residual shape
//!   produced by [`crate::decode_inter_macroblock`] and the
//!   [`crate::generate_b_vop_luma_prediction`] /
//!   [`crate::bvop_prediction::generate_b_vop_chroma_prediction`]
//!   prediction shape produced by the round-26 / round-29 B-VOP
//!   prediction module.
//!
//! Intra macroblocks bypass the predictor and clip to the display
//! range directly. The §7.4.5 IDCT already clamps to
//! `[-2^bpp, 2^bpp - 1]`, so the §7.3 step-3 clip is the only
//! remaining transformation that applies to an intra-block sample.
//! [`reconstruct_intra_block_8x8`] / [`reconstruct_intra_macroblock`]
//! make the no-predictor case explicit.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};

use crate::block::{InterMacroblock, IntraMacroblock};

/// Side length of an 8×8 block in samples.
pub const BLOCK_SIDE: usize = 8;

/// Side length of a 4:2:0 luminance macroblock in samples.
pub const MACROBLOCK_LUMA_SIDE: usize = 16;

/// Side length of a 4:2:0 chrominance macroblock in samples (Cb / Cr).
pub const MACROBLOCK_CHROMA_SIDE: usize = 8;

/// §7.3 step-3 per-sample display-range clip.
///
/// Saturates `value` to the display range `[0, 2^bits_per_pixel - 1]`,
/// returning `0` for negative inputs and `2^bits_per_pixel - 1` for
/// inputs at or above the upper bound.
///
/// # Panics
///
/// Panics when `bits_per_pixel >= 31` (the upper bound `2^bpp - 1`
/// would overflow `i32`). The §6.3.3 `bits_per_pixel` field is at most
/// 12 in practice.
#[inline]
pub fn clip_display_sample(value: i32, bits_per_pixel: u32) -> i32 {
    assert!(
        bits_per_pixel < 31,
        "bits_per_pixel = {bits_per_pixel} is out of range"
    );
    let hi = (1i32 << bits_per_pixel) - 1;
    value.clamp(0, hi)
}

/// §7.3 step-2 + step-3 reconstruction of one 8×8 inter block.
///
/// `prediction[y][x]` is the motion-compensated `p[y][x]` from §7.6
/// (range `[0, 2^bpp - 1]`); `residual[y][x]` is the §7.4.5-saturated
/// `f[y][x]` from [`crate::decode_inter_block`] (range
/// `[-2^bpp, 2^bpp - 1]`). The returned block holds `d[y][x] =
/// clip(p[y][x] + f[y][x], 0, 2^bpp - 1)`.
///
/// Arithmetic uses `i32` so the worst-case sum
/// `(2^bpp - 1) + (2^bpp - 1) = 2^(bpp + 1) - 2` stays well inside the
/// type for any practical `bits_per_pixel`. The clip catches both the
/// over-range and under-range cases without further sign analysis.
#[inline]
pub fn reconstruct_inter_block_8x8(
    prediction: &[[i32; BLOCK_SIDE]; BLOCK_SIDE],
    residual: &[[i32; BLOCK_SIDE]; BLOCK_SIDE],
    bits_per_pixel: u32,
) -> [[i32; BLOCK_SIDE]; BLOCK_SIDE] {
    let mut out = [[0i32; BLOCK_SIDE]; BLOCK_SIDE];
    reconstruct_inter_block_8x8_into(prediction, residual, bits_per_pixel, &mut out);
    out
}

/// In-place variant of [`reconstruct_inter_block_8x8`].
///
/// Writes the reconstructed `d[y][x]` to `out[y][x]`. Useful when
/// reconstructing a macroblock by iterating over its four luma
/// sub-blocks into a 16×16 destination buffer one block at a time.
#[inline]
pub fn reconstruct_inter_block_8x8_into(
    prediction: &[[i32; BLOCK_SIDE]; BLOCK_SIDE],
    residual: &[[i32; BLOCK_SIDE]; BLOCK_SIDE],
    bits_per_pixel: u32,
    out: &mut [[i32; BLOCK_SIDE]; BLOCK_SIDE],
) {
    let hi = (1i32 << bits_per_pixel) - 1;
    for y in 0..BLOCK_SIDE {
        for x in 0..BLOCK_SIDE {
            // §7.3 step-2: d[y][x] = p[y][x] + f[y][x].
            let d = prediction[y][x] + residual[y][x];
            // §7.3 step-3: saturate to [0, 2^bpp - 1].
            out[y][x] = d.clamp(0, hi);
        }
    }
}

/// §7.3 step-1 + step-3 reconstruction of one 8×8 intra block.
///
/// The §7.3 step-1 branch sets `d[y][x] = f[y][x]` (no prediction add);
/// the §7.3 step-3 clip then bounds the value to the display range.
/// `decode_intra_block` already applies the display clip internally,
/// so this entry point is the per-sample identity-plus-clip for
/// callers that prefer to keep the §7.3 step-3 invariant explicit.
#[inline]
pub fn reconstruct_intra_block_8x8(
    sample: &[[i32; BLOCK_SIDE]; BLOCK_SIDE],
    bits_per_pixel: u32,
) -> [[i32; BLOCK_SIDE]; BLOCK_SIDE] {
    let hi = (1i32 << bits_per_pixel) - 1;
    let mut out = [[0i32; BLOCK_SIDE]; BLOCK_SIDE];
    for y in 0..BLOCK_SIDE {
        for x in 0..BLOCK_SIDE {
            out[y][x] = sample[y][x].clamp(0, hi);
        }
    }
    out
}

/// §7.3 step-2 + step-3 reconstruction of one 4:2:0 inter macroblock.
///
/// `prediction.luma` is the motion-compensated 16×16 luminance plane
/// produced by §7.6.2.1 / §7.6.2.2 interpolation (one of
/// [`crate::half_sample::interpolate_block_into`],
/// [`crate::quarter_sample::interpolate_block_qpel_into`], or
/// [`crate::generate_b_vop_luma_prediction`]); `prediction.cb` /
/// `prediction.cr` are the matching 8×8 chrominance planes (the §7.6.5
/// chroma-MV-derived [`crate::half_sample::interpolate_block_into`]
/// outputs). `residual` is the [`InterMacroblock`] returned by
/// [`crate::decode_inter_macroblock`]. The returned macroblock holds
/// the §7.3 step-3-clipped `d[y][x]` for each of the three planes,
/// ready to be written into the VOP frame buffer.
#[inline]
pub fn reconstruct_inter_macroblock(
    prediction: &InterPredictionMacroblock,
    residual: &InterMacroblock,
    bits_per_pixel: u32,
) -> ReconstructedMacroblock {
    let mut out = ReconstructedMacroblock {
        luma: [[0i32; MACROBLOCK_LUMA_SIDE]; MACROBLOCK_LUMA_SIDE],
        cb: [[0i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
        cr: [[0i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
    };
    reconstruct_inter_macroblock_into(prediction, residual, bits_per_pixel, &mut out);
    out
}

/// In-place variant of [`reconstruct_inter_macroblock`].
pub fn reconstruct_inter_macroblock_into(
    prediction: &InterPredictionMacroblock,
    residual: &InterMacroblock,
    bits_per_pixel: u32,
    out: &mut ReconstructedMacroblock,
) {
    let hi = (1i32 << bits_per_pixel) - 1;
    for y in 0..MACROBLOCK_LUMA_SIDE {
        for x in 0..MACROBLOCK_LUMA_SIDE {
            let d = prediction.luma[y][x] + residual.luma[y][x];
            out.luma[y][x] = d.clamp(0, hi);
        }
    }
    for y in 0..MACROBLOCK_CHROMA_SIDE {
        for x in 0..MACROBLOCK_CHROMA_SIDE {
            let d_cb = prediction.cb[y][x] + residual.cb[y][x];
            out.cb[y][x] = d_cb.clamp(0, hi);
            let d_cr = prediction.cr[y][x] + residual.cr[y][x];
            out.cr[y][x] = d_cr.clamp(0, hi);
        }
    }
}

/// §7.7.1 inverse field-DCT permutation of one 16×16 luminance
/// residual / texture array: with `dct_type == 1` the upper eight rows
/// hold the top field and the lower eight the bottom field (Figure
/// 6-12); the inverse permutation re-interleaves them to frame lines.
/// Chrominance is unaffected by `dct_type`.
pub fn inverse_field_dct_luma(luma: &[[i32; 16]; 16]) -> [[i32; 16]; 16] {
    let mut out = [[0i32; 16]; 16];
    for k in 0..8 {
        out[2 * k] = luma[k];
        out[2 * k + 1] = luma[8 + k];
    }
    out
}

/// §7.3 step-1 + step-3 reconstruction of one 4:2:0 intra macroblock.
///
/// Step-1 sets `d[y][x] = f[y][x]` plane-by-plane; step-3 clips to
/// `[0, 2^bpp - 1]`. The clip is a no-op against
/// [`crate::decode_intra_macroblock`]'s output (which already clamps),
/// but the entry point exposes the §7.3 invariant for the intra path
/// alongside the inter path.
#[inline]
pub fn reconstruct_intra_macroblock(
    sample: &IntraMacroblock,
    bits_per_pixel: u32,
) -> ReconstructedMacroblock {
    let hi = (1i32 << bits_per_pixel) - 1;
    let mut out = ReconstructedMacroblock {
        luma: [[0i32; MACROBLOCK_LUMA_SIDE]; MACROBLOCK_LUMA_SIDE],
        cb: [[0i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
        cr: [[0i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
    };
    for y in 0..MACROBLOCK_LUMA_SIDE {
        for x in 0..MACROBLOCK_LUMA_SIDE {
            out.luma[y][x] = sample.luma[y][x].clamp(0, hi);
        }
    }
    for y in 0..MACROBLOCK_CHROMA_SIDE {
        for x in 0..MACROBLOCK_CHROMA_SIDE {
            out.cb[y][x] = sample.cb[y][x].clamp(0, hi);
            out.cr[y][x] = sample.cr[y][x].clamp(0, hi);
        }
    }
    out
}

/// A §7.3 step-2 motion-compensated prediction macroblock — the
/// `p[y][x]` input to [`reconstruct_inter_macroblock`].
///
/// The luminance plane is 16×16, the two chrominance planes 8×8 each
/// per §6.1.3.4 4:2:0 sampling. Each sample is in the display range
/// `[0, 2^bpp - 1]`. The §7.6.2.1 half-sample / §7.6.2.2 quarter-
/// sample interpolation routines write directly into this shape (the
/// caller assembles four 8×8 sub-blocks into the 16×16 luma plane and
/// runs one 8×8 interpolation per chroma component).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterPredictionMacroblock {
    /// `p[y][x]` luminance samples, `luma[row][col]`, 16×16.
    pub luma: [[i32; MACROBLOCK_LUMA_SIDE]; MACROBLOCK_LUMA_SIDE],
    /// `p[y][x]` Cb samples, `cb[row][col]`, 8×8.
    pub cb: [[i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
    /// `p[y][x]` Cr samples, `cr[row][col]`, 8×8.
    pub cr: [[i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
}

impl InterPredictionMacroblock {
    /// Construct an all-zero prediction macroblock — the §7.6.9.6 / §7.6
    /// trivial case where the prediction contributes no signal (e.g. a
    /// boundary-substitution fallback). Adding this prediction to a
    /// residual reduces the §7.3 step-2 sum to the residual itself,
    /// which then takes the §7.3 step-3 clip.
    pub fn zero() -> Self {
        Self {
            luma: [[0i32; MACROBLOCK_LUMA_SIDE]; MACROBLOCK_LUMA_SIDE],
            cb: [[0i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
            cr: [[0i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
        }
    }
}

/// One fully-reconstructed 4:2:0 macroblock — the `d[y][x]` output of
/// the §7.3 pipeline, ready to be blitted into the VOP frame buffer.
///
/// Every sample is in the §7.3 step-3 display range `[0, 2^bpp - 1]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconstructedMacroblock {
    /// `d[y][x]` luminance samples, `luma[row][col]`, 16×16.
    pub luma: [[i32; MACROBLOCK_LUMA_SIDE]; MACROBLOCK_LUMA_SIDE],
    /// `d[y][x]` Cb samples, `cb[row][col]`, 8×8.
    pub cb: [[i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
    /// `d[y][x]` Cr samples, `cr[row][col]`, 8×8.
    pub cr: [[i32; MACROBLOCK_CHROMA_SIDE]; MACROBLOCK_CHROMA_SIDE],
}


