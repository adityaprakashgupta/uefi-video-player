//! §6.3.6 / §7.8.7.1 S(GMC)-VOP macroblock prediction routing.
//!
//! In an S(GMC)-VOP every inter macroblock carries an `mcsel` flag
//! (§6.3.6). Per §7.8.7.1:
//!
//! * `mcsel == 1` — the macroblock (including its grayscale alpha) is
//!   predicted by **global motion compensation**: the §7.8.4/§7.8.5/
//!   §7.8.6 warp is applied to the reference VOP. No local block motion
//!   vectors are transmitted.
//! * `mcsel == 0` — the macroblock is predicted exactly as in a P-VOP,
//!   using the transmitted local motion vector(s) and the §7.6.2 half-
//!   or §7.6.3 quarter-sample interpolation.
//!
//! This module supplies [`s_gmc_prediction_macroblock`], the gate that
//! selects between those two prediction stages and produces a single
//! [`InterPredictionMacroblock`] ready for the §7.3 step-2 residual add.
//! The GMC branch is generated here from the warp geometry + reference
//! planes; the translational branch is built by the existing
//! half/quarter-sample machinery (the caller owns the per-block MVs and
//! passes the finished translational prediction in).
//!
//! Per §7.8.7.1's note, GMC prediction is performed using **frame**
//! prediction even when `interlaced == 1` (the warp is identical to the
//! progressive case), so this gate is field-agnostic.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::gmc::{gmc_chroma_prediction, gmc_luma_prediction};
use crate::half_sample::ReferenceVop;
use crate::reconstruct::{InterPredictionMacroblock, MACROBLOCK_CHROMA_SIDE, MACROBLOCK_LUMA_SIDE};
use crate::sample::Sample;
use crate::warp::WarpGeometry;

/// The reference VOP planes (luma + the two chroma components) an
/// S(GMC)-VOP warps from. Each plane is a reconstructed reference frame
/// with §7.6.4 edge clamping handled by [`ReferenceVop`].
#[derive(Debug)]
pub struct GmcReferencePlanes<'a, S: Sample = u8> {
    /// Luminance reference plane (full resolution).
    pub luma: ReferenceVop<'a, S>,
    /// Cb reference plane (half resolution, 4:2:0).
    pub cb: ReferenceVop<'a, S>,
    /// Cr reference plane (half resolution, 4:2:0).
    pub cr: ReferenceVop<'a, S>,
}

/// Build the §7.8.7.1 GMC prediction macroblock whose top-left luminance
/// pixel is at VOP coordinate `(mb_x, mb_y)` (luma pixels; the chroma
/// origin is `(mb_x / 2, mb_y / 2)` per 4:2:0).
///
/// `rounding_control` is the VOP-header `vop_rounding_type` (§7.6.2);
/// `bits_per_pixel` is from the VOL header.
pub fn gmc_prediction_macroblock<S: Sample>(
    geometry: &WarpGeometry,
    reference: &GmcReferencePlanes<'_, S>,
    mb_x: i64,
    mb_y: i64,
    rounding_control: u8,
    bits_per_pixel: u32,
) -> InterPredictionMacroblock {
    let luma_pred = gmc_luma_prediction(
        geometry,
        &reference.luma,
        mb_x,
        mb_y,
        rounding_control,
        bits_per_pixel,
    );
    let cb_x = mb_x / 2;
    let cb_y = mb_y / 2;
    let cb_pred = gmc_chroma_prediction(
        geometry,
        &reference.cb,
        cb_x,
        cb_y,
        rounding_control,
        bits_per_pixel,
    );
    let cr_pred = gmc_chroma_prediction(
        geometry,
        &reference.cr,
        cb_x,
        cb_y,
        rounding_control,
        bits_per_pixel,
    );

    let mut out = InterPredictionMacroblock::zero();
    for y in 0..MACROBLOCK_LUMA_SIDE {
        for x in 0..MACROBLOCK_LUMA_SIDE {
            out.luma[y][x] = luma_pred[y * MACROBLOCK_LUMA_SIDE + x].working();
        }
    }
    for y in 0..MACROBLOCK_CHROMA_SIDE {
        for x in 0..MACROBLOCK_CHROMA_SIDE {
            out.cb[y][x] = cb_pred[y * MACROBLOCK_CHROMA_SIDE + x].working();
            out.cr[y][x] = cr_pred[y * MACROBLOCK_CHROMA_SIDE + x].working();
        }
    }
    out
}

/// §7.8.7.1 prediction-stage selection for one S(GMC)-VOP inter
/// macroblock.
///
/// * `mcsel == true` → return the GMC-warped prediction (built here from
///   `geometry` + `reference`).
/// * `mcsel == false` → return `translational`, the local-MC prediction
///   the caller already produced via the §7.6.2/§7.6.3 interpolation
///   path (the warp parameters are not used).
///
/// `mb_x`/`mb_y` are the luma top-left of the macroblock;
/// `rounding_control` / `bits_per_pixel` as in
/// [`gmc_prediction_macroblock`].
#[allow(clippy::too_many_arguments)]
pub fn s_gmc_prediction_macroblock<S: Sample>(
    mcsel: bool,
    geometry: &WarpGeometry,
    reference: &GmcReferencePlanes<'_, S>,
    mb_x: i64,
    mb_y: i64,
    rounding_control: u8,
    bits_per_pixel: u32,
    translational: InterPredictionMacroblock,
) -> InterPredictionMacroblock {
    if mcsel {
        gmc_prediction_macroblock(
            geometry,
            reference,
            mb_x,
            mb_y,
            rounding_control,
            bits_per_pixel,
        )
    } else {
        translational
    }
}


