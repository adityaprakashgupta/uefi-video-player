//! §7.4.3 spatial DC / AC predictor for intra macroblocks.
//!
//! This module implements the four sub-sections of ISO/IEC 14496-2:2004
//! §7.4.3:
//!
//! * §7.4.3.1 — DC prediction direction. Three neighbours `A` (left),
//!   `B` (above-left), and `C` (above) supply their already-decoded
//!   inverse-quantised DC values `F[0][0]`. The predictor direction is
//!   `C` (above) when `|FA - FB| < |FB - FC|`, otherwise `A` (left).
//!   Neighbours that fall outside the VOP / video packet, or that
//!   belong to a non-intra macroblock, are treated as having
//!   `F[0][0] = 2^(bits_per_pixel + 2)`.
//! * §7.4.3.2 — Adaptive DC coefficient prediction. The chosen
//!   neighbour's `F[0][0]` is divided by `dc_scaler` (Table 7-1,
//!   piece-wise linear in `quantiser_scale`, with separate Type 1
//!   (luminance) and Type 2 (chrominance) formulas) and added to the
//!   stream-side `PQFX[0][0]` to yield `QFX[0][0]`.
//! * §7.4.3.3 — Adaptive AC coefficient prediction. When
//!   `ac_pred_flag == 1`, the first row (predictor C) or first column
//!   (predictor A) of the chosen neighbour, scaled by the ratio of the
//!   neighbour's `QpA`/`QpC` to the current block's `QpX`, is added to
//!   `PQFX`'s first row or column.
//! * §7.4.3.4 — Saturation of `QF[v][u]` to the range `[-2048, 2047]`.
//!
//! All numeric values are sourced from ISO/IEC 14496-2:2004 (3rd
//! edition):
//!
//! * §7.4.3 page 242 — the four sub-sections and Figure 7-5 (the three
//!   neighbours `A`, `B`, `C`).
//! * §7.4.3.1 page 242 — the default-neighbour rule
//!   `F[0][0] = 2^(bits_per_pixel + 2)`.
//! * Table 7-1 page 246 — the non-linear `dc_scaler` table.
//! * §7.4.3.4 page 243 — the saturation range `[-2048, 2047]`.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::texture::DcComponent;

/// One of the three §7.4.3.1 neighbour positions used to derive the
/// DC and AC prediction. Positions follow Figure 7-5:
///
/// ```text
///        B   C
///        A   X
/// ```
///
/// where `X` is the block being decoded. `A` is the horizontally
/// adjacent (left) block, `C` is the vertically adjacent (above) block,
/// and `B` is the diagonal (above-left) block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeighbourPosition {
    /// Block `A` — the horizontally adjacent (left) block.
    Left,
    /// Block `B` — the above-left (diagonal) block.
    AboveLeft,
    /// Block `C` — the vertically adjacent (above) block.
    Above,
}

/// The §7.4.3.1 DC-prediction direction chosen for one block.
///
/// Re-exported as [`crate::scan::DcPredictionDirection`] via the
/// existing scan-module enum; this module owns the §7.4.3.1
/// selection logic that produces the value.
pub use crate::scan::DcPredictionDirection;

/// The data carried per neighbouring block when running the §7.4.3
/// predictor. The two inverse-quantised first-row / first-column AC
/// coefficients are stored separately so the caller can supply just
/// the row for predictor `C` and just the column for predictor `A`
/// without paying for the unused side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeighbourBlock {
    /// The inverse-quantised DC value `F[0][0]` of the neighbour.
    pub dc: i32,
    /// The neighbour's quantiser scale `Qp` used when its AC
    /// coefficients were quantised. Required by §7.4.3.3.
    pub qp: u32,
    /// The first row `QF[0][1..=7]` of the neighbour, used when this
    /// block is the predictor for the current block's `C`-direction
    /// AC prediction. `None` if the neighbour is outside the VOP /
    /// video packet — §7.4.3.3 says "all the prediction coefficients
    /// of that block are assumed to be zero" in that case.
    pub first_row: Option<[i32; 7]>,
    /// The first column `QF[1..=7][0]` of the neighbour, used when
    /// this block is the predictor for the current block's
    /// `A`-direction AC prediction. Same out-of-bounds rule as
    /// `first_row`.
    pub first_column: Option<[i32; 7]>,
}

/// Compute the §7.4.3.1 default DC value used when a neighbour is
/// outside the VOP / video packet, or when it belongs to a non-intra
/// macroblock.
///
/// `F[0][0]` is assumed to take the value `2^(bits_per_pixel + 2)`.
/// `bits_per_pixel` is the §6.3.3 VOL field with a default of `8`
/// (per the `not_8_bit == 0` path) and a §6.3.3 valid range of
/// `4..=12`, so the result fits comfortably in an `i32`.
///
/// # Panics
///
/// Panics if `bits_per_pixel` exceeds `29`, which would overflow the
/// shift; this is well outside the §6.3.3 valid range.
pub fn default_neighbour_dc(bits_per_pixel: u32) -> i32 {
    assert!(
        bits_per_pixel < 30,
        "bits_per_pixel = {bits_per_pixel} is out of range"
    );
    1i32 << (bits_per_pixel + 2)
}

/// Compute the Table 7-1 `dc_scaler` value for the given block
/// component and quantiser-scale.
///
/// The table is piece-wise linear in `quantiser_scale`:
///
/// | `quantiser_scale` | Luminance (Type 1) | Chrominance (Type 2) |
/// |-------------------|--------------------|----------------------|
/// | `1..=4`           | `8`                | `8`                  |
/// | `5..=8`           | `2 * qs`           | `(qs + 13) / 2`      |
/// | `9..=24`          | `qs + 8`           | `(qs + 13) / 2`      |
/// | `>= 25`           | `2 * qs - 16`      | `qs - 6`             |
///
/// The chrominance row in Table 7-1 has a single formula
/// `(qs + 13) / 2` spanning the `5..=24` range; the layout merges the
/// `5..=8` and `9..=24` columns into one cell. The text immediately
/// preceding the table confirms the per-component split into Type 1
/// (luminance) and Type 2 (chrominance) blocks; the `short_video_header
/// == 1` path is handled separately by the §7.4.1.1 caller (fixed
/// `dc_scaler = 8`).
///
/// # Panics
///
/// Panics on `quantiser_scale == 0`; §7.4.4.2 forbids a zero scale
/// (the valid range is `1..=2^quant_precision - 1`).
pub fn dc_scaler(component: DcComponent, quantiser_scale: u32) -> u32 {
    assert!(quantiser_scale > 0, "quantiser_scale must be > 0");
    match component {
        DcComponent::Luminance => match quantiser_scale {
            1..=4 => 8,
            5..=8 => 2 * quantiser_scale,
            9..=24 => quantiser_scale + 8,
            _ => 2 * quantiser_scale - 16,
        },
        DcComponent::Chrominance => match quantiser_scale {
            1..=4 => 8,
            5..=24 => (quantiser_scale + 13) / 2,
            _ => quantiser_scale - 6,
        },
    }
}

/// Apply the §7.4.3.1 direction-selection rule.
///
/// ```text
/// if (|FA[0][0] - FB[0][0]| < |FB[0][0] - FC[0][0]|)
///     predict from block C        // FromAbove
/// else
///     predict from block A        // FromLeft
/// ```
///
/// `fa`, `fb`, `fc` are the inverse-quantised DC values of blocks
/// `A` (left), `B` (above-left), `C` (above). Use
/// [`default_neighbour_dc`] to supply the value for any neighbour
/// outside the VOP / video packet or in a non-intra macroblock.
pub fn select_dc_direction(fa: i32, fb: i32, fc: i32) -> DcPredictionDirection {
    let d_ab = (fa - fb).unsigned_abs();
    let d_bc = (fb - fc).unsigned_abs();
    if d_ab < d_bc {
        DcPredictionDirection::FromAbove
    } else {
        DcPredictionDirection::FromLeft
    }
}

/// Reconstruct the §7.4.3.2 quantised DC value `QFX[0][0]` for one
/// block.
///
/// ```text
/// if (predict from block C)
///     QFX[0][0] = PQFX[0][0] + FC[0][0] // dc_scaler
/// else
///     QFX[0][0] = PQFX[0][0] + FA[0][0] // dc_scaler
/// ```
///
/// `pqfx_dc` is the bitstream-side decoded differential placed at scan
/// position 0 (from [`crate::texture::decode_intra_dc`]). `fa_dc` /
/// `fc_dc` are the inverse-quantised DC values of the two horizontal /
/// vertical neighbours (use [`default_neighbour_dc`] when a neighbour
/// is unavailable). `dc_scaler_x` is the result of [`dc_scaler`] for
/// the *current* block `X`.
///
/// The `//` operator in the spec (§4.1 arithmetic operators) denotes
/// integer division with rounding to the *nearest* integer,
/// half-integer values away from zero (`3//2 == 2`, `-3//2 == -2`) —
/// see `div_round_half_away`.
///
/// # Panics
///
/// Panics on `dc_scaler_x == 0`; [`dc_scaler`] never returns zero.
pub fn predict_intra_dc(
    pqfx_dc: i32,
    direction: DcPredictionDirection,
    fa_dc: i32,
    fc_dc: i32,
    dc_scaler_x: u32,
) -> i32 {
    assert!(dc_scaler_x > 0, "dc_scaler_x must be > 0");
    let chosen = match direction {
        DcPredictionDirection::FromAbove => fc_dc,
        DcPredictionDirection::FromLeft => fa_dc,
    };
    pqfx_dc + div_round_half_away(chosen, dc_scaler_x as i32)
}

/// §4.1 `//` operator: integer division with rounding to the nearest
/// integer, half-integer values rounded away from zero (`3//2 == 2`,
/// `-3//2 == -2`). `d` must be positive.
#[inline]
fn div_round_half_away(n: i32, d: i32) -> i32 {
    debug_assert!(d > 0);
    if n >= 0 {
        (n + d / 2) / d
    } else {
        -((-n + d / 2) / d)
    }
}

/// Reconstruct the §7.4.3.3 first column of quantised AC coefficients
/// `QFX[1..=7][0]` when the §7.4.3.1 direction is `A` (left).
///
/// ```text
/// QFX[v][0] = PQFX[v][0] + (QFA[v][0] * QpA) // QpX     v = 1 to 7
/// ```
///
/// If `qfa_col` is `None` — block `A` is outside the VOP / video
/// packet — all prediction coefficients are taken as zero and the
/// function returns `pqfx_col` unchanged (§7.4.3.3).
///
/// # Panics
///
/// Panics on `qp_x == 0`.
pub fn predict_intra_ac_column(
    pqfx_col: [i32; 7],
    qfa_col: Option<[i32; 7]>,
    qp_a: u32,
    qp_x: u32,
) -> [i32; 7] {
    assert!(qp_x > 0, "qp_x must be > 0");
    let Some(qfa) = qfa_col else {
        return pqfx_col;
    };
    let qp_a = qp_a as i32;
    let qp_x = qp_x as i32;
    let mut out = [0i32; 7];
    for v in 0..7 {
        out[v] = pqfx_col[v] + div_round_half_away(qfa[v] * qp_a, qp_x);
    }
    out
}

/// Reconstruct the §7.4.3.3 first row of quantised AC coefficients
/// `QFX[0][1..=7]` when the §7.4.3.1 direction is `C` (above).
///
/// ```text
/// QFX[0][u] = PQFX[0][u] + (QFC[0][u] * QpC) // QpX     u = 1 to 7
/// ```
///
/// Same out-of-bounds rule as [`predict_intra_ac_column`]: if
/// `qfc_row` is `None`, returns `pqfx_row` unchanged.
///
/// # Panics
///
/// Panics on `qp_x == 0`.
pub fn predict_intra_ac_row(
    pqfx_row: [i32; 7],
    qfc_row: Option<[i32; 7]>,
    qp_c: u32,
    qp_x: u32,
) -> [i32; 7] {
    assert!(qp_x > 0, "qp_x must be > 0");
    let Some(qfc) = qfc_row else {
        return pqfx_row;
    };
    let qp_c = qp_c as i32;
    let qp_x = qp_x as i32;
    let mut out = [0i32; 7];
    for u in 0..7 {
        out[u] = pqfx_row[u] + div_round_half_away(qfc[u] * qp_c, qp_x);
    }
    out
}

/// Apply the §7.4.3.4 saturation: clamp `QF[v][u]` to `[-2048, 2047]`.
///
/// "The quantised coefficients resulting from the DC and AC Prediction
/// are saturated to lie in the range \[-2048, 2047\]."
pub fn saturate_qf(value: i32) -> i32 {
    value.clamp(-2048, 2047)
}

/// Apply [`saturate_qf`] to every cell of an 8×8 block in place.
pub fn saturate_block(block: &mut [[i32; 8]; 8]) {
    for row in block.iter_mut() {
        for cell in row.iter_mut() {
            *cell = saturate_qf(*cell);
        }
    }
}


