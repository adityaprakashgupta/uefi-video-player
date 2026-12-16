//! §7.4.4 inverse quantisation for 8×8 DCT coefficient blocks.
//!
//! This module implements every numerically-distinct sub-section of
//! ISO/IEC 14496-2:2004 §7.4.4 except for the §7.4.4.5 mismatch
//! control (which is fused into [`inverse_quant_method1`] because its
//! per-coefficient sum has to be computed in the same pass as the
//! per-coefficient arithmetic + saturation;
//! [`inverse_quant_method1_no_mismatch`] is the toggle-free sibling
//! the ecosystem-compat intra path uses — see [`crate::compat`]):
//!
//! * §7.4.4.1.1 — intra DC reconstruction `F''[0][0] = dc_scaler *
//!   QF[0][0]`.
//! * §7.4.4.1.2 — first inverse quantisation method ("method 1",
//!   `quant_type == 1`), the matrix-using path with separate intra /
//!   non-intra formulas. The matrix-free DC coefficient of an intra
//!   block is handled by §7.4.4.1.1.
//! * §7.4.4.2.1 — second inverse quantisation method ("method 2",
//!   `quant_type == 0`), the matrix-free path with separate
//!   odd / even `quantiser_scale` formulas. The DC of an intra block
//!   is *also* handled by §7.4.4.1.1 per §7.4.4.2's "is quantised
//!   using the same method as in the first inverse quantisation
//!   method" sentence.
//! * §7.4.4.4 — saturation of `F''[v][u]` to
//!   `[-2^(bits_per_pixel + 3), 2^(bits_per_pixel + 3) - 1]`.
//! * §7.4.4.5 — mismatch control. The block sum's parity gates a
//!   one-bit toggle on `F[7][7]`; only applicable to method 1.
//! * §7.4.4.6 — summary of method-1 quantiser process. The
//!   [`inverse_quant_method1`] entry point implements this pseudo-code
//!   verbatim (with the bracketing reshuffle that the spec text
//!   itself allows under "any process numerically equivalent to").
//!
//! Notes:
//! * The §7.4.4.3 "non-linear inverse DC quantisation" sub-section is
//!   the Table 7-1 `dc_scaler` that already lives in
//!   [`crate::predictor::dc_scaler`]; this module re-uses that
//!   function for the intra DC path.
//! * Both the §7.4.4.6 pseudo-code's `/` and the §7.4.4.1.2 NOTE
//!   confirm the `/` operator is the §4.1 "integer division with
//!   truncation of the result toward zero" — Rust's `/` on signed
//!   integers matches.
//! * `Sign(x)` per §4.1 is `+1` for `x >= 0` and `-1` for `x < 0`
//!   (note that `Sign(0) == 1`). It never enters the method-1
//!   formula for `QF[v][u] == 0` because that branch short-circuits
//!   to `F''[v][u] = 0`.
//! * `bits_per_pixel` comes from §6.3.3 — default 8 (the `not_8_bit
//!   == 0` path), valid range 4..=12 (`not_8_bit == 1`). This module
//!   accepts any value up to 28 to leave headroom for the `+3`
//!   saturation exponent without overflowing `i32`.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::predictor::dc_scaler;
use crate::texture::DcComponent;

/// One §7.4.4 inverse-quantisation context for a single 8×8 block.
///
/// Bundles the per-block scalars the §7.4.4.6 summary pseudo-code
/// reads to keep call-sites readable. Per-coefficient inputs are the
/// quantisation matrix `w` (`W[0]` for intra, `W[1]` for non-intra
/// per §7.4.4.1.2) and the 8×8 `QF[v][u]` array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InverseQuantContext {
    /// `true` if the macroblock owning this block is an intra
    /// macroblock. Selects:
    ///
    /// * the §7.4.4.1.1 DC formula (only when this block's `(v, u) =
    ///   (0, 0)` cell is being processed),
    /// * the `k = 0` branch in method 1 (per §7.4.4.1.2 / §7.4.4.6),
    /// * the `W[0]` matrix in method 1 (intra) vs `W[1]` (non-intra).
    pub macroblock_intra: bool,
    /// The current block's component, used by [`dc_scaler`] when the
    /// `(0, 0)` coefficient of an intra block is reconstructed.
    /// Ignored when `macroblock_intra == false`.
    pub component: DcComponent,
    /// The §6.2.5 `quantiser_scale` after `dquant` / `dbquant`
    /// adjustment, in the §7.4.4 spec's `quantiser_scale` slot. Valid
    /// range `1..=31` when `not_8_bit == 0` (§7.4.4.1.2), or
    /// `1..=2^quant_precision - 1` when `not_8_bit == 1` (§7.4.4.2).
    pub quantiser_scale: u32,
    /// `bits_per_pixel` from §6.3.3 — default 8, valid range 4..=12.
    /// Used by §7.4.4.4 saturation.
    pub bits_per_pixel: u32,
    /// `short_video_header == 1` selects the fixed `dc_scaler = 8`
    /// path of §7.4.4.3 for the DC coefficient of intra blocks; per
    /// §7.4.4.1.1 / §7.4.4.3, otherwise [`dc_scaler`] (Table 7-1) is
    /// used.
    pub short_video_header: bool,
}

/// §7.4.4.4 saturation bounds for `F'[v][u]` given `bits_per_pixel`.
///
/// Returns `(lo, hi)` where `lo = -2^(bits_per_pixel + 3)` and
/// `hi = 2^(bits_per_pixel + 3) - 1`. Caller-side clamps use these
/// directly via [`i32::clamp`].
///
/// # Panics
///
/// Panics if `bits_per_pixel` exceeds 28; `2^31` would overflow `i32`.
#[inline]
pub fn saturation_bounds(bits_per_pixel: u32) -> (i32, i32) {
    assert!(
        bits_per_pixel < 29,
        "bits_per_pixel = {bits_per_pixel} is out of range"
    );
    let mag = 1i32 << (bits_per_pixel + 3);
    (-mag, mag - 1)
}

/// §7.4.4.4 saturation applied to a single coefficient.
#[inline]
pub fn saturate_fprime(value: i32, bits_per_pixel: u32) -> i32 {
    let (lo, hi) = saturation_bounds(bits_per_pixel);
    value.clamp(lo, hi)
}

/// §7.4.4.1.1 intra DC reconstruction: `F''[0][0] = dc_scaler * QF[0][0]`.
///
/// When `short_video_header == 1`, `dc_scaler` is fixed at 8 per
/// §7.4.4.3 + §7.4.1.1; otherwise Table 7-1 is consulted via
/// [`dc_scaler`].
///
/// # Panics
///
/// Panics on `quantiser_scale == 0` when `short_video_header == 0`.
#[inline]
pub fn inverse_quant_intra_dc(
    qf00: i32,
    component: DcComponent,
    quantiser_scale: u32,
    short_video_header: bool,
) -> i32 {
    let scaler = if short_video_header {
        8
    } else {
        dc_scaler(component, quantiser_scale) as i32
    };
    scaler * qf00
}

/// §7.4.4.2.1 method-2 reconstruction for one *non-DC* coefficient
/// (or the DC of a non-intra block).
///
/// ```text
///   if QF[v][u] == 0                       -> F''[v][u] = 0
///   else if quantiser_scale is odd         -> F''[v][u] = (2*|QF| + 1) * quantiser_scale
///   else                                   -> F''[v][u] = (2*|QF| + 1) * quantiser_scale - 1
///   F''[v][u] *= Sign(QF[v][u])            // §7.4.4.2.1 trailing sentence
/// ```
///
/// The "Sign incorporation" sentence in §7.4.4.2.1 says "The sign of
/// `QF[v][u]` is then incorporated to obtain `F''[v][u]`: `F''[v][u]` =
/// Sign(`QF[v][u]`) * |`F''[v][u]`|." The intermediate magnitude is
/// computed on `|QF|`.
///
/// # Panics
///
/// Panics on `quantiser_scale == 0`.
#[inline]
pub fn inverse_quant_method2_coef(qf: i32, quantiser_scale: u32) -> i32 {
    assert!(quantiser_scale > 0, "quantiser_scale must be > 0");
    if qf == 0 {
        return 0;
    }
    let abs_qf = qf.unsigned_abs() as i32;
    let qs = quantiser_scale as i32;
    let magnitude = if qs % 2 == 1 {
        (2 * abs_qf + 1) * qs
    } else {
        (2 * abs_qf + 1) * qs - 1
    };
    if qf < 0 { -magnitude } else { magnitude }
}

/// Apply §7.4.4.2 (method 2) end-to-end to one 8×8 block.
///
/// Per §7.4.4.2 first paragraph, the DC coefficient of an intra block
/// uses §7.4.4.1.1 (the same method 1 DC formula); every other
/// coefficient uses §7.4.4.2.1. Each `F''[v][u]` is then saturated
/// per §7.4.4.4. Mismatch control (§7.4.4.5) is method 1-only.
///
/// # Panics
///
/// Panics on `ctx.quantiser_scale == 0`.
pub fn inverse_quant_method2(qf: &[[i32; 8]; 8], ctx: InverseQuantContext) -> [[i32; 8]; 8] {
    assert!(ctx.quantiser_scale > 0, "quantiser_scale must be > 0");
    let (lo, hi) = saturation_bounds(ctx.bits_per_pixel);
    let mut out = [[0i32; 8]; 8];
    // §7.4.4.2.1 with the quantiser terms hoisted: |F''| =
    // (2·|QF| + 1) · quantiser_scale, minus one for an even scale;
    // zero stays zero.
    let qs = ctx.quantiser_scale as i32;
    let even = i32::from(qs % 2 == 0);
    for v in 0..8 {
        if qf[v] == [0i32; 8] {
            continue;
        }
        for u in 0..8 {
            let q = qf[v][u];
            if q != 0 {
                let magnitude = (2 * q.abs() + 1) * qs - even;
                out[v][u] = (if q < 0 { -magnitude } else { magnitude }).clamp(lo, hi);
            }
        }
    }
    if ctx.macroblock_intra {
        // The intra DC cell follows §7.4.4.1.1.
        out[0][0] = inverse_quant_intra_dc(
            qf[0][0],
            ctx.component,
            ctx.quantiser_scale,
            ctx.short_video_header,
        )
        .clamp(lo, hi);
    }
    out
}

/// §7.4.4.1.2 method-1 reconstruction for one non-DC coefficient.
///
/// Intra: `F''[v][u] = (QF[v][u] * W[0][v][u] * quantiser_scale * 2) / 16`.
/// Non-intra: `F''[v][u] = ((2*QF[v][u] + Sign(QF[v][u])) * W[1][v][u] * quantiser_scale) / 16`.
///
/// Both branches short-circuit to 0 when `QF[v][u] == 0` (the
/// §7.4.4.6 pseudo-code's first `if`); the caller-driven short-circuit
/// avoids invoking the Sign-of-zero branch on the non-intra side.
///
/// The `/` is §4.1 truncation-toward-zero division; Rust's `/` on
/// signed integers matches.
///
/// # Panics
///
/// Panics on `quantiser_scale == 0`.
#[inline]
pub fn inverse_quant_method1_coef(
    qf: i32,
    w: u8,
    quantiser_scale: u32,
    macroblock_intra: bool,
) -> i32 {
    assert!(quantiser_scale > 0, "quantiser_scale must be > 0");
    if qf == 0 {
        return 0;
    }
    let w = w as i32;
    let qs = quantiser_scale as i32;
    if macroblock_intra {
        (qf * w * qs * 2) / 16
    } else {
        // Sign(qf): +1 for qf >= 0, -1 for qf < 0. qf == 0 already
        // short-circuited above so the >= 0 branch always returns +1
        // (consistent with §4.1).
        let sign = if qf < 0 { -1 } else { 1 };
        ((2 * qf + sign) * w * qs) / 16
    }
}

/// Apply §7.4.4 (method 1) end-to-end to one 8×8 block, including
/// §7.4.4.4 saturation and §7.4.4.5 mismatch control.
///
/// This is a faithful Rust transcription of §7.4.4.6's pseudo-code:
///
/// 1. For every `(v, u)`, compute `F''[v][u]` via the §7.4.4.1.1 DC
///    formula (intra `(0,0)`) or [`inverse_quant_method1_coef`] (all
///    other cells).
/// 2. Saturate `F''[v][u]` to `[-2^(bpp+3), 2^(bpp+3) - 1]` to obtain
///    `F'[v][u]` (§7.4.4.4).
/// 3. Sum every `F'[v][u]`; if the sum is even, toggle the least
///    significant bit of `F'[7][7]` to obtain `F[7][7]` (§7.4.4.5).
///    Else `F = F'`.
///
/// `w` is `W[0]` (intra) or `W[1]` (non-intra) per §7.4.4.1.2; the
/// `(0, 0)` cell is ignored for intra blocks (DC path uses
/// [`dc_scaler`] instead).
///
/// # Panics
///
/// Panics on `ctx.quantiser_scale == 0`.
pub fn inverse_quant_method1(
    qf: &[[i32; 8]; 8],
    w: &[[u8; 8]; 8],
    ctx: InverseQuantContext,
) -> [[i32; 8]; 8] {
    inverse_quant_method1_impl(qf, w, ctx, true)
}

/// [`inverse_quant_method1`] **without** the §7.4.4.5 mismatch toggle
/// (steps 1–2 of the §7.4.4.6 pseudo-code only, so `F = F'`).
///
/// This is the ecosystem-compat intra path (see [`crate::compat`]):
/// black-box-observed reference decodes apply the method-1 mismatch
/// control to non-intra blocks only, so a compat-mode decode
/// reconstructs intra blocks through this entry while non-intra blocks
/// keep [`inverse_quant_method1`]. The spec text itself contains no
/// intra exemption — spec-mode decodes never call this function.
///
/// # Panics
///
/// Panics on `ctx.quantiser_scale == 0`.
pub fn inverse_quant_method1_no_mismatch(
    qf: &[[i32; 8]; 8],
    w: &[[u8; 8]; 8],
    ctx: InverseQuantContext,
) -> [[i32; 8]; 8] {
    inverse_quant_method1_impl(qf, w, ctx, false)
}

/// Shared §7.4.4.6 body: per-coefficient reconstruction + §7.4.4.4
/// saturation, with the §7.4.4.5 mismatch toggle gated by
/// `mismatch_control`.
fn inverse_quant_method1_impl(
    qf: &[[i32; 8]; 8],
    w: &[[u8; 8]; 8],
    ctx: InverseQuantContext,
    mismatch_control: bool,
) -> [[i32; 8]; 8] {
    assert!(ctx.quantiser_scale > 0, "quantiser_scale must be > 0");
    let (lo, hi) = saturation_bounds(ctx.bits_per_pixel);
    let mut f_prime = [[0i32; 8]; 8];
    let mut sum: i64 = 0;
    for v in 0..8 {
        for u in 0..8 {
            let f_pp = if ctx.macroblock_intra && u == 0 && v == 0 {
                inverse_quant_intra_dc(
                    qf[0][0],
                    ctx.component,
                    ctx.quantiser_scale,
                    ctx.short_video_header,
                )
            } else {
                inverse_quant_method1_coef(
                    qf[v][u],
                    w[v][u],
                    ctx.quantiser_scale,
                    ctx.macroblock_intra,
                )
            };
            let f_p = f_pp.clamp(lo, hi);
            f_prime[v][u] = f_p;
            sum += f_p as i64;
        }
    }
    // §7.4.4.5 mismatch control: if sum is even, toggle LSB of F[7][7].
    if mismatch_control && sum & 1 == 0 {
        // The spec's "if F'[7][7] is odd -> F[7][7] = F'[7][7] - 1;
        // else F[7][7] = F'[7][7] + 1" is equivalent to flipping the
        // LSB via XOR (NOTE 1 of §7.4.4.5).
        f_prime[7][7] ^= 1;
    }
    f_prime
}


