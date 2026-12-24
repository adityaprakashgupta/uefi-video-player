//! Inverse Shape-Adaptive DCT (SA-DCT) — Annex A §A.3.2, steps I-S2..I-S5.
//!
//! When a block belongs to a non-rectangular VOP with `sadct_disable == 0`
//! and `opaque_pels < 64`, the textbook 8×8 inverse DCT (Annex A §A.1) is
//! replaced by the **inverse SA-DCT** (§7.3.5, Table 7-2). The SA-DCT
//! reconverts the inverse-quantised coefficients `F[v][u]` — laid out in
//! the `PQF[v][u]` packing produced by the §7.4.2 modified inverse scan
//! (see [`crate::scan`]) — back into the decoded texture `f[y][x]`, using
//! only the opaque samples described by the decoded binary shape
//! `f_shape[y][x]`.
//!
//! The inverse SA-DCT is a *separable, shape-adaptive* transform built
//! from variable-length one-dimensional inverse DCTs:
//!
//! * **I-S1** derives the auxiliary shape parameters `coeff_width[v]`,
//!   `shift_shape[y][x]` and `pels_height[x]` from `f_shape[y][x]`. The
//!   `coeff_width[]` / `opaque_pels` halves already live in
//!   [`crate::scan::ShapeParams`] (they feed the modified inverse scan);
//!   this module recomputes the full set locally from the same
//!   `f_shape[y][x]` so that the transform has a single source of truth.
//! * **I-S2** runs, for every row `v` with `coeff_width[v] != 0`, an
//!   `coeff_width[v]`-point inverse DCT over the first `coeff_width[v]`
//!   coefficients of `F[v][u]`, producing `shift_intermediate[v][x]`.
//! * **I-S3** re-shifts each row of `shift_intermediate[v][·]` from the
//!   left-packed position back to the original column positions defined
//!   by `shift_shape[v][x]`, yielding `F_intermediate[v][x]`.
//! * **I-S4** runs, for every column `x` with `pels_height[x] != 0`, a
//!   `pels_height[x]`-point inverse DCT over the first `pels_height[x]`
//!   intermediate coefficients `F_intermediate[v][x]`, producing
//!   `shift_texture[y][x]`.
//! * **I-S5** re-shifts each column of `shift_texture[·][x]` from the
//!   top-packed position back to the original row positions defined by
//!   `f_shape[y][x]`, yielding the decoded texture `f[y][x]`.
//!
//! Per Annex A NOTE 3 the entire transform runs in floating point; the
//! input coefficients are 12-bit integers in `[-2048, 2047]` and the
//! output is rounded to the nearest integer (half-away-from-zero,
//! matching §4.1 and [`crate::idct::idct_8x8`]). Transparent positions
//! (`f_shape[y][x] == 0`) carry no reconstructed texture and are left at
//! the caller-supplied fill (this module returns `0` there).
//!
//! ## Spec transcription notes
//!
//! The ISO/IEC 14496-2:2004 listing of I-S3 / I-S5 contains two obvious
//! typos that this module corrects to the unambiguous intent:
//!
//! * I-S3 reads `…=shift_intermediate[v][coff_count]`; `coff_count` is
//!   the loop's `coeff_count`.
//! * I-S5 reads `f[y][x]=shift_texture[x]` (missing the `[pels_count]`
//!   row index); the value re-shifted is `shift_texture[pels_count][x]`,
//!   the next top-packed pel of column `x`, exactly mirroring the I-S1 /
//!   forward-S1 vertical shift.
//!
//! ## References
//!
//! * Annex A §A.3.2 — *Definition of Inverse SA-DCT* (steps I-S1..I-S5).
//! * §7.3.5 / Table 7-2 — the transform-selection decision rule.
//! * §7.4.2 / [`crate::scan`] — the modified inverse scan that produces
//!   the `PQF[v][u]` (= `F[v][u]`) layout consumed here.

use crate::float_ext::FloatExt as _;
use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::sample_padding::SamplePresence;

/// Shape parameters of an 8×8 block needed by the inverse SA-DCT, derived
/// from the decoded binary shape `f_shape[y][x]` per Annex A §A.3.2 step
/// I-S1.
///
/// This is the *full* I-S1 output: in addition to the `coeff_width[v]` /
/// `opaque_pels` pair exposed by [`crate::scan::ShapeParams`], it carries
/// `pels_height[x]` (opaque count per column) and `shift_shape[y][x]`
/// (the vertically top-packed binary mask) that steps I-S3..I-S5 need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SadctShape {
    /// `pels_height[x]` — opaque samples in column `x`, `0..=8`.
    pels_height: [u8; 8],
    /// `coeff_width[v]` — SA-DCT coefficients in row `v`, `0..=8`.
    coeff_width: [u8; 8],
    /// `shift_shape[y][x]` — the per-column top-packed opacity mask
    /// (`true` == opaque). Column `x` has its `pels_height[x]` opaque
    /// cells packed against `y = 0`.
    shift_shape: [[bool; 8]; 8],
}

impl SadctShape {
    /// I-S1: derive `pels_height[x]`, `coeff_width[v]` and
    /// `shift_shape[y][x]` from the decoded `f_shape[y][x]`.
    fn from_shape(f_shape: &[[SamplePresence; 8]; 8]) -> Self {
        let mut pels_height = [0u8; 8];
        let mut shift_shape = [[false; 8]; 8];
        // Per-column vertical shift: pack the opaque cells of each column
        // against the top into shift_shape, counting pels_height[x].
        for x in 0..8 {
            let mut pels_count = 0usize;
            for row in f_shape.iter() {
                if row[x].is_opaque() {
                    shift_shape[pels_count][x] = true;
                    pels_count += 1;
                }
            }
            pels_height[x] = pels_count as u8;
        }
        // coeff_width[v] = number of opaque cells in row v of shift_shape.
        let mut coeff_width = [0u8; 8];
        for (v, cw) in coeff_width.iter_mut().enumerate() {
            *cw = shift_shape[v].iter().filter(|&&c| c).count() as u8;
        }
        SadctShape {
            pels_height,
            coeff_width,
            shift_shape,
        }
    }
}

/// A shape-adaptive `n`-point inverse DCT (I-S2 / I-S4 kernel).
///
/// Computes, for the first `n` inputs `input[0..n]`:
///
/// ```text
///   out[k] = √(2/n) · Σ_{u=0}^{n-1} C(u) · cos(u·(k+0.5)·π/n) · input[u]
/// ```
///
/// with `C(0) = √0.5`, `C(u>0) = 1`, exactly mirroring the Annex A
/// §A.3.2 pseudo-C inner loops. `n` must be in `1..=8`; the result rows
/// `out[n..8]` are left at zero. This is the SA-DCT 1-D kernel: the same
/// orthonormal `√(2/N)` normalisation as the standard IDCT, but with `N`
/// taken from the shape parameter rather than fixed at 8.
#[inline]
fn sadct_idct_1d(input: &[f64; 8], n: usize) -> [f64; 8] {
    debug_assert!((1..=8).contains(&n));
    let scaling = (2.0_f64 / n as f64).sqrt();
    let mut out = [0.0f64; 8];
    for (k, slot) in out.iter_mut().enumerate().take(n) {
        let mut acc = 0.0f64;
        for (u, &coef) in input.iter().enumerate().take(n) {
            let c0 = if u == 0 { 0.5_f64.sqrt() } else { 1.0 };
            let dct_n =
                c0 * (u as f64 * (k as f64 + 0.5) * (core::f64::consts::PI / n as f64)).cos();
            acc += scaling * dct_n * coef;
        }
        *slot = acc;
    }
    out
}

/// Round a reconstructed sample to the nearest integer, half-away-from-zero
/// (§4.1), matching the rounding used by [`crate::idct::idct_8x8`].
#[inline]
fn round_sample(value: f64) -> i32 {
    if value >= 0.0 {
        (value + 0.5).floor() as i32
    } else {
        (value - 0.5).ceil() as i32
    }
}

/// Apply the inverse SA-DCT (Annex A §A.3.2 steps I-S2..I-S5) to a single
/// 8×8 block.
///
/// * `pqf` is the inverse-quantised coefficient block `F[v][u]` in the
///   `PQF[v][u]` packing produced by the §7.4.2 modified inverse scan:
///   row `v` carries `coeff_width[v]` meaningful coefficients left-packed
///   at `u < coeff_width[v]`, all other positions zero.
/// * `f_shape` is the decoded binary shape `f_shape[y][x]` of the block.
///
/// The return value is the decoded texture `f[y][x]` rounded to the
/// nearest integer; positions outside the shape (`f_shape[y][x]`
/// transparent) are returned as `0`.
///
/// Caller-applied saturation/clip (e.g. §7.4.5) and the prediction add
/// are *not* performed here — this routine returns the raw inverse
/// transform output, exactly like [`crate::idct::idct_8x8`] returns
/// before any reconstruction add.
pub fn inverse_sadct(pqf: &[[i32; 8]; 8], f_shape: &[[SamplePresence; 8]; 8]) -> [[i32; 8]; 8] {
    let (f, _shape) = inverse_sadct_float(pqf, f_shape);
    let mut out = [[0i32; 8]; 8];
    for (y, row) in f.iter().enumerate() {
        for (x, &val) in row.iter().enumerate() {
            out[y][x] = round_sample(val);
        }
    }
    out
}

/// The floating-point core of the inverse SA-DCT (steps I-S1..I-S5),
/// returning the *unrounded* decoded texture `f[y][x]` alongside the
/// I-S1 [`SadctShape`].
///
/// This is the building block both [`inverse_sadct`] (which rounds the
/// result) and [`inverse_delta_dc_sadct`] (which applies the Annex A
/// §A.4.2 ∆DC pre-/post-processing) sit on. Per Annex A NOTE 2 the entire
/// transform runs in floating point and the rounding to integers happens
/// only at the very end, so the ∆DC correction in I-∆S3 / I-∆S4 must be
/// computed against these unrounded `f[y][x]` values. Transparent
/// positions (`f_shape[y][x]` transparent) are returned as `0.0`.
fn inverse_sadct_float(
    pqf: &[[i32; 8]; 8],
    f_shape: &[[SamplePresence; 8]; 8],
) -> ([[f64; 8]; 8], SadctShape) {
    let shape = SadctShape::from_shape(f_shape);

    // I-S2: per-row coeff_width[v]-point inverse DCT over F[v][0..cw].
    // shift_intermediate[v][x] for x in 0..coeff_width[v].
    let mut shift_intermediate = [[0.0f64; 8]; 8];
    for v in 0..8 {
        let cw = shape.coeff_width[v] as usize;
        if cw == 0 {
            // Per the spec loop `(v<8) && (coeff_width[v]!=0)` the row
            // scan stops at the first empty row; because coeff_width is
            // monotonically non-increasing in v, all later rows are 0 too.
            break;
        }
        let mut row_in = [0.0f64; 8];
        for (u, slot) in row_in.iter_mut().enumerate().take(cw) {
            *slot = pqf[v][u] as f64;
        }
        shift_intermediate[v] = sadct_idct_1d(&row_in, cw);
    }

    // I-S3: re-shift each row of shift_intermediate from the left-packed
    // position back to the original column positions of shift_shape[v][x].
    let mut f_intermediate = [[0.0f64; 8]; 8];
    for (v, fi_row) in f_intermediate.iter_mut().enumerate() {
        let mut coeff_count = 0usize;
        for (x, slot) in fi_row.iter_mut().enumerate() {
            if shape.shift_shape[v][x] {
                *slot = shift_intermediate[v][coeff_count];
                coeff_count += 1;
            }
        }
    }

    // I-S4: per-column pels_height[x]-point inverse DCT over the first
    // pels_height[x] intermediate coefficients F_intermediate[v][x].
    let mut shift_texture = [[0.0f64; 8]; 8];
    for x in 0..8 {
        let ph = shape.pels_height[x] as usize;
        if ph == 0 {
            continue;
        }
        let mut col_in = [0.0f64; 8];
        for (v, slot) in col_in.iter_mut().enumerate().take(ph) {
            *slot = f_intermediate[v][x];
        }
        let col_out = sadct_idct_1d(&col_in, ph);
        for (y, &val) in col_out.iter().enumerate().take(ph) {
            shift_texture[y][x] = val;
        }
    }

    // I-S5: re-shift each column of shift_texture from the top-packed
    // position back to the original row positions of f_shape[y][x].
    let mut f = [[0.0f64; 8]; 8];
    for x in 0..8 {
        let mut pels_count = 0usize;
        for y in 0..8 {
            if f_shape[y][x].is_opaque() {
                f[y][x] = shift_texture[pels_count][x];
                pels_count += 1;
            }
        }
    }
    (f, shape)
}

/// Apply the inverse **∆DC-SA-DCT** (Annex A §A.4.2 steps I-∆S1..I-∆S4) to
/// a single 8×8 block.
///
/// ∆DC-SA-DCT is an extension of the plain inverse SA-DCT used for
/// intra-coded 8×8 blocks of a non-rectangular VOP when `opaque_pels < 64`
/// (the per-block transform-selection rule of §7.3.5 / Table 7-2). On the
/// encoder side the block mean is subtracted before the forward SA-DCT
/// (∆S1) and re-injected as a *scaled* `F[0][0] = 8·mean_value` (∆S3),
/// overwriting the redundant SA-DCT DC. The decoder must undo that:
///
/// * **I-∆S1** extracts `mean_value = F[0][0] / 8` and zeroes `F[0][0]`.
/// * **I-∆S2** runs the inverse SA-DCT (steps I-S1..I-S5) on the modified
///   coefficients via `inverse_sadct_float`.
/// * **I-∆S3** computes the ∆DC correction term that compensates the
///   systematic error from the overwritten (non-zero) SA-DCT DC:
///
///   ```text
///     check_sum = Σ_{x,y} bin_shape[y][x] · f[y][x]   (opaque samples)
///     sqrt_sum  = Σ_{x : pels_height[x] != 0} √pels_height[x]
///     corr_term = check_sum / sqrt_sum
///   ```
///
/// * **I-∆S4** adds the re-scaled mean and the per-column-weighted
///   correction back to every opaque sample:
///
///   ```text
///     f[y][x] += mean_value − corr_term / √pels_height[x]
///   ```
///
/// `pqf` is the inverse-quantised coefficient block `F[v][u]` in the
/// `PQF[v][u]` packing produced by the §7.4.2 modified inverse scan;
/// `f_shape` is the decoded binary shape. The return value is the decoded
/// texture `f[y][x]` rounded to the nearest integer (half-away-from-zero,
/// §4.1); transparent positions are returned as `0`.
///
/// Per Annex A NOTE 2 the entire transform — mean extraction, inverse
/// SA-DCT, correction term, and the final additions — runs in floating
/// point, with rounding to integers only at the very end.
pub fn inverse_delta_dc_sadct(
    pqf: &[[i32; 8]; 8],
    f_shape: &[[SamplePresence; 8]; 8],
) -> [[i32; 8]; 8] {
    // I-∆S1: extract the re-scaled mean value and zero F[0][0] before the
    // inverse SA-DCT runs (the SA-DCT DC carried here is the scaled mean,
    // not a transform coefficient).
    let mean_value = pqf[0][0] as f64 / 8.0;
    let mut modified = *pqf;
    modified[0][0] = 0;

    // I-∆S2: inverse SA-DCT on the modified coefficients (unrounded).
    let (mut f, shape) = inverse_sadct_float(&modified, f_shape);

    // I-∆S3: ∆DC correction term.
    //   check_sum = Σ bin_shape[y][x]·f[y][x] over opaque samples
    //   sqrt_sum  = Σ_{pels_height[x]!=0} √pels_height[x]
    let mut check_sum = 0.0f64;
    let mut sqrt_sum = 0.0f64;
    for x in 0..8 {
        let ph = shape.pels_height[x];
        if ph == 0 {
            continue;
        }
        sqrt_sum += (ph as f64).sqrt();
        for (y, row) in f.iter().enumerate() {
            if f_shape[y][x].is_opaque() {
                check_sum += row[x];
            }
        }
    }
    // sqrt_sum is non-zero whenever the block has any opaque column, which
    // is guaranteed for an opaque_pels < 64 block carrying texture; guard
    // the degenerate all-transparent input so corr_term stays finite.
    let corr_term = if sqrt_sum != 0.0 {
        check_sum / sqrt_sum
    } else {
        0.0
    };

    // I-∆S4: add the re-scaled mean and the per-column-weighted correction
    // back to every opaque sample, then round to integers.
    let mut out = [[0i32; 8]; 8];
    for x in 0..8 {
        let ph = shape.pels_height[x];
        if ph == 0 {
            continue;
        }
        let weight = mean_value - corr_term / (ph as f64).sqrt();
        for (y, f_row) in f.iter_mut().enumerate() {
            if f_shape[y][x].is_opaque() {
                f_row[x] += weight;
                out[y][x] = round_sample(f_row[x]);
            }
        }
    }
    out
}


