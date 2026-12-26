//! §7.4.5 + Annex A inverse discrete cosine transform (IDCT) for one
//! 8×8 DCT coefficient block.
//!
//! The spec text in §7.4.5 simply says: "Once the DCT coefficients,
//! `F[u][v]` are reconstructed, the inverse DCT transform defined in
//! Annex A shall be applied to obtain the inverse transformed values,
//! `f[y][x]`. These values shall be saturated so that:
//! `-2^bits_per_pixel ≤ f[y][x] ≤ 2^bits_per_pixel - 1`, for all
//! `x, y`."
//!
//! Annex A.1 gives the orthonormal 8×8 IDCT directly:
//!
//! ```text
//!                 2  N-1 N-1                       (2x + 1)uπ     (2y + 1)vπ
//!     f(x, y) =  --- ∑    ∑   C(u) C(v) F(u, v) cos ----------- cos -----------
//!                 N  u=0  v=0                          2N             2N
//!
//!     with  N = 8,  C(0) = 1/√2,  C(k) = 1 for k ≠ 0.
//! ```
//!
//! Annex A.1 then defers the accuracy requirements to IEEE Std
//! 1180-1990 with two normative deviations (the test-set parameters in
//! §3.2 and the per-pixel "peak error ≤ 1" tolerance in §3.3). It does
//! NOT prescribe a specific factorisation; any process whose output
//! satisfies the §3.3 tolerance against the saturated mathematical
//! integer-number IDCT is conformant. The §7.4.4.5 mismatch-control
//! step on `F[7][7]` already gives the bitstream side enough latitude
//! that the IDCT itself can be evaluated in a wider intermediate type
//! (the standard practice that 1180-1990 was written around).
//!
//! Implementation: we evaluate the 2-D IDCT as two passes of the 1-D
//! 8-point IDCT (row pass, then column pass) using `f64` intermediates
//! against a pre-computed cosine-table `COS[u][x] = cos((2x+1)uπ/16)`,
//! then round the final value to the nearest integer and saturate to
//! `[-2^bpp, 2^bpp - 1]` per §7.4.5. `f64` mantissa precision (53 bits)
//! is more than enough headroom against the §7.4.4.4 coefficient range
//! (`[-2^(bpp+3), 2^(bpp+3) - 1]`, so ≤ 20 bits at `bpp = 12`).
//!
//! The math is plain Annex A — no library or third-party
//! transcription. The cosine table is generated at runtime by
//! `f64::cos` on multiples of π/16. The output type sits in `i32` to
//! match the rest of the §7.4.x pipeline (`InverseQuantContext` outputs
//! `[[i32; 8]; 8]`).
//!
//! ## Lint allowance
//!
//! `#![allow(clippy::needless_range_loop)]` applies to the whole
//! module. Every loop in this file is the Annex A.1 sum `Σ_{u, v}`
//! whose index `(v, u)` (or `(x, y)`) tracks the spec notation
//! directly. Rewriting as `.iter().enumerate()` over the outer
//! dimension would obscure the spec correspondence with no measurable
//! benefit.


use crate::float_ext::FloatExt as _;
use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
const N: usize = 8;

/// Pre-computed 1-D cosine table: `COS[u][x] = cos((2x + 1) * u * π / (2 * N))`
/// for `N = 8`. Lazy-initialised on first use.
///
/// Used by both passes of the separable 2-D IDCT.
/// `cos(kπ/16)` for `k = 0..=8`, each the **correctly-rounded**
/// nearest-`f64` to the mathematical value (`k == 4` is exactly
/// `1/√2`, `k == 8` exactly `0`). Compile-time literals instead of
/// runtime `f64::cos`: libm implementations differ by an ulp across
/// platforms, and both the conformance pins and the encoder's closed
/// decode loop need the transform byte-deterministic everywhere.
pub(crate) const COS_K_PI_16: [f64; 9] = [
    1.0,
    0.980_785_280_403_230_4,
    0.923_879_532_511_286_7,
    0.831_469_612_302_545_2,
    core::f64::consts::FRAC_1_SQRT_2,
    0.555_570_233_019_602_2,
    0.382_683_432_365_089_8,
    0.195_090_322_016_128_28,
    0.0,
];

/// Build `COS[u][x] = cos((2x + 1)uπ / 16)` from [`COS_K_PI_16`] via
/// the quarter-wave symmetry of the cosine (`m = (2x+1)·u mod 32`;
/// the four quadrants map onto `±COS_K_PI_16[k]`). Sign flips and
/// copies only — every value stays correctly rounded.
pub(crate) fn cos_table() -> &'static [[f64; N]; N] {
    use crate::once::OnceLock;
    static TABLE: OnceLock<[[f64; N]; N]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [[0.0f64; N]; N];
        for (u, row) in table.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                let m = ((2 * x + 1) * u) % 32;
                *cell = match m {
                    0..=8 => COS_K_PI_16[m],
                    9..=16 => -COS_K_PI_16[16 - m],
                    17..=24 => -COS_K_PI_16[m - 16],
                    _ => COS_K_PI_16[32 - m],
                };
            }
        }
        table
    })
}

/// `C(k)` from Annex A.1: `1/√2` when `k == 0`, `1` otherwise.
#[inline]
fn c(k: usize) -> f64 {
    if k == 0 {
        core::f64::consts::FRAC_1_SQRT_2
    } else {
        1.0
    }
}

/// §7.4.5 saturation bounds for `f[y][x]` given `bits_per_pixel`.
///
/// Returns `(lo, hi)` where `lo = -2^bits_per_pixel` and
/// `hi = 2^bits_per_pixel - 1`. With the default `bits_per_pixel = 8`
/// this gives `(-256, 255)` — note that this is the §7.4.5 *output*
/// range, which is one bit wider on the negative side than the
/// `[0, 255]` pixel-space clip eventually applied at the end of §6.3.2
/// after the prediction add.
///
/// # Panics
///
/// Panics if `bits_per_pixel` exceeds 30; `2^31` would overflow `i32`.
#[inline]
pub fn idct_saturation_bounds(bits_per_pixel: u32) -> (i32, i32) {
    assert!(
        bits_per_pixel < 31,
        "bits_per_pixel = {bits_per_pixel} is out of range"
    );
    let mag = 1i32 << bits_per_pixel;
    (-mag, mag - 1)
}

/// §7.4.5 saturation applied to a single transformed sample.
#[inline]
pub fn saturate_idct_sample(value: i32, bits_per_pixel: u32) -> i32 {
    let (lo, hi) = idct_saturation_bounds(bits_per_pixel);
    value.clamp(lo, hi)
}

/// Annex A.1 1-D 8-point orthonormal IDCT.
///
/// `input[u]` is `F(u)` (the 1-D coefficient at index `u`); `output[x]`
/// is the spatial value at index `x`. The transform is:
///
/// ```text
///                √(2/N) Σ_u C(u) F(u) cos((2x + 1)uπ / (2N))
/// ```
///
/// (`√(2/N)` is the orthonormal scaling that makes the transform its
/// own inverse; combined with `C(0) = 1/√2` the DC contribution
/// reduces to `F(0) / √N`.)
#[inline]
fn idct_1d(input: &[f64; N]) -> [f64; N] {
    let cos = cos_table();
    let scale = 0.5; // sqrt(2/8), exact
    // Each output accumulates its terms in ascending `u`, exactly as
    // the defining sum reads; the loops are nested `u`-outer so the
    // eight accumulators advance together, and a zero input (whose
    // term is an exact zero) is skipped. Neither changes any
    // accumulated value.
    let mut output = [0.0f64; N];
    for u in 0..N {
        if input[u] == 0.0 {
            continue;
        }
        let term = c(u) * input[u];
        for x in 0..N {
            output[x] += term * cos[u][x];
        }
    }
    for value in &mut output {
        *value *= scale;
    }
    output
}

/// The defining double loop of [`idct_1d`], kept as the bit-identity
/// reference for the restructured evaluation.
#[cfg(test)]
fn idct_1d_reference(input: &[f64; N]) -> [f64; N] {
    let cos = cos_table();
    let scale = 0.5; // sqrt(2/8), exact
    let mut output = [0.0f64; N];
    for x in 0..N {
        let mut acc = 0.0f64;
        for u in 0..N {
            acc += c(u) * input[u] * cos[u][x];
        }
        output[x] = scale * acc;
    }
    output
}

/// Annex A.1 8×8 orthonormal inverse DCT followed by §7.4.5 saturation.
///
/// `coefficients[v][u]` is `F[v][u]` (the §7.4.4 reconstructed DCT
/// coefficient block). The function returns `f[y][x]` rounded to the
/// nearest integer and clamped to `[-2^bpp, 2^bpp - 1]` per the §7.4.5
/// closing sentence.
///
/// The computation is a straightforward two-pass separable IDCT (row
/// pass over `u`, column pass over `v`) in `f64`, then rounded to the
/// nearest integer. A mathematically exact half-integer (detected
/// within `HALF_INTEGER_TOLERANCE`, so the `f64` evaluation error
/// cannot tip it either way) rounds away from zero, the §4 convention
/// for half-integers; [`idct_8x8_rounded`] selects the alternative.
pub fn idct_8x8(coefficients: &[[i32; 8]; 8], bits_per_pixel: u32) -> [[i32; 8]; 8] {
    idct_8x8_rounded(
        coefficients,
        bits_per_pixel,
        HalfIntegerRounding::AwayFromZero,
    )
}

/// How [`idct_8x8_rounded`] resolves a transformed value that lies
/// exactly half-way between two integers.
///
/// Annex A.1 bounds the IDCT only by accuracy (a peak error of 1
/// against the mathematical IDCT on the item-3 set, 2 on the IEEE
/// 1180 random sets), so either neighbour of an exact half-integer is
/// conformant. Exact halves are common, not a corner case: a DC-only
/// block evaluates to `F[0][0] / 8`, a half-integer whenever
/// `F[0][0] = dc_scaler · QF[0][0]` is congruent to 4 modulo 8 (Table
/// 7-1 `dc_scaler` values other than 8 and 16, i.e. most quantisers
/// above 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum HalfIntegerRounding {
    /// Away from zero — the convention ISO/IEC 14496-2 §4 states for
    /// its `//` operator ("Half-integer values are rounded away from
    /// zero unless otherwise specified"). The default, spec-literal
    /// decode.
    #[default]
    AwayFromZero,
    /// To the even neighbour — the ecosystem-compat choice
    /// ([`crate::compat`]): black-box reference decodes resolve every
    /// exact half-integer of a DC-only block to the even neighbour
    /// (202.5 → 202, 166.5 → 166, 203.5 → 204).
    ToEven,
}

/// The §7.4.5 inverse transform a decode path applies to one
/// dequantised block.
///
/// Annex A admits any transform within its accuracy tolerance; two are
/// implemented. [`BlockTransform::Exact`] is the mathematical Annex A.1
/// transform rounded to nearest (the default, with its half-integer
/// rule); [`BlockTransform::VariantRc`] is the integer row–column
/// transform of [`crate::variant_rc`], which has no ties and therefore
/// no rounding rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockTransform {
    /// [`idct_8x8_rounded`] with the given half-integer rule.
    Exact(HalfIntegerRounding),
    /// [`crate::variant_rc::idct_8x8_variant_rc`].
    VariantRc,
}

impl Default for BlockTransform {
    fn default() -> Self {
        Self::SPEC
    }
}

impl BlockTransform {
    /// The literal-spec default: the exact transform, half-integers
    /// away from zero.
    pub const SPEC: Self = Self::Exact(HalfIntegerRounding::AwayFromZero);

    /// Inverse-transform `coefficients[v][u]` and saturate to
    /// `[-2^bits_per_pixel, 2^bits_per_pixel - 1]`.
    #[inline]
    pub fn apply(self, coefficients: &[[i32; 8]; 8], bits_per_pixel: u32) -> [[i32; 8]; 8] {
        match self {
            Self::Exact(rounding) => idct_8x8_rounded(coefficients, bits_per_pixel, rounding),
            Self::VariantRc => crate::variant_rc::idct_8x8_variant_rc(coefficients, bits_per_pixel),
        }
    }
}

/// Distance from one half below which a transformed `f64` value is
/// treated as an exact half-integer. A true half-integer comes out of
/// the two `f64` passes within a few hundred ulps of the value
/// (magnitudes stay below `2^12`, so under `1e-10`); a value that is
/// not a half-integer but lies within `1e-8` of one is far rarer than
/// one sample per million and is equally conformant either way.
const HALF_INTEGER_TOLERANCE: f64 = 1e-8;

/// Round `value` to the nearest integer, resolving exact
/// half-integers (within [`HALF_INTEGER_TOLERANCE`]) per `rounding`.
#[inline]
fn round_to_integer(value: f64, rounding: HalfIntegerRounding) -> i32 {
    // Cast-based floor: IDCT outputs are bounded by a few thousand, and
    // libm floor/round calls dominated this path on UEFI. Exact for
    // every finite value in i32 range.
    let trunc = value as i32;
    let below = if value < trunc as f64 { trunc - 1 } else { trunc } as f64;
    if (value - below - 0.5).abs() < HALF_INTEGER_TOLERANCE {
        let below = below as i32;
        return match rounding {
            HalfIntegerRounding::AwayFromZero => {
                if below >= 0 {
                    below + 1
                } else {
                    below
                }
            }
            HalfIntegerRounding::ToEven => below + (below & 1),
        };
    }
    if value - below >= 0.5 { below as i32 + 1 } else { below as i32 }
}

/// [`idct_8x8`] with an explicit [`HalfIntegerRounding`] for the
/// final round-to-integer step (the transform itself is identical).
pub fn idct_8x8_rounded(
    coefficients: &[[i32; 8]; 8],
    bits_per_pixel: u32,
    rounding: HalfIntegerRounding,
) -> [[i32; 8]; 8] {
    // Row pass: 1-D IDCT on each row of F (varying u for each fixed v).
    let mut row_out = [[0.0f64; N]; N];
    let mut row_coded = [false; N];
    for v in 0..N {
        // An all-zero coefficient row transforms to zeros.
        if coefficients[v] == [0i32; N] {
            continue;
        }
        row_coded[v] = true;
        let mut row_in = [0.0f64; N];
        for u in 0..N {
            row_in[u] = coefficients[v][u] as f64;
        }
        row_out[v] = idct_1d(&row_in);
    }

    // Column pass: 1-D IDCT on each column of the row-pass output
    // (varying v for each fixed x). The eight columns advance
    // together: every `full[y][x]` accumulates its terms
    // `c(v) · row_out[v][x] · cos[v][y]` in ascending `v`, exactly the
    // per-column sum, and a row of the row pass that is entirely zero
    // (its terms are exact zeros) is skipped.
    let cos = cos_table();
    let scale = 0.5; // sqrt(2/8), exact
    let mut full = [[0.0f64; N]; N];
    for v in 0..N {
        if !row_coded[v] {
            continue;
        }
        let cv = c(v);
        let mut term = [0.0f64; N];
        for x in 0..N {
            term[x] = cv * row_out[v][x];
        }
        for y in 0..N {
            let k = cos[v][y];
            for x in 0..N {
                full[y][x] += term[x] * k;
            }
        }
    }
    for row in &mut full {
        for value in row {
            *value *= scale;
        }
    }

    // §7.4.5 rounding (§4.1 round-to-nearest) + saturation.
    let (lo, hi) = idct_saturation_bounds(bits_per_pixel);
    let mut out = [[0i32; 8]; 8];
    for y in 0..N {
        for x in 0..N {
            out[y][x] = round_to_integer(full[y][x], rounding).clamp(lo, hi);
        }
    }
    out
}


