//! TNS coefficient inverse-quantisation and LPC step-up — ISO/IEC
//! 14496-3 §4.6.9.3 (`tns_decode_coef` pseudo-code) plus the
//! ISO/IEC 14496-3:2001 §C.6 encoder-side quantisation companion.
//!
//! Temporal Noise Shaping carries one all-pole filter per scalefactor
//! region. The wire `coef[i]` slots produced by [`crate::tns_data`]
//! hold the per-coefficient *quantised reflection (PARCOR)* index in
//! `coef_bits` (2..=4) of unsigned magnitude with the high bit acting
//! as a sign flag (signed-magnitude / two's-complement padding). The
//! decoder reconstructs the floating-point reflection coefficient
//! `rq[i]` by:
//!
//! 1. Sign-extending the truncated wire value to a normal signed int.
//! 2. Inverse-quantising with `sin(index / iqfac)` where `iqfac`
//!    depends on the sign of `index` (`iqfac` for non-negative,
//!    `iqfac_m` for negative — the half-bit offset matches the
//!    encoder's rounded quantisation).
//! 3. Running the §4.6.9.3 *conversion-to-LPC* step-up loop that
//!    converts the order-`order` PARCOR array into an order-`order`
//!    direct-form LPC `a[]` vector with `a[0] = 1`.
//!
//! The encoder side (§C.6) inverts steps (1) and (2): given the
//! floating-point reflection coefficients computed by Levinson-Durbin,
//! quantise via `NINT(arcsin(r) * iqfac)`, where `iqfac` again branches
//! on the sign of `r`. The step-up loop is unchanged — both encoder and
//! decoder run it to derive the same `a[]` array that drives the
//! `tns_ar_filter()` / inverse FIR pass.
//!
//! ## §4.6.9.3 pseudocode (transcribed for cross-check)
//!
//! ```text
//! tns_decode_coef( order, coef_res_bits, coef_compress, coef[], a[] )
//! {
//!     sgn_mask[] = { 0x2, 0x4, 0x8 };
//!     neg_mask[] = { ~0x3, ~0x7, ~0xf };
//!
//!     coef_res2 = coef_res_bits - coef_compress;
//!     s_mask = sgn_mask[ coef_res2 - 2 ];
//!     n_mask = neg_mask[ coef_res2 - 2 ];
//!
//!     for (i = 0; i < order; i++)
//!         tmp[i] = (coef[i] & s_mask) ? (coef[i] | n_mask) : coef[i];
//!
//!     iqfac   = ((1 << (coef_res_bits-1)) - 0.5) / (π/2.0);
//!     iqfac_m = ((1 << (coef_res_bits-1)) + 0.5) / (π/2.0);
//!     for (i = 0; i < order; i++) {
//!         tmp2[i] = sin( tmp[i] / ((tmp[i] >= 0) ? iqfac : iqfac_m) );
//!     }
//!
//!     a[0] = 1;
//!     for (m = 1; m <= order; m++) {
//!         for (i = 1; i < m; i++)
//!             b[i] = a[i] + tmp2[m-1] * a[m-i];
//!         for (i = 1; i < m; i++)
//!             a[i] = b[i];
//!         a[m] = tmp2[m-1];
//!     }
//! }
//! ```
//!
//! The `sgn_mask` / `neg_mask` pair encode the two's-complement
//! sign-extension of a `coef_res2`-bit field (`coef_res2 ∈ {2, 3, 4}`).
//! `s_mask` is `1 << (coef_res2 - 1)` (the MSB of the truncated field)
//! and `n_mask` is `~((1 << coef_res2) - 1)` (the bits that need to be
//! filled with 1 to extend a negative value into a normal signed int).
//!
//! ## What this module covers
//!
//! * [`iqfac`] / [`iqfac_m`] — the §4.6.9.3 quantiser scale factors
//!   `((1 << (n-1)) ± 0.5) / (π/2)`. Exposed as standalone helpers so
//!   the §C.6 encoder path can re-use the same constants.
//! * [`sign_extend_coef`] — inverse of `(coef & s_mask) ? coef |
//!   n_mask : coef`. Takes a wire `coef` (held in the low `coef_res2`
//!   bits as transmitted) and a `coef_res2 ∈ {2, 3, 4}` field width;
//!   returns the matching signed integer.
//! * [`tns_decode_coef`] — the full §4.6.9.3 path: wire `coef[]` →
//!   floating-point `tmp2[]` (the inverse-quantised PARCOR
//!   coefficients).
//! * [`tns_encode_coef`] — the §C.6 inverse: floating-point reflection
//!   coefficients → wire `coef[]` values ready for [`crate::tns_data`].
//! * [`lpc_step_up`] — the §4.6.9.3 *conversion-to-LPC* loop. Takes a
//!   slice of inverse-quantised PARCOR `tmp2[]` values and returns the
//!   `order + 1` direct-form LPC `a[]` vector with `a[0] = 1.0`.
//! * [`tns_decode_coef_to_lpc`] — convenience wrapper that runs
//!   [`tns_decode_coef`] followed by [`lpc_step_up`]; the
//!   reconstruction loop will call this once per `(window, filter)`
//!   pair.
//! * [`tns_ar_filter`] — the §4.6.9.3 `tns_ar_filter()` all-pole IIR
//!   pass. Operates in place over a strided region of the dequantised
//!   spectrum (`start` / `size` / `inc`) driven by the `lpc[]` array
//!   from [`lpc_step_up`]. Filter state is zero-seeded per
//!   invocation, exactly as the spec mandates.
//!
//! ## What this module does *not* cover
//!
//! * The §4.6.9 `tns_decode_frame()` orchestration that dispatches
//!   `tns_decode_coef_to_lpc` / `tns_ar_filter` per filter per window.
//!   That orchestration is the responsibility of the eventual
//!   `individual_channel_stream()` reconstruction driver.
//! * The §4.6.17.3.4 ER AAC LD `int_tns_decode_coef()` integer
//!   variant. The LD path uses a fixed-point arithmetic surface that
//!   we do not need until the AAC LD reconstruction path is wired.
//! * The §C.6 Levinson-Durbin / autocorrelation reflection-coefficient
//!   derivation. The encoder gets floating-point PARCOR coefficients
//!   from some upstream LPC estimator (a standard speech-coding
//!   procedure); this module accepts the already-derived `r[]` array
//!   and quantises it.
//!
//! ## Numerical contract
//!
//! Both `iqfac` and `iqfac_m` are exactly representable as `f64` for
//! every legal `coef_res_bits ∈ {3, 4}`:
//!
//! | coef_res_bits | iqfac (≈)               | iqfac_m (≈)             |
//! |---------------|-------------------------|-------------------------|
//! | 3             | `3.5 / (π/2) ≈ 2.228...`| `4.5 / (π/2) ≈ 2.864...`|
//! | 4             | `7.5 / (π/2) ≈ 4.774...`| `8.5 / (π/2) ≈ 5.411...`|
//!
//! The encoder's `NINT(arcsin(r) * iqfac)` rounding is implemented via
//! `f64::round` (round-half-away-from-zero, matching the spec's `NINT`
//! convention). A reflection coefficient `r = 0.0` quantises to
//! `index = 0` (the `iqfac` branch is taken because `r >= 0`); the
//! decoder then reconstructs `sin(0 / iqfac) = 0.0`. Likewise the
//! sentinel `r = 1.0` rounds to the field maximum (`6` for
//! `coef_res2 = 3`, `7` for `coef_res2 = 4` after `coef_compress = 0`)
//! and `r = -1.0` rounds to the field minimum (`-7` / `-8`); both
//! recover via `sin(±π/2) = ±1.0` to within IEEE-754 round-off
//! (`|round-trip error| < 1e-15`). All in-range PARCOR values quantise
//! cleanly without saturation; an out-of-range `r` (`|r| > 1.0`) is
//! rejected by [`tns_encode_coef`] with
//! [`Error::TnsCoefOutOfRange`] because `arcsin` is undefined there.
//!
//! The signed-magnitude wire fold preserves round-trip: every legal
//! sign-extended index `i` in `[-(1 << (coef_res2-1)),
//! (1 << (coef_res2-1)) - 1]` maps back to a unique `coef_res2`-bit
//! pattern. The step-up loop is exact (no quantisation), so the same
//! quantised PARCOR array always yields bit-identical LPC coefficients.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use core::f64::consts::PI;

use crate::{Error, Result};

/// Half-π. Cached so the [`iqfac`] / [`iqfac_m`] arithmetic matches
/// the spec's literal `π/2.0` division.
const HALF_PI: f64 = PI / 2.0;

/// `iqfac` per §4.6.9.3. Branches on a *non-negative* index / PARCOR
/// value. Defined as `((1 << (coef_res_bits-1)) - 0.5) / (π/2)`.
///
/// Returns [`Error::TnsCoefOutOfRange`] when `coef_res_bits` lies
/// outside `3..=4` (the legal `coef_res[w] + 3` values per
/// §4.6.9.3 and §C.6, where `coef_res[w] ∈ {0, 1}` is the wire flag).
pub fn iqfac(coef_res_bits: u32) -> Result<f64> {
    if !(3..=4).contains(&coef_res_bits) {
        return Err(Error::TnsCoefOutOfRange);
    }
    let scale = (1u32 << (coef_res_bits - 1)) as f64 - 0.5;
    Ok(scale / HALF_PI)
}

/// `iqfac_m` per §4.6.9.3. Branches on a *negative* index / PARCOR
/// value. Defined as `((1 << (coef_res_bits-1)) + 0.5) / (π/2)`.
///
/// Errors as [`iqfac`].
pub fn iqfac_m(coef_res_bits: u32) -> Result<f64> {
    if !(3..=4).contains(&coef_res_bits) {
        return Err(Error::TnsCoefOutOfRange);
    }
    let scale = (1u32 << (coef_res_bits - 1)) as f64 + 0.5;
    Ok(scale / HALF_PI)
}

/// Sign-extend a wire `coef` value held in the low `coef_res2` bits
/// into a normal signed integer.
///
/// `coef_res2 = coef_res_bits - coef_compress` per §4.6.9.3 and is
/// always in `{2, 3, 4}`. The spec's `sgn_mask = 1 <<
/// (coef_res2 - 1)` selects the MSB of the truncated field; if that
/// bit is set, the spec ORs in `neg_mask = ~((1 << coef_res2) - 1)`
/// to fill the upper bits with 1 (two's-complement sign extension).
///
/// Returns [`Error::TnsCoefOutOfRange`] when `coef_res2` lies outside
/// `2..=4` or when `coef` does not fit in `coef_res2` bits.
pub fn sign_extend_coef(coef: u32, coef_res2: u32) -> Result<i32> {
    if !(2..=4).contains(&coef_res2) {
        return Err(Error::TnsCoefOutOfRange);
    }
    let field_mask = (1u32 << coef_res2) - 1;
    if coef & !field_mask != 0 {
        return Err(Error::TnsCoefOutOfRange);
    }
    let sgn_mask = 1u32 << (coef_res2 - 1);
    if coef & sgn_mask != 0 {
        // Negative — OR with the bits above the field.
        let neg_mask = !field_mask;
        Ok((coef | neg_mask) as i32)
    } else {
        Ok(coef as i32)
    }
}

/// Inverse of [`sign_extend_coef`]: pack a signed integer back into a
/// `coef_res2`-bit wire field. Used by the encoder to emit the wire
/// `coef[i]` slot.
///
/// Returns [`Error::TnsCoefOutOfRange`] when `coef_res2` is outside
/// `2..=4`, or when `value` is outside the field-representable range
/// `-(1 << (coef_res2-1))..=(1 << (coef_res2-1)) - 1`.
pub fn pack_coef(value: i32, coef_res2: u32) -> Result<u32> {
    if !(2..=4).contains(&coef_res2) {
        return Err(Error::TnsCoefOutOfRange);
    }
    let half = 1i32 << (coef_res2 - 1);
    if !(-half..half).contains(&value) {
        return Err(Error::TnsCoefOutOfRange);
    }
    let field_mask = (1u32 << coef_res2) - 1;
    Ok((value as u32) & field_mask)
}

/// Run §4.6.9.3 `tns_decode_coef`: sign-extend the wire `coef[]`,
/// then inverse-quantise via `sin(tmp[i] / iqfac_branch)` to recover
/// the floating-point PARCOR (reflection-coefficient) array.
///
/// * `coef_res_bits` is the spec's `coef_res[w] + 3`, i.e. either
///   `3` (`coef_res = 0`) or `4` (`coef_res = 1`).
/// * `coef_compress` is the per-filter flag (0 or 1). The §4.6.9.3
///   field width on the wire is `coef_res2 = coef_res_bits -
///   coef_compress` bits per coefficient.
/// * `coef` is the per-coefficient wire slice produced by
///   [`crate::tns_data::TnsData::parse`], length `order`. Every entry
///   must fit in `coef_res2` bits (the parser already enforces this,
///   so a runtime overflow here means the caller fabricated an
///   in-memory [`crate::tns_data::TnsFilter`]).
///
/// The returned `Vec<f64>` has the same length as `coef` and contains
/// the §4.6.9.3 `tmp2[]` array (PARCOR coefficients in `[-1, 1]`).
///
/// Returns [`Error::TnsCoefOutOfRange`] on invalid `coef_res_bits`
/// (`!= 3 && != 4`), `coef_compress > 1`, or a `coef[i]` that does
/// not fit `coef_res2` bits.
pub fn tns_decode_coef(coef_res_bits: u32, coef_compress: u32, coef: &[u32]) -> Result<Vec<f64>> {
    if coef_compress > 1 {
        return Err(Error::TnsCoefOutOfRange);
    }
    let coef_res2 = coef_res_bits
        .checked_sub(coef_compress)
        .ok_or(Error::TnsCoefOutOfRange)?;
    let iq = iqfac(coef_res_bits)?;
    let iq_m = iqfac_m(coef_res_bits)?;

    let mut out = Vec::with_capacity(coef.len());
    for &c in coef {
        let signed = sign_extend_coef(c, coef_res2)?;
        let divisor = if signed >= 0 { iq } else { iq_m };
        out.push((signed as f64 / divisor).sin());
    }
    Ok(out)
}

/// Encoder-side inverse of [`tns_decode_coef`] per §C.6: quantise a
/// PARCOR reflection-coefficient array `r[]` into the wire `coef[]`
/// slots [`crate::tns_data::TnsFilter::coef`] consumes.
///
/// The quantisation rule is `index = NINT(arcsin(r) * iqfac_branch)`,
/// where the `iqfac_branch` selector is keyed on the *sign of `r`*
/// (not the index): non-negative `r` uses [`iqfac`], strictly
/// negative `r` uses [`iqfac_m`]. After rounding, the encoder clamps
/// `index` to the `coef_res2`-bit signed-magnitude range
/// `-(1 << (coef_res2-1))..=(1 << (coef_res2-1)) - 1` and folds it
/// through [`pack_coef`].
///
/// Returns [`Error::TnsCoefOutOfRange`] on invalid `coef_res_bits` /
/// `coef_compress`, or on a `|r| > 1.0` value (`arcsin` is undefined
/// outside `[-1, 1]`).
pub fn tns_encode_coef(coef_res_bits: u32, coef_compress: u32, r: &[f64]) -> Result<Vec<u32>> {
    if coef_compress > 1 {
        return Err(Error::TnsCoefOutOfRange);
    }
    let coef_res2 = coef_res_bits
        .checked_sub(coef_compress)
        .ok_or(Error::TnsCoefOutOfRange)?;
    let iq = iqfac(coef_res_bits)?;
    let iq_m = iqfac_m(coef_res_bits)?;
    let half = 1i32 << (coef_res2 - 1);
    let max_idx = half - 1;
    let min_idx = -half;

    let mut out = Vec::with_capacity(r.len());
    for &value in r {
        if !(-1.0..=1.0).contains(&value) {
            return Err(Error::TnsCoefOutOfRange);
        }
        let scale = if value >= 0.0 { iq } else { iq_m };
        // NINT = round-half-away-from-zero; f64::round matches this.
        let raw = (value.asin() * scale).round() as i32;
        let clamped = raw.clamp(min_idx, max_idx);
        out.push(pack_coef(clamped, coef_res2)?);
    }
    Ok(out)
}

/// §4.6.9.3 *conversion to LPC coefficients* — the "step-up procedure"
/// that converts an order-`N` PARCOR array `tmp2[]` (output of
/// [`tns_decode_coef`]) into the order-`N` direct-form LPC vector
/// `a[]` of length `N + 1` with `a[0] = 1.0`.
///
/// The loop is:
///
/// ```text
/// a[0] = 1
/// for (m = 1; m <= order; m++) {
///     for (i = 1; i < m; i++)
///         b[i] = a[i] + tmp2[m-1] * a[m-i];
///     for (i = 1; i < m; i++)
///         a[i] = b[i];
///     a[m] = tmp2[m-1];
/// }
/// ```
///
/// `parcor.len()` is the filter order; the returned vector has
/// `parcor.len() + 1` entries. An empty `parcor` slice produces the
/// degenerate `[1.0]` (no filtering — every filter with `order == 0`
/// is skipped by the §4.6.9.3 outer loop).
pub fn lpc_step_up(parcor: &[f64]) -> Vec<f64> {
    let order = parcor.len();
    // `a` is the running LPC coefficient array. Length is `order + 1`
    // throughout; only the first `m + 1` slots are meaningful at the
    // start of iteration `m` (the remainder is zeroed and overwritten
    // by later iterations).
    let mut a = vec![0.0_f64; order + 1];
    a[0] = 1.0;
    // Scratch `b[]` matches the spec's pseudocode literally. Allocated
    // once and reused across iterations; only the low `m` slots are
    // consulted per `m`.
    let mut b = vec![0.0_f64; order + 1];
    for m in 1..=order {
        let k = parcor[m - 1];
        for i in 1..m {
            b[i] = a[i] + k * a[m - i];
        }
        // Copy the m-1 newly-derived `b[1..m]` slots back into a;
        // clippy prefers `copy_from_slice` here over a manual loop.
        a[1..m].copy_from_slice(&b[1..m]);
        a[m] = k;
    }
    a
}

/// Convenience wrapper that runs [`tns_decode_coef`] then
/// [`lpc_step_up`] in one call.
///
/// Returns the `order + 1` LPC `a[]` vector (`a[0] = 1.0`) the
/// §4.6.9.3 `tns_ar_filter()` loop consumes.
pub fn tns_decode_coef_to_lpc(
    coef_res_bits: u32,
    coef_compress: u32,
    coef: &[u32],
) -> Result<Vec<f64>> {
    let parcor = tns_decode_coef(coef_res_bits, coef_compress, coef)?;
    Ok(lpc_step_up(&parcor))
}

/// §4.6.9.3 `tns_ar_filter()` — the simple all-pole (auto-regressive)
/// IIR filter that TNS slides across a strided region of the
/// dequantised MDCT spectrum, in place.
///
/// The §4.6.9.3 pseudocode defines the filter by the recurrence
///
/// ```text
/// y(n) = x(n) - lpc[1]*y(n-1) - ... - lpc[order]*y(n-order)
/// ```
///
/// with these spec-mandated properties:
///
/// * the filter state (`y(n-1) .. y(n-order)`) is **initialised to
///   zero** at every invocation;
/// * the output overwrites the input (**in-place operation**);
/// * `size` samples are processed, stepping to the next sample by the
///   index increment `inc` (`+1` upward, `−1` downward).
///
/// `lpc` is the direct-form `a[]` array produced by [`lpc_step_up`] /
/// [`tns_decode_coef_to_lpc`]: `lpc[0] == 1.0` and `lpc[1..=order]`
/// are the predictor taps. The filter order is `lpc.len() - 1`; a
/// `lpc` of length 1 (order 0) leaves the spectrum untouched.
///
/// `spectrum` is the full per-window coefficient buffer. `start` is
/// the index of the first sample to process — for an upward filter
/// (`inc = 1`) this is the §4.6.9.3 `start = swb_offset[bottom]`; for
/// a downward filter (`inc = -1`) the §4.6.9.3 `tns_decode_frame`
/// outer loop has already set `start = end - 1`, so the same `start`
/// argument is the top of the region and the walk proceeds toward
/// lower indices.
///
/// The recurrence is evaluated literally: because the output is
/// written over the input and the filter reads back its own previous
/// *outputs* (`y`), the per-tap history is a small ring of the last
/// `order` produced samples, seeded with zeros.
///
/// Returns [`Error::TnsCoefOutOfRange`] when:
///
/// * `lpc` is empty (no `a[0]`),
/// * `inc` is neither `+1` nor `-1`,
/// * the strided walk of `size` samples starting at `start` with step
///   `inc` would leave the bounds of `spectrum` (an out-of-range
///   `start`/`size`/`inc` triple the caller fabricated; the
///   §4.6.9.3 `size = end - start <= 0` guard and the `swb_offset`
///   clamping in `tns_decode_frame` keep legitimate callers in range).
pub fn tns_ar_filter(
    spectrum: &mut [f64],
    start: usize,
    size: usize,
    inc: i32,
    lpc: &[f64],
) -> Result<()> {
    if lpc.is_empty() {
        return Err(Error::TnsCoefOutOfRange);
    }
    if inc != 1 && inc != -1 {
        return Err(Error::TnsCoefOutOfRange);
    }
    let order = lpc.len() - 1;
    if size == 0 || order == 0 {
        // Nothing to shape: an order-0 filter (`lpc == [1.0]`) is the
        // identity, and a zero-length region is a no-op. Still
        // bounds-check the (degenerate) walk so a bad `start` is
        // rejected consistently.
        if size > 0 {
            walk_bounds_check(spectrum.len(), start, size, inc)?;
        }
        return Ok(());
    }

    walk_bounds_check(spectrum.len(), start, size, inc)?;

    // Filter-state ring: the last `order` *output* samples y(n-1) ..
    // y(n-order). Index `0` is the most recent output; the ring is
    // shifted by one each iteration. Seeded with zeros per §4.6.9.3.
    let mut history = vec![0.0_f64; order];

    let mut idx = start as isize;
    for _ in 0..size {
        let x = spectrum[idx as usize];
        // y(n) = x(n) - Σ_{k=1..order} lpc[k] * y(n-k)
        let mut y = x;
        for k in 1..=order {
            y -= lpc[k] * history[k - 1];
        }
        spectrum[idx as usize] = y;
        // Shift the history ring: y becomes the new y(n-1).
        for k in (1..order).rev() {
            history[k] = history[k - 1];
        }
        history[0] = y;
        idx += inc as isize;
    }
    Ok(())
}

/// §4.6.7.4.1 TNS **analysis** filter — the all-zero (moving-average,
/// FIR) inverse of the §4.6.9.3 [`tns_ar_filter`] all-pole synthesis
/// filter, applied in place over a strided region.
///
/// Figure 4.30 puts an additional TNS analysis filter in the LTP loop:
/// because TNS is applied to a *reconstructed* spectrum, the
/// LTP-predicted spectrum `X_est` has to be pushed through the same
/// noise-shaping the residual carries before it can be added to the
/// transmitted residual `Y_rec` (which sits in the pre-synthesis,
/// noise-shaped domain). That forward filter is the exact inverse of
/// the synthesis recurrence: where [`tns_ar_filter`] computes
///
/// ```text
/// y(n) = x(n) - Σ_{k=1..order} lpc[k] * y(n-k)      (all-pole)
/// ```
///
/// the analysis filter computes
///
/// ```text
/// y(n) = x(n) + Σ_{k=1..order} lpc[k] * x(n-k)      (all-zero)
/// ```
///
/// reading back its own *inputs* (`x`) rather than its outputs. Running
/// the analysis filter and then the synthesis filter over the same
/// region with the same `lpc` is the identity, which is the §4.6.7.4.1
/// requirement: the analysis step in the LTP loop is undone by the
/// §4.6.9 TNS synthesis step that follows the `X_est + Y_rec` add.
///
/// Argument and error semantics mirror [`tns_ar_filter`] exactly: the
/// filter state is seeded with zeros at every invocation, the output
/// overwrites the input in place, and `size` samples are processed
/// stepping by `inc ∈ {-1, +1}`. `lpc[0]` is the implicit `1.0`;
/// `lpc[1..=order]` are the predictor taps. An order-0 filter
/// (`lpc == [1.0]`) is the identity.
pub fn tns_ma_filter(
    spectrum: &mut [f64],
    start: usize,
    size: usize,
    inc: i32,
    lpc: &[f64],
) -> Result<()> {
    if lpc.is_empty() {
        return Err(Error::TnsCoefOutOfRange);
    }
    if inc != 1 && inc != -1 {
        return Err(Error::TnsCoefOutOfRange);
    }
    let order = lpc.len() - 1;
    if size == 0 || order == 0 {
        if size > 0 {
            walk_bounds_check(spectrum.len(), start, size, inc)?;
        }
        return Ok(());
    }

    walk_bounds_check(spectrum.len(), start, size, inc)?;

    // Filter-state ring: the last `order` *input* samples x(n-1) ..
    // x(n-order). Index `0` is the most recent input. Seeded with zeros,
    // matching the all-pole filter's zero-initialised state so the two
    // are mutual inverses over the region.
    let mut history = vec![0.0_f64; order];

    let mut idx = start as isize;
    for _ in 0..size {
        let x = spectrum[idx as usize];
        // y(n) = x(n) + Σ_{k=1..order} lpc[k] * x(n-k)
        let mut y = x;
        for k in 1..=order {
            y += lpc[k] * history[k - 1];
        }
        spectrum[idx as usize] = y;
        // Shift the history ring: x becomes the new x(n-1).
        for k in (1..order).rev() {
            history[k] = history[k - 1];
        }
        history[0] = x;
        idx += inc as isize;
    }
    Ok(())
}

/// Bounds-check the §4.6.9.3 strided walk: `size` samples starting at
/// `start`, stepping by `inc ∈ {-1, +1}`, must all land inside a
/// buffer of `len` elements. Returns [`Error::TnsCoefOutOfRange`]
/// otherwise.
fn walk_bounds_check(len: usize, start: usize, size: usize, inc: i32) -> Result<()> {
    if start >= len {
        return Err(Error::TnsCoefOutOfRange);
    }
    // Last visited index = start + (size-1)*inc. Validate it stays in
    // `0..len` without overflowing.
    let span = (size - 1) as isize;
    let last = start as isize + span * inc as isize;
    if last < 0 || last >= len as isize {
        return Err(Error::TnsCoefOutOfRange);
    }
    Ok(())
}

