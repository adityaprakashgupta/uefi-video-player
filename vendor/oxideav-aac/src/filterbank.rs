//! §4.6.11 Filterbank and block switching — the inverse modified
//! discrete cosine transform (IMDCT), the analysis/synthesis windows
//! (sine and Kaiser-Bessel-derived), and the overlap-add that maps a
//! window-major decoded spectrum back to the time domain.
//!
//! This is the last stage of the per-channel decode chain
//! ([`crate::decoded_spectrum::decode_channel_spectrum`]) for a
//! single channel: it consumes the `num_windows × window_len = 1024`
//! window-major coefficients and emits 1024 PCM-domain samples per
//! frame after overlap-adding against the previous frame's tail.
//!
//! Spec basis (ISO/IEC 14496-3:2001, §4.6.11):
//!
//! * §4.6.11.3.1 — the IMDCT
//!   `x[n] = (2/N) · Σ_k spec[k] · cos((2π/N)·(n + n0)·(k + 1/2))`
//!   for `0 ≤ n < N`, with `n0 = (N/2 + 1)/2`. `N` is the
//!   *transform* window length (2048 for long sequences, 256 for each
//!   of the eight short windows). The crate carries the spectrum at
//!   `N/2` resolution (1024 long, 128 short) as
//!   [`crate::swb_offset::LONG_WINDOW_LEN`] /
//!   [`crate::swb_offset::SHORT_WINDOW_LEN`].
//! * §4.6.11.3.2 — windowing and block switching. The sine window is
//!   `W_SIN(n) = sin((π/N)·(n + 1/2))`; the KBD window is the
//!   normalized running sum of the Kaiser-Bessel kernel `W'(n, α)`
//!   with `α = 4` for the long transform and `α = 6` for the short
//!   transform. The four `window_sequence` shapes
//!   (`ONLY_LONG`, `LONG_START`, `EIGHT_SHORT`, `LONG_STOP`) compose
//!   left/right window halves; the left half's shape is inherited
//!   from the *previous* block's `window_shape`.
//! * §4.6.11.3.3 — the inter-block overlap-add
//!   `out[n] = z[i][n] + z[i-1][n + N/2]` for `0 ≤ n < N/2`,
//!   `N = 2048`, valid for all four sequences.
//!
//! The frame-length-960 (`N = 1920 / 240`) variant of the spec is
//! out of scope: the rest of the crate's `swb_offset` tables and
//! transmission-order machinery are wired to the 1024-coefficient
//! layout, so this module mirrors that and only implements the 2048
//! transform family.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::Error;
use crate::ics_info::{IcsInfo, WindowSequence, WindowShape};
use crate::swb_offset::{FrameFamily, SHORT_WINDOW_LEN};

/// `N` for a long-sequence transform (§4.6.11.3.1): 2 ×
/// [`LONG_WINDOW_LEN`].
/// `N` for a single short-sequence transform: 2 ×
/// [`SHORT_WINDOW_LEN`].
const SHORT_TRANSFORM_LEN: usize = 2 * SHORT_WINDOW_LEN as usize; // 256
/// `M = N_l / N_s` = number of short windows in an `EIGHT_SHORT`
/// sequence.
const NUM_SHORT_WINDOWS: usize = 8;
/// `N_l` — the long transform length, used as the frame's PCM stride.
/// `N_s` — the short transform length.
const N_S: usize = SHORT_TRANSFORM_LEN; // 256

/// Result of [`Filterbank::synthesize`]: one frame of
/// `LONG_WINDOW_LEN` (1024) PCM-domain samples for a single channel.
type Result<T> = core::result::Result<T, Error>;

/// §4.6.11.3.1 — inverse MDCT for a length-`n_transform` window.
///
/// `spec` holds the `N/2` transmitted coefficients; the returned
/// vector holds the `N` time-domain values
/// `x[n] = (2/N) · Σ_k spec[k] · cos((2π/N)·(n + n0)·(k + 1/2))`.
///
/// `n0 = (N/2 + 1)/2` is the §4.6.11.3.1 phase offset. The `2/N`
/// scale and the half-coefficient phase are the only normalization
/// the spec attaches to the inverse transform; the energy-correcting
/// window then follows in the per-sequence windowing step.

/// §4.6.15.3.3 / §4.6.11.3.1 — the forward (analysis) MDCT for a
/// length-`n_transform` window.
///
/// `time` holds the `N` windowed time-domain values `z[n]`; the
/// returned vector holds the `N/2` spectral coefficients
/// `X[k] = 2 · Σ_n z[n] · cos((2π/N)·(n + n0)·(k + 1/2))`,
/// `0 ≤ k < N/2`, with the §4.6.11.3.1 phase `n0 = (N/2 + 1)/2`.
///
/// This is the exact analysis pair of [`imdct`]: the IMDCT carries the
/// `2/N` scale, the analysis here carries the matching factor `2`, so
/// the windowed-and-overlap-added round trip is unity for a
/// power-complementary §4.6.11.3.2 window. The same transform is the
/// `MDCT(x_est)` of the §4.6.7.3 Long-Term-Prediction loop.

/// A complex value as `(re, im)`.
type Complex = (f64, f64);

/// In-place radix-2 decimation-in-time FFT, `X[k] = Σ x[n]·e^(-2πi·nk/N)`,
/// for a power-of-two length. Twiddles come straight from `cos`/`sin`
/// per butterfly column rather than a recurrence, so the result holds
/// to a few ulps at the lengths used here (16 to 512 points).
fn fft_in_place(buf: &mut [Complex]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = -2.0 * core::f64::consts::PI / len as f64;
        for k in 0..half {
            let angle = step * k as f64;
            let (wr, wi) = (angle.cos(), angle.sin());
            for start in (0..n).step_by(len) {
                let (ar, ai) = buf[start + k];
                let (br, bi) = buf[start + k + half];
                let (tr, ti) = (br * wr - bi * wi, br * wi + bi * wr);
                buf[start + k] = (ar + tr, ai + ti);
                buf[start + k + half] = (ar - tr, ai - ti);
            }
        }
        len <<= 1;
    }
}

/// `a · b` for complex values.
fn cmul((ar, ai): Complex, (br, bi): Complex) -> Complex {
    (ar * br - ai * bi, ar * bi + ai * br)
}

/// Forward DFT of any length. A power-of-two length goes straight to
/// [`fft_in_place`]; any other (the 960-sample frame families need 480,
/// 240, 60 and 30 points) goes through Bluestein's chirp-z identity
/// `nk = (n² + k² − (k − n)²) / 2`, which turns the DFT into one
/// convolution with the chirp `e^(−iπn²/L)`, evaluated by three
/// power-of-two FFTs of a length at least `2L − 1`.
fn fft(input: &[Complex]) -> Vec<Complex> {
    let l = input.len();
    if l.is_power_of_two() {
        let mut out = input.to_vec();
        fft_in_place(&mut out);
        return out;
    }
    let p = (2 * l - 1).next_power_of_two();
    let chirp: Vec<Complex> = (0..l)
        .map(|n| {
            // `n²` taken modulo `2L` keeps the angle small and exact.
            let angle = -core::f64::consts::PI * ((n * n) % (2 * l)) as f64 / l as f64;
            (angle.cos(), angle.sin())
        })
        .collect();
    let mut a = vec![(0.0f64, 0.0f64); p];
    let mut b = vec![(0.0f64, 0.0f64); p];
    for n in 0..l {
        a[n] = cmul(input[n], chirp[n]);
        let conj = (chirp[n].0, -chirp[n].1);
        b[n] = conj;
        b[(p - n) % p] = conj;
    }
    fft_in_place(&mut a);
    fft_in_place(&mut b);
    // The inverse FFT of the product, as a forward FFT of the conjugate.
    for (x, y) in a.iter_mut().zip(&b) {
        let (re, im) = cmul(*x, *y);
        *x = (re, -im);
    }
    fft_in_place(&mut a);
    let scale = 1.0 / p as f64;
    (0..l)
        .map(|k| cmul((a[k].0 * scale, -a[k].1 * scale), chirp[k]))
        .collect()
}

/// DCT-IV of an even length `M`, `y[k] = Σ x[n]·cos((π/M)(n + 1/2)(k + 1/2))`,
/// through one `M/2`-point complex FFT: the even-indexed inputs and the
/// reversed odd-indexed inputs pair up as `v[m] = x[2m] + i·x[M−1−2m]`,
/// a pre-twiddle by `e^(−iπm/M)` and a post-twiddle by `e^(−iπ(k + 1/4)/M)`
/// turn the FFT into `t[k]` with `y[2k] = Re t[k]` and `y[M−1−2k] = −Im t[k]`.
fn dct_iv(x: &[f64]) -> Vec<f64> {
    let m = x.len();
    let half = m / 2;
    debug_assert_eq!(m % 2, 0);
    let v: Vec<Complex> = (0..half)
        .map(|n| {
            let (re, im) = (x[2 * n], x[m - 1 - 2 * n]);
            let angle = -core::f64::consts::PI * n as f64 / m as f64;
            let (c, s) = (angle.cos(), angle.sin());
            (re * c - im * s, re * s + im * c)
        })
        .collect();
    let v = fft(&v);
    let mut y = vec![0.0f64; m];
    for (k, &(re, im)) in v.iter().enumerate() {
        let angle = -core::f64::consts::PI * (k as f64 + 0.25) / m as f64;
        let (c, s) = (angle.cos(), angle.sin());
        y[2 * k] = re * c - im * s;
        y[m - 1 - 2 * k] = -(re * s + im * c);
    }
    y
}

/// §4.6.11.3.1 — inverse MDCT for a length-`n_transform` window.
///
/// `spec` holds the `N/2` transmitted coefficients; the returned
/// vector holds the `N` time-domain values
/// `x[n] = (2/N) · Σ_k spec[k] · cos((2π/N)·(n + n0)·(k + 1/2))`,
/// `n0 = (N/2 + 1)/2` (the §4.6.11.3.1 phase offset), computed as the
/// DCT-IV of the coefficients unfolded onto the four quarters of the
/// window (the transpose of [`forward_mdct`]'s fold), so the cost is
/// `O(N log N)` instead of the direct sum's `O(N²)`. `imdct_direct`
/// (test only) is that sum and the oracle for this.
pub(crate) fn imdct(spec: &[f64], n_transform: usize) -> Vec<f64> {
    let m = n_transform / 2;
    let q = m / 2;
    debug_assert_eq!(spec.len(), m);
    let y = dct_iv(spec);
    let scale = 2.0 / n_transform as f64;
    let mut out = vec![0.0f64; n_transform];
    for n in 0..q {
        out[n] = scale * y[q + n];
        out[m - 1 - n] = -scale * y[q + n];
        out[3 * q - 1 - n] = -scale * y[n];
        out[3 * q + n] = -scale * y[n];
    }
    out
}

/// §4.6.15.3.3 / §4.6.11.3.1 — the forward (analysis) MDCT for a
/// length-`n_transform` window.
///
/// `time` holds the `N` windowed time-domain values `z[n]`; the
/// returned vector holds the `N/2` spectral coefficients
/// `X[k] = 2 · Σ_n z[n] · cos((2π/N)·(n + n0)·(k + 1/2))`,
/// `0 ≤ k < N/2`, with the §4.6.11.3.1 phase `n0 = (N/2 + 1)/2`. With
/// the window split into quarters `a b c d`, that is twice the DCT-IV of
/// the folded sequence `(−c_r − d, a − b_r)` (`_r` reverses a quarter),
/// `O(N log N)` through [`dct_iv`]; `forward_mdct_direct` (test only) is
/// the defining sum and the oracle for this. The scale pairs with
/// [`imdct`] as before: the windowed-and-overlap-added round trip is
/// unity for a power-complementary §4.6.11.3.2 window.
pub(crate) fn forward_mdct(time: &[f64], n_transform: usize) -> Vec<f64> {
    let m = n_transform / 2;
    let q = m / 2;
    debug_assert_eq!(time.len(), n_transform);
    let mut folded = vec![0.0f64; m];
    for n in 0..q {
        folded[n] = -time[3 * q - 1 - n] - time[3 * q + n];
        folded[q + n] = time[n] - time[m - 1 - n];
    }
    dct_iv(&folded).into_iter().map(|y| 2.0 * y).collect()
}

/// §4.6.11.3.2 — build the `ONLY_LONG_SEQUENCE` analysis window
/// `[W_LEFT_l | W_RIGHT_l]` at the family's long transform length,
/// with the family's window style (the LD families map
/// `window_shape == 1` to the §4.6.17.2.3 low-overlap window).
///
/// Exposed for the §4.6.7.3 LTP loop, which windows the predicted time
/// signal `x_est` with the current long window before the analysis
/// [`forward_mdct`]. (LTP is restricted to long windows, §4.6.7.1.)
pub(crate) fn long_only_window_family(
    family: FrameFamily,
    left_shape: WindowShape,
    right_shape: WindowShape,
) -> Vec<f64> {
    let n_l = family.long_transform_len();
    let halves = window_halves_style(
        n_l,
        left_shape,
        right_shape,
        WindowStyle::for_family(family),
    );
    let half_l = n_l / 2;
    let mut w = vec![0.0f64; n_l];
    w[..half_l].copy_from_slice(&halves.left);
    for (m, &rv) in halves.right.iter().enumerate() {
        w[half_l + m] = rv;
    }
    w
}

/// §4.6.11.3.2 — the window for any of the three long-transform
/// sequences at an arbitrary `(n_l, n_s)` transform family (2048 / 256,
/// the 960-line family's 1920 / 240). The window is shared between the
/// decoder's synthesis and the encoder's analysis (the §4.6.11
/// filterbank is its own transpose up to the TDAC fold). Returns
/// [`Error::FilterbankInvalid`] for `EIGHT_SHORT_SEQUENCE` — use
/// [`short_window_n`] per short window instead. The SSR gain-control
/// filterbank (§4.6.12.1) runs the same window geometry at
/// `(512, 64)` — one quarter of the standard family — per band.
pub(crate) fn long_sequence_window_n(
    n_l: usize,
    n_s: usize,
    sequence: WindowSequence,
    left_shape: WindowShape,
    right_shape: WindowShape,
) -> Result<Vec<f64>> {
    let kind = match sequence {
        WindowSequence::OnlyLong => LongKind::OnlyLong,
        WindowSequence::LongStart => LongKind::Start,
        WindowSequence::LongStop => LongKind::Stop,
        WindowSequence::EightShort => return Err(Error::FilterbankInvalid),
    };
    Ok(build_long_window_n(n_l, n_s, left_shape, right_shape, kind))
}

/// §4.6.11.3.2 c) — the length-256 window of short window `j`
/// (`0..8`) inside an `EIGHT_SHORT_SEQUENCE` frame: window 0's left
/// half inherits the previous block's shape, all other halves use
/// this block's shape.
pub(crate) fn short_window_j(
    j: usize,
    left_shape: WindowShape,
    right_shape: WindowShape,
) -> Vec<f64> {
    short_window_n(N_S, j, left_shape, right_shape)
}

/// §4.6.11.3.2 c) — [`short_window_j`] generalized to an arbitrary
/// short-transform length `n_s` (64 for the SSR §4.6.12.1 per-band
/// family).
pub(crate) fn short_window_n(
    n_s: usize,
    j: usize,
    left_shape: WindowShape,
    right_shape: WindowShape,
) -> Vec<f64> {
    let this_left = if j == 0 { left_shape } else { right_shape };
    let halves = window_halves(n_s, this_left, right_shape);
    let mut w = vec![0.0f64; n_s];
    w[..n_s / 2].copy_from_slice(&halves.left);
    for (m, &rv) in halves.right.iter().enumerate() {
        w[n_s / 2 + m] = rv;
    }
    w
}

/// Modified Bessel function of the first kind, order 0, via its power
/// series `I0(x) = Σ_k ((x/2)^k / k!)^2` (§4.6.11.3.2). The series
/// converges quickly for the `x = π·α` arguments the KBD window uses
/// (`α ∈ {4, 6}`), so a fixed term cap with an early-out on negligible
/// terms is exact to f64 precision.
fn bessel_i0(x: f64) -> f64 {
    let half_x = x / 2.0;
    let mut term = 1.0f64; // k = 0 term: (half_x^0 / 0!)^2 = 1
    let mut sum = 1.0f64;
    let mut k = 1.0f64;
    loop {
        // term_k = term_{k-1} · (half_x / k)^2
        term *= (half_x / k) * (half_x / k);
        sum += term;
        if term <= sum * 1e-18 {
            break;
        }
        k += 1.0;
        if k > 256.0 {
            break;
        }
    }
    sum
}

/// §4.6.11.3.2 — the Kaiser-Bessel kernel
/// `W'(n, α) = I0(π·α·sqrt(1 − ((n − N/4)/(N/4))^2)) / I0(π·α)`
/// for `0 ≤ n ≤ N/2`, evaluated over `0..=half` (`half = N/2`).
fn kbd_kernel(half: usize, alpha: f64) -> Vec<f64> {
    let quarter = half as f64 / 2.0; // N/4
    let denom = bessel_i0(core::f64::consts::PI * alpha);
    (0..=half)
        .map(|n| {
            let t = (n as f64 - quarter) / quarter;
            let radicand = (1.0 - t * t).max(0.0);
            bessel_i0(core::f64::consts::PI * alpha * radicand.sqrt()) / denom
        })
        .collect()
}

/// §4.6.11.3.2 — the left half of the KBD window:
/// `W_KBD_LEFT(n) = sqrt( Σ_{p=0..n} W'(p) / Σ_{p=0..N/2} W'(p) )`
/// for `0 ≤ n < N/2`. Returns the `half = N/2` left-half samples.
///
/// `alpha` is 4 for the long transform and 6 for the short transform.
fn kbd_left(half: usize, alpha: f64) -> Vec<f64> {
    let kernel = kbd_kernel(half, alpha);
    let total: f64 = kernel.iter().sum();
    let mut running = 0.0f64;
    let mut out = Vec::with_capacity(half);
    for &w in kernel.iter().take(half) {
        running += w;
        out.push((running / total).sqrt());
    }
    out
}

/// §4.6.11.3.2 — the sine window left half
/// `W_SIN_LEFT(n) = sin((π/N)·(n + 1/2))`, `0 ≤ n < N/2`. Returns the
/// `half = N/2` samples.
fn sine_left(half: usize) -> Vec<f64> {
    let n_transform = (2 * half) as f64;
    (0..half)
        .map(|n| (core::f64::consts::PI / n_transform * (n as f64 + 0.5)).sin())
        .collect()
}

/// One transform's analysis/synthesis window halves, each `half = N/2`
/// long. The right half of a sine/KBD window is the mirror of its
/// left half (`W_RIGHT(n) = W_LEFT(N − 1 − n)`), so we store left
/// halves and index the right half by mirror at apply time.
struct WindowHalves {
    /// Left half, indices `0..half`.
    left: Vec<f64>,
    /// Right half, indices `0..half`; element `m` is the window value
    /// at transform position `half + m`.
    right: Vec<f64>,
}

/// §4.6.17.2.3 Table 4.171 — the ER AAC LD *low-overlap* window's
/// left half. Over the full length-`N` window:
///
/// ```text
/// W(i) = 0                                   i in [0, 3N/16)
///        sin(π(i − 3N/16 + 0.5) / (N/4))     i in [3N/16, 5N/16)
///        1                                   i in [5N/16, 11N/16)
///        sin(π(i − 9N/16 + 0.5) / (N/4))     i in [11N/16, 13N/16)
///        0                                   i in [13N/16, N)
/// ```
///
/// The two sine segments' arguments sum to π at mirrored positions
/// (`i` and `N − 1 − i`), so the right half is the exact spatial
/// mirror of this left half — the same mirror convention every other
/// window shape uses — and the TDAC partners inside the rise region
/// have arguments summing to π/2, making the window
/// power-complementary (`sin² + cos² = 1`), as §4.6.11.3.2 requires
/// for perfect reconstruction.
fn low_overlap_left(half: usize) -> Vec<f64> {
    let n = 2 * half; // full window length N (1024 or 960)
    let rise_start = 3 * n / 16;
    let rise_end = 5 * n / 16;
    let quarter = n as f64 / 4.0;
    (0..half)
        .map(|i| {
            if i < rise_start {
                0.0
            } else if i < rise_end {
                (core::f64::consts::PI * (i as f64 - rise_start as f64 + 0.5) / quarter).sin()
            } else {
                1.0
            }
        })
        .collect()
}

/// Which window family the `window_shape` bit selects between —
/// §4.6.11.3.2 (sine / KBD) for the general families, §4.6.17.2.3
/// Table 4.171 (sine / low-overlap) for ER AAC LD.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WindowStyle {
    /// `window_shape == 1` selects the Kaiser-Bessel-derived window.
    Standard,
    /// `window_shape == 1` selects the §4.6.17.2.3 low-overlap
    /// window (ER AAC LD).
    LowDelay,
}

impl WindowStyle {
    /// The style a [`FrameFamily`] mandates.
    pub(crate) fn for_family(family: FrameFamily) -> Self {
        if family.is_ld() {
            WindowStyle::LowDelay
        } else {
            WindowStyle::Standard
        }
    }
}

/// Build the left half for the requested `shape` at transform length
/// `n_transform` under a [`WindowStyle`].
///
/// The KBD kernel alpha follows the transform's *role*: the long
/// transform of a family uses `α = 4`, the short transform `α = 6`.
/// §4.6.11.3.2 states this for the 2048/256 (1920/240) family; for the
/// SSR 512/64 family the same pair reproduces the normative
/// Table 4.A.14 / Table 4.A.13 window listings (each printed value
/// matches the α = 4 / α = 6 running-sum construction to the tables'
/// print precision — pinned by the `ssr_kbd_*` tests below). Under
/// [`WindowStyle::LowDelay`] the `window_shape == 1` bit selects the
/// §4.6.17.2.3 low-overlap window instead of KBD.
fn half_window_style(n_transform: usize, shape: WindowShape, style: WindowStyle) -> Vec<f64> {
    let half = n_transform / 2;
    match (shape, style) {
        (WindowShape::Sine, _) => sine_left(half),
        (WindowShape::Kbd, WindowStyle::LowDelay) => low_overlap_left(half),
        (WindowShape::Kbd, WindowStyle::Standard) => {
            let alpha = match n_transform {
                // Long transforms: 2048 (1920) per §4.6.11.3.2; 512 per
                // the Table 4.A.14 SSR window fit.
                2048 | 1920 | 512 => 4.0,
                // Short transforms: 256 (240) per §4.6.11.3.2; 64 per
                // the Table 4.A.13 SSR window fit.
                _ => 6.0,
            };
            kbd_left(half, alpha)
        }
    }
}

/// §4.6.11.3.2 — assemble a transform's window from a `left` shape
/// (inherited from the previous block) and a `right` shape (this
/// block's `window_shape`). For a sine/KBD window the right half is
/// the spatial mirror of that shape's *left* half, so we build the
/// `right`-shape left half and reverse it.
fn window_halves(
    n_transform: usize,
    left_shape: WindowShape,
    right_shape: WindowShape,
) -> WindowHalves {
    window_halves_style(n_transform, left_shape, right_shape, WindowStyle::Standard)
}

/// [`window_halves`] with an explicit [`WindowStyle`].
fn window_halves_style(
    n_transform: usize,
    left_shape: WindowShape,
    right_shape: WindowShape,
    style: WindowStyle,
) -> WindowHalves {
    let left = half_window_style(n_transform, left_shape, style);
    let mut right = half_window_style(n_transform, right_shape, style);
    right.reverse();
    WindowHalves { left, right }
}

/// The stateful per-channel §4.6.11 filterbank. One instance per
/// decoded channel; [`Filterbank::synthesize`] is called once per
/// frame and carries the overlap-add tail (`z[i-1][n + N/2]`) plus the
/// previous block's `window_shape` (which determines the left-half
/// shape of the next block, §4.6.11.3.2) across calls.
#[derive(Clone, Debug)]
pub struct Filterbank {
    /// The §4.5.1.1 frame-length family this filterbank synthesizes
    /// (transform lengths, overlap length, and — for LD — the
    /// §4.6.17.2.3 window style). Fixed at construction; a frame
    /// whose `ics_info.family` disagrees is rejected.
    family: FrameFamily,
    /// `z[i-1][N/2 .. N]` — the right half of the previous frame's
    /// windowed time signal, added to the left half of this frame's
    /// windowed signal (§4.6.11.3.3). `family.frame_len()` long.
    overlap: Vec<f64>,
    /// `window_shape` of the previous block, governing the left-half
    /// window shape of the next block. [`None`] before the first
    /// frame: per §4.6.11.3.2 the first block's left and right halves
    /// share its own `window_shape`.
    prev_shape: Option<WindowShape>,
    /// The shape assumed for the (absent) block before the first, in
    /// place of the §4.6.11.3.2 first-block rule
    /// ([`Self::set_sine_before_first_block`]).
    first_left_shape: Option<WindowShape>,
    /// The ER AAC ELD low-delay filterbank (§4.6.20) in place of the
    /// MDCT one: `overlap` then holds the windowed contributions of
    /// the three previous blocks to the next `3N` output samples.
    low_delay: bool,
}

impl Default for Filterbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Filterbank {
    /// A fresh filterbank with a zeroed overlap buffer and no
    /// previous-block shape (so the first frame uses its own
    /// `window_shape` for both halves, per §4.6.11.3.2).
    pub fn new() -> Self {
        Self::new_family(FrameFamily::Lc1024)
    }

    /// A fresh filterbank for an arbitrary §4.5.1.1 [`FrameFamily`]:
    /// the 1024 / 960 block-switching families or the long-only LD
    /// 512 / 480 families (whose `window_shape == 1` selects the
    /// §4.6.17.2.3 low-overlap window in place of KBD).
    pub fn new_family(family: FrameFamily) -> Self {
        Filterbank {
            family,
            overlap: vec![0.0f64; family.frame_len()],
            prev_shape: None,
            first_left_shape: None,
            low_delay: false,
        }
    }

    /// Treat the stream as if a sine-shaped block preceded the first
    /// (off by default). §4.6.11.3.2 gives the first block's left half
    /// its own `window_shape`; two independent black-box decoders
    /// give it the sine window's, which differs on a stream whose
    /// first block is KBD-shaped. Only the first block is affected;
    /// set before it.
    pub fn set_sine_before_first_block(&mut self, enabled: bool) {
        self.first_left_shape = enabled.then_some(WindowShape::Sine);
    }

    /// A fresh ER AAC ELD low-delay filterbank (§4.6.20) for the
    /// 512- or 480-line family.
    pub fn new_low_delay(family: FrameFamily) -> Result<Self> {
        if !family.is_ld() {
            return Err(Error::FilterbankInvalid);
        }
        Ok(Filterbank {
            family,
            overlap: vec![0.0f64; 3 * family.frame_len()],
            prev_shape: None,
            first_left_shape: None,
            low_delay: true,
        })
    }

    /// The [`FrameFamily`] this filterbank was constructed for.
    pub fn family(&self) -> FrameFamily {
        self.family
    }

    /// §4.6.7.3 — the current frame's *aliased half window*
    /// `x_rec(0 … N/2 − 1)`: the right half of the just-synthesized
    /// frame's windowed (pre-overlap-add) time signal `z[i][N/2 … N]`.
    ///
    /// After a [`Self::synthesize`] call the internal overlap buffer
    /// holds exactly this tail (it is reused as the *next* frame's
    /// overlap-add term, §4.6.11.3.3). The LTP reconstruction history
    /// ([`crate::ltp::LtpState`]) needs the same vector — its
    /// `x_rec(0 … N/2 − 1)` region — so the element driver reads it here
    /// after each synthesis and feeds it to
    /// [`crate::ltp::LtpState::push_frame`]. Before the first frame this
    /// is the zero buffer, matching the §4.6.7.3 zero initialisation.
    pub fn aliased_tail(&self) -> &[f64] {
        &self.overlap
    }

    /// §4.6.11.3.2 — the previous block's `window_shape`, which governs
    /// the left-half shape of the *next* block's analysis/synthesis
    /// window. [`None`] before the first frame (the first block uses its
    /// own shape for both halves), or the sine shape before the first
    /// frame under [`Self::set_sine_before_first_block`].
    ///
    /// The §4.6.7.4.1 LTP analysis MDCT must window `x_est` with the
    /// same composite long window the filterbank uses for this frame, so
    /// the element driver reads the previous shape here before
    /// synthesizing.
    pub fn prev_shape(&self) -> Option<WindowShape> {
        self.prev_shape.or(self.first_left_shape)
    }

    /// §4.6.11 — synthesize one frame of `LONG_WINDOW_LEN` (1024) PCM
    /// samples from `spec`, the window-major decoded spectrum produced
    /// by [`crate::decoded_spectrum::decode_channel_spectrum`].
    ///
    /// `spec` must be:
    ///
    /// * `LONG_WINDOW_LEN` (1024) coefficients for `ONLY_LONG`,
    ///   `LONG_START`, `LONG_STOP`;
    /// * `8 × SHORT_WINDOW_LEN` (1024 total) for `EIGHT_SHORT`,
    ///   laid out window-major: window `w` at `spec[w * 128 ..]`.
    ///
    /// The result is the §4.6.11.3.3 overlap-added output; the method
    /// updates the internal overlap tail and previous-block shape for
    /// the next call.
    ///
    /// Errors: [`Error::FilterbankInvalid`] if `spec.len()` disagrees
    /// with `ics_info.window_sequence`.
    pub fn synthesize(&mut self, spec: &[f64], ics_info: &IcsInfo) -> Result<Vec<f64>> {
        if ics_info.family != self.family {
            return Err(Error::FilterbankInvalid);
        }
        if self.low_delay {
            return self.synthesize_low_delay(spec);
        }
        let z = self.windowed_signal(spec, ics_info)?;
        debug_assert_eq!(z.len(), self.family.long_transform_len());

        // §4.6.11.3.3 overlap-add: out[n] = z[i][n] + z[i-1][n + N/2].
        let half = self.family.frame_len();
        let out: Vec<f64> = z[..half]
            .iter()
            .zip(self.overlap.iter())
            .map(|(&zn, &on)| zn + on)
            .collect();

        // Retain z[i][N/2 .. N] as next frame's z[i-1][n + N/2].
        self.overlap.clear();
        self.overlap.extend_from_slice(&z[half..]);

        // §4.6.11.3.2: the left-half shape of the *next* block is this
        // block's window_shape.
        self.prev_shape = Some(ics_info.window_shape);
        Ok(out)
    }

    /// §4.6.20 — the ELD low-delay synthesis of one `N`-line block:
    /// the inverse transform with phase `n0 = (-N/2 + 1)/2` and scale
    /// `-2/N` (the MDCT transform's output delayed by `3N/4`), extended
    /// to `4N` samples by `y[n + 2N] = -y[n]`, windowed by the `4N`
    /// low-delay window, and overlap-added with the three previous
    /// blocks: `out[n] = z[i][n] + z[i-1][n + N] + z[i-2][n + 2N] +
    /// z[i-3][n + 3N]`.
    fn synthesize_low_delay(&mut self, spec: &[f64]) -> Result<Vec<f64>> {
        let n = self.family.frame_len();
        if spec.len() != n {
            return Err(Error::FilterbankInvalid);
        }
        let window: &[f64] = match self.family {
            FrameFamily::Ld512 => &crate::eld_window::LD_WINDOW_512,
            _ => &crate::eld_window::LD_WINDOW_480,
        };
        let x = imdct(spec, 2 * n);
        let shift = 3 * n / 4;
        let y = |m: usize| -> f64 {
            let base = m % (2 * n);
            let value = if base < shift {
                x[base + 2 * n - shift]
            } else {
                -x[base - shift]
            };
            if m < 2 * n { value } else { -value }
        };
        // z[m] for m < window.len(); the window is zero beyond.
        let z: Vec<f64> = window.iter().enumerate().map(|(m, &w)| w * y(m)).collect();
        let out: Vec<f64> = (0..n).map(|m| z[m] + self.overlap[m]).collect();
        let mut next = vec![0.0f64; 3 * n];
        for (k, slot) in next.iter_mut().enumerate() {
            let carried = if k + n < 3 * n {
                self.overlap[k + n]
            } else {
                0.0
            };
            *slot = carried + z.get(k + n).copied().unwrap_or(0.0);
        }
        self.overlap = next;
        Ok(out)
    }

    /// §4.6.11.3.1 + §4.6.11.3.2 — produce the full-length (`N_l =
    /// 2048`) windowed time signal `z[i][n]` for this frame, before
    /// the inter-block overlap-add. Dispatches on `window_sequence`.
    fn windowed_signal(&self, spec: &[f64], ics_info: &IcsInfo) -> Result<Vec<f64>> {
        let left_shape = self.prev_shape().unwrap_or(ics_info.window_shape);
        let right_shape = ics_info.window_shape;
        match ics_info.window_sequence {
            WindowSequence::OnlyLong => {
                self.long_windowed(spec, left_shape, right_shape, LongKind::OnlyLong)
            }
            WindowSequence::LongStart => {
                self.long_windowed(spec, left_shape, right_shape, LongKind::Start)
            }
            WindowSequence::LongStop => {
                self.long_windowed(spec, left_shape, right_shape, LongKind::Stop)
            }
            WindowSequence::EightShort => self.short_windowed(spec, left_shape, right_shape),
        }
    }

    /// §4.6.11.3.2 a)/b)/d) — the three long-transform sequences. Each
    /// runs a single length-2048 IMDCT and applies a composite window
    /// whose left half (`ONLY_LONG`, `LONG_START`) or right half
    /// (`LONG_STOP`) is the full long half-window, and whose other
    /// half is shaped by the start/stop transition (a short half-window
    /// flanked by a flat `1.0` plateau and a zero region).
    fn long_windowed(
        &self,
        spec: &[f64],
        left_shape: WindowShape,
        right_shape: WindowShape,
        kind: LongKind,
    ) -> Result<Vec<f64>> {
        if spec.len() != self.family.frame_len() {
            return Err(Error::FilterbankInvalid);
        }
        let x = imdct(spec, self.family.long_transform_len());
        let w = self.long_window(left_shape, right_shape, kind)?;
        let z: Vec<f64> = x.iter().zip(w.iter()).map(|(&xv, &wv)| xv * wv).collect();
        Ok(z)
    }

    /// §4.6.11.3.2 — assemble the length-2048 window vector for a
    /// long-transform sequence.
    ///
    /// * `OnlyLong` (a): `[W_LEFT_l | W_RIGHT_l]`.
    /// * `Start` (b): left half is `W_LEFT_l`; the right half is a
    ///   flat `1.0` plateau over `[N_l/2, (3N_l − N_s)/4)`, the short
    ///   right half-window over `[(3N_l − N_s)/4, (3N_l + N_s)/4)`, and
    ///   `0.0` over `[(3N_l + N_s)/4, N_l)`.
    /// * `Stop` (d): the left half is `0.0` over `[0, (N_l − N_s)/4)`,
    ///   the short left half-window over `[(N_l − N_s)/4, (N_l +
    ///   N_s)/4)`, and a flat `1.0` plateau over `[(N_l + N_s)/4,
    ///   N_l/2)`; the right half is `W_RIGHT_l`.
    fn long_window(
        &self,
        left_shape: WindowShape,
        right_shape: WindowShape,
        kind: LongKind,
    ) -> Result<Vec<f64>> {
        let n_l = self.family.long_transform_len();
        match self.family.short_transform_len() {
            Some(n_s) => Ok(build_long_window_style(
                n_l,
                n_s,
                left_shape,
                right_shape,
                kind,
                WindowStyle::for_family(self.family),
            )),
            // LD: long-only — Start / Stop transitions do not exist
            // (§4.6.17.2.2), so only the OnlyLong composite is legal.
            None => match kind {
                LongKind::OnlyLong => {
                    let halves =
                        window_halves_style(n_l, left_shape, right_shape, WindowStyle::LowDelay);
                    let half_l = n_l / 2;
                    let mut w = vec![0.0f64; n_l];
                    w[..half_l].copy_from_slice(&halves.left);
                    for (m, &rv) in halves.right.iter().enumerate() {
                        w[half_l + m] = rv;
                    }
                    Ok(w)
                }
                _ => Err(Error::LdShortWindow),
            },
        }
    }
}

/// §4.6.11.3.2 — [`build_long_window`] generalized to an arbitrary
/// `(n_l, n_s)` transform family; every breakpoint is the spec's
/// `N_l`/`N_s` expression evaluated at the caller's lengths (the
/// standard family passes `(2048, 256)`, the SSR §4.6.12.1 per-band
/// family `(512, 64)`).
fn build_long_window_n(
    n_l: usize,
    n_s: usize,
    left_shape: WindowShape,
    right_shape: WindowShape,
    kind: LongKind,
) -> Vec<f64> {
    build_long_window_style(
        n_l,
        n_s,
        left_shape,
        right_shape,
        kind,
        WindowStyle::Standard,
    )
}

/// [`build_long_window_n`] with an explicit [`WindowStyle`] (the LD
/// families map `window_shape == 1` to the §4.6.17.2.3 low-overlap
/// window; the LD long-only path never reaches the Start / Stop
/// composites, but the parameterization keeps the construction
/// uniform).
fn build_long_window_style(
    n_l: usize,
    n_s: usize,
    left_shape: WindowShape,
    right_shape: WindowShape,
    kind: LongKind,
    style: WindowStyle,
) -> Vec<f64> {
    let long = window_halves_style(n_l, left_shape, right_shape, style);
    let short = window_halves_style(n_s, left_shape, right_shape, style);
    let half_l = n_l / 2;
    let mut w = vec![0.0f64; n_l];

    // Left half is always the plain long left half for OnlyLong /
    // Start; Stop replaces it with the start-transition mirror.
    match kind {
        LongKind::OnlyLong | LongKind::Start => {
            w[..half_l].copy_from_slice(&long.left);
        }
        LongKind::Stop => {
            // 0.0 over [0, (N_l − N_s)/4); short left half over
            // [(N_l − N_s)/4, (N_l + N_s)/4); 1.0 over
            // [(N_l + N_s)/4, N_l/2).
            let a = (n_l - n_s) / 4;
            for (m, &sv) in short.left.iter().enumerate() {
                w[a + m] = sv;
            }
            for slot in w.iter_mut().take(half_l).skip(a + n_s / 2) {
                *slot = 1.0;
            }
        }
    }

    match kind {
        LongKind::OnlyLong => {
            for (m, &rv) in long.right.iter().enumerate() {
                w[half_l + m] = rv;
            }
        }
        LongKind::Start => {
            // 1.0 over [N_l/2, (3N_l − N_s)/4); short right half
            // over [(3N_l − N_s)/4, (3N_l + N_s)/4); 0.0 after.
            let b = (3 * n_l - n_s) / 4;
            for slot in w.iter_mut().take(b).skip(half_l) {
                *slot = 1.0;
            }
            for (m, &rv) in short.right.iter().enumerate() {
                w[b + m] = rv;
            }
            // [(3N_l + N_s)/4, N_l) stays 0.0 from the vec init.
        }
        LongKind::Stop => {
            for (m, &rv) in long.right.iter().enumerate() {
                w[half_l + m] = rv;
            }
        }
    }
    w
}

impl Filterbank {
    /// §4.6.11.3.2 c) — the `EIGHT_SHORT` sequence: eight length-256
    /// IMDCTs, each windowed with a short window, then overlapped and
    /// added into the 2048-sample frame with leading/trailing zeros.
    ///
    /// Window-shape inheritance (§4.6.11.3.2): the *first* short
    /// window's left half uses the previous block's shape; every
    /// later short window's left half — and every short window's right
    /// half — uses this block's `window_shape`.
    fn short_windowed(
        &self,
        spec: &[f64],
        left_shape: WindowShape,
        right_shape: WindowShape,
    ) -> Result<Vec<f64>> {
        let n_s = self
            .family
            .short_transform_len()
            .ok_or(Error::LdShortWindow)?;
        let n_l = self.family.long_transform_len();
        let short_len = n_s / 2; // 128 (120)
        if spec.len() != NUM_SHORT_WINDOWS * short_len {
            return Err(Error::FilterbankInvalid);
        }

        // Per-window windowed length-N_s time signals.
        let mut windowed: Vec<Vec<f64>> = Vec::with_capacity(NUM_SHORT_WINDOWS);
        for j in 0..NUM_SHORT_WINDOWS {
            let coeffs = &spec[j * short_len..(j + 1) * short_len];
            let x = imdct(coeffs, n_s);
            // W_0 left half inherits the previous block's shape; all
            // other windows' left halves use this block's shape.
            let this_left = if j == 0 { left_shape } else { right_shape };
            let halves = window_halves(n_s, this_left, right_shape);
            let mut z = vec![0.0f64; n_s];
            for n in 0..n_s / 2 {
                z[n] = x[n] * halves.left[n];
            }
            for n in n_s / 2..n_s {
                z[n] = x[n] * halves.right[n - n_s / 2];
            }
            windowed.push(z);
        }

        // §4.6.11.3.2 c) overlap-add of the eight short windows into a
        // N_l-sample frame. Short window `j` starts at offset
        // `(N_l − N_s)/4 + j·N_s/2` (each successive short window is
        // hopped by N_s/2 = 128 (120) samples) — the spec's piecewise
        // z_{i,n} is exactly this 50%-overlap-add with the first
        // window placed at (N_l − N_s)/4 = 448 (420).
        let mut z = vec![0.0f64; n_l];
        let start = (n_l - n_s) / 4; // 448 (420)
        let hop = n_s / 2; // 128 (120)
        for (j, win) in windowed.iter().enumerate() {
            let base = start + j * hop;
            for (n, &v) in win.iter().enumerate() {
                z[base + n] += v;
            }
        }
        Ok(z)
    }
}

/// Discriminates the three long-transform `window_sequence` shapes
/// inside [`Filterbank::long_window`].
#[derive(Clone, Copy)]
enum LongKind {
    OnlyLong,
    Start,
    Stop,
}


