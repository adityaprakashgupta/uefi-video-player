//! SSR front-half filterbank — ISO/IEC 14496-3 §4.6.12.1 (matching
//! ISO/IEC 13818-7 §16.1): the spectrum → PQF-band de-interleave, the
//! even-band spectral reversal, and the per-band 256/32-line IMDCTs
//! with the quarter-scale §4.6.11.3.2 windows.
//!
//! When the gain control tool is active (the SSR object type, AOT 3),
//! the §4.6.11 filterbank configuration changes (§4.6.12.1):
//!
//! * the IMDCT is 256 lines instead of 1024 (one per PQF band) for the
//!   long window sequences, and 32 lines instead of 128 (eight per
//!   band) for `EIGHT_SHORT_SEQUENCE`;
//! * "the filter bank tool outputs a total of 2048 non-overlapped
//!   values per frame" — four bands × 512 windowed samples, handed to
//!   the §4.6.12.3.3 gain-control windowing/overlap stage as
//!   `U_{W,B}(j)`;
//! * "the order of the MDCT coefficients in each even PQF band must be
//!   reversed … exchanging the higher frequency MDCT coefficients with
//!   the lower frequency MDCT coefficients".
//!
//! ## The spectrum → band arrangement
//!
//! The PQF splits the input into "four equal width frequency bands"
//! (Annex C.2.1.1), band `B` covering the `B`-th quarter of the
//! spectrum in ascending frequency (its modulator is centred on
//! `(2B+1)π/8`). The transmitted spectrum keeps the ordinary
//! ascending-frequency coefficient order (the §4.5.2.3 scalefactor-band
//! machinery runs on it unchanged), so band `B`'s 256 (long) / 32
//! (short, per window) coefficient column is the contiguous quarter
//! `spec[256·B ..][..256]` / `spec[128·w + 32·B ..][..32]`.
//!
//! ## Which bands are "even"
//!
//! The §4.6.12.2 definitions count IPQF bands ordinally — `max_band`
//! is defined over "the 2nd / 3rd / 4th IPQF band" — so the "even PQF
//! `band[s]`" whose coefficients are reversed are the 2nd and 4th, i.e.
//! 0-based bands 1 and 3. This is also forced by the filterbank
//! mathematics: decimating band `B` by four spectrally inverts the
//! odd-indexed (0-based) bands, so exactly those bands need the
//! reversal for the assembled spectrum to be frequency-ascending. The
//! `tone_lands_at_its_spectral_bin` test pins this against the Annex
//! C.2.1.1 analysis PQF: a pure tone encoded through the PQF → MDCT →
//! reversal chain peaks at its global spectral bin only under this
//! convention (bands 1 and 3 mirror without it).
//!
//! ## Provenance
//!
//! Transform sizes, output layout and the reversal rule are the
//! §4.6.12.1 / §16.1 prose; the window geometry is §4.6.11.3.2
//! evaluated at the `(512, 64)` family with the KBD windows pinned
//! against Tables 4.A.13 / 4.A.14; the validation PQF is the Annex
//! C.2.1.1 formula. All from the spec PDFs staged under
//! `docs/audio/aac/`. No external SSR implementation was consulted.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::Error;
use crate::filterbank::{imdct, long_sequence_window_n, short_window_n};
use crate::ics_info::{IcsInfo, WindowSequence, WindowShape};
use crate::ipqf::NUM_BANDS;

type Result<T> = core::result::Result<T, Error>;

/// The SSR per-band long transform length (§4.6.12.1: 256 lines →
/// `N = 512`).
pub const SSR_LONG_TRANSFORM: usize = 512;
/// The SSR per-band short transform length (§4.6.12.1: 32 lines →
/// `N = 64`).
pub const SSR_SHORT_TRANSFORM: usize = 64;
/// Spectral lines per band for the long window sequences.
pub const BAND_LINES_LONG: usize = SSR_LONG_TRANSFORM / 2; // 256
/// Spectral lines per band per short window.
pub const BAND_LINES_SHORT: usize = SSR_SHORT_TRANSFORM / 2; // 32
/// Short windows in an `EIGHT_SHORT_SEQUENCE`.
const NUM_SHORT_WINDOWS: usize = 8;
/// Non-overlapped windowed samples each band contributes per frame
/// (§4.6.12.1: `4 × 512 = 2048` total).
pub const BAND_SAMPLES_PER_FRAME: usize = SSR_LONG_TRANSFORM;

/// §4.6.12.1 — split the frame's 1024 decoded spectral coefficients
/// into the four PQF-band coefficient columns, applying the even-band
/// (0-based 1 and 3, see the module notes) spectral reversal.
///
/// * Long sequences: `spec` is the 1024-line frequency-ascending
///   spectrum; band `B`'s column is `spec[256·B ..][..256]`, reversed
///   for bands 1 and 3.
/// * `EIGHT_SHORT_SEQUENCE`: `spec` is window-major (window `w` at
///   `spec[128·w ..][..128]`); band `B`'s column concatenates the
///   eight per-window quarters `spec[128·w + 32·B ..][..32]` (each
///   reversed for bands 1 and 3), so it is itself window-major.
///
/// Errors with [`Error::FilterbankInvalid`] if `spec` is not 1024
/// coefficients.
pub fn split_bands(spec: &[f64], seq: WindowSequence) -> Result<[Vec<f64>; NUM_BANDS]> {
    if spec.len() != NUM_BANDS * BAND_LINES_LONG {
        return Err(Error::FilterbankInvalid);
    }
    let mut bands: [Vec<f64>; NUM_BANDS] =
        core::array::from_fn(|_| Vec::with_capacity(BAND_LINES_LONG));
    match seq {
        WindowSequence::EightShort => {
            for w in 0..NUM_SHORT_WINDOWS {
                let win =
                    &spec[w * (NUM_BANDS * BAND_LINES_SHORT)..][..NUM_BANDS * BAND_LINES_SHORT];
                for (b, band) in bands.iter_mut().enumerate() {
                    let col = &win[b * BAND_LINES_SHORT..][..BAND_LINES_SHORT];
                    if b % 2 == 1 {
                        band.extend(col.iter().rev());
                    } else {
                        band.extend_from_slice(col);
                    }
                }
            }
        }
        _ => {
            for (b, band) in bands.iter_mut().enumerate() {
                let col = &spec[b * BAND_LINES_LONG..][..BAND_LINES_LONG];
                if b % 2 == 1 {
                    band.extend(col.iter().rev());
                } else {
                    band.extend_from_slice(col);
                }
            }
        }
    }
    Ok(bands)
}

/// The stateful SSR front-half synthesis for one channel: the
/// §4.6.12.1 band split + per-band IMDCT + quarter-scale §4.6.11.3.2
/// windowing, producing the non-overlapped `U_{W,B}(j)` columns the
/// §4.6.12.3.3 gain-control stage consumes.
///
/// Carries the previous block's `window_shape` across frames (the left
/// half of every window inherits it, §4.6.11.3.2 — the SSR family
/// keeps the standard inheritance rule).
#[derive(Debug, Clone, Default)]
pub struct SsrSynthesis {
    /// `window_shape` of the previous block; `None` before the first
    /// frame (the first block uses its own shape for both halves).
    prev_shape: Option<WindowShape>,
}

impl SsrSynthesis {
    /// A fresh front half with no previous-block shape.
    #[must_use]
    pub fn new() -> Self {
        SsrSynthesis::default()
    }

    /// Produce the four per-band non-overlapped windowed columns
    /// `U_{W,B}` for one frame.
    ///
    /// `spec` is the frame's decoded 1024-line spectrum (window-major
    /// for `EIGHT_SHORT_SEQUENCE`). Each returned column holds
    /// [`BAND_SAMPLES_PER_FRAME`] (512) samples: a single windowed
    /// 512-sample block for the long sequences, or eight windowed
    /// 64-sample blocks concatenated window-major for
    /// `EIGHT_SHORT_SEQUENCE` — exactly the `u` layout
    /// [`crate::gain_control::GainBandState::window_overlap`] expects.
    pub fn windowed_bands(
        &mut self,
        spec: &[f64],
        ics_info: &IcsInfo,
    ) -> Result<[Vec<f64>; NUM_BANDS]> {
        let left_shape = self.prev_shape.unwrap_or(ics_info.window_shape);
        let right_shape = ics_info.window_shape;
        let seq = ics_info.window_sequence;
        let cols = split_bands(spec, seq)?;

        let mut out: [Vec<f64>; NUM_BANDS] = core::array::from_fn(|_| Vec::new());
        match seq {
            WindowSequence::EightShort => {
                // Eight per-band 32-line IMDCTs, each windowed with the
                // 64-sample short window (window 0's left half inherits
                // the previous block's shape). No intra-sequence
                // overlap-add here: §4.6.12.3.3 performs it after the
                // gain is applied.
                for (band, col) in out.iter_mut().zip(cols.iter()) {
                    let mut u = Vec::with_capacity(BAND_SAMPLES_PER_FRAME);
                    for w in 0..NUM_SHORT_WINDOWS {
                        let lines = &col[w * BAND_LINES_SHORT..][..BAND_LINES_SHORT];
                        let x = imdct(lines, SSR_SHORT_TRANSFORM);
                        let win = short_window_n(SSR_SHORT_TRANSFORM, w, left_shape, right_shape);
                        u.extend(x.iter().zip(win.iter()).map(|(&xv, &wv)| xv * wv));
                    }
                    band.extend_from_slice(&u);
                }
            }
            _ => {
                let win = long_sequence_window_n(
                    SSR_LONG_TRANSFORM,
                    SSR_SHORT_TRANSFORM,
                    seq,
                    left_shape,
                    right_shape,
                )?;
                for (band, col) in out.iter_mut().zip(cols.iter()) {
                    let x = imdct(col, SSR_LONG_TRANSFORM);
                    band.extend(x.iter().zip(win.iter()).map(|(&xv, &wv)| xv * wv));
                }
            }
        }

        self.prev_shape = Some(right_shape);
        Ok(out)
    }
}


