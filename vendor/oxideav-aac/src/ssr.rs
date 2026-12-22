//! SSR per-channel gain-control + IPQF back-end driver (ISO/IEC
//! 14496-3 §4.6.12).
//!
//! [`SsrGainControl`] composes the four-band gain-control state
//! ([`crate::gain_control::GainBandState`]) and the IPQF synthesizer
//! ([`crate::ipqf::Ipqf`]) into one persistent per-channel pipeline.
//! Per frame it consumes the four per-band IMDCT outputs `U_{W,B}` plus
//! the `gain_control_data()` side info and returns the reconstructed
//! PCM time signal `AS(n)`:
//!
//! ```text
//! for each PQF band B in 0..4:
//!     V_B = GainBandState[B].window_overlap(ladder[B], U_B, seq)   §4.6.12.3.3
//! AS = IPQF.synthesize([V_0, V_1, V_2, V_3])                       §4.6.12.3.4
//! ```
//!
//! ## Front half
//!
//! [`SsrGainControl`] runs the §4.6.12.3.3–4 *back half* of the SSR
//! tool: the per-band gain windowing/overlap and the IPQF synthesis,
//! from caller-supplied non-overlapped `U_{W,B}` columns. The
//! §4.6.12.1 *front half* — splitting the transmitted spectrum into
//! the four PQF-band coefficient columns, the even-band spectral
//! reversal, and the per-band 256-line (long) / 32-line (short)
//! IMDCTs + windows — lives in [`crate::ssr_filterbank`];
//! [`SsrChannelDecoder`] chains the two into the complete
//! spectrum → PCM pipeline.
//!
//! ## Provenance
//!
//! Composes the §4.6.12.1 front half ([`crate::ssr_filterbank`]) and
//! the §4.6.12.3.1–4 stages implemented in [`crate::gain_control`] and
//! [`crate::ipqf`]; no new tables. No external SSR implementation was
//! consulted — the full-pipeline tests below validate against the
//! Annex C.2.1.1 analysis PQF and the §4.6.11 TDAC property.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::Result;
use crate::gain_control::{GainBandState, band_record};
use crate::gain_control_data::GainControlData;
use crate::ics_info::{IcsInfo, WindowSequence};
use crate::ipqf::{Ipqf, NUM_BANDS};
use crate::ssr_filterbank::SsrSynthesis;

/// One channel's persistent SSR gain-control + IPQF state: the four
/// per-band [`GainBandState`] carries plus the streaming [`Ipqf`].
#[derive(Debug, Clone)]
pub struct SsrGainControl {
    /// Per-PQF-band gain-control cross-frame state (`PFMD` / `PT`).
    bands: [GainBandState; NUM_BANDS],
    /// The streaming IPQF synthesizer (cross-frame band history).
    ipqf: Ipqf,
}

impl Default for SsrGainControl {
    fn default() -> Self {
        Self::new()
    }
}

impl SsrGainControl {
    /// A fresh per-channel SSR pipeline with the §4.6.12 spec initial
    /// state (`PFMD ≡ 1.0`, `PT ≡ 0.0`, zero IPQF history).
    #[must_use]
    pub fn new() -> Self {
        SsrGainControl {
            bands: core::array::from_fn(|_| GainBandState::new()),
            ipqf: Ipqf::new(),
        }
    }

    /// Reconstruct one frame of PCM `AS(n)` from the four per-band IMDCT
    /// outputs and the frame's gain-control side info.
    ///
    /// * `u` — the four non-overlapped per-band IMDCT outputs
    ///   `U_{W,B}`. `u[B]` is the band-`B` column: a single 512-sample
    ///   window for the long sequences, or eight 64-sample windows
    ///   concatenated for `EIGHT_SHORT_SEQUENCE`.
    /// * `gcd` — the decoded `gain_control_data()` (`None` ⇒ no gain
    ///   control active this frame, every band runs `T = U`).
    /// * `seq` — the frame's `window_sequence`.
    ///
    /// Returns `NUM_BANDS · |V_B|` PCM samples (`4 · 256 = 1024` for the
    /// steady `ONLY_LONG` / `EIGHT_SHORT` case).
    #[must_use]
    pub fn decode_frame(
        &mut self,
        u: &[Vec<f64>; NUM_BANDS],
        gcd: Option<&GainControlData>,
        seq: WindowSequence,
    ) -> Vec<f64> {
        // §4.6.12.3.3 — per-band gain windowing + overlap → V_B.
        let mut v: [Vec<f64>; NUM_BANDS] = core::array::from_fn(|_| Vec::new());
        for (b, slot) in v.iter_mut().enumerate() {
            // Spec band index is 1..=3 for gain-controlled bands; PQF
            // band 0 never carries a ladder (§4.6.12.3.3 `B == 0`).
            let ladder = gcd.and_then(|g| band_record(g, b));
            *slot = self.bands[b].window_overlap(ladder, &u[b], seq);
        }

        // §4.6.12.3.4 — IPQF synthesis. All four V_B share the same
        // per-frame length by construction.
        let len = v[0].len();
        debug_assert!(v.iter().all(|vb| vb.len() == len));
        let band_refs: [&[f64]; NUM_BANDS] = core::array::from_fn(|b| v[b].as_slice());
        self.ipqf.synthesize(&band_refs, len)
    }
}

/// One channel's *complete* §4.6.12 SSR reconstruction pipeline: the
/// §4.6.12.1 front-half filterbank ([`SsrSynthesis`] — band split,
/// even-band reversal, per-band 256/32-line IMDCTs + windows) chained
/// into the §4.6.12.3 gain-control + IPQF back end
/// ([`SsrGainControl`]).
///
/// This is the SSR (AOT 3) replacement for the per-channel §4.6.11
/// [`crate::filterbank::Filterbank`]: it consumes the same decoded
/// 1024-line spectrum (window-major for `EIGHT_SHORT_SEQUENCE`, after
/// TNS) and produces the frame's PCM time signal `AS(n)`.
#[derive(Debug, Clone, Default)]
pub struct SsrChannelDecoder {
    /// §4.6.12.1 front half (carries the previous block's
    /// `window_shape`).
    synth: SsrSynthesis,
    /// §4.6.12.3 back half (carries `PFMD` / `PT` / IPQF history).
    gain: SsrGainControl,
}

impl SsrChannelDecoder {
    /// A fresh SSR channel pipeline with the spec initial state.
    #[must_use]
    pub fn new() -> Self {
        SsrChannelDecoder::default()
    }

    /// Decode one frame: 1024-line spectrum (+ this frame's
    /// `gain_control_data()`, if any) → PCM `AS(n)`.
    ///
    /// The output length follows the §4.6.12.3.3 band fragment length
    /// times the four-band IPQF interpolation: 1024 samples for
    /// `ONLY_LONG` / `EIGHT_SHORT`, 1472 for `LONG_START`, 576 for
    /// `LONG_STOP` (a `START`/`STOP` pair still totals 2048, so stream
    /// timing is preserved).
    pub fn decode_frame(
        &mut self,
        spec: &[f64],
        ics_info: &IcsInfo,
        gcd: Option<&GainControlData>,
    ) -> Result<Vec<f64>> {
        let u = self.synth.windowed_bands(spec, ics_info)?;
        Ok(self.gain.decode_frame(&u, gcd, ics_info.window_sequence))
    }
}


