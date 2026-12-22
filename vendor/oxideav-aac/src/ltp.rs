//! Long-Term Prediction (LTP) synthesis — ISO/IEC 14496-3 §4.6.7.
//!
//! LTP is a forward-adaptive, single-tap time-domain predictor that
//! reduces inter-frame redundancy for signals with a clear pitch.
//! Because the predictor coefficients are transmitted as side
//! information (`ltp_data()`, Table 4.55, parsed by
//! [`crate::ics_info::LtpData`]), the decoder applies the predictor
//! without the round-off sensitivity of the backward-adaptive MPEG-2
//! frequency-domain predictor (§4.6.6).
//!
//! ## Scope of this module
//!
//! This module implements the §4.6.7.3 **long-window** decoding
//! process, which is the only window family LTP supports for the AAC
//! LTP audio object type (§4.6.7.1 restricts LTP to long windows for
//! bitstream compatibility with MPEG-2 AAC). The three long sequences
//! (`ONLY_LONG_SEQUENCE`, `LONG_START_SEQUENCE`, `LONG_STOP_SEQUENCE`)
//! are handled; `EIGHT_SHORT_SEQUENCE` is a no-op here (LTP is disabled
//! and the per-window predictors are reset, §4.6.7.3 / the short-block
//! reset note).
//!
//! The decode steps, transcribed from the §4.6.7.3 pseudo code:
//!
//! ```text
//! x_est = predict();              // 1-tap time-domain prediction
//! X_est = MDCT(x_est);            // windowed analysis transform
//! for (sfb = 0; sfb < num_sfb; sfb++)
//!     if (ltp_data_present && ltp_long_used[sfb])
//!         X_rec = X_est + Y_rec;  // add predicted spectrum
//!     else
//!         X_rec = Y_rec;          // pass the transmitted spectrum
//! ```
//!
//! * `predict()` forms `x_est(i) = ltp_coef · x_rec(i − M − ltp_lag)`,
//!   `i = 0 … N−1`, with `M = 0` for every non-LD AOT and `M = N/2`
//!   for ER AAC LD (§4.6.7.3; the LD lag is 10-bit with the
//!   `ltp_lag_update` repeat, §4.6.7.2). `x_rec` is the per-channel
//!   reconstruction history (see [`LtpState`]).
//! * `MDCT(x_est)` windows `x_est` with the current frame's §4.6.11
//!   long window and applies the §4.6.15.3.3 analysis transform
//!   (`crate::filterbank::forward_mdct`).
//! * `Y_rec` is the decoded (de-interleaved, inverse-quantised)
//!   spectrum; `X_est + Y_rec` replaces it on the sfb that carry
//!   `ltp_long_used == 1`.
//!
//! Per §4.6.7.4.1 (Figure 4.30) the LTP add precedes TNS synthesis in
//! the decode chain, so the spectrum passed in / out here is the
//! pre-TNS reconstructed spectrum.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::Error;
use crate::filterbank::{forward_mdct, long_only_window_family, short_window_j};
use crate::ics_info::{IcsInfo, LtpData, WindowSequence, WindowShape};
use crate::swb_offset::{FrameFamily, SHORT_WINDOW_LEN, short_window_offsets};

type Result<T> = core::result::Result<T, Error>;

/// The short transform length `N_s = 2 · 128 = 256` (§4.6.11.3.1).
const SHORT_TRANSFORM_LEN: usize = 2 * SHORT_WINDOW_LEN as usize;

/// ISO/IEC 14496-3:2001 §4.6.7.3 — the number of scalefactor bands a
/// short-window LTP contribution covers ("for (sfb = 0; sfb < 8;
/// sfb++)": the first 8 SFBs of each predicted subwindow only).
pub const LTP_SHORT_MAX_SFB: usize = 8;

/// Table 4.98 — the 8-entry LTP coefficient codebook. `ltp_coef`
/// (3 bits) indexes this table; the value is the single-tap predictor
/// gain applied in `LtpState::predict_long`.
pub const LTP_COEF: [f64; 8] = [
    0.570829, 0.696616, 0.813004, 0.911304, 0.984900, 1.067894, 1.194601, 1.369533,
];

/// Map a 3-bit `ltp_coef` index to its Table 4.98 gain.
///
/// Errors: [`Error::LtpInvalid`] if `index > 7`.
pub fn ltp_coefficient(index: u8) -> Result<f64> {
    LTP_COEF
        .get(index as usize)
        .copied()
        .ok_or(Error::LtpInvalid)
}

/// Per-channel LTP reconstruction-history buffer (§4.6.7.3).
///
/// The predictor reads `x_rec(i − M − ltp_lag)`; the buffer therefore
/// has to retain enough past output to cover the maximum lag
/// (`ltp_lag ≤ 2047`) plus the current transform window. The layout,
/// per §4.6.7.3:
///
/// * `x_rec(0 … N/2 − 1)` — the last aliased half window from the
///   current frame's IMDCT (the pre-overlap-add windowed tail);
/// * `x_rec(N/2 … N − 1)` — always all zeros;
/// * `x_rec(i < 0)` — the previous fully reconstructed time-domain
///   output of the decoder.
///
/// `Self::history` stores the `i < 0` region in chronological order
/// (oldest first), so `x_rec(j)` for `j < 0` is
/// `history[history.len() + j]`. `Self::aliased_tail` stores
/// `x_rec(0 … N/2 − 1)`. At the start of decoding the whole buffer is
/// zero, matching the §4.6.7.3 initialisation.
#[derive(Clone, Debug, Default)]
pub struct LtpState {
    /// The §4.5.1.1 frame-length family this channel decodes under.
    /// Sets the transform length `N`, the aliased-tail length `N/2`,
    /// the §4.6.7.3 LD lag offset `M = N/2`, and the history depth.
    family: FrameFamily,
    /// Previously reconstructed decoder output (the `i < 0` region),
    /// oldest sample first. Capped at [`Self::history_cap`] samples.
    history: Vec<f64>,
    /// `x_rec(0 … N/2 − 1)` — the current frame's aliased IMDCT half
    /// window, `family.frame_len()` samples. Empty before the first
    /// frame (treated as zeros).
    aliased_tail: Vec<f64>,
    /// §4.6.7.2 (ER AAC LD) `ltp_prev_lag` — the last transmitted
    /// `ltp_lag`, repeated when a frame signals
    /// `ltp_lag_update == 0`. Zero before any lag was transmitted.
    prev_lag: u16,
}

impl LtpState {
    /// Maximum 11-bit `ltp_lag` (§4.6.7.2), used to size the history
    /// buffer so the deepest possible prediction still has data.
    const MAX_LAG: usize = 2047;

    /// A fresh, all-zero LTP state (§4.6.7.3 initialisation) for the
    /// 1024-line family.
    pub fn new() -> Self {
        Self::default()
    }

    /// A fresh, all-zero LTP state for an arbitrary §4.5.1.1 family.
    /// For the LD families this arms the §4.6.7.3 `M = N/2` lag
    /// offset, the 10-bit lag range and the `ltp_prev_lag` repeat
    /// mechanism (§4.6.17.2.6 scales the delay buffer with the frame,
    /// 2048 / 1920 samples for N = 512 / 480).
    pub fn new_family(family: FrameFamily) -> Self {
        LtpState {
            family,
            ..Self::default()
        }
    }

    /// §4.6.7.3 — the LD lag offset `M`: `N/2` (== the frame length,
    /// since `N` is the transform window length `2 × frame_len`) for
    /// ER AAC LD, `0` otherwise.
    fn lag_offset(&self) -> usize {
        if self.family.is_ld() {
            self.family.frame_len()
        } else {
            0
        }
    }

    /// Resolve this frame's effective `ltp_lag` and update the
    /// `ltp_prev_lag` repeat state (§4.6.7.2, ER AAC LD): a
    /// transmitted lag becomes the new `ltp_prev_lag`; an absent lag
    /// (LD `ltp_lag_update == 0`) repeats the previous one. Non-LD
    /// streams always transmit the 11-bit lag, so the repeat arm is
    /// only reachable for LD.
    fn resolve_lag(&mut self, ltp: &LtpData) -> Result<u16> {
        match ltp.lag {
            Some(lag) => {
                self.prev_lag = lag;
                Ok(lag)
            }
            None => {
                if ltp.lag_update == Some(false) {
                    Ok(self.prev_lag)
                } else {
                    // A missing lag without the LD repeat signal is a
                    // malformed in-memory record.
                    Err(Error::LtpInvalid)
                }
            }
        }
    }

    /// Number of past-output samples to retain. The predictor needs
    /// `M + ltp_lag` samples before index 0 (`M = N/2` for LD), and
    /// the deepest window read is `N − 1`, so `MAX_LAG + M + N` past
    /// samples always suffice; the non-LD families keep the historic
    /// `MAX_LAG + N` depth.
    fn history_cap(&self) -> usize {
        Self::MAX_LAG + self.lag_offset() + self.family.long_transform_len()
    }

    /// Read `x_rec(j)` for any integer index `j` per the §4.6.7.3
    /// buffer arrangement. Out-of-range indices (deeper than the
    /// retained history, or `j ≥ N`) read as zero, matching the
    /// zero-initialised buffer.
    fn x_rec(&self, j: isize) -> f64 {
        let half = self.family.frame_len() as isize; // N/2
        if j < 0 {
            // Previous fully reconstructed output, chronological.
            let idx = self.history.len() as isize + j;
            if idx < 0 {
                0.0
            } else {
                self.history[idx as usize]
            }
        } else if j < half {
            // Aliased IMDCT half window.
            self.aliased_tail.get(j as usize).copied().unwrap_or(0.0)
        } else {
            // x_rec(N/2 … N−1) is always zero.
            0.0
        }
    }

    /// §4.6.7.3 `predict()` — form the predicted time-domain signal
    /// `x_est(i) = ltp_coef · x_rec(i − M − ltp_lag)`, `i = 0 … N−1`,
    /// with `M = N/2` for the ER AAC LD families and `M = 0`
    /// otherwise.
    fn predict_long(&self, lag: u16, coef: f64) -> Vec<f64> {
        let shift = lag as isize + self.lag_offset() as isize;
        (0..self.family.long_transform_len() as isize)
            .map(|i| coef * self.x_rec(i - shift))
            .collect()
    }

    /// Update the history after a frame is fully reconstructed.
    ///
    /// * `output` — this frame's `LONG_WINDOW_LEN` (1024) PCM samples,
    ///   i.e. the §4.6.11.3.3 overlap-added output, which become the
    ///   `i < 0` region for subsequent frames.
    /// * `aliased_tail` — this frame's `x_rec(0 … N/2 − 1)`, the
    ///   pre-overlap-add windowed IMDCT tail of length
    ///   `LONG_WINDOW_LEN`.
    ///
    /// Call once per frame, after synthesis, regardless of whether LTP
    /// was active, so the predictor history stays continuous.
    pub fn push_frame(&mut self, output: &[f64], aliased_tail: &[f64]) {
        self.history.extend_from_slice(output);
        let cap = self.history_cap();
        if self.history.len() > cap {
            let excess = self.history.len() - cap;
            self.history.drain(0..excess);
        }
        self.aliased_tail.clear();
        self.aliased_tail.extend_from_slice(aliased_tail);
    }

    /// §4.6.7.3 — apply long-window LTP to one channel's reconstructed
    /// spectrum in place.
    ///
    /// * `spec` — the `LONG_WINDOW_LEN` (1024) decoded coefficients
    ///   `Y_rec`, modified to `X_rec` on the predicted bands.
    /// * `ics_info` — provides `window_sequence`, `window_shape` and
    ///   `max_sfb`; LTP only acts on the three long sequences.
    /// * `ltp` — the parsed §4.6.7.2 side info for this channel.
    /// * `prev_shape` — the previous block's `window_shape`, governing
    ///   the left half of this block's analysis window
    ///   (§4.6.11.3.2). `None` before the first frame, in which case
    ///   the block's own shape is used for both halves.
    /// * `fs_index` — the sampling-frequency index, selecting the
    ///   §4.5.4 long-window scalefactor-band offsets.
    ///
    /// When LTP is inactive (short sequence, or `ltp.long_used` all
    /// false) the spectrum is left untouched. Errors:
    /// [`Error::LtpInvalid`] for an out-of-range `ltp_coef`, a missing
    /// `ltp_lag`, or a spectrum length that is not `LONG_WINDOW_LEN`;
    /// the [`Error`] surfaced by [`long_window_offsets`] for a bad
    /// `fs_index`.
    pub fn apply_long(
        &mut self,
        spec: &mut [f64],
        ics_info: &IcsInfo,
        ltp: &LtpData,
        prev_shape: Option<WindowShape>,
        fs_index: u8,
    ) -> Result<()> {
        self.apply_long_with_analysis(spec, ics_info, ltp, prev_shape, fs_index, |_| Ok(()))
    }

    /// §4.6.7.3 + §4.6.7.4.1 — the LTP long-window add with the
    /// Figure 4.30 **TNS analysis filter** inserted between
    /// `X_est = MDCT(x_est)` and the per-sfb `X_rec = X_est + Y_rec`.
    ///
    /// When TNS is active on the channel, the transmitted residual
    /// `Y_rec` carried in `spec` lives in the noise-shaped (pre-TNS-
    /// synthesis) domain. The LTP-predicted spectrum `X_est` is a clean
    /// MDCT, so it has to be pushed through the same all-zero TNS
    /// analysis filter before it can be added like-for-like. `analyze`
    /// applies that filter in place to the freshly transformed `X_est`
    /// (length `LONG_WINDOW_LEN`); pass a no-op closure when the channel
    /// carries no TNS (which is what [`Self::apply_long`] does).
    ///
    /// The subsequent §4.6.9 TNS *synthesis* pass over the combined
    /// `X_rec` (run by the element driver after this add) undoes the
    /// analysis on the LTP contribution while shaping the residual,
    /// per the §4.6.7.4.1 inverse-filter relationship.
    ///
    /// All other semantics match [`Self::apply_long`].
    pub fn apply_long_with_analysis<F>(
        &mut self,
        spec: &mut [f64],
        ics_info: &IcsInfo,
        ltp: &LtpData,
        prev_shape: Option<WindowShape>,
        fs_index: u8,
        analyze: F,
    ) -> Result<()>
    where
        F: FnOnce(&mut [f64]) -> Result<()>,
    {
        // §4.6.7.3 / short-block note: prediction is disabled for
        // EIGHT_SHORT_SEQUENCE in the long-window LTP path.
        if ics_info.window_sequence == WindowSequence::EightShort {
            return Ok(());
        }
        // The channel state and the frame side info must agree on the
        // §4.5.1.1 family (transform length, LD lag offset).
        if ics_info.family != self.family {
            return Err(Error::LtpInvalid);
        }
        if spec.len() != self.family.frame_len() {
            return Err(Error::LtpInvalid);
        }
        // The effective lag (with the LD ltp_prev_lag repeat) must be
        // resolved on EVERY LTP-bearing frame — even one that flags no
        // bands — so the repeat state tracks the wire exactly.
        let lag = self.resolve_lag(ltp)?;
        // No bands flagged → nothing to add.
        if !ltp.long_used.iter().any(|&u| u) {
            return Ok(());
        }

        let coef = ltp_coefficient(ltp.coef)?;

        // predict() → MDCT(x_est).
        let n_transform = self.family.long_transform_len();
        let x_est = self.predict_long(lag, coef);
        let left_shape = prev_shape.unwrap_or(ics_info.window_shape);
        let window = long_only_window_family(self.family, left_shape, ics_info.window_shape);
        let z: Vec<f64> = x_est
            .iter()
            .zip(window.iter())
            .map(|(&x, &w)| x * w)
            .collect();
        let mut x_est_spec = forward_mdct(&z, n_transform);

        // §4.6.7.4.1 / Figure 4.30: TNS analysis filter on X_est.
        analyze(&mut x_est_spec)?;

        // Per-sfb: X_rec = X_est + Y_rec where ltp_long_used[sfb].
        let offsets = crate::swb_offset::long_window_offsets_family(self.family, fs_index)?;
        let num_sfb = ics_info.max_sfb as usize;
        for sfb in 0..num_sfb {
            if !ltp.long_used.get(sfb).copied().unwrap_or(false) {
                continue;
            }
            let start = offsets[sfb] as usize;
            let end = offsets[sfb + 1] as usize;
            for c in start..end.min(spec.len()) {
                spec[c] += x_est_spec[c];
            }
        }
        Ok(())
    }

    /// ISO/IEC 14496-3:**2001** §4.6.7.3 — short-window LTP synthesis
    /// for one channel's `EIGHT_SHORT_SEQUENCE` spectrum, in place.
    ///
    /// This is the reconstruction counterpart of the 2001-edition
    /// `ltp_data()` short branch (`ltp_short_used[w]` /
    /// `ltp_short_lag[w]`, parsed under
    /// [`crate::ics_info::LtpEdition::Iso2001`]). The 2009 edition
    /// **removed** short-window LTP entirely (§4.6.7.1 "LTP is
    /// restricted to long windows only"), so this entry point is never
    /// reached by the 2009 decode chain; it exists for 2001-edition
    /// streams. Per the 2001 pseudo-code, for each of the eight
    /// subwindows `w` flagged `ltp_short_used[w]`:
    ///
    /// ```text
    /// x_est = predict();            // lag = ltp_lag + ltp_short_lag[w]
    /// X_est = MDCT(x_est);          // the 256-point short transform
    /// for (sfb = 0; sfb < 8; sfb++) // first 8 SFBs only
    ///     X_rec = X_est + Y_rec;
    /// ```
    ///
    /// with the same Table 4.98 `ltp_coef` for every subwindow, and
    /// `ltp_short_lag[w] ∈ −8..=7` a per-window *relative* delay added
    /// to the frame's 11-bit `ltp_lag` (`0` when
    /// `ltp_short_lag_present[w] == 0`). A negative combined lag
    /// (possible only when `ltp_lag < 8`) is floored at `0` — the
    /// history holds no future samples.
    ///
    /// ## The `window_origins` parameter — a documented spec ambiguity
    ///
    /// §4.6.7.3 (2001) states the `x_rec` buffer arrangement once, in
    /// terms of a single long transform, and never respecifies the
    /// **index origin of each subwindow** into that shared history —
    /// i.e. which absolute history position subwindow `w`'s
    /// `x_est(0)` reads from (see the staged analysis
    /// `docs/audio/aac/short-window-ltp-blocked.md` §5; no encoder
    /// emits this syntax and no reference decode exists to pin it).
    /// Rather than invent a convention, this routine takes the
    /// per-subwindow origin explicitly: subwindow `w` predicts
    /// `x_est(i) = ltp_coef · x_rec(window_origins[w] + i − lag_w)`
    /// for `i = 0..256`. When a fixture (or errata) eventually fixes
    /// the origin rule, the caller encodes it here without touching
    /// the pinned math.
    ///
    /// Errors: [`Error::LtpInvalid`] when `ics_info` is not
    /// `EIGHT_SHORT_SEQUENCE`, `spec` is not the 8 × 128 window-major
    /// short spectrum, `ltp.short` is missing / not 8 entries, the
    /// frame `ltp_lag` is absent, or `ltp_coef` is out of range.
    pub fn apply_short_2001(
        &self,
        spec: &mut [f64],
        ics_info: &IcsInfo,
        ltp: &LtpData,
        prev_shape: Option<WindowShape>,
        fs_index: u8,
        window_origins: &[isize; 8],
    ) -> Result<()> {
        if ics_info.window_sequence != WindowSequence::EightShort {
            return Err(Error::LtpInvalid);
        }
        let wlen = SHORT_WINDOW_LEN as usize;
        if spec.len() != 8 * wlen {
            return Err(Error::LtpInvalid);
        }
        let Some(short) = ltp.short.as_ref() else {
            return Err(Error::LtpInvalid);
        };
        if short.len() != 8 {
            return Err(Error::LtpInvalid);
        }
        if !short.iter().any(|s| s.used) {
            return Ok(());
        }
        let coef = ltp_coefficient(ltp.coef)?;
        let lag = ltp.lag.ok_or(Error::LtpInvalid)? as isize;
        let offsets = short_window_offsets(fs_index)?;
        let num_sfb = LTP_SHORT_MAX_SFB
            .min(ics_info.max_sfb as usize)
            .min(offsets.len() - 1);
        let left_shape = prev_shape.unwrap_or(ics_info.window_shape);

        for (w, sw) in short.iter().enumerate() {
            if !sw.used {
                continue;
            }
            // lag_w = ltp_lag + ltp_short_lag[w], floored at 0.
            let lag_w = (lag + isize::from(sw.lag)).max(0);
            let origin = window_origins[w];
            let x_est: Vec<f64> = (0..SHORT_TRANSFORM_LEN as isize)
                .map(|i| coef * self.x_rec(origin + i - lag_w))
                .collect();
            // Window subwindow w (window 0's left half inherits the
            // previous block's shape, §4.6.11.3.2) and run the
            // 256-point analysis transform.
            let window = short_window_j(w, left_shape, ics_info.window_shape);
            let z: Vec<f64> = x_est
                .iter()
                .zip(window.iter())
                .map(|(&x, &wv)| x * wv)
                .collect();
            let x_est_spec = forward_mdct(&z, SHORT_TRANSFORM_LEN);
            // X_rec = X_est + Y_rec on the first 8 SFBs.
            let base = w * wlen;
            for sfb in 0..num_sfb {
                let start = offsets[sfb] as usize;
                let end = (offsets[sfb + 1] as usize).min(wlen);
                for c in start..end {
                    spec[base + c] += x_est_spec[c];
                }
            }
        }
        Ok(())
    }
}

