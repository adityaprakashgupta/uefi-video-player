//! Channel-element decode driver — the §4.6 block-order chain that
//! turns a parsed `single_channel_element()` (SCE / LFE) or
//! `channel_pair_element()` (CPE) into PCM-domain samples.
//!
//! Every per-tool reconstruction primitive landed in earlier rounds;
//! what was missing was the element-level glue that runs them in the
//! ISO/IEC 14496-3 §4.6 block order and carries the per-channel
//! filterbank overlap state across frames. This module is that glue.
//!
//! ## §4.6 block order
//!
//! For a single channel the per-channel chain is (§4.6, Figure 4.1 /
//! the "Decoder block diagram"):
//!
//! 1. **Noiseless decoding** — `spectral_data()` (Table 4.56), already
//!    parsed into [`crate::spectral_data::SpectralData`].
//! 2. **Pulse fix-up** (§4.6.3.3) — fold the `±pulse_amp` corrections
//!    into the quantised spectrum (long windows only, Table 4.50
//!    Note 1).
//! 3. **Inverse quantisation** (§4.6.1.3) + **scalefactor application**
//!    (§4.6.2.3.3) — [`crate::dequant::rescale_spectrum`] over the
//!    §4.6.2.3.2-accumulated absolute scalefactors.
//! 4. **De-interleave** (§4.6.3.3 `quant_to_spec()`) — group-interleaved
//!    transmission order → window-major `spec[w][k]`
//!    ([`crate::decoded_spectrum::quant_to_spec`]).
//! 5. **Joint stereo / noise** (CPE only, §4.6.8 / §4.6.13) — M/S
//!    de-matrix (§4.6.8.1), then intensity stereo (§4.6.8.2), then PNS
//!    (§4.6.13). The spec applies these *before* TNS (§4.6.13.5: noise
//!    is injected prior to the TNS step) and on the de-interleaved
//!    pre-TNS spectrum, which is exactly the
//!    [`crate::ms_stereo::ChannelPairSpectra`] /
//!    [`crate::intensity_stereo::IntensityPairSpectra`] /
//!    [`crate::pns::PnsChannel`] contract.
//! 6. **TNS** (§4.6.9) — [`crate::tns_frame::tns_decode_frame`] in
//!    place on the window-major spectrum.
//! 7. **Filterbank** (§4.6.11) — IMDCT + window + inter-frame
//!    overlap-add ([`crate::filterbank::Filterbank::synthesize`]),
//!    emitting `LONG_WINDOW_LEN` (1024) PCM samples per channel per
//!    frame.
//!
//! Because the joint-stereo / noise tools (step 5) sit *between*
//! `quant_to_spec()` and TNS, the CPE path cannot reuse the
//! single-channel [`crate::decoded_spectrum::decode_channel_spectrum`]
//! (which runs TNS internally at the end of its own chain). This module
//! therefore composes the finer-grained primitives directly:
//! `reconstruct_pre_pair` runs steps 2–4 for one channel, the pair
//! tools run on both pre-TNS spectra, then `finish_channel` runs
//! steps 6–7 per channel.
//!
//! ## Scope
//!
//! * **LTP (§4.6.7)** is wired in for long windows: `finish_channel`
//!   runs the §4.6.7.4.1 / Figure 4.30 block order — long-term
//!   synthesis (with the all-zero TNS analysis filter on `X_est`)
//!   *before* the §4.6.9 TNS synthesis filter — and advances the
//!   per-channel [`crate::ltp::LtpState`] reconstruction history each
//!   frame. Short-window LTP and the ER AAC LD `M = N/2` lag offset
//!   remain out of scope (the predictor is left off for those, per the
//!   §4.6.7.1 long-window restriction).
//! * **Frequency-domain prediction (§4.6.6)** is wired in for the AAC
//!   Main object type (AOT 1): `finish_channel` runs the
//!   §4.6.6.3.2.1 backward-adaptive predictor bank
//!   ([`crate::predictor::PredictorBank`]) on every long frame *before*
//!   §4.6.7 LTP / §4.6.9 TNS, adding `x_est + y_rec` on the signalled
//!   bands and resetting the signalled group / the whole bank on a short
//!   block. The per-channel bank persists across frames so the LMS
//!   coefficients keep adapting. Prediction and LTP are mutually
//!   exclusive by object type (AOT 1 carries no `ltp_data`), so only one
//!   predictor ever fires per channel.
//! * **SSR gain control (§4.6.12)** is wired in for the SSR object
//!   type (AOT 3): `finish_channel` replaces the §4.6.11 filterbank
//!   with the per-channel [`crate::ssr::SsrChannelDecoder`] pipeline —
//!   the §4.6.12.1 four-band front-half filterbank, the §4.6.12.3 gain
//!   compensation/overlap driven by the frame's `gain_control_data()`,
//!   and the IPQF synthesis. Note the §4.6.12.3.3 variable per-frame
//!   output length (1472 / 576 for `LONG_START` / `LONG_STOP`).
//! * PNS output is RNG-defined per §4.6.13.3 (only the per-band L2 norm
//!   is spec-determined); the driver uses the default
//!   [`crate::pns::gen_rand_vector`] LCG, seeded once per decoder so the
//!   noise is reproducible across a decode run, or restarted at every
//!   frame from the frame's own bytes ([`ElementDecoder::reseed_pns`],
//!   the stream decoder's opt-in per-frame seed) so it is reproducible
//!   wherever a decode run begins.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::cce::CouplingChannelElement;
use crate::decoded_spectrum::quant_to_spec;
use crate::dequant::rescale_spectrum;
use crate::filterbank::Filterbank;
use crate::ics_body::IcsBody;
use crate::ics_info::IcsInfo;
use crate::intensity_stereo::{IntensityPairSpectra, apply_intensity_stereo};
use crate::ltp::LtpState;
use crate::ms_stereo::{ChannelPairSpectra, MsMaskPresent, apply_ms_stereo};
use crate::pns::{PnsChannel, apply_pns, apply_pns_pair_channels, gen_rand_vector};
use crate::predictor::PredictorBank;
use crate::scale_factor_data::{AbsoluteScaleFactorEntry, AbsoluteScaleFactors, accumulate};
use crate::section_data::ZERO_HCB;
use crate::spectral_data::SpectralData;
use crate::ssr::SsrChannelDecoder;
use crate::swb_offset::apply_pulse_data_family;
use crate::tns_frame::{tns_analysis_frame_ics, tns_decode_frame_ics};
use crate::{Error, Result};

/// One channel's parsed Table 4.50 body plus its Table 4.56 spectrum,
/// bundled so the element driver can take them by reference.
#[derive(Debug)]
pub struct ChannelInput<'a> {
    /// The parsed `individual_channel_stream()` body
    /// ([`IcsBody::parse`] / [`IcsBody::parse_with_ics_info`]).
    pub body: &'a IcsBody,
    /// The channel's `ics_info()`. For an SCE / LFE or a non-shared
    /// CPE this is `body.ics_info`; for a `common_window == 1` CPE this
    /// is the shared `ics_info` the caller parsed once.
    pub ics_info: &'a IcsInfo,
    /// The channel's parsed `spectral_data()`
    /// ([`SpectralData::parse`]).
    pub spectral: &'a SpectralData,
}

/// Expand a wire-order [`AbsoluteScaleFactors`] into the band-indexed
/// `track[g][sfb]` layout (size `num_window_groups × max_sfb`) the
/// §4.6.8.2 / §4.6.13 synthesis passes consume.
///
/// `accumulate()` returns one record per non-`ZERO_HCB` band in
/// wire (low-frequency-first) order; the joint-stereo / noise tools
/// instead index by `(g, sfb)`. This walks `sfb_cb[g][sfb]` in lock-step
/// with the wire records and scatters the requested track value into the
/// `(g, sfb)` slot, leaving non-matching bands at `default`.
///
/// `pick` maps an [`AbsoluteScaleFactorEntry`] to the track value of
/// interest (`is_pos` or `noise_nrg`), or `None` for a record that
/// belongs to a different track (in which case the slot stays
/// `default`).
fn band_indexed_track<F>(
    abs: &AbsoluteScaleFactors,
    sfb_cb: &[Vec<u8>],
    max_sfb: usize,
    default: i32,
    pick: F,
) -> Result<Vec<Vec<i32>>>
where
    F: Fn(&AbsoluteScaleFactorEntry) -> Option<i32>,
{
    if abs.entries.len() != sfb_cb.len() {
        return Err(Error::ElementDecodeInvalid);
    }
    let mut out: Vec<Vec<i32>> = Vec::with_capacity(sfb_cb.len());
    for (group_records, group_cb) in abs.entries.iter().zip(sfb_cb.iter()) {
        if group_cb.len() < max_sfb {
            return Err(Error::ElementDecodeInvalid);
        }
        let mut row = vec![default; max_sfb];
        let mut rec = group_records.iter();
        for (sfb, &cb) in group_cb.iter().enumerate() {
            if cb == ZERO_HCB {
                continue;
            }
            // Every non-ZERO_HCB band consumes exactly one wire record,
            // in lock-step with the accumulate() walk.
            let entry = rec.next().ok_or(Error::ElementDecodeInvalid)?;
            if sfb < max_sfb
                && let Some(v) = pick(entry)
            {
                row[sfb] = v;
            }
        }
        out.push(row);
    }
    Ok(out)
}

/// Band-indexed `is_pos[g][sfb]` (§4.6.8.1.4), default `0` on
/// non-intensity bands.
pub(crate) fn is_pos_table(
    abs: &AbsoluteScaleFactors,
    sfb_cb: &[Vec<u8>],
    max_sfb: usize,
) -> Result<Vec<Vec<i32>>> {
    band_indexed_track(abs, sfb_cb, max_sfb, 0, |e| match e {
        AbsoluteScaleFactorEntry::IsPos(p) => Some(i32::from(*p)),
        _ => None,
    })
}

/// Band-indexed `noise_nrg[g][sfb]` (§4.6.13.3), default `0` on
/// non-noise bands.
pub(crate) fn noise_nrg_table(
    abs: &AbsoluteScaleFactors,
    sfb_cb: &[Vec<u8>],
    max_sfb: usize,
) -> Result<Vec<Vec<i32>>> {
    band_indexed_track(abs, sfb_cb, max_sfb, 0, |e| match e {
        AbsoluteScaleFactorEntry::NoiseNrg(n) => Some(*n),
        _ => None,
    })
}

/// Run §4.6 steps 2–4 for one channel: pulse fix-up → scalefactor
/// accumulation → inverse quantisation + rescaling → `quant_to_spec()`.
///
/// Returns the window-major **pre-TNS** spectrum (the joint-stereo /
/// noise tools' input) alongside the accumulated absolute scalefactors
/// (so the caller can derive the band-indexed `is_pos` / `noise_nrg`
/// tracks without re-running the accumulator).
fn reconstruct_pre_pair(
    ch: &ChannelInput<'_>,
    fs_index: u8,
) -> Result<(Vec<f64>, AbsoluteScaleFactors)> {
    // 2. §4.6.3.3 pulse fix-up on the quantised spectrum (long windows
    //    only — the parser already rejects pulse on EIGHT_SHORT, and a
    //    long sequence has exactly one group).
    let x_quant: SpectralData = if let Some(pd) = &ch.body.pulse_data {
        let mut patched = ch.spectral.clone();
        let group0 = patched.x_quant.first_mut().ok_or(Error::DequantInvalid)?;
        apply_pulse_data_family(group0, ch.ics_info.family, fs_index, pd)?;
        patched
    } else {
        ch.spectral.clone()
    };

    // 3a. §4.6.2.3.2 scalefactor accumulation.
    let abs = accumulate(
        &ch.body.scale_factor_data,
        &ch.body.section_data.sfb_cb,
        ch.body.global_gain,
    )?;

    // 3b. §4.6.1.3 + §4.6.2.3.3 inverse quantisation + rescaling.
    let rescaled = rescale_spectrum(
        &x_quant,
        &abs,
        &ch.body.section_data.sfb_cb,
        ch.ics_info,
        fs_index,
    )?;

    // 4. §4.6.3.3 quant_to_spec() de-interleaving.
    let spec = quant_to_spec(&rescaled, ch.ics_info, fs_index)?;
    Ok((spec, abs))
}

/// Run the §4.6.7.4.1 / §4.6.9 / §4.6.11 tail for one channel in the
/// Figure 4.30 block order: **LTP long-term synthesis** (§4.6.7) →
/// **TNS synthesis** (§4.6.9) → **filterbank** (§4.6.11), then update
/// the per-channel LTP reconstruction history (§4.6.7.3).
///
/// Figure 4.30 places long-term synthesis *before* the TNS synthesis
/// filter; because the transmitted residual `Y_rec` in `spec` is in the
/// noise-shaped (pre-synthesis) domain, the LTP-predicted spectrum
/// `X_est` is first passed through the matching all-zero **TNS analysis
/// filter** ([`tns_analysis_frame`]) so the `X_rec = X_est + Y_rec` add
/// is like-for-like. The single TNS synthesis pass that follows then
/// shapes the residual while undoing the analysis on the LTP
/// contribution (the §4.6.7.4.1 inverse-filter relationship).
///
/// `ltp` is the channel's parsed [`crate::ics_info::LtpData`] (from
/// `ics_info.ltp_data` for an SCE / CPE channel 0, or `ltp_data_pair`
/// for the shared-window CPE channel 1); `None` when
/// `ltp_data_present == 0`, in which case no prediction is added but the
/// history is still advanced so it stays continuous across frames.
#[allow(clippy::too_many_arguments)]
fn finish_channel(
    spec: &mut [f64],
    body: &IcsBody,
    ics_info: &IcsInfo,
    ltp: Option<&crate::ics_info::LtpData>,
    aot: u8,
    fs_index: u8,
    fb: &mut Filterbank,
    ltp_state: &mut LtpState,
    predictor_bank: &mut Option<PredictorBank>,
    ssr: &mut Option<Box<SsrChannelDecoder>>,
    coupling: &[CouplingApply<'_>],
) -> Result<Vec<f64>> {
    // §4.6.6 MPEG-2 frequency-domain prediction (AAC Main, AOT 1 only).
    // The backward-adaptive predictor bank is run on EVERY frame so its
    // coefficients keep tracking the signal statistics, whether or not
    // prediction is signalled this frame; a short block resets the whole
    // bank. The bank is created lazily on the first Main frame.
    if aot == 1 {
        let bank = match predictor_bank {
            Some(b) => b,
            None => {
                *predictor_bank = Some(PredictorBank::new(fs_index)?);
                predictor_bank.as_mut().expect("just inserted")
            }
        };
        bank.apply_long(spec, ics_info, ics_info.predictor_data.as_ref(), fs_index)?;
    }

    // §4.6.7 long-term synthesis (long windows only). The analysis
    // filter applied to X_est mirrors this frame's TNS; an order-0 /
    // filter-less TNS makes tns_analysis_frame a no-op, so a channel
    // without TNS gets the plain X_est + Y_rec add.
    if let Some(ltp) = ltp {
        let prev_shape = fb.prev_shape();
        let tns = body.tns_data.as_ref();
        ltp_state.apply_long_with_analysis(spec, ics_info, ltp, prev_shape, fs_index, |x_est| {
            if let Some(tns) = tns {
                tns_analysis_frame_ics(x_est, tns, ics_info, aot, fs_index)?;
            }
            Ok(())
        })?;
    }

    // §4.6.8.3.3 dependently-switched coupling with cc_domain == 0:
    // the CCE spectra are scaled and added *before* the target's TNS
    // decoding.
    apply_freq_coupling(spec, ics_info, fs_index, coupling, false)?;

    // §4.6.9 TNS synthesis.
    if let Some(tns) = &body.tns_data {
        tns_decode_frame_ics(spec, tns, ics_info, aot, fs_index)?;
    }

    // §4.6.8.3.3 dependently-switched coupling with cc_domain == 1:
    // scaled and added *after* the target's TNS decoding.
    apply_freq_coupling(spec, ics_info, fs_index, coupling, true)?;

    // §4.6.12 — the SSR object type (AOT 3) replaces the §4.6.11
    // filterbank with the four-band gain-control pipeline: the
    // §4.6.12.1 front-half filterbank (band split + 256/32-line
    // IMDCTs), the §4.6.12.3 gain compensation/overlap driven by this
    // frame's gain_control_data(), and the IPQF synthesis. LTP and the
    // §4.6.6 predictor are other object types' tools, so the state
    // advance below does not apply.
    let mut out = if aot == 3 {
        let dec = ssr.get_or_insert_with(Default::default);
        dec.decode_frame(spec, ics_info, body.gain_control_data.as_ref())?
    } else {
        // §4.6.11 filterbank → PCM, then advance the LTP history with
        // this frame's output and aliased IMDCT tail (§4.6.7.3).
        let out = fb.synthesize(spec, ics_info)?;
        ltp_state.push_frame(&out, fb.aliased_tail());
        out
    };

    // §4.6.8.3.3 independently-switched coupling: the CCE was decoded
    // all the way to the time domain and is scaled and added here.
    apply_time_coupling(&mut out, coupling)?;
    Ok(out)
}

/// One §4.6.8.3.3 coupling contribution addressed at a single target
/// channel: the parsed CCE (gain lists + embedded-SCE geometry), its
/// decoded embedded spectrum / time signal, and the `list_index` the
/// `decode_coupling_channel()` target walk assigned to this channel.
#[derive(Debug, Clone, Copy)]
pub struct CouplingApply<'a> {
    /// The parsed `coupling_channel_element()`.
    pub cce: &'a CouplingChannelElement,
    /// The CCE's decoded embedded `single_channel_element()`
    /// ([`CceDecoder::decode`]).
    pub decoded: &'a DecodedCce,
    /// The §4.6.8.3.3 `couple_channel()` gain-list index for this
    /// target channel.
    pub list_index: usize,
}

/// §4.6.8.3.3 — apply every *dependently switched* coupling
/// contribution whose `cc_domain` matches `after_tns` onto the target
/// spectrum in place.
///
/// A dependently switched CCE "must have a window state that matches
/// all of the target SCE and CPE channels" — a `window_sequence` /
/// window-group-geometry mismatch is rejected with
/// [`Error::CceInvalid`] rather than mis-addressing bands.
fn apply_freq_coupling(
    spec: &mut [f64],
    ics_info: &IcsInfo,
    fs_index: u8,
    coupling: &[CouplingApply<'_>],
    after_tns: bool,
) -> Result<()> {
    for c in coupling {
        if c.cce.header.ind_sw_cce_flag || c.cce.header.cc_domain != after_tns {
            continue;
        }
        let cce_ics = &c.cce.ics_info;
        if cce_ics.window_sequence != ics_info.window_sequence
            || cce_ics.num_window_groups != ics_info.num_window_groups
            || cce_ics.window_group_length != ics_info.window_group_length
        {
            return Err(Error::CceInvalid);
        }
        let offsets = cce_ics.swb_offsets(fs_index)?;
        c.cce.gains.couple_channel(
            &c.decoded.spectrum,
            spec,
            c.list_index,
            &c.cce.body.section_data.sfb_cb,
            &cce_ics.window_group_length,
            usize::from(cce_ics.max_sfb),
            offsets,
        )?;
    }
    Ok(())
}

/// §4.6.8.3.3 — apply every *independently switched* coupling
/// contribution onto the target's time signal in place. An
/// independently switched CCE only carries `common_gain_element`s, so
/// the whole frame is scaled by one `cc_gain`.
fn apply_time_coupling(out: &mut [f64], coupling: &[CouplingApply<'_>]) -> Result<()> {
    for c in coupling {
        if !c.cce.header.ind_sw_cce_flag {
            continue;
        }
        let time = c.decoded.time.as_deref().ok_or(Error::CceInvalid)?;
        if time.len() != out.len() {
            // The SSR variable-length frames cannot take a 1024-sample
            // time coupling; surface the mismatch instead of adding a
            // misaligned signal.
            return Err(Error::CceInvalid);
        }
        let cc_gain = c.cce.gains.cc_gain(c.list_index, 0, 0)?;
        for (o, &t) in out.iter_mut().zip(time.iter()) {
            *o += cc_gain * t;
        }
    }
    Ok(())
}

/// The decoded embedded `single_channel_element()` of one CCE
/// (§4.6.8.3.3 `cc_spectrum`), ready to be coupled onto targets.
#[derive(Debug, Clone)]
pub struct DecodedCce {
    /// The fully decoded spectrum (pulse → dequant → `quant_to_spec()`
    /// → PNS → the CCE's *own* TNS), window-major — the §4.6.8.3.3
    /// `cc_spectrum[]` buffer a dependently switched CCE couples from.
    pub spectrum: Vec<f64>,
    /// The time-domain signal (through the CCE's own §4.6.11
    /// filterbank) — present only for an independently switched CCE,
    /// which §4.6.8.3.3 requires to be "decoded all the way to the
    /// time domain … before it is scaled and added".
    pub time: Option<Vec<f64>>,
}

/// Stateful per-CCE-slot decoder for the embedded
/// `single_channel_element()` of a `coupling_channel_element()`
/// (§4.6.8.3.3). Keyed per `element_instance_tag` by the stream
/// driver so the independently-switched filterbank overlap and the
/// PNS generator persist across frames.
#[derive(Debug, Clone)]
pub struct CceDecoder {
    /// The CCE's own §4.6.11 filterbank (independently-switched CCEs
    /// synthesize to the time domain with their own window state).
    fb: Filterbank,
    /// §4.6.13.3 generator state for noise bands in the embedded SCE.
    pns_state: u32,
}

impl Default for CceDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CceDecoder {
    /// A fresh CCE decoder with zeroed filterbank overlap.
    #[must_use]
    pub fn new() -> Self {
        Self::new_family(crate::swb_offset::FrameFamily::Lc1024)
    }

    /// A fresh CCE decoder for an arbitrary §4.5.1.1 frame-length
    /// family.
    #[must_use]
    pub fn new_family(family: crate::swb_offset::FrameFamily) -> Self {
        CceDecoder {
            fb: Filterbank::new_family(family),
            pns_state: 0x0001_2345,
        }
    }

    /// [`Filterbank::set_sine_before_first_block`] on this coupling
    /// channel's independently switched filterbank.
    pub fn set_sine_before_first_block(&mut self, enabled: bool) {
        self.fb.set_sine_before_first_block(enabled);
    }

    /// Restart the embedded SCE's PNS generator at `seed` (the stream
    /// decoder's per-frame seed, [`crate::pns::element_pns_seed`]).
    pub fn reseed_pns(&mut self, seed: u32) {
        self.pns_state = seed;
    }

    /// Decode the CCE's embedded `single_channel_element()` to the
    /// §4.6.8.3.3 `cc_spectrum[]` (and, for an independently switched
    /// CCE, on to the time domain through this slot's persistent
    /// filterbank).
    pub fn decode(
        &mut self,
        cce: &CouplingChannelElement,
        aot: u8,
        fs_index: u8,
    ) -> Result<DecodedCce> {
        let ch = ChannelInput {
            body: &cce.body,
            ics_info: &cce.ics_info,
            spectral: &cce.spectral,
        };
        let (mut spec, abs) = reconstruct_pre_pair(&ch, fs_index)?;

        // §4.6.13 PNS on the embedded single channel.
        let max_sfb = usize::from(cce.ics_info.max_sfb);
        let noise_nrg = noise_nrg_table(&abs, &cce.body.section_data.sfb_cb, max_sfb)?;
        let state = &mut self.pns_state;
        let mut pns_chan = PnsChannel {
            spec: &mut spec,
            sfb_cb: &cce.body.section_data.sfb_cb,
            noise_nrg: &noise_nrg,
        };
        apply_pns(&mut pns_chan, &cce.ics_info, fs_index, |out| {
            gen_rand_vector(out, state)
        })?;

        // The CCE's own §4.6.9 TNS (the embedded ICS is decoded like
        // any other; the target's TNS relationship is what cc_domain
        // selects).
        if let Some(tns) = &cce.body.tns_data {
            tns_decode_frame_ics(&mut spec, tns, &cce.ics_info, aot, fs_index)?;
        }

        // Independently switched: decode to the time domain through
        // this slot's persistent filterbank.
        let time = if cce.header.ind_sw_cce_flag {
            Some(self.fb.synthesize(&spec, &cce.ics_info)?)
        } else {
            None
        };
        Ok(DecodedCce {
            spectrum: spec,
            time,
        })
    }
}

/// The shared `channel_pair_element()` joint-stereo header (Table 4.4)
/// the caller reads after `common_window`.
///
/// Only meaningful when `common_window == 1`. For
/// `common_window == 0` both channels carry their own `ics_info()` and
/// no M/S mask is transmitted, so the joint-stereo tools do not run.
#[derive(Debug, Clone)]
pub struct CpeJointStereo {
    /// Decoded `ms_mask_present` (§4.6.8.1.1, Table 4.4): `00`
    /// all-zeros, `01` per-band `ms_used` mask, `10` all-ones; `11` is
    /// reserved (the caller rejects it before constructing this).
    pub ms_mask_present: MsMaskPresent,
    /// `ms_used[g][sfb]` when `ms_mask_present == 01`; empty otherwise.
    /// Each row must cover `max_sfb`.
    pub ms_used: Vec<Vec<bool>>,
}

impl Default for CpeJointStereo {
    /// The `common_window == 0` / no-joint-stereo default: all-zeros
    /// M/S mask (an identity de-matrix) and no per-band `ms_used`.
    fn default() -> Self {
        CpeJointStereo {
            ms_mask_present: MsMaskPresent::AllZeros,
            ms_used: Vec::new(),
        }
    }
}

/// Stateful per-element decoder: holds one [`Filterbank`] per channel
/// slot (so the inter-frame overlap-add tail and previous-block window
/// shape persist across frames) and the PNS generator state.
///
/// Construct one [`ElementDecoder`] per channel element of the stream
/// (one for an SCE / LFE, one for a CPE) and call [`Self::decode_sce`]
/// / [`Self::decode_cpe`] once per frame.
#[derive(Debug, Clone)]
pub struct ElementDecoder {
    /// Per-channel filterbanks. `[0]` for the SCE / LFE or the CPE's
    /// first channel; `[1]` for the CPE's second channel.
    filterbanks: [Filterbank; 2],
    /// Per-channel §4.6.7.3 LTP reconstruction history, advanced once
    /// per frame (whether or not LTP fired) so the predictor buffer
    /// stays continuous. Same channel-slot indexing as `filterbanks`.
    ltp_states: [LtpState; 2],
    /// Per-channel §4.6.6 frequency-domain predictor bank (AAC Main,
    /// AOT 1). `None` until the first Main frame creates the bank for the
    /// stream's sampling rate; thereafter the backward-adaptive state
    /// persists and is advanced every frame. Same channel-slot indexing
    /// as `filterbanks`.
    predictor_banks: [Option<PredictorBank>; 2],
    /// Per-channel §4.6.12 SSR pipeline (AOT 3), replacing the §4.6.11
    /// filterbank for the SSR object type. `None` until the first SSR
    /// frame; thereafter the gain-control / IPQF / window-shape state
    /// persists across frames. Same channel-slot indexing as
    /// `filterbanks`.
    ssr_decoders: [Option<Box<SsrChannelDecoder>>; 2],
    /// §4.6.13.3 generator state, advanced across every noise band of
    /// every frame so the noise is reproducible per decode run. By
    /// default only slot 0 is used: one generator serves both channels
    /// of a pair, so bands that are noise in both channels draw
    /// independent vectors (the §4.6.13.3 default process). With
    /// `shared_pns_seed` each channel advances its own slot, both
    /// started from the common seed.
    pns_state: [u32; 2],
    /// [`Self::set_shared_pns_seed`].
    shared_pns_seed: bool,
}

impl Default for ElementDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ElementDecoder {
    /// A fresh element decoder with zeroed filterbank overlap and a
    /// fixed PNS generator seed.
    pub fn new() -> Self {
        Self::new_family(crate::swb_offset::FrameFamily::Lc1024)
    }

    /// A fresh element decoder whose per-channel filterbank and LTP
    /// state run an arbitrary §4.5.1.1 frame-length family.
    pub fn new_family(family: crate::swb_offset::FrameFamily) -> Self {
        ElementDecoder {
            filterbanks: [
                Filterbank::new_family(family),
                Filterbank::new_family(family),
            ],
            ltp_states: [LtpState::new_family(family), LtpState::new_family(family)],
            predictor_banks: [None, None],
            ssr_decoders: [None, None],
            // Any non-zero seed yields a non-degenerate sequence; the
            // §4.6.13.3 normalisation makes the per-band energy
            // independent of the seed, so this choice only fixes the
            // (spec-undefined) per-coefficient phase.
            pns_state: [0x0001_2345; 2],
            shared_pns_seed: false,
        }
    }

    /// [`Filterbank::set_sine_before_first_block`] on both channel
    /// filterbanks (off by default; set before the first block).
    pub fn set_sine_before_first_block(&mut self, enabled: bool) {
        for fb in &mut self.filterbanks {
            fb.set_sine_before_first_block(enabled);
        }
    }

    /// A fresh element decoder whose channels run the ER AAC ELD
    /// low-delay filterbank (§4.6.20) of the 512- or 480-line family.
    pub fn new_low_delay(family: crate::swb_offset::FrameFamily) -> Result<Self> {
        let mut decoder = Self::new_family(family);
        decoder.filterbanks = [
            Filterbank::new_low_delay(family)?,
            Filterbank::new_low_delay(family)?,
        ];
        Ok(decoder)
    }

    /// A fresh element decoder with an explicit PNS generator seed.
    /// Per §4.6.13.3 the seed only affects the noise *phase*, not the
    /// (spec-determined) per-band energy.
    pub fn with_pns_seed(seed: u32) -> Self {
        ElementDecoder {
            filterbanks: [Filterbank::new(), Filterbank::new()],
            ltp_states: [LtpState::new(), LtpState::new()],
            predictor_banks: [None, None],
            ssr_decoders: [None, None],
            pns_state: [seed; 2],
            shared_pns_seed: false,
        }
    }

    /// Draw each channel's PNS noise from its own generator, both
    /// started from the same seed (off by default). Bands that are
    /// noise in both channels of a pair then carry identical noise
    /// until the channels' noise histories diverge, the way a black-box
    /// decoder was observed to render them. The default keeps one generator for both channels,
    /// so independent noise bands decode decorrelated (the §4.6.13.3
    /// default process).
    pub fn set_shared_pns_seed(&mut self, shared: bool) {
        self.shared_pns_seed = shared;
    }

    /// Restart the PNS generator at `seed` before the next element is
    /// decoded: both channel slots, so with
    /// [`Self::set_shared_pns_seed`] each channel again starts from the
    /// common seed. The stream decoder's per-frame seed
    /// ([`crate::decode::StreamDecoder::set_pns_frame_seed`]) calls this
    /// at every frame, so a frame's noise depends on the frame alone.
    pub fn reseed_pns(&mut self, seed: u32) {
        self.pns_state = [seed; 2];
    }

    /// Decode one single-channel element (SCE) or LFE channel to PCM.
    ///
    /// Runs the full §4.6 single-channel chain (pulse → dequant →
    /// `quant_to_spec()` → PNS → TNS → filterbank). M/S and intensity
    /// stereo are channel-*pair* tools and do not apply to an SCE; PNS
    /// (§4.6.13) does, so a single-channel noise band is synthesised
    /// here.
    ///
    /// Returns `LONG_WINDOW_LEN` (1024) PCM-domain samples for the
    /// frame.
    pub fn decode_sce(&mut self, ch: &ChannelInput<'_>, aot: u8, fs_index: u8) -> Result<Vec<f64>> {
        self.decode_sce_coupled(ch, aot, fs_index, &[])
    }

    /// [`Self::decode_sce`] with §4.6.8.3.3 coupling contributions:
    /// each [`CouplingApply`] is scaled and added at its signalled
    /// stage (before / after TNS for a dependently switched CCE, on
    /// the time signal for an independently switched one).
    pub fn decode_sce_coupled(
        &mut self,
        ch: &ChannelInput<'_>,
        aot: u8,
        fs_index: u8,
        coupling: &[CouplingApply<'_>],
    ) -> Result<Vec<f64>> {
        self.decode_channel(0, ch, aot, fs_index, coupling)
    }

    /// One channel through PNS, LTP, TNS and the filterbank of slot
    /// `slot`, with no pair tools: an SCE, or a CPE channel without
    /// `common_window`.
    fn decode_channel(
        &mut self,
        slot: usize,
        ch: &ChannelInput<'_>,
        aot: u8,
        fs_index: u8,
        coupling: &[CouplingApply<'_>],
    ) -> Result<Vec<f64>> {
        let (mut spec, abs) = reconstruct_pre_pair(ch, fs_index)?;
        let max_sfb = ch.ics_info.max_sfb as usize;

        // §4.6.13 PNS on the single channel (no pair correlation).
        let noise_nrg = noise_nrg_table(&abs, &ch.body.section_data.sfb_cb, max_sfb)?;
        // One generator per pair by default (the §4.6.13.3 default
        // process); the channel's own slot with set_shared_pns_seed.
        let state = &mut self.pns_state[if self.shared_pns_seed { slot } else { 0 }];
        let mut pns_chan = PnsChannel {
            spec: &mut spec,
            sfb_cb: &ch.body.section_data.sfb_cb,
            noise_nrg: &noise_nrg,
        };
        apply_pns(&mut pns_chan, ch.ics_info, fs_index, |out| {
            gen_rand_vector(out, state)
        })?;

        let ltp = ltp_for_channel(ch.ics_info, false);
        finish_channel(
            &mut spec,
            ch.body,
            ch.ics_info,
            ltp,
            aot,
            fs_index,
            &mut self.filterbanks[slot],
            &mut self.ltp_states[slot],
            &mut self.predictor_banks[slot],
            &mut self.ssr_decoders[slot],
            coupling,
        )
    }

    /// Decode one channel-pair element (CPE) to a `(left, right)` pair
    /// of PCM frames.
    ///
    /// * `left` / `right` — the two channels' parsed bodies + spectra.
    ///   For the shared-info form both [`ChannelInput::ics_info`] point
    ///   at the same shared `ics_info`.
    /// * `joint` — the Table 4.4 joint-stereo header
    ///   ([`CpeJointStereo`]); pass [`CpeJointStereo::default`] (mask
    ///   all-zeros, no `ms_used`) for a `common_window == 0` pair, where
    ///   no joint-stereo tools run.
    ///
    /// Runs the full §4.6 chain with the joint-stereo / noise tools in
    /// block order: per-channel pulse → dequant → `quant_to_spec()`,
    /// then M/S (§4.6.8.1) → intensity (§4.6.8.2) → PNS (§4.6.13) on the
    /// pre-TNS pair, then per-channel TNS (§4.6.9) → filterbank
    /// (§4.6.11).
    ///
    /// Both channels must share `window_sequence` (the `common_window`
    /// geometry the §4.6.8 tools require) when any joint-stereo tool is
    /// active; a mismatch surfaces as [`Error::ElementDecodeInvalid`].
    pub fn decode_cpe(
        &mut self,
        left: &ChannelInput<'_>,
        right: &ChannelInput<'_>,
        joint: &CpeJointStereo,
        aot: u8,
        fs_index: u8,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        self.decode_cpe_coupled(left, right, joint, aot, fs_index, &[], &[])
    }

    /// [`Self::decode_cpe`] with §4.6.8.3.3 coupling contributions,
    /// one list per target channel (`cc_l` / `cc_r` and the shared
    /// Table 4.153 layout decide which lists the stream driver builds
    /// for each side).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_cpe_coupled(
        &mut self,
        left: &ChannelInput<'_>,
        right: &ChannelInput<'_>,
        joint: &CpeJointStereo,
        aot: u8,
        fs_index: u8,
        left_coupling: &[CouplingApply<'_>],
        right_coupling: &[CouplingApply<'_>],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        // Without common_window each channel carries its own ics_info
        // (window sequence, grouping and max_sfb may differ) and no M/S
        // mask: the channels decode independently. Intensity bands still
        // need the shared geometry below.
        if left.ics_info != right.ics_info
            && !right
                .body
                .section_data
                .sfb_cb
                .iter()
                .flatten()
                .any(|&cb| crate::section_data::Codebook::from_value(cb).is_intensity())
        {
            let out_left = self.decode_channel(0, left, aot, fs_index, left_coupling)?;
            let out_right = self.decode_channel(1, right, aot, fs_index, right_coupling)?;
            return Ok((out_left, out_right));
        }
        // The §4.6.8 joint-stereo tools de-matrix the two channels
        // band-for-band, so they require a shared window geometry. The
        // shared-info CPE form guarantees this; reject a mismatch the
        // non-shared form might present.
        if left.ics_info.window_sequence != right.ics_info.window_sequence
            || left.ics_info.num_window_groups != right.ics_info.num_window_groups
            || left.ics_info.window_group_length != right.ics_info.window_group_length
        {
            return Err(Error::ElementDecodeInvalid);
        }
        // The joint-stereo geometry keys off the shared (here: left)
        // ics_info's max_sfb; the pair tools validate both channels'
        // sfb_cb against it.
        let geom = left.ics_info;
        let max_sfb = geom.max_sfb as usize;

        let (mut left_spec, left_abs) = reconstruct_pre_pair(left, fs_index)?;
        let (mut right_spec, right_abs) = reconstruct_pre_pair(right, fs_index)?;

        // §4.6.8.1 M/S de-matrix (suppressed on intensity / noise bands
        // by apply_ms_stereo itself).
        let ms_used_slice: &[Vec<bool>] = if joint.ms_mask_present == MsMaskPresent::Mask {
            validate_ms_used(&joint.ms_used, geom)?;
            &joint.ms_used
        } else {
            &[]
        };
        {
            let mut pair = ChannelPairSpectra {
                left: &mut left_spec,
                right: &mut right_spec,
                left_sfb_cb: &left.body.section_data.sfb_cb,
                right_sfb_cb: &right.body.section_data.sfb_cb,
            };
            apply_ms_stereo(
                &mut pair,
                joint.ms_mask_present,
                ms_used_slice,
                geom,
                fs_index,
            )?;
        }

        // §4.6.8.2 intensity stereo: right derived from left on
        // intensity bands. invert_intensity reads the per-band M/S mask
        // only when ms_mask_present == 01 (Mask).
        let right_is_pos = is_pos_table(&right_abs, &right.body.section_data.sfb_cb, max_sfb)?;
        let is_mask = joint.ms_mask_present == MsMaskPresent::Mask;
        {
            let mut pair = IntensityPairSpectra {
                left: &left_spec,
                right: &mut right_spec,
                right_sfb_cb: &right.body.section_data.sfb_cb,
                is_pos: &right_is_pos,
            };
            apply_intensity_stereo(&mut pair, is_mask, ms_used_slice, geom, fs_index)?;
        }

        // §4.6.13 PNS with the shared-vector correlation rule. PNS and
        // M/S are mutually exclusive per band (§4.6.13.5), so a noise
        // band was skipped by the M/S de-matrix above; here it is filled.
        let left_nrg = noise_nrg_table(&left_abs, &left.body.section_data.sfb_cb, max_sfb)?;
        let right_nrg = noise_nrg_table(&right_abs, &right.body.section_data.sfb_cb, max_sfb)?;
        let all_shared = joint.ms_mask_present == MsMaskPresent::AllOnes;
        {
            let mut left_chan = PnsChannel {
                spec: &mut left_spec,
                sfb_cb: &left.body.section_data.sfb_cb,
                noise_nrg: &left_nrg,
            };
            let mut right_chan = PnsChannel {
                spec: &mut right_spec,
                sfb_cb: &right.body.section_data.sfb_cb,
                noise_nrg: &right_nrg,
            };
            let shared_seed = self.shared_pns_seed;
            let states = &mut self.pns_state;
            apply_pns_pair_channels(
                &mut left_chan,
                &mut right_chan,
                is_mask,
                all_shared,
                ms_used_slice,
                geom,
                fs_index,
                |channel, out| {
                    if !shared_seed {
                        // The default process: one generator serves the
                        // left, right and shared vectors alike.
                        gen_rand_vector(out, &mut states[0]);
                    } else if channel == 2 {
                        // a shared vector: both channels' noise histories
                        // advance by it
                        let [left, right] = states;
                        gen_rand_vector(out, left);
                        gen_rand_vector(&mut vec![0.0; out.len()], right);
                    } else {
                        gen_rand_vector(out, &mut states[channel]);
                    }
                },
            )?;
        }

        // §4.6.7 LTP + §4.6.9 TNS + §4.6.11 filterbank, per channel.
        // Channel 0 reads the first ltp_data; channel 1 of a shared-
        // window CPE reads ltp_data_pair (the second ltp_data_present
        // subtree, Table 4.4), falling back to its own ltp_data in the
        // non-shared form where each channel carries separate side info.
        let left_ltp = ltp_for_channel(left.ics_info, false);
        let right_ltp = ltp_for_channel(right.ics_info, true);
        let out_left = finish_channel(
            &mut left_spec,
            left.body,
            left.ics_info,
            left_ltp,
            aot,
            fs_index,
            &mut self.filterbanks[0],
            &mut self.ltp_states[0],
            &mut self.predictor_banks[0],
            &mut self.ssr_decoders[0],
            left_coupling,
        )?;
        let out_right = finish_channel(
            &mut right_spec,
            right.body,
            right.ics_info,
            right_ltp,
            aot,
            fs_index,
            &mut self.filterbanks[1],
            &mut self.ltp_states[1],
            &mut self.predictor_banks[1],
            &mut self.ssr_decoders[1],
            right_coupling,
        )?;
        Ok((out_left, out_right))
    }
}

/// Select the parsed §4.6.7.2 [`crate::ics_info::LtpData`] that drives
/// one channel's long-term prediction, or `None` when LTP is off for
/// that channel this frame (`ltp_data_present == 0`).
///
/// * `is_pair_slot == false` (SCE, CPE channel 0) reads the primary
///   `ltp_data` subtree.
/// * `is_pair_slot == true` (CPE channel 1) reads the second
///   `ltp_data_pair` subtree carried after `common_window == 1`
///   (Table 4.4). In the non-shared CPE form the second channel parses
///   its own `ics_info()` with the side info in `ltp_data` and
///   `ltp_data_pair == None`; the fall-through keeps that case working.
fn ltp_for_channel(ics_info: &IcsInfo, is_pair_slot: bool) -> Option<&crate::ics_info::LtpData> {
    if is_pair_slot && let Some(pair) = ics_info.ltp_data_pair.as_ref() {
        return Some(pair);
    }
    ics_info.ltp_data.as_ref()
}

/// Validate that an `ms_used[g][sfb]` mask covers
/// `num_window_groups × max_sfb`. The pair tools re-check this, but
/// surfacing the element-level [`Error::ElementDecodeInvalid`] gives the
/// caller a single, element-scoped failure mode.
fn validate_ms_used(ms_used: &[Vec<bool>], ics_info: &IcsInfo) -> Result<()> {
    let num_groups = ics_info.num_window_groups as usize;
    let max_sfb = ics_info.max_sfb as usize;
    if ms_used.len() != num_groups {
        return Err(Error::ElementDecodeInvalid);
    }
    for row in ms_used {
        if row.len() < max_sfb {
            return Err(Error::ElementDecodeInvalid);
        }
    }
    Ok(())
}

