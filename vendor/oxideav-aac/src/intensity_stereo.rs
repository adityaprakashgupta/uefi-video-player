//! §4.6.8.2 Intensity Stereo (IS) decoding — ISO/IEC 14496-3.
//!
//! Intensity stereo is the second joint-channel tool of a channel
//! pair (the first being M/S, [`crate::ms_stereo`]). Where M/S
//! reconstructs both channels from a mid/side basis, intensity stereo
//! derives the **right** channel entirely from the **left** channel
//! by a single per-band real scale, exploiting the ear's reduced
//! sensitivity to phase at high frequencies. The left channel is
//! untouched.
//!
//! ## §4.6.8.2.3 decoding process
//!
//! Intensity stereo is signalled by the pseudo codebooks
//! `INTENSITY_HCB` (15, in-phase) and `INTENSITY_HCB2` (14,
//! out-of-phase) appearing in the **right** channel's `sfb_cb` (their
//! use in a left channel is illegal). For each intensity-coded band a
//! transmitted *intensity stereo position* `is_pos[g][sfb]` replaces
//! the right channel's scalefactor; the §4.6.8.2.3 reconstruction is
//!
//! ```text
//! is_intensity(g,sfb)    = +1  if right sfb_cb == INTENSITY_HCB  (15)
//!                          -1  if right sfb_cb == INTENSITY_HCB2 (14)
//!                           0  otherwise
//! invert_intensity(g,sfb)= 1 - 2*ms_used[g][sfb]  if ms_mask_present == 1
//!                                                  (and aot != AAC scalable)
//!                          +1                       otherwise
//! scale = is_intensity(g,sfb) * invert_intensity(g,sfb)
//!         * 0.5^(0.25 * is_pos[g][sfb]);
//! for (i = 0; i < swb_offset[sfb+1]-swb_offset[sfb]; i++)
//!     r_spec[g][b][sfb][i] = scale * l_spec[g][b][sfb][i];
//! ```
//!
//! The `0.5^(0.25·is_pos)` magnitude is the same per-quarter-step gain
//! ladder as the §4.6.2.3.3 scalefactor gain `2^(0.25·(sf−100))` (the
//! intensity position plays the role of a scalefactor difference); the
//! `is_intensity` factor carries the in/out-of-phase sign of the
//! codebook and `invert_intensity` flips it when the band's `ms_used`
//! bit is set under a per-band M/S mask (`ms_mask_present == 1`). This
//! is a deterministic algebraic reconstruction — no rounding tables and
//! no RNG — so an intensity-coded band comes out byte-exact.
//!
//! ## Mutual exclusion (§4.6.8.1.3 note / §4.6.8.2.3 / §4.6.13.3)
//!
//! M/S, intensity stereo, and PNS are mutually exclusive on any one
//! `(group, sfb)`. This tool only ever rewrites the right channel of a
//! band whose **right** `sfb_cb` is an intensity book; M/S already
//! skips those bands (it consults the right channel's intensity status
//! via `is_intensity`). A band that is `NOISE_HCB` cannot also be an
//! intensity book, so no extra noise guard is needed here — the
//! `is_intensity` predicate is `0` for every non-intensity codebook
//! and the band is left as the inverse-quantised passthrough.
//!
//! ## Decoder block order
//!
//! Per §4.6 the channel-pair / noise tools run inverse-quant → M/S →
//! PNS → intensity → TNS on the **de-interleaved, window-major**
//! spectrum produced by [`crate::decoded_spectrum::quant_to_spec`]
//! (`spec[w * window_len + k]`), so this pass runs after
//! [`crate::ms_stereo::apply_ms_stereo`] and before the §4.6.9 TNS
//! filter. The per-band coefficient extent
//! `swb_offset[sfb+1]-swb_offset[sfb]` and the
//! `(group, in-group window) → absolute window` mapping match the rest
//! of the pipeline.
//!
//! ## Scope
//!
//! This module is the intensity-stereo / left-to-right derivation only.
//! The dependently-switched coupling channel contribution of the
//! "intensity stereo / coupling" tool (§4.6.8.2.1, fed by a CCE) and
//! PNS synthesis (§4.6.13) are separate follow-ups. The
//! `is_position[g][sfb]` track itself is produced upstream by the
//! §4.6.8.1.4 DPCM accumulator
//! ([`crate::scale_factor_data::accumulate`]).

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::ics_info::IcsInfo;
use crate::section_data::{INTENSITY_HCB, INTENSITY_HCB2};
use crate::{Error, Result};

/// §4.6.8.2.3 `is_intensity(g,sfb)` — the in/out-of-phase sign of an
/// intensity band, keyed on the **right** channel codebook.
///
/// `+1` for `INTENSITY_HCB` (15, in-phase), `-1` for `INTENSITY_HCB2`
/// (14, out-of-phase), `0` for any non-intensity codebook (the band is
/// not intensity-coded and is left untouched).
pub fn is_intensity(right_cb: u8) -> i32 {
    match right_cb {
        INTENSITY_HCB => 1,
        INTENSITY_HCB2 => -1,
        _ => 0,
    }
}

/// §4.6.8.2.3 `invert_intensity(g,sfb)` — the phase-reversal factor.
///
/// Returns `1 - 2*ms_used` (i.e. `+1` when `ms_used == false`, `-1`
/// when `true`) under a per-band M/S mask (`ms_mask_present == 1`) for
/// a non-scalable GA decoder; `+1` otherwise. Because M/S and
/// intensity are mutually exclusive on a band, a set `ms_used` bit on
/// an intensity band carries the §4.6.8.2.3 phase reversal rather than
/// an M/S de-matrix.
pub fn invert_intensity(per_band_mask: bool, ms_used: bool) -> i32 {
    if per_band_mask {
        1 - 2 * (ms_used as i32)
    } else {
        1
    }
}

/// §4.6.8.2.3 `0.5^(0.25 * is_pos)` — the intensity-position gain.
///
/// The same per-quarter-step ladder as the §4.6.2.3.3 scalefactor gain
/// but on a base of `1/2`; a larger position attenuates the derived
/// right channel.
pub fn intensity_gain(is_pos: i32) -> f64 {
    0.5f64.powf(0.25 * is_pos as f64)
}

/// A channel pair's de-interleaved spectra plus the right-channel
/// codebooks and intensity positions the §4.6.8.2.3 derivation needs.
///
/// `left` / `right` are the window-major decoded spectra
/// (`num_windows × window_len`) produced by
/// [`crate::decoded_spectrum::quant_to_spec`]. `left` is read only;
/// for every intensity-coded band `right` is overwritten with
/// `scale · left`. Bands whose right `sfb_cb` is not an intensity book
/// are left exactly as they arrive (the inverse-quantised passthrough).
///
/// `right_sfb_cb` is the right channel's `sfb_cb[g][sfb]` (from its
/// [`crate::section_data::SectionData`]); it both selects which bands
/// are intensity-coded and supplies the in/out-of-phase sign.
///
/// `is_pos` is the right channel's absolute `is_pos[g][sfb]` track
/// (§4.6.8.1.4, from [`crate::scale_factor_data::accumulate`]). Only
/// the entries at intensity-coded `(g, sfb)` are consulted.
#[derive(Debug)]
pub struct IntensityPairSpectra<'a> {
    /// First ("left") channel spectrum — read only.
    pub left: &'a [f64],
    /// Second ("right") channel spectrum — derived from `left` on
    /// intensity bands, untouched elsewhere.
    pub right: &'a mut [f64],
    /// Right channel `sfb_cb[g][sfb]`.
    pub right_sfb_cb: &'a [Vec<u8>],
    /// Right channel absolute `is_pos[g][sfb]` (§4.6.8.1.4).
    pub is_pos: &'a [Vec<i32>],
}

/// Apply the §4.6.8.2.3 intensity-stereo left→right derivation in place.
///
/// * `pair` — the channel-pair spectra, right-channel codebooks, and
///   intensity positions ([`IntensityPairSpectra`]).
/// * `ms_mask_present` — `true` ⇔ the CPE carries a per-band `ms_used`
///   mask (`ms_mask_present == 1`); selects the §4.6.8.2.3
///   `invert_intensity` phase-reversal branch.
/// * `ms_used` — `ms_used[g][sfb]` (one row per window group, each at
///   least `max_sfb` long). Consulted only when `ms_mask_present` is
///   `true`; pass an empty slice otherwise.
/// * `ics_info` — the shared `common_window` `ics_info()`; supplies
///   `num_window_groups`, `window_group_length`, `max_sfb`, and the
///   window geometry.
/// * `fs_index` — `samplingFrequencyIndex`, selecting the `swb_offset`
///   table.
///
/// Returns [`Error::IntensityStereoInvalid`] if the buffer / mask /
/// `sfb_cb` / `is_pos` shapes disagree with `ics_info` (see the variant
/// docs). When no band is intensity-coded the right buffer is left
/// untouched.
pub fn apply_intensity_stereo(
    pair: &mut IntensityPairSpectra<'_>,
    ms_mask_present: bool,
    ms_used: &[Vec<bool>],
    ics_info: &IcsInfo,
    fs_index: u8,
) -> Result<()> {
    let IntensityPairSpectra {
        left,
        right,
        right_sfb_cb,
        is_pos,
    } = pair;

    let window_len = ics_info.window_len()?;
    let offsets = ics_info.swb_offsets(fs_index)?;
    let num_swb = offsets.len() - 1;
    let num_windows = ics_info.num_windows as usize;
    let num_groups = ics_info.num_window_groups as usize;
    let max_sfb = ics_info.max_sfb as usize;

    // Geometry consistency: both channels share the common_window
    // ics_info, so both spectra are num_windows × window_len.
    let expected = num_windows * window_len;
    if left.len() != expected || right.len() != expected {
        return Err(Error::IntensityStereoInvalid);
    }
    if ics_info.window_group_length.len() != num_groups
        || ics_info
            .window_group_length
            .iter()
            .map(|&w| w as usize)
            .sum::<usize>()
            != num_windows
    {
        return Err(Error::IntensityStereoInvalid);
    }
    // max_sfb must not exceed the band count of the active window.
    if max_sfb > num_swb {
        return Err(Error::IntensityStereoInvalid);
    }
    // The right channel drives both the intensity predicate and the
    // is_pos lookup, so both tables must cover every (g, sfb).
    if right_sfb_cb.len() != num_groups || is_pos.len() != num_groups {
        return Err(Error::IntensityStereoInvalid);
    }
    for g in 0..num_groups {
        if right_sfb_cb[g].len() < max_sfb || is_pos[g].len() < max_sfb {
            return Err(Error::IntensityStereoInvalid);
        }
    }
    // A per-band mask needs a full ms_used[g][sfb]; otherwise it is
    // ignored.
    if ms_mask_present {
        if ms_used.len() != num_groups {
            return Err(Error::IntensityStereoInvalid);
        }
        for row in ms_used {
            if row.len() < max_sfb {
                return Err(Error::IntensityStereoInvalid);
            }
        }
    }

    let mut window_base = 0usize;
    for g in 0..num_groups {
        let wgl = ics_info.window_group_length[g] as usize;
        for sfb in 0..max_sfb {
            let sign = is_intensity(right_sfb_cb[g][sfb]);
            if sign == 0 {
                // Not an intensity band: leave the right channel as the
                // inverse-quantised / M/S-reconstructed passthrough.
                continue;
            }
            let used = ms_mask_present && ms_used[g][sfb];
            let inv = invert_intensity(ms_mask_present, used);
            let scale = sign as f64 * inv as f64 * intensity_gain(is_pos[g][sfb]);
            let start = offsets[sfb] as usize;
            let end = offsets[sfb + 1] as usize;
            for b in 0..wgl {
                let base = (window_base + b) * window_len;
                for i in start..end {
                    right[base + i] = scale * left[base + i];
                }
            }
        }
        window_base += wgl;
    }

    Ok(())
}

