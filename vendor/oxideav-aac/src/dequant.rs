//! §4.6.1.3 inverse quantization + §4.6.2.3.3 scalefactor
//! application — ISO/IEC 14496-3.
//!
//! The first numeric reconstruction stage after the Table 4.56
//! `spectral_data()` wire walk: convert the quantised integer
//! spectrum `x_quant` into the rescaled real-valued spectrum
//! `x_rescal` that the downstream tools (TNS, filterbank) consume.
//!
//! ## §4.6.1.3 — inverse quantization
//!
//! The encoder's non-uniform quantizer is inverted per coefficient:
//!
//! ```text
//! x_invquant = Sign(x_quant) * |x_quant|^(4/3)
//! ```
//!
//! The maximum allowed absolute amplitude for `x_quant` is 8191
//! ([`crate::spectral_codebook::MAX_QUANT`]); the wire walker
//! already enforces it, so [`inverse_quantize`] accepts any `i32`
//! and leaves range policing to the parser.
//!
//! ## §4.6.2.3.3 — applying scalefactors
//!
//! Every scalefactor band is rescaled by the gain of its absolute
//! scalefactor:
//!
//! ```text
//! gain = 2^(0.25 * (sf[g][sfb] - SF_OFFSET))      SF_OFFSET = 100
//! x_rescal[...] = x_invquant[...] * gain
//! ```
//!
//! per the §4.6.2.3.3 pseudocode, with the same gain applied to all
//! grouped short windows of a (virtual) scalefactor band. The
//! band → coefficient mapping is the §4.5.2.3.4
//! [`crate::spectral_data::sect_sfb_offset`] derivation, so the
//! whole operation runs directly over the §4.5.2.3.5 interleaved
//! transmission-order buffers produced by
//! [`crate::spectral_data::SpectralData::parse`].
//!
//! Bands whose codebook carries no spectrum keep a `0.0` output:
//! `ZERO_HCB` bands and bands at or above `max_sfb` transmit
//! nothing (and the wire walker leaves their `x_quant` at 0), while
//! `NOISE_HCB` / intensity bands are reconstructed by the PNS /
//! intensity-stereo tools (§4.6.13 / §4.6.8) which are not part of
//! this stage — their [`AbsoluteScaleFactorEntry::NoiseNrg`] /
//! [`AbsoluteScaleFactorEntry::IsPos`] records are consumed (to
//! keep the wire-order lockstep) but produce no rescaled energy
//! here.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::ics_info::IcsInfo;
use crate::scale_factor_data::{AbsoluteScaleFactorEntry, AbsoluteScaleFactors};
use crate::section_data::{Codebook, ZERO_HCB};
use crate::spectral_data::{SpectralData, sect_sfb_offset};
use crate::{Error, Result};

/// `SF_OFFSET` per §4.6.2.3.3 — the scalefactor that maps to unit
/// gain. "The constant SF_OFFSET must be set to 100."
pub const SF_OFFSET: i32 = 100;

/// §4.6.1.3 inverse quantization of one coefficient:
/// `Sign(x_quant) · |x_quant|^(4/3)`.
#[inline]
pub fn inverse_quantize(x_quant: i32) -> f64 {
    // |x|^(4/3) computed as |x| · |x|^(1/3): `cbrt` is correctly
    // rounded, so perfect cubes (and 0 / ±1) invert exactly, and the
    // general case avoids the representation error of the literal
    // exponent 4/3.
    let abs = f64::from(x_quant.unsigned_abs());
    let mag = abs * abs.cbrt();
    if x_quant < 0 { -mag } else { mag }
}

/// §4.6.2.3.3 `get_scale_factor_gain()`:
/// `2^(0.25 · (sf − SF_OFFSET))`.
#[inline]
pub fn scale_factor_gain(sf: u8) -> f64 {
    (0.25 * f64::from(i32::from(sf) - SF_OFFSET)).exp2()
}

/// Run §4.6.1.3 inverse quantization and §4.6.2.3.3 scalefactor
/// application over one channel's quantised spectrum.
///
/// * `spectral` — the per-group interleaved `x_quant` buffers from
///   [`SpectralData::parse`] (or the same shape with the §4.6.3.3
///   pulse fix-up already folded in via
///   [`crate::swb_offset::apply_pulse_data`]).
/// * `scale_factors` — the absolute per-band records from
///   [`crate::scale_factor_data::accumulate`].
/// * `sfb_cb` — the per-`(g, sfb)` codebook map from
///   [`crate::section_data::SectionData::parse`].
/// * `ics_info` / `fs_index` — drive the §4.5.2.3.4 band →
///   coefficient mapping and the group buffer shapes.
///
/// Returns the rescaled spectrum `x_rescal` in the same per-group
/// interleaved layout (and lengths) as the input `x_quant`.
///
/// Errors:
///
/// * [`Error::IcsInfoUnsupportedSampleRateIndex`] /
///   [`Error::SpectralDataInvalid`] — propagated from
///   [`sect_sfb_offset`] (`fs_index` out of range, `max_sfb` above
///   `num_swb`).
/// * [`Error::DequantInvalid`] — structural mismatch between the
///   three inputs: group counts disagreeing with
///   `num_window_groups`, a group buffer length disagreeing with
///   `window_group_length[g] × 128` (or 1024 long), or a
///   scalefactor-entry sequence that does not match the
///   non-`ZERO_HCB` codebook classification of `sfb_cb` (including
///   the reserved codebook 12, which carries a scalefactor on the
///   wire but has no spectrum semantics to rescale).
pub fn rescale_spectrum(
    spectral: &SpectralData,
    scale_factors: &AbsoluteScaleFactors,
    sfb_cb: &[Vec<u8>],
    ics_info: &IcsInfo,
    fs_index: u8,
) -> Result<Vec<Vec<f64>>> {
    let offsets = sect_sfb_offset(ics_info, fs_index)?;
    let num_groups = ics_info.num_window_groups as usize;
    if spectral.x_quant.len() != num_groups
        || scale_factors.entries.len() != num_groups
        || sfb_cb.len() != num_groups
    {
        return Err(Error::DequantInvalid);
    }

    let mut out = Vec::with_capacity(num_groups);
    for (g, group_offsets) in offsets.iter().enumerate() {
        let x_quant = &spectral.x_quant[g];
        let window_len = ics_info.window_len().map_err(|_| Error::DequantInvalid)?;
        let expected_len = if ics_info.window_sequence.is_eight_short() {
            ics_info.window_group_length[g] as usize * window_len
        } else {
            window_len
        };
        if x_quant.len() != expected_len || sfb_cb[g].len() != ics_info.max_sfb as usize {
            return Err(Error::DequantInvalid);
        }

        let mut rescal = vec![0.0f64; x_quant.len()];
        let mut entries = scale_factors.entries[g].iter();
        for (sfb, &cb) in sfb_cb[g].iter().enumerate() {
            if cb == ZERO_HCB {
                continue;
            }
            let entry = entries.next().ok_or(Error::DequantInvalid)?;
            let kind = Codebook::from_value(cb);
            match entry {
                AbsoluteScaleFactorEntry::Sf(sf)
                    if matches!(
                        kind,
                        Codebook::Quad { .. } | Codebook::Pair { .. } | Codebook::Esc
                    ) =>
                {
                    let gain = scale_factor_gain(*sf);
                    let start = group_offsets[sfb] as usize;
                    let end = group_offsets[sfb + 1] as usize;
                    for k in start..end {
                        rescal[k] = inverse_quantize(x_quant[k]) * gain;
                    }
                }
                // PNS / intensity bands transmit no spectrum; their
                // §4.6.13 / §4.6.8 reconstruction happens in the
                // dedicated tools, not the rescale stage. Consume
                // the record to keep the wire-order lockstep.
                AbsoluteScaleFactorEntry::NoiseNrg(_) if kind.is_noise() => {}
                AbsoluteScaleFactorEntry::IsPos(_) if kind.is_intensity() => {}
                _ => return Err(Error::DequantInvalid),
            }
        }
        if entries.next().is_some() {
            return Err(Error::DequantInvalid);
        }
        out.push(rescal);
    }
    Ok(out)
}

