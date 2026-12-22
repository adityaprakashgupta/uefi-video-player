//! §4.6.9.3 `tns_decode_frame()` — per-frame Temporal Noise Shaping
//! orchestration.
//!
//! This module chains the three TNS building blocks that previous
//! rounds landed into the spec's outer per-frame loop:
//!
//! * [`crate::tns_data`] — the Table 4.54 wire parser that yields the
//!   per-window `n_filt` / `coef_res` and per-filter `length` /
//!   `order` / `direction` / `coef_compress` / `coef[]` fields;
//! * [`crate::tns_coef::tns_decode_coef_to_lpc`] — the §4.6.9.3
//!   `tns_decode_coef()` inverse-quantisation + conversion-to-LPC
//!   step-up;
//! * [`crate::tns_coef::tns_ar_filter`] — the §4.6.9.3
//!   `tns_ar_filter()` all-pole IIR pass over a strided spectral
//!   region.
//!
//! The orchestration follows the §4.6.9.3 pseudocode:
//!
//! ```text
//! tns_decode_frame()
//! {
//!     for (w = 0; w < num_windows; w++) {
//!         bottom = num_swb;
//!         for (f = 0; f < n_filt[w]; f++) {
//!             top = bottom;
//!             bottom = max( top - length[w][f], 0 );
//!             tns_order = min( order[w][f], TNS_MAX_ORDER );
//!             if (!tns_order) continue;
//!             tns_decode_coef( tns_order, coef_res[w]+3,
//!                              coef_compress[w][f], coef[w][f], lpc[] );
//!             start = swb_offset[min(bottom, TNS_MAX_BANDS, max_sfb)];
//!             end   = swb_offset[min(top,    TNS_MAX_BANDS, max_sfb)];
//!             if ((size = end - start) <= 0) continue;
//!             if (direction[w][f]) { inc = -1; start = end - 1; }
//!             else                 { inc =  1; }
//!             tns_ar_filter( &spec[w][start], size, inc, lpc[], tns_order );
//!         }
//!     }
//! }
//! ```
//!
//! Filter regions are sliced top-down: the first transmitted filter
//! covers the topmost `length[w][0]` scalefactor bands (counting down
//! from `num_swb`), the next filter covers the `length[w][1]` bands
//! immediately below, and so on, with `bottom` clamped at band 0. The
//! band → coefficient-index mapping goes through the
//! [`crate::swb_offset`] tables, with each lookup index clamped by the
//! three-way `min(band, TNS_MAX_BANDS, max_sfb)`
//! ([`crate::tns_max::clamp_tns_band`]); the filter order is clamped
//! by `TNS_MAX_ORDER` ([`crate::tns_max::clamp_tns_order`]). Both
//! caps are object-type-dependent (Tables 4.102 / 4.103).
//!
//! Scope: the canonical 1024-line long / 8 × 128-line short frames
//! that the [`crate::swb_offset`] tables cover. The ER AAC LD
//! 480/512-line frames (Tables 4.119 / 4.120 band caps, dedicated
//! `swb_offset` tables) remain deferred until the LD reconstruction
//! path is wired, matching the standing `int_tns_decode_coef()`
//! deferral.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::ics_info::IcsInfo;
use crate::ics_info::WindowSequence;
use crate::swb_offset::{FrameFamily, long_window_offsets_family, short_window_offsets_family};
use crate::tns_coef::{tns_ar_filter, tns_decode_coef_to_lpc, tns_ma_filter};
use crate::tns_data::{TnsData, num_windows};
use crate::tns_max::{clamp_tns_band_family, clamp_tns_order};
use crate::{Error, Result};

/// Apply §4.6.9.3 `tns_decode_frame()` to one channel's dequantised
/// spectrum, in place.
///
/// ## Inputs
///
/// * `spec` — the channel's full-frame coefficient buffer, windows
///   concatenated in order: `num_windows × window_len` samples, i.e.
///   `8 × 128 = 1024` for `EIGHT_SHORT_SEQUENCE` and `1 × 1024`
///   otherwise. Window `w` occupies
///   `spec[w * window_len .. (w + 1) * window_len]` (the pseudocode's
///   `spec[w][..]`).
/// * `tns` — the parsed [`TnsData`] block for this channel. Its
///   window count must match `window_sequence` (which
///   [`TnsData::parse`] guarantees when called under the same
///   sequence).
/// * `window_sequence` — the surrounding `ics_info()` window
///   sequence; selects `num_windows`, `window_len`, the
///   [`crate::swb_offset`] table, and the short/long columns of
///   Tables 4.102 / 4.103.
/// * `max_sfb` — the surrounding `ics_info()` field; third operand of
///   the §4.6.9.3 band clamp.
/// * `aot` — `audioObjectType` (Table 1.17); selects the
///   `TNS_MAX_ORDER` row and the PQF / non-PQF `TNS_MAX_BANDS`
///   columns.
/// * `fs_index` — `samplingFrequencyIndex` (Table 1.18, `0..=11`);
///   selects the `swb_offset` table and the `TNS_MAX_BANDS` row.
///
/// ## Errors
///
/// * [`Error::TnsFrameInvalid`] — `spec.len()` is not
///   `num_windows × window_len`; `tns.windows.len()` disagrees with
///   `window_sequence`; or a filter's `coef` vector is shorter than
///   its `TNS_MAX_ORDER`-clamped `tns_order` (a fabricated
///   structure — the wire parser always emits `coef.len() == order`).
/// * [`Error::IcsInfoUnsupportedSampleRateIndex`] — `fs_index` has no
///   `swb_offset` / `TNS_MAX_BANDS` entry (`>= 12`).
/// * [`Error::TnsCoefOutOfRange`] — a wire `coef[i]` magnitude does
///   not fit `coef_res2 = coef_res_bits − coef_compress` bits
///   (propagated from [`tns_decode_coef_to_lpc`]).
///
/// An order-0 filter and an empty (clamped-away) region are
/// well-defined no-ops per the pseudocode's `continue` arms; a
/// `TnsData` with no filters at all leaves `spec` untouched.
pub fn tns_decode_frame(
    spec: &mut [f64],
    tns: &TnsData,
    window_sequence: WindowSequence,
    max_sfb: u8,
    aot: u8,
    fs_index: u8,
) -> Result<()> {
    tns_frame_filter(
        spec,
        tns,
        FrameFamily::Lc1024,
        window_sequence,
        max_sfb,
        aot,
        fs_index,
        TnsFilterKind::Synthesis,
    )
}

/// [`tns_decode_frame`] driven by a parsed [`IcsInfo`] — the frame's
/// §4.5.1.1 family, `window_sequence` and `max_sfb` all come from the
/// side info, so the 960 / LD geometries (window lengths, family SWB
/// tables and the §4.6.17.2.5 LD `TNS_MAX_BANDS`) are selected
/// consistently with the rest of the channel decode.
pub fn tns_decode_frame_ics(
    spec: &mut [f64],
    tns: &TnsData,
    ics_info: &IcsInfo,
    aot: u8,
    fs_index: u8,
) -> Result<()> {
    tns_frame_filter(
        spec,
        tns,
        ics_info.family,
        ics_info.window_sequence,
        ics_info.max_sfb,
        aot,
        fs_index,
        TnsFilterKind::Synthesis,
    )
}

/// §4.6.7.4.1 TNS **analysis** pass — the same per-window / per-filter
/// region walk as [`tns_decode_frame`], but applying the all-zero
/// [`tns_ma_filter`] (the inverse of the §4.6.9.3 all-pole synthesis
/// filter) instead.
///
/// Figure 4.30 requires this forward filter inside the LTP loop: the
/// LTP-predicted spectrum `X_est = MDCT(x_est)` must be moved into the
/// noise-shaped residual domain (the domain the transmitted `Y_rec`
/// lives in, *before* TNS synthesis) so that `X_rec = X_est + Y_rec`
/// adds like-for-like. The subsequent §4.6.9 TNS synthesis pass over
/// `X_rec` then undoes the analysis on the LTP contribution while
/// shaping the residual, exactly as the all-pole filter inverts the
/// all-zero one over a shared region.
///
/// Inputs, scope and errors mirror [`tns_decode_frame`]; the only
/// difference is the filter polarity. When `tns` carries no filters
/// (or only order-0 / empty-region filters) the spectrum is untouched,
/// so a channel without TNS needs no analysis pass.
pub fn tns_analysis_frame(
    spec: &mut [f64],
    tns: &TnsData,
    window_sequence: WindowSequence,
    max_sfb: u8,
    aot: u8,
    fs_index: u8,
) -> Result<()> {
    tns_frame_filter(
        spec,
        tns,
        FrameFamily::Lc1024,
        window_sequence,
        max_sfb,
        aot,
        fs_index,
        TnsFilterKind::Analysis,
    )
}

/// [`tns_analysis_frame`] under an explicit §4.5.1.1 frame family
/// (the encoder's 960-line path).
pub(crate) fn tns_analysis_frame_family(
    spec: &mut [f64],
    tns: &TnsData,
    family: FrameFamily,
    window_sequence: WindowSequence,
    max_sfb: u8,
    aot: u8,
    fs_index: u8,
) -> Result<()> {
    tns_frame_filter(
        spec,
        tns,
        family,
        window_sequence,
        max_sfb,
        aot,
        fs_index,
        TnsFilterKind::Analysis,
    )
}

/// [`tns_analysis_frame`] driven by a parsed [`IcsInfo`] (see
/// [`tns_decode_frame_ics`] for the family selection).
pub fn tns_analysis_frame_ics(
    spec: &mut [f64],
    tns: &TnsData,
    ics_info: &IcsInfo,
    aot: u8,
    fs_index: u8,
) -> Result<()> {
    tns_frame_filter(
        spec,
        tns,
        ics_info.family,
        ics_info.window_sequence,
        ics_info.max_sfb,
        aot,
        fs_index,
        TnsFilterKind::Analysis,
    )
}

/// Which TNS filter polarity [`tns_frame_filter`] applies over each
/// region: the §4.6.9.3 all-pole synthesis filter (the normal decode
/// path) or the §4.6.7.4.1 all-zero analysis filter (the LTP loop).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TnsFilterKind {
    /// All-pole [`tns_ar_filter`] — §4.6.9.3 decode.
    Synthesis,
    /// All-zero [`tns_ma_filter`] — §4.6.7.4.1 LTP-loop analysis.
    Analysis,
}

/// Shared §4.6.9.3 region walk for both TNS polarities. Identical band
/// clamping, coefficient decode and region selection; only the final
/// per-region filter call differs (`kind`).
#[allow(clippy::too_many_arguments)]
fn tns_frame_filter(
    spec: &mut [f64],
    tns: &TnsData,
    family: FrameFamily,
    window_sequence: WindowSequence,
    max_sfb: u8,
    aot: u8,
    fs_index: u8,
    kind: TnsFilterKind,
) -> Result<()> {
    let windows = num_windows(window_sequence);
    let (window_len, offsets) = if window_sequence.is_eight_short() {
        (
            family.short_window_len().ok_or(Error::LdShortWindow)?,
            short_window_offsets_family(family, fs_index)?,
        )
    } else {
        (
            family.frame_len(),
            long_window_offsets_family(family, fs_index)?,
        )
    };

    if tns.windows.len() != windows {
        return Err(Error::TnsFrameInvalid);
    }
    if spec.len() != windows * window_len {
        return Err(Error::TnsFrameInvalid);
    }

    // `num_swb + 1` entries per swb_offset table; the top band index
    // (the pseudocode's initial `bottom = num_swb`) is the sentinel
    // slot, so every clamped lookup below stays in bounds.
    let num_swb = offsets.len() - 1;

    for (w, tns_window) in tns.windows.iter().enumerate() {
        let coef_res_bits = 3 + u32::from(tns_window.coef_res);
        let window_spec = &mut spec[w * window_len..(w + 1) * window_len];

        let mut bottom = num_swb;
        for filter in &tns_window.filters {
            let top = bottom;
            bottom = top.saturating_sub(filter.length as usize);

            let tns_order = clamp_tns_order(filter.order, aot, window_sequence, fs_index)? as usize;
            if tns_order == 0 {
                continue;
            }
            if filter.coef.len() < tns_order {
                return Err(Error::TnsFrameInvalid);
            }

            // tns_decode_coef( tns_order, coef_res[w]+3,
            //                  coef_compress[w][f], coef[w][f], lpc[] )
            // — only the first `tns_order` transmitted magnitudes
            // participate when the wire `order` exceeded the cap.
            let coef: Vec<u32> = filter.coef[..tns_order]
                .iter()
                .map(|&c| u32::from(c))
                .collect();
            let lpc =
                tns_decode_coef_to_lpc(coef_res_bits, u32::from(filter.coef_compress), &coef)?;

            // Band indices are at most `num_swb` (bottom/top start
            // there and only decrease), so the u8 narrowing is exact:
            // every standard table has num_swb <= 51.
            let start_band = clamp_tns_band_family(
                bottom as u8,
                max_sfb,
                family,
                aot,
                window_sequence,
                fs_index,
            )?;
            let end_band =
                clamp_tns_band_family(top as u8, max_sfb, family, aot, window_sequence, fs_index)?;
            let start = offsets[start_band as usize] as usize;
            let end = offsets[end_band as usize] as usize;
            if end <= start {
                continue;
            }
            let size = end - start;

            let (filter_start, inc) = if filter.direction {
                (end - 1, -1)
            } else {
                (start, 1)
            };
            match kind {
                TnsFilterKind::Synthesis => {
                    tns_ar_filter(window_spec, filter_start, size, inc, &lpc)?;
                }
                TnsFilterKind::Analysis => {
                    tns_ma_filter(window_spec, filter_start, size, inc, &lpc)?;
                }
            }
        }
    }
    Ok(())
}

