//! Maximum TNS filter order and bandwidth lookup tables —
//! ISO/IEC 14496-3 §4.6.9.4 Tables 4.102 / 4.103 (general AAC)
//! and §4.6.17.2.5 Tables 4.119 / 4.120 (AAC LD).
//!
//! ## What this module covers
//!
//! TNS (Temporal Noise Shaping) places caps on two per-filter wire
//! quantities that the decoder must clamp during reconstruction
//! (the dispatching `tns_data()` parser, [`crate::tns_data`],
//! surfaces wire values *literally* — clamping happens here):
//!
//! * `TNS_MAX_ORDER` (Table 4.102) — the upper bound for
//!   `order[w][filt]` as a function of audio-object type, window
//!   sequence, and whether the surrounding stream's sampling rate
//!   exceeds 32 kHz.
//! * `TNS_MAX_BANDS` (Table 4.103) — the upper bound for the
//!   `bottom` and `top` band indices a TNS filter touches, as a
//!   function of audio-object type and `samplingFrequencyIndex`.
//!   Two AOT families dispatch differently: AOT 3 (AAC SSR) uses the
//!   polyphase-quadrature-filterbank columns; every other GA AOT
//!   uses the non-PQF columns.
//! * `TNS_MAX_BANDS` for AAC LD (Tables 4.119 / 4.120) — a separate
//!   pair of tables keyed by the AAC LD frame size (480 vs 512
//!   samples) and sampling rate, used by AOT 23 (ER AAC LD).
//!
//! ## How the spec applies these caps
//!
//! Per §4.6.9.3 the TNS reconstruction loop clamps the wire `order`
//! and the per-filter band range with:
//!
//! ```text
//! tns_order = min(order[w][f], TNS_MAX_ORDER);
//! start     = swb_offset[min(bottom, TNS_MAX_BANDS, max_sfb)];
//! end       = swb_offset[min(top,    TNS_MAX_BANDS, max_sfb)];
//! ```
//!
//! [`tns_max_order`] and [`tns_max_bands`] return those caps; the
//! [`clamp_tns_order`] / [`clamp_tns_band`] helpers fold the
//! `min` chain into one call so the eventual reconstruction layer
//! consumes them without re-deriving the dispatch from the AOT.
//!
//! ## AOT dispatch
//!
//! The Table 4.102 row map:
//!
//! | AOT       | name                  | row                |
//! |-----------|-----------------------|--------------------|
//! | 1         | AAC Main              | first row          |
//! | 2         | AAC LC                | second row         |
//! | 3         | AAC SSR               | third row          |
//! | 4, 17, 19, 20, 21, 22, 23 | other GA + ER variants using TNS | fourth row ("other AOT using TNS") |
//!
//! AOT 6 (AAC Scalable) and AOT 7 (TwinVQ) are GA dispatch targets
//! per `crate::asc::GA_AOTS` but do not use the AAC TNS surface
//! verbatim — AOT 6 wraps an inner AAC layer (which picks its own
//! row), and AOT 7 is a different frequency-domain codec entirely.
//! The accessor surfaces them as the "other" row when invoked, since
//! the field-width dispatch in [`crate::tns_data`] does not gate on
//! AOT in any case.
//!
//! The Table 4.103 column map:
//!
//! | AOT  | columns used                          |
//! |------|---------------------------------------|
//! | 1, 2, 4, 6, 7, 17, 19, 20, 21, 22 | columns 1 (long) / 2 (short) — "without PQF filterbank" |
//! | 3    | columns 3 (long) / 4 (short) — "with PQF filterbank" |
//!
//! AOT 23 (ER AAC LD) does **not** use Table 4.103 at all; its
//! `TNS_MAX_BANDS` cap comes from the §4.6.17.2.5 LD-specific tables
//! [`TNS_MAX_BANDS_LD_480`] / [`TNS_MAX_BANDS_LD_512`] keyed by the
//! AAC LD frame size (480 vs 512 samples). The crate's frame-size
//! tracking is the responsibility of the dispatching
//! `individual_channel_stream()` layer (not landed yet); the
//! accessor here exposes both tables as a stand-alone surface so
//! the eventual LD reconstruction loop can pick the right one.
//!
//! ## What this module does *not* cover
//!
//! * No wire-format I/O. The clamps are decoder-side reconstruction
//!   constraints; the literal `length` / `order` values are still
//!   written and read by [`crate::tns_data`] without clamping.
//! * No actual TNS LPC reconstruction. That belongs in the
//!   per-AOT IMDCT back-end (not yet present in this crate).
//! * No ER AAC ELD (AOT 39) TNS cap. ELD uses its own MDCT length
//!   (480 / 512 like AAC LD) and an ELD-specific reconstruction
//!   path; the spec subclause for that cap lives in §4.6.20 and is
//!   deferred until ELD-specific machinery lands.
//! * No xHE-AAC / USAC (AOT 42) caps. USAC's TNS is governed by
//!   ISO/IEC 23003-3 which is out of scope for this crate.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::ics_info::WindowSequence;
use crate::{Error, Result};

/// AOT 1 — AAC Main.
pub const AOT_AAC_MAIN: u8 = 1;
/// AOT 2 — AAC LC (Low Complexity).
pub const AOT_AAC_LC: u8 = 2;
/// AOT 3 — AAC SSR (Scalable Sampling Rate). Uses the PQF-filterbank
/// columns of Table 4.103.
pub const AOT_AAC_SSR: u8 = 3;
/// AOT 4 — AAC LTP (Long-Term Prediction).
pub const AOT_AAC_LTP: u8 = 4;
/// AOT 23 — ER AAC LD (Low Delay). Uses the §4.6.17.2.5 LD-specific
/// `TNS_MAX_BANDS` tables, not Table 4.103.
pub const AOT_ER_AAC_LD: u8 = 23;

/// Sample-rate index threshold for the "short window / long window
/// >32 kHz / long window ≤32 kHz" partition in Table 4.102.
///
/// `samplingFrequencyIndex` 0..=4 cover 96000 / 88200 / 64000 /
/// 48000 / 44100 Hz — all > 32 kHz. Index 5 is exactly 32 kHz which
/// the table's `<= 32kHz` column also covers. Indices 6..=11 cover
/// 24000 / 22050 / 16000 / 12000 / 11025 / 8000 Hz — all ≤ 32 kHz.
/// Index 12 (7350 Hz) is also ≤ 32 kHz.
const FS_INDEX_FIRST_LE_32K: u8 = 5;

/// `TNS_MAX_BANDS` lookup for AOTs that use the "without PQF
/// filterbank" columns of Table 4.103 with **long** windows. Indexed
/// by `samplingFrequencyIndex` 0..=11 — slot 12 (7350 Hz) is not
/// covered by the table.
const TNS_MAX_BANDS_LONG_NON_PQF: [u8; 12] = [31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39];

/// `TNS_MAX_BANDS` lookup for AOTs that use the "without PQF
/// filterbank" columns of Table 4.103 with **short** windows.
const TNS_MAX_BANDS_SHORT_NON_PQF: [u8; 12] = [9, 9, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14];

/// `TNS_MAX_BANDS` lookup for AOT 3 (AAC SSR) — the "with PQF
/// filterbank" columns of Table 4.103 — with **long** windows.
const TNS_MAX_BANDS_LONG_PQF: [u8; 12] = [28, 28, 27, 26, 26, 26, 29, 29, 23, 23, 23, 19];

/// `TNS_MAX_BANDS` lookup for AOT 3 (AAC SSR) — the "with PQF
/// filterbank" columns of Table 4.103 — with **short** windows.
const TNS_MAX_BANDS_SHORT_PQF: [u8; 12] = [7, 7, 7, 6, 6, 6, 7, 7, 8, 8, 8, 7];

/// `TNS_MAX_BANDS` for the AAC LD coder when the frame is 480
/// samples per ISO/IEC 14496-3 Table 4.119. Indexed by
/// `samplingFrequencyIndex` 0..=11; entries marked `None` mean the
/// rate is not covered by the table (Table 4.119 only specifies
/// 48000, 44100, 32000, 24000, 22050 Hz — fs indices 3, 4, 5, 6, 7).
pub const TNS_MAX_BANDS_LD_480: [Option<u8>; 12] = [
    None,     // 0 = 96000
    None,     // 1 = 88200
    None,     // 2 = 64000
    Some(31), // 3 = 48000
    Some(32), // 4 = 44100
    Some(37), // 5 = 32000
    Some(30), // 6 = 24000
    Some(30), // 7 = 22050
    None,     // 8 = 16000
    None,     // 9 = 12000
    None,     // 10 = 11025
    None,     // 11 = 8000
];

/// `TNS_MAX_BANDS` for the AAC LD coder when the frame is 512
/// samples per ISO/IEC 14496-3 Table 4.120. Indexed by
/// `samplingFrequencyIndex` 0..=11.
pub const TNS_MAX_BANDS_LD_512: [Option<u8>; 12] = [
    None,     // 0 = 96000
    None,     // 1 = 88200
    None,     // 2 = 64000
    Some(31), // 3 = 48000
    Some(32), // 4 = 44100
    Some(37), // 5 = 32000
    Some(31), // 6 = 24000
    Some(31), // 7 = 22050
    None,     // 8 = 16000
    None,     // 9 = 12000
    None,     // 10 = 11025
    None,     // 11 = 8000
];

/// Look up `TNS_MAX_ORDER` per ISO/IEC 14496-3 Table 4.102.
///
/// `aot` is the `audioObjectType` value driving the stream
/// (1 = Main, 2 = LC, 3 = SSR; all other AOTs fall into the
/// "other AOT using TNS" row of the table). `window_sequence` is
/// the per-frame `ics_info()` value; `EIGHT_SHORT_SEQUENCE`
/// dispatches the `short windows` column, every other sequence
/// dispatches one of the two `long windows` columns. `fs_index` is
/// `samplingFrequencyIndex` (Table 1.18) and partitions the long-
/// window dispatch between `> 32 kHz` (fs 0..=4) and `<= 32 kHz`
/// (fs 5..=12) per the Table 4.102 header.
///
/// Returns [`Error::IcsInfoUnsupportedSampleRateIndex`] when
/// `fs_index >= 13`.
pub fn tns_max_order(aot: u8, window_sequence: WindowSequence, fs_index: u8) -> Result<u8> {
    if fs_index >= 13 {
        return Err(Error::IcsInfoUnsupportedSampleRateIndex(fs_index));
    }

    if window_sequence.is_eight_short() {
        // Every AOT row collapses to 7 for short windows.
        return Ok(7);
    }

    let above_32k = fs_index < FS_INDEX_FIRST_LE_32K;
    Ok(match aot {
        AOT_AAC_MAIN => 20,
        AOT_AAC_LC => 12,
        AOT_AAC_SSR => 12,
        _ => {
            if above_32k {
                20
            } else {
                12
            }
        }
    })
}

/// Look up `TNS_MAX_BANDS` per ISO/IEC 14496-3 Table 4.103.
///
/// `aot` selects the table column pair: AOT 3 (AAC SSR) uses the
/// "with PQF filterbank" columns; every other AOT uses the
/// "without PQF filterbank" columns. `window_sequence` distinguishes
/// the long-window column (every sequence except
/// `EIGHT_SHORT_SEQUENCE`) from the short-window column.
///
/// Returns [`Error::IcsInfoUnsupportedSampleRateIndex`] when
/// `fs_index >= 12` (Table 4.103 does not cover fs 12 = 7350 Hz).
///
/// For AOT 23 (ER AAC LD) this accessor returns the non-PQF Table
/// 4.103 entry as a syntactic fallback; callers in an LD stream
/// should use [`tns_max_bands_ld_480`] or [`tns_max_bands_ld_512`]
/// directly per the LD frame size in [`crate::asc`].
pub fn tns_max_bands(aot: u8, window_sequence: WindowSequence, fs_index: u8) -> Result<u8> {
    let idx = fs_index as usize;
    if idx >= TNS_MAX_BANDS_LONG_NON_PQF.len() {
        return Err(Error::IcsInfoUnsupportedSampleRateIndex(fs_index));
    }

    let table = match (aot, window_sequence.is_eight_short()) {
        (AOT_AAC_SSR, false) => &TNS_MAX_BANDS_LONG_PQF,
        (AOT_AAC_SSR, true) => &TNS_MAX_BANDS_SHORT_PQF,
        (_, false) => &TNS_MAX_BANDS_LONG_NON_PQF,
        (_, true) => &TNS_MAX_BANDS_SHORT_NON_PQF,
    };
    Ok(table[idx])
}

/// [`tns_max_bands`] under an explicit §4.5.1.1 frame-length family.
///
/// * `Lc1024` / `Lc960` read Table 4.157 (its values are per sampling
///   rate, not per frame length; the §4.6.9.3 three-way `min` with
///   `max_sfb` keeps any 960-family band-count difference in bounds).
/// * `Ld512` / `Ld480` read the §4.6.17.2.5 LD tables (Tables 4.173 /
///   4.172), with the §4.5.1.1 nearest-defined-table rule for the
///   rates those tables omit: 96 / 88.2 / 64 kHz resolve to the
///   48 kHz entry, 16 kHz and below to the 22.05 kHz entry.
pub fn tns_max_bands_family(
    family: crate::swb_offset::FrameFamily,
    aot: u8,
    window_sequence: WindowSequence,
    fs_index: u8,
) -> Result<u8> {
    use crate::swb_offset::FrameFamily;
    match family {
        FrameFamily::Lc1024 | FrameFamily::Lc960 => tns_max_bands(aot, window_sequence, fs_index),
        FrameFamily::Ld512 | FrameFamily::Ld480 => {
            if window_sequence.is_eight_short() {
                return Err(Error::LdShortWindow);
            }
            // §4.5.1.1 nearest-defined-table rule (the LD tables only
            // cover fs 3..=7).
            let slot = match fs_index {
                0..=3 => 3,
                4..=7 => fs_index,
                8..=11 => 7,
                other => return Err(Error::IcsInfoUnsupportedSampleRateIndex(other)),
            };
            if family == FrameFamily::Ld512 {
                tns_max_bands_ld_512(slot)
            } else {
                tns_max_bands_ld_480(slot)
            }
        }
    }
}

/// Look up `TNS_MAX_BANDS` for an AAC LD stream with a 480-sample
/// frame, per ISO/IEC 14496-3 Table 4.119.
///
/// Returns [`Error::IcsInfoUnsupportedSampleRateIndex`] when
/// `fs_index >= 12`, and the same error when `fs_index` lies in the
/// table's covered range (0..=11) but the entry is `None` (i.e. the
/// sampling rate is not one of the five LD rates 48 / 44.1 / 32 / 24 /
/// 22.05 kHz).
pub fn tns_max_bands_ld_480(fs_index: u8) -> Result<u8> {
    let idx = fs_index as usize;
    if idx >= TNS_MAX_BANDS_LD_480.len() {
        return Err(Error::IcsInfoUnsupportedSampleRateIndex(fs_index));
    }
    TNS_MAX_BANDS_LD_480[idx].ok_or(Error::IcsInfoUnsupportedSampleRateIndex(fs_index))
}

/// Look up `TNS_MAX_BANDS` for an AAC LD stream with a 512-sample
/// frame, per ISO/IEC 14496-3 Table 4.120.
///
/// Returns [`Error::IcsInfoUnsupportedSampleRateIndex`] when
/// `fs_index >= 12`, and the same error when the table entry is
/// `None` (Table 4.120 only covers fs indices 3, 4, 5, 6, 7).
pub fn tns_max_bands_ld_512(fs_index: u8) -> Result<u8> {
    let idx = fs_index as usize;
    if idx >= TNS_MAX_BANDS_LD_512.len() {
        return Err(Error::IcsInfoUnsupportedSampleRateIndex(fs_index));
    }
    TNS_MAX_BANDS_LD_512[idx].ok_or(Error::IcsInfoUnsupportedSampleRateIndex(fs_index))
}

/// Clamp a raw `order[w][filt]` wire value by `TNS_MAX_ORDER` per
/// §4.6.9.3:
///
/// ```text
/// tns_order = min(order[w][f], TNS_MAX_ORDER);
/// ```
///
/// Returns the clamped order, or
/// [`Error::IcsInfoUnsupportedSampleRateIndex`] when the cap lookup
/// rejects `fs_index`.
pub fn clamp_tns_order(
    order: u8,
    aot: u8,
    window_sequence: WindowSequence,
    fs_index: u8,
) -> Result<u8> {
    let cap = tns_max_order(aot, window_sequence, fs_index)?;
    Ok(order.min(cap))
}

/// Clamp a TNS filter band-index (the `bottom` or `top` operand of
/// the swb_offset lookup) by `min(band, TNS_MAX_BANDS, max_sfb)` per
/// §4.6.9.3:
///
/// ```text
/// start = swb_offset[min(bottom, TNS_MAX_BANDS, max_sfb)];
/// end   = swb_offset[min(top,    TNS_MAX_BANDS, max_sfb)];
/// ```
///
/// `max_sfb` is the surrounding `ics_info()` field. Returns the
/// three-way `min`. Errors mirror [`tns_max_bands`].
pub fn clamp_tns_band(
    band: u8,
    max_sfb: u8,
    aot: u8,
    window_sequence: WindowSequence,
    fs_index: u8,
) -> Result<u8> {
    let cap = tns_max_bands(aot, window_sequence, fs_index)?;
    Ok(band.min(cap).min(max_sfb))
}

/// [`clamp_tns_band`] under an explicit §4.5.1.1 frame-length family
/// (the `TNS_MAX_BANDS` operand comes from [`tns_max_bands_family`]).
pub fn clamp_tns_band_family(
    band: u8,
    max_sfb: u8,
    family: crate::swb_offset::FrameFamily,
    aot: u8,
    window_sequence: WindowSequence,
    fs_index: u8,
) -> Result<u8> {
    let cap = tns_max_bands_family(family, aot, window_sequence, fs_index)?;
    Ok(band.min(cap).min(max_sfb))
}

