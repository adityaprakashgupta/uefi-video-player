//! `spectral_data()` wire walker — ISO/IEC 14496-3 Table 4.56.
//!
//! This module is the §4.4.6 driver that the round-259 README named
//! as the next step after the Codebook 1..=11 table set completed:
//! it loops over the window groups and sections established by
//! [`crate::ics_info`] / [`crate::section_data`] and recovers the
//! quantised spectral coefficients `x_quant` by dispatching, per
//! section, onto the [`crate::spectrum_huffman`] codeword decoders
//! and the [`crate::spectral_codebook`] index/sign/ESC translation
//! helpers.
//!
//! ## Table 4.56 layout
//!
//! ```text
//! spectral_data() {
//!     for (g = 0; g < num_window_groups; g++) {
//!         for (i = 0; i < num_sec[g]; i++) {
//!             if (sect_cb[g][i] != ZERO_HCB &&
//!                 sect_cb[g][i] != NOISE_HCB &&
//!                 sect_cb[g][i] != INTENSITY_HCB &&
//!                 sect_cb[g][i] != INTENSITY_HCB2) {
//!                 for (k = sect_sfb_offset[g][sect_start[g][i]];
//!                      k < sect_sfb_offset[g][sect_end[g][i]];) {
//!                     if (sect_cb[g][i] < FIRST_PAIR_HCB) {
//!                         hcod[sect_cb[g][i]][w][x][y][z];   // 1..16 vlclbf
//!                         if (unsigned_cb[sect_cb[g][i]])
//!                             quad_sign_bits;                // 0..4 bslbf
//!                         k += QUAD_LEN;
//!                     } else {
//!                         hcod[sect_cb[g][i]][y][z];         // 1..15 vlclbf
//!                         if (unsigned_cb[sect_cb[g][i]])
//!                             pair_sign_bits;                // 0..2 bslbf
//!                         k += PAIR_LEN;
//!                         if (sect_cb[g][i] == ESC_HCB) {
//!                             if (y == ESC_FLAG) hcod_esc_y; // 5..21 vlclbf
//!                             if (z == ESC_FLAG) hcod_esc_z; // 5..21 vlclbf
//!                         }
//!                     }
//!                 }
//!             }
//!         }
//!     }
//! }
//! ```
//!
//! ## `sect_sfb_offset` — §4.5.2.3.4
//!
//! The loop bounds come from the per-group coefficient offsets
//! `sect_sfb_offset[g][sfb]` derived in §4.5.2.3.4:
//!
//! * For the three long window sequences (`num_window_groups == 1`,
//!   `window_group_length[0] == 1`) the offsets are simply
//!   `swb_offset_long_window[fs_index][sfb]` for
//!   `sfb ∈ 0..=max_sfb`.
//! * For `EIGHT_SHORT_SEQUENCE` each group `g` spans
//!   `window_group_length[g]` grouped short windows whose spectral
//!   data is interleaved scalefactor-band by scalefactor-band
//!   (§4.5.2.3.5), so each *virtual* scalefactor band is
//!   `window_group_length[g]` times the Table 4.130-family
//!   scalefactor-window-band width:
//!   `sect_sfb_offset[g][i+1] = sect_sfb_offset[g][i] +
//!   (swb_offset_short[i+1] − swb_offset_short[i]) ×
//!   window_group_length[g]`.
//!
//! [`sect_sfb_offset`] exposes that derivation so follow-up tools
//! (the §4.6.3.3 `quant_to_spec()` deinterleaver, intensity / PNS
//! reconstruction) can reuse it.
//!
//! ## Coefficient storage
//!
//! [`SpectralData::x_quant`] holds one buffer per window group, in
//! the §4.5.2.3.5 *transmission* order: groups sequential, and
//! within a group the coefficients of all grouped short windows
//! interleaved per scalefactor band ("virtual" scalefactor bands).
//! Each group buffer is allocated at the full group span —
//! `window_group_length[g] × 128` for `EIGHT_SHORT_SEQUENCE`,
//! `1024` otherwise — with the bands above `max_sfb` (and every
//! `ZERO_HCB` / `NOISE_HCB` / intensity band) left at `0`, matching
//! the §4.5.2.3 "all spectral data associated with Huffman codebook
//! zero are omitted [and zeroed]" rule. De-interleaving into the
//! `spec[w][k]` window-major layout consumed by TNS / the filterbank
//! (the §4.6.3.3 `quant_to_spec()` pseudocode) is a follow-up tool.
//!
//! ## §4.6.3.3 per-codeword translation
//!
//! * The Huffman codeword index is translated to the n-tuple via
//!   [`crate::spectral_codebook::decode_index_to_tuple`].
//! * For unsigned codebooks (3, 4, 7..=11) the
//!   `quad_sign_bits` / `pair_sign_bits` field follows the codeword
//!   — one bit per non-zero coefficient, low frequency first, `1` =
//!   negative — applied via
//!   [`crate::spectral_codebook::apply_sign_bits`].
//! * For the ESC codebook (11) a decoded magnitude of `16`
//!   (`ESC_FLAG`) is not a literal value: a `hcod_esc_y` /
//!   `hcod_esc_z` escape sequence follows the sign bits (in `y`,
//!   `z` order) — an `escape_prefix` of `N` ones, a zero
//!   `escape_separator`, and an `(N + 4)`-bit `escape_word` —
//!   decoding to `2^(N+4) + escape_word` via
//!   [`crate::spectral_codebook::decode_esc_value`], with the sign
//!   carried by the already-parsed sign bit. §4.6.1.3 caps the
//!   magnitude at `MAX_QUANT` (8191), so `N ≤ 8` on a conforming
//!   stream.
//!
//! [`SpectralData::write`] is the symmetric encoder: it re-derives
//! the codeword index via
//! [`crate::spectral_codebook::encode_tuple_to_index`] (clamping
//! ESC-book magnitudes ≥ 16 to the in-band `ESC_FLAG`), emits the
//! sign bits via [`crate::spectral_codebook::derive_sign_bits`], and
//! appends the escape sequences via
//! [`crate::spectral_codebook::encode_esc_value`], producing a
//! bit-exact inverse of [`SpectralData::parse`].

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::core_shim::bits::{BitReader, BitWriter};

use crate::ics_info::IcsInfo;
use crate::section_data::{Codebook, Section, SectionData};
use crate::spectral_codebook::{
    MAX_QUANT, apply_sign_bits, decode_esc_value, decode_index_to_tuple, encode_esc_value,
    encode_tuple_to_index, table_4_95,
};
use crate::spectrum_huffman::{
    hcod1_decode, hcod1_encode, hcod1_write, hcod2_decode, hcod2_encode, hcod2_write, hcod3_decode,
    hcod3_encode, hcod3_write, hcod4_decode, hcod4_encode, hcod4_write, hcod5_decode, hcod5_encode,
    hcod5_write, hcod6_decode, hcod6_encode, hcod6_write, hcod7_decode, hcod7_encode, hcod7_write,
    hcod8_decode, hcod8_encode, hcod8_write, hcod9_decode, hcod9_encode, hcod9_write,
    hcod10_decode, hcod10_encode, hcod10_write, hcod11_decode, hcod11_encode, hcod11_write,
};
use crate::{Error, Result};

/// `QUAD_LEN` — coefficients per codeword for the dim-4 books
/// (1..=4), per Table 4.56 / Table 4.151.
pub const QUAD_LEN: usize = 4;

/// `PAIR_LEN` — coefficients per codeword for the dim-2 books
/// (5..=11), per Table 4.56 / Table 4.151.
pub const PAIR_LEN: usize = 2;

/// `ESC_FLAG` — the in-band ESC-book magnitude (16) that signals a
/// following `hcod_esc_y` / `hcod_esc_z` escape sequence
/// (§4.6.3.3).
pub const ESC_FLAG: i32 = 16;

/// Derive `sect_sfb_offset[g][sfb]` (`sfb ∈ 0..=max_sfb`) per the
/// §4.5.2.3.4 pseudocode — the offset of the first coefficient of
/// each (virtual) scalefactor band within window group `g`'s
/// interleaved coefficient stream.
///
/// Returns one `max_sfb + 1`-entry offset vector per window group.
/// For the long window sequences this is a single group mirroring
/// `swb_offset_long_window[fs_index]`; for `EIGHT_SHORT_SEQUENCE`
/// each group scales the Table 4.130-family band widths by
/// `window_group_length[g]`.
///
/// Errors:
///
/// * [`Error::IcsInfoUnsupportedSampleRateIndex`] — `fs_index`
///   outside the `0..=11` SWB-table range.
/// * [`Error::SpectralDataInvalid`] — `max_sfb` exceeds the
///   `num_swb` of the active window sequence (the §4.5.2.3.4 loops
///   index `swb_offset[max_sfb]`, which only exists up to
///   `num_swb`).
pub fn sect_sfb_offset(ics_info: &IcsInfo, fs_index: u8) -> Result<Vec<Vec<u32>>> {
    let max_sfb = ics_info.max_sfb as usize;
    if ics_info.window_sequence.is_eight_short() {
        let swb = ics_info.swb_offsets(fs_index)?;
        // `swb` has num_swb + 1 entries; band widths exist for
        // sfb < num_swb only.
        if max_sfb + 1 > swb.len() {
            return Err(Error::SpectralDataInvalid);
        }
        let mut per_group = Vec::with_capacity(ics_info.num_window_groups as usize);
        for &group_len in &ics_info.window_group_length[..ics_info.num_window_groups as usize] {
            let wgl = u32::from(group_len);
            let mut offsets = Vec::with_capacity(max_sfb + 1);
            let mut offset = 0u32;
            offsets.push(offset);
            for i in 0..max_sfb {
                let width = u32::from(swb[i + 1] - swb[i]) * wgl;
                offset += width;
                offsets.push(offset);
            }
            per_group.push(offsets);
        }
        Ok(per_group)
    } else {
        let swb = ics_info.swb_offsets(fs_index)?;
        if max_sfb + 1 > swb.len() {
            return Err(Error::SpectralDataInvalid);
        }
        let offsets = swb[..=max_sfb].iter().map(|&o| u32::from(o)).collect();
        Ok(vec![offsets])
    }
}

/// Quantised spectral coefficients recovered from (or destined for)
/// a Table 4.56 `spectral_data()` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpectralData {
    /// `x_quant`, one buffer per window group, in the §4.5.2.3.5
    /// transmission (interleaved) order. `x_quant[g].len() ==
    /// window_group_length[g] × 128` for `EIGHT_SHORT_SEQUENCE`,
    /// `1024` otherwise; bands at or above `max_sfb` and bands whose
    /// section codebook carries no spectrum (`ZERO_HCB`,
    /// `NOISE_HCB`, intensity) are `0`.
    pub x_quant: Vec<Vec<i32>>,
}

impl SpectralData {
    /// Length of one window group's coefficient buffer.
    fn group_len(ics_info: &IcsInfo, g: usize) -> usize {
        // The parser rejects LD + EIGHT_SHORT, so window_len() cannot
        // fail on a parsed ics_info; fall back to the family frame
        // length defensively.
        let window_len = ics_info
            .window_len()
            .unwrap_or_else(|_| ics_info.family.frame_len());
        if ics_info.window_sequence.is_eight_short() {
            ics_info.window_group_length[g] as usize * window_len
        } else {
            window_len
        }
    }

    /// Parse a Table 4.56 `spectral_data()` block.
    ///
    /// * `reader` — positioned at the first `spectral_data()` bit
    ///   (the position [`crate::ics_body::IcsBody`] surfaces as
    ///   `spectral_data_bit_offset`).
    /// * `ics_info` — the channel's parsed `ics_info()` (drives
    ///   `num_window_groups` / `window_group_length` /
    ///   `window_sequence`).
    /// * `section_data` — the channel's parsed `section_data()`
    ///   (drives the per-section codebook dispatch and the
    ///   `sect_start` / `sect_end` loop bounds).
    /// * `fs_index` — `samplingFrequencyIndex` selecting the
    ///   Table 4.129-family `swb_offset` tables.
    ///
    /// Errors:
    ///
    /// * [`Error::UnexpectedEnd`] — bit-reader underflow inside a
    ///   codeword, sign-bit field, or escape sequence.
    /// * [`Error::SpectralDataInvalid`] — structural violations: see
    ///   [`sect_sfb_offset`], a `section_data` group count that
    ///   disagrees with `ics_info`, a section carrying the reserved
    ///   codebook 12, or a section span that is not a whole number
    ///   of n-tuples.
    /// * [`Error::SpectralCodebookEscOutOfRange`] — an escape
    ///   sequence whose decoded magnitude exceeds `MAX_QUANT`
    ///   (8191) per §4.6.1.3.
    pub fn parse(
        reader: &mut BitReader<'_>,
        ics_info: &IcsInfo,
        section_data: &SectionData,
        fs_index: u8,
    ) -> Result<Self> {
        let offsets = sect_sfb_offset(ics_info, fs_index)?;
        let num_groups = ics_info.num_window_groups as usize;
        if section_data.sections.len() != num_groups {
            return Err(Error::SpectralDataInvalid);
        }

        let mut x_quant = Vec::with_capacity(num_groups);
        for (g, group_offsets) in offsets.iter().enumerate() {
            let mut buf = vec![0i32; Self::group_len(ics_info, g)];
            for sec in &section_data.sections[g] {
                let (cb, dim) = match section_codebook(sec)? {
                    Some(pair) => pair,
                    None => continue,
                };
                let start = group_offsets[sec.start as usize] as usize;
                let end = group_offsets[sec.end as usize] as usize;
                debug_assert!(end <= buf.len(), "offsets bounded by group span");
                let mut k = start;
                let fast = crate::spectral_fast::book(cb);
                while k < end {
                    if k + dim > end {
                        return Err(Error::SpectralDataInvalid);
                    }
                    // The common case through the lookup tables; the
                    // bit-serial path below takes the stream's last
                    // few bits and every malformed case.
                    if let Some(tuple) = fast.and_then(|b| b.decode(reader)) {
                        let unsigned = fast.is_some_and(|b| b.unsigned);
                        for (slot, &m) in buf[k..k + dim].iter_mut().zip(&tuple) {
                            let mut v = i32::from(m);
                            if unsigned
                                && v != 0
                                && reader.read_bit().map_err(|_| Error::UnexpectedEnd)?
                            {
                                v = -v;
                            }
                            *slot = v;
                        }
                        if cb == 11 {
                            // §4.6.3.3: escape sequences follow the
                            // sign bits, in y then z order.
                            for slot in &mut buf[k..k + dim] {
                                if slot.abs() == ESC_FLAG {
                                    let mag = read_escape_sequence(reader)? as i32;
                                    *slot = if *slot < 0 { -mag } else { mag };
                                }
                            }
                        }
                        k += dim;
                        continue;
                    }
                    let idx = decode_codeword(reader, cb)?;
                    let tuple = decode_index_to_tuple(cb, idx)?;
                    let tuple = read_and_apply_signs(reader, cb, dim, tuple)?;
                    for (j, &v) in tuple.iter().take(dim).enumerate() {
                        buf[k + j] = if cb == 11 && v.abs() == ESC_FLAG {
                            // §4.6.3.3: escape sequences follow the
                            // sign bits, in y then z order; the sign
                            // bit already parsed applies to the
                            // escaped magnitude.
                            let mag = read_escape_sequence(reader)? as i32;
                            if v < 0 { -mag } else { mag }
                        } else {
                            v
                        };
                    }
                    k += dim;
                }
            }
            x_quant.push(buf);
        }
        Ok(SpectralData { x_quant })
    }

    /// Write a Table 4.56 `spectral_data()` block — the bit-exact
    /// inverse of [`SpectralData::parse`] under the same `ics_info`
    /// / `section_data` / `fs_index`.
    ///
    /// Errors:
    ///
    /// * [`Error::SpectralDataInvalid`] — same structural checks as
    ///   the parser.
    /// * [`Error::SpectralDataEncodeInvalid`] — group buffer count
    ///   or lengths disagreeing with the `ics_info` grouping, or a
    ///   non-zero coefficient in a band that transmits no spectrum
    ///   (`ZERO_HCB` / `NOISE_HCB` / intensity sections, or at and
    ///   above `max_sfb`).
    /// * [`Error::SpectralCodebookTupleOutOfRange`] — a coefficient
    ///   magnitude exceeding the section codebook's LAV (for the
    ///   ESC book, propagated as
    ///   [`Error::SpectralCodebookEscOutOfRange`] above
    ///   `MAX_QUANT`).
    pub fn write(
        &self,
        writer: &mut BitWriter,
        ics_info: &IcsInfo,
        section_data: &SectionData,
        fs_index: u8,
    ) -> Result<()> {
        let offsets = sect_sfb_offset(ics_info, fs_index)?;
        let num_groups = ics_info.num_window_groups as usize;
        if section_data.sections.len() != num_groups {
            return Err(Error::SpectralDataInvalid);
        }
        if self.x_quant.len() != num_groups {
            return Err(Error::SpectralDataEncodeInvalid);
        }

        for (g, group_offsets) in offsets.iter().enumerate() {
            let buf = &self.x_quant[g];
            if buf.len() != Self::group_len(ics_info, g) {
                return Err(Error::SpectralDataEncodeInvalid);
            }
            // Bands that transmit no spectrum must hold zeros:
            // everything not covered by a spectrum-carrying section.
            let mut covered = vec![false; buf.len()];
            for sec in &section_data.sections[g] {
                if section_codebook(sec)?.is_none() {
                    continue;
                }
                let start = group_offsets[sec.start as usize] as usize;
                let end = group_offsets[sec.end as usize] as usize;
                covered[start..end].fill(true);
            }
            if buf.iter().zip(covered.iter()).any(|(&v, &c)| v != 0 && !c) {
                return Err(Error::SpectralDataEncodeInvalid);
            }

            for sec in &section_data.sections[g] {
                let (cb, dim) = match section_codebook(sec)? {
                    Some(pair) => pair,
                    None => continue,
                };
                let start = group_offsets[sec.start as usize] as usize;
                let end = group_offsets[sec.end as usize] as usize;
                let mut k = start;
                while k < end {
                    if k + dim > end {
                        return Err(Error::SpectralDataInvalid);
                    }
                    write_tuple(writer, cb, dim, &buf[k..k + dim])?;
                    k += dim;
                }
            }
        }
        Ok(())
    }
}

/// Classify a section for the Table 4.56 dispatch: `Ok(None)` for
/// the codebooks that transmit no spectral data (`ZERO_HCB`,
/// `NOISE_HCB`, `INTENSITY_HCB`, `INTENSITY_HCB2`),
/// `Ok(Some((cb, dim)))` for the spectrum books 1..=11, and
/// [`Error::SpectralDataInvalid`] for the reserved codebook 12
/// (which the Table 4.56 condition does not exclude but which has
/// no Huffman table to dispatch onto).
fn section_codebook(sec: &Section) -> Result<Option<(u8, usize)>> {
    match sec.codebook_kind() {
        Codebook::Zero
        | Codebook::Noise
        | Codebook::IntensityInPhase
        | Codebook::IntensityOutOfPhase => Ok(None),
        Codebook::Quad { number, .. } => Ok(Some((number, QUAD_LEN))),
        Codebook::Pair { number, .. } => Ok(Some((number, PAIR_LEN))),
        Codebook::Esc => Ok(Some((11, PAIR_LEN))),
        Codebook::Reserved12 => Err(Error::SpectralDataInvalid),
    }
}

/// Dispatch one `hcod[cb]` codeword decode onto the per-book
/// decoder (Tables 4.A.2 … 4.A.12).
pub(crate) fn decode_codeword(reader: &mut BitReader<'_>, cb: u8) -> Result<u32> {
    match cb {
        1 => hcod1_decode(reader),
        2 => hcod2_decode(reader),
        3 => hcod3_decode(reader),
        4 => hcod4_decode(reader),
        5 => hcod5_decode(reader),
        6 => hcod6_decode(reader),
        7 => hcod7_decode(reader),
        8 => hcod8_decode(reader),
        9 => hcod9_decode(reader),
        10 => hcod10_decode(reader),
        11 => hcod11_decode(reader),
        _ => Err(Error::SpectralDataInvalid),
    }
}

/// Length in bits of spectrum book `cb`'s codeword for `idx`, read
/// from the same Table 4.A.x row the writer emits.
fn codeword_bits(cb: u8, idx: u32) -> Result<u32> {
    Ok(u32::from(codeword(cb, idx)?.0))
}

/// The `(length, codeword)` row of spectrum book `cb` for `idx`.
pub(crate) fn codeword(cb: u8, idx: u32) -> Result<(u8, u16)> {
    match cb {
        1 => hcod1_encode(idx),
        2 => hcod2_encode(idx),
        3 => hcod3_encode(idx),
        4 => hcod4_encode(idx),
        5 => hcod5_encode(idx),
        6 => hcod6_encode(idx),
        7 => hcod7_encode(idx),
        8 => hcod8_encode(idx),
        9 => hcod9_encode(idx),
        10 => hcod10_encode(idx),
        11 => hcod11_encode(idx),
        _ => Err(Error::SpectralDataInvalid),
    }
}

/// Dispatch one `hcod[cb]` codeword write onto the per-book writer.
fn write_codeword(writer: &mut BitWriter, cb: u8, idx: u32) -> Result<()> {
    match cb {
        1 => hcod1_write(writer, idx),
        2 => hcod2_write(writer, idx),
        3 => hcod3_write(writer, idx),
        4 => hcod4_write(writer, idx),
        5 => hcod5_write(writer, idx),
        6 => hcod6_write(writer, idx),
        7 => hcod7_write(writer, idx),
        8 => hcod8_write(writer, idx),
        9 => hcod9_write(writer, idx),
        10 => hcod10_write(writer, idx),
        11 => hcod11_write(writer, idx),
        _ => Err(Error::SpectralDataInvalid),
    }
}

/// For unsigned codebooks, read the `quad_sign_bits` /
/// `pair_sign_bits` field (one bit per non-zero coefficient, low
/// frequency first, `1` = negative) and apply it to the magnitude
/// tuple per §4.6.3.3. Signed codebooks pass through unchanged.
pub(crate) fn read_and_apply_signs(
    reader: &mut BitReader<'_>,
    cb: u8,
    dim: usize,
    tuple: [i32; 4],
) -> Result<[i32; 4]> {
    let row = table_4_95(cb)?;
    if !row.is_unsigned() {
        return Ok(tuple);
    }
    let nonzero = tuple.iter().take(dim).filter(|&&v| v != 0).count();
    let mut signs = Vec::with_capacity(nonzero);
    for _ in 0..nonzero {
        signs.push(reader.read_bit().map_err(|_| Error::UnexpectedEnd)?);
    }
    apply_sign_bits(cb, tuple, &signs)
}

/// Read one `hcod_esc_y` / `hcod_esc_z` escape sequence per
/// §4.6.3.3: an `escape_prefix` of `N` ones, a zero
/// `escape_separator`, and an `(N + 4)`-bit `escape_word`, decoding
/// to `2^(N+4) + escape_word`. §4.6.2 caps the *encoded* magnitude
/// at `MAX_QUANT` (`N ≤ 8`), but the decoder accepts up to `N == 24`
/// — the ISO/IEC 14496-26 ER AAC LD conformance vectors transmit
/// escapes up to `N == 15` (magnitude 783 966) whose reference
/// waveforms require the decoded value (see
/// [`crate::spectral_codebook::decode_esc_value`]); a longer prefix
/// run is rejected without consuming further bits.
pub(crate) fn read_escape_sequence(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut prefix_len = 0u32;
    while reader.read_bit().map_err(|_| Error::UnexpectedEnd)? {
        prefix_len += 1;
        if prefix_len > 24 {
            return Err(Error::SpectralCodebookEscOutOfRange);
        }
    }
    let escape_word = reader
        .read_u32(prefix_len + 4)
        .map_err(|_| Error::UnexpectedEnd)?;
    decode_esc_value(prefix_len, escape_word)
}

/// Write one n-tuple: the Huffman codeword, the sign bits (unsigned
/// books), and the escape sequences (ESC book, magnitudes ≥ 16).
/// One tuple's in-band form and codeword index: for the ESC book,
/// magnitudes >= 16 are clamped to the `ESC_FLAG` (signed, so the
/// sign bit survives); §4.6.1.3 bounds the true magnitude at
/// `MAX_QUANT`. Fixed-size scratch, no allocation: the encoder's
/// rate loop measures every band under every book through here.
fn tuple_index(cb: u8, dim: usize, coeffs: &[i32]) -> Result<([i32; 4], u32, bool)> {
    let mut tuple = [0i32; 4];
    for (slot, &v) in tuple.iter_mut().zip(coeffs.iter()) {
        if cb == 11 && v.abs() >= ESC_FLAG {
            if v.abs() > MAX_QUANT {
                return Err(Error::SpectralCodebookEscOutOfRange);
            }
            *slot = v.signum() * ESC_FLAG;
        } else {
            *slot = v;
        }
    }
    let unsigned = table_4_95(cb)?.is_unsigned();
    let mut index_tuple = tuple;
    if unsigned {
        for v in &mut index_tuple[..dim] {
            *v = v.abs();
        }
    }
    let idx = encode_tuple_to_index(cb, &index_tuple[..dim])?;
    Ok((tuple, idx, unsigned))
}

/// Exact bit cost of [`write_tuple`] for the same arguments, without
/// writing: the codeword length from the book's table, one sign bit
/// per nonzero coefficient of an unsigned book, and for each ESC
/// escape its unary prefix, separator and `prefix + 4` word.
pub(crate) fn tuple_bits(cb: u8, dim: usize, coeffs: &[i32]) -> Result<u32> {
    if let Some(book) = crate::spectral_fast::book(cb)
        && book.dim == dim
        && coeffs.len() >= dim
        && let Some(bits) = book.bits(coeffs)
    {
        return Ok(bits);
    }
    tuple_bits_plain(cb, dim, coeffs)
}

/// [`tuple_bits`] counted from the codebook rows, field by field.
pub(crate) fn tuple_bits_plain(cb: u8, dim: usize, coeffs: &[i32]) -> Result<u32> {
    let (tuple, idx, unsigned) = tuple_index(cb, dim, coeffs)?;
    let mut bits = codeword_bits(cb, idx)?;
    if unsigned {
        bits += tuple[..dim].iter().filter(|&&v| v != 0).count() as u32;
    }
    if cb == 11 {
        for (&clamped, &v) in tuple.iter().zip(coeffs.iter()).take(dim) {
            if clamped.abs() == ESC_FLAG {
                let (prefix_len, _) = encode_esc_value(v.unsigned_abs())?;
                bits += 2 * prefix_len + 5;
            }
        }
    }
    Ok(bits)
}

pub(crate) fn write_tuple(
    writer: &mut BitWriter,
    cb: u8,
    dim: usize,
    coeffs: &[i32],
) -> Result<()> {
    let (tuple, idx, unsigned) = tuple_index(cb, dim, coeffs)?;
    write_codeword(writer, cb, idx)?;

    if unsigned {
        for &v in &tuple[..dim] {
            if v != 0 {
                writer.write_bit(v < 0);
            }
        }
    }

    if cb == 11 {
        for (&clamped, &v) in tuple.iter().zip(coeffs.iter()).take(dim) {
            if clamped.abs() == ESC_FLAG {
                let (prefix_len, escape_word) = encode_esc_value(v.unsigned_abs())?;
                for _ in 0..prefix_len {
                    writer.write_bit(true);
                }
                writer.write_bit(false);
                writer.write_u32(escape_word, prefix_len + 4);
            }
        }
    }
    Ok(())
}

