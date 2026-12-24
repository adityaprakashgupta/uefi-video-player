//! Parser **and writer** for the MPEG-1 / MPEG-2 video
//! `group_of_pictures_header()` syntax element.
//!
//! Implements the bitstream syntax in ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §6.2.2.6 and the field semantics in §6.3.8. The same
//! wire syntax is the ISO/IEC 11172-2 (MPEG-1) §2.4.2.4 group-of-
//! pictures layer with the §2.4.3.3 field semantics — one
//! group_start_code, the 25-bit time_code, and the `closed_gop` /
//! `broken_link` flags — so the parser and [`write_gop_header`] writer
//! here serve both standards (MPEG-1 makes the layer mandatory:
//! §2.4.2.2 `video_sequence()` loops `group_of_pictures()` directly
//! under each `sequence_header()`).
//!
//! `group_of_pictures_header()` is an optional layer that may precede
//! a `picture_header()`. When present it sets a 25-bit time-code (per
//! IEC publication 461) for the next coded picture whose
//! `temporal_reference` is zero, plus two single-bit flags that govern
//! how a decoder may handle the leading B-pictures of the GOP after
//! editing splices:
//!
//! * `closed_gop` -- the first consecutive B-pictures following the
//!   first coded I-frame in this GOP were encoded with backward
//!   prediction or intra coding only (so they are safely decodable
//!   without any preceding reference).
//! * `broken_link` -- shall be `'0'` during encoding; an editor may
//!   set it to `'1'` to mark that the preceding reference frame has
//!   been removed and the leading B-pictures of this GOP may not be
//!   correctly decoded.
//!
//! Per §6.3.8 the information carried by `time_code` plays no part in
//! the decoding process; we surface every sub-field nevertheless so
//! callers that propagate timecode metadata (e.g. demuxers) can use
//! it.
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::{BitReader, BitWriter};

use crate::{Error, Result};

/// The 32-bit start code that introduces a
/// `group_of_pictures_header()`: the byte string `00 00 01 B8`
/// (§6.2.1 Table 6-1, §6.3.8).
pub const GROUP_START_CODE: u32 = 0x0000_01B8;

/// Decoded 25-bit `time_code` sub-fields per Table 6-11 of §6.3.8.
///
/// The numeric ranges enforced by the parser match the spec's
/// "range of value" column:
///
/// * `time_code_hours` ∈ 0..=23
/// * `time_code_minutes` ∈ 0..=59
/// * `time_code_seconds` ∈ 0..=59
/// * `time_code_pictures` ∈ 0..=59
///
/// `drop_frame_flag` may be either `'0'` or `'1'`; per §6.3.8 it may
/// be set to `'1'` only if the frame rate is 29,97 Hz. Enforcing the
/// frame-rate cross-check requires the `sequence_header()` /
/// `sequence_extension()` companion data, which is the caller's
/// responsibility (see [`crate::sequence_extension::Mpeg2Sequence`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeCode {
    /// `drop_frame_flag`: when `'1'`, picture numbers 0 and 1 are
    /// dropped at the start of each minute except minutes 0, 10, 20,
    /// 30, 40, 50 (NTSC drop-frame convention).
    pub drop_frame: bool,
    /// `time_code_hours` ∈ 0..=23 (5-bit field).
    pub hours: u8,
    /// `time_code_minutes` ∈ 0..=59 (6-bit field).
    pub minutes: u8,
    /// `time_code_seconds` ∈ 0..=59 (6-bit field).
    pub seconds: u8,
    /// `time_code_pictures` ∈ 0..=59 (6-bit field).
    pub pictures: u8,
}

impl TimeCode {
    /// Derive the time code of the display frame at continuous display
    /// index `display_index` for the sequence header's 4-bit
    /// `picture_rate` / `frame_rate_code` (Table 6-4 of §6.3.3 /
    /// ISO/IEC 11172-2 §2.4.3.2), with `drop_frame = 0`.
    ///
    /// Per §6.3.8 (and 11172-2 §2.4.3.3), with `drop_frame_flag == 0`
    /// *"pictures are counted assuming rounding to the nearest integral
    /// number of pictures per second"* — so the 23,976 / 29,97 / 59,94
    /// rates count as 24 / 30 / 60 pictures per second. The hours field
    /// wraps modulo 24 (its Table 6-11 range is `0..=23`).
    ///
    /// This is the encoder-side helper for GOP emission: the §6.3.8
    /// time code *"refers to the first picture in the group of pictures
    /// that has a `temporal_reference` of zero"* (the GOP's earliest
    /// picture in display order), so a display-order assembler passes
    /// the continuous display index of each GOP's first frame.
    ///
    /// # Errors
    /// [`Error::InvalidBitstream`] for a `picture_rate` code outside
    /// the defined `1..=8` range.
    pub fn from_display_index(display_index: u64, picture_rate_code: u8) -> Result<Self> {
        let fps = nominal_pictures_per_second(picture_rate_code)?;
        let fps = u64::from(fps);
        let pictures = (display_index % fps) as u8;
        let total_seconds = display_index / fps;
        let seconds = (total_seconds % 60) as u8;
        let total_minutes = total_seconds / 60;
        let minutes = (total_minutes % 60) as u8;
        let hours = ((total_minutes / 60) % 24) as u8;
        Ok(Self {
            drop_frame: false,
            hours,
            minutes,
            seconds,
            pictures,
        })
    }
}

/// The Table 6-4 (§6.3.3) / ISO/IEC 11172-2 §2.4.3.2 picture-rate
/// table, rounded to the nearest integral number of pictures per
/// second as the `drop_frame == 0` counting rule prescribes (§6.3.8):
/// codes 1..=8 → 24, 24, 25, 30, 30, 50, 60, 60.
///
/// # Errors
/// [`Error::InvalidBitstream`] for code `0` (forbidden) or the
/// reserved codes `9..=15`.
pub fn nominal_pictures_per_second(picture_rate_code: u8) -> Result<u8> {
    Ok(match picture_rate_code {
        1 | 2 => 24, // 23,976 (24 000/1001) rounds to 24; 24 exact
        3 => 25,
        4 | 5 => 30, // 29,97 (30 000/1001) rounds to 30; 30 exact
        6 => 50,
        7 | 8 => 60, // 59,94 (60 000/1001) rounds to 60; 60 exact
        _ => {
            return Err(Error::InvalidBitstream(
                "picture_rate: only codes 1..=8 are defined (Table 6-4 / §2.4.3.2)",
            ));
        }
    })
}

/// Write a `group_of_pictures_header()` — the §6.2.2.6 / ISO/IEC
/// 11172-2 §2.4.2.4 syntax: `group_start_code`, the 25-bit `time_code`
/// (with its embedded marker bit), `closed_gop`, `broken_link`, then
/// zero-padding to the next byte boundary for `next_start_code()`.
///
/// The writer emits exactly the fields [`Mpeg2Gop::parse`] reads back;
/// the caller is responsible for the Table 6-11 / §2.4.3.3 value
/// ranges (out-of-range values would be rejected by the parser).
pub fn write_gop_header(bw: &mut BitWriter, gop: &Mpeg2Gop) {
    bw.write_u32(GROUP_START_CODE, 32);
    bw.write_bit(gop.time_code.drop_frame);
    bw.write_u32(u32::from(gop.time_code.hours), 5);
    bw.write_u32(u32::from(gop.time_code.minutes), 6);
    bw.write_bit(true); // marker_bit (Table 6-11)
    bw.write_u32(u32::from(gop.time_code.seconds), 6);
    bw.write_u32(u32::from(gop.time_code.pictures), 6);
    bw.write_bit(gop.closed_gop);
    bw.write_bit(gop.broken_link);
    bw.align_to_byte();
}

/// Parsed result of `group_of_pictures_header()` (§6.2.2.6).
///
/// The trailing `next_start_code()` byte-align + zero stuffing
/// (§5.2.3) is *not* consumed: the caller is in a better position to
/// chain into the following `picture_header()` (§6.2.3) or whatever
/// layer comes next in the elementary stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mpeg2Gop {
    /// Decoded 25-bit `time_code`.
    pub time_code: TimeCode,
    /// `closed_gop` flag (§6.3.8).
    pub closed_gop: bool,
    /// `broken_link` flag (§6.3.8).
    pub broken_link: bool,
}

impl Mpeg2Gop {
    /// Parse a `group_of_pictures_header()` from a slice that starts
    /// with the four start-code bytes `00 00 01 B8`.
    ///
    /// On success the returned struct mirrors the bitstream sub-fields
    /// from Table 6-11 plus the two GOP flags. The trailing
    /// `next_start_code()` is not consumed.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let mut br = BitReader::new(buf);

        // §6.2.2.6: 32-bit group_start_code, value 0x000001B8.
        let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
        if code != GROUP_START_CODE {
            return Err(Error::InvalidBitstream(
                "group_start_code: expected 0x000001B8 (§6.2.2.6)",
            ));
        }

        // §6.2.2.6 / Table 6-11: 25-bit time_code.
        // Read the sub-fields in spec order so the marker_bit lands
        // between minutes and seconds.
        let drop_frame = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;

        let hours = br.read_u32(5).map_err(|_| Error::ShortHeader)? as u8;
        if hours > 23 {
            return Err(Error::InvalidBitstream(
                "time_code_hours: out of range 0..=23 (Table 6-11)",
            ));
        }

        let minutes = br.read_u32(6).map_err(|_| Error::ShortHeader)? as u8;
        if minutes > 59 {
            return Err(Error::InvalidBitstream(
                "time_code_minutes: out of range 0..=59 (Table 6-11)",
            ));
        }

        // Table 6-11 marker_bit, shall be '1'.
        let marker = br.read_u32(1).map_err(|_| Error::ShortHeader)?;
        if marker != 1 {
            return Err(Error::InvalidBitstream(
                "marker_bit in time_code: expected '1' (Table 6-11)",
            ));
        }

        let seconds = br.read_u32(6).map_err(|_| Error::ShortHeader)? as u8;
        if seconds > 59 {
            return Err(Error::InvalidBitstream(
                "time_code_seconds: out of range 0..=59 (Table 6-11)",
            ));
        }

        let pictures = br.read_u32(6).map_err(|_| Error::ShortHeader)? as u8;
        if pictures > 59 {
            return Err(Error::InvalidBitstream(
                "time_code_pictures: out of range 0..=59 (Table 6-11)",
            ));
        }

        let closed_gop = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
        let broken_link = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;

        Ok(Self {
            time_code: TimeCode {
                drop_frame,
                hours,
                minutes,
                seconds,
                pictures,
            },
            closed_gop,
            broken_link,
        })
    }
}


