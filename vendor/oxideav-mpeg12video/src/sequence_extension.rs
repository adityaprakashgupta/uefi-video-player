//! Parser for the MPEG-2 video `sequence_extension()` element.
//!
//! Implements the bitstream syntax in ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §6.2.2.3 and the field semantics in §6.3.5.
//!
//! `sequence_extension()` is the MPEG-2 layer that must immediately
//! follow `sequence_header()` (§6.2.2.1) when the bitstream is
//! MPEG-2 rather than ISO/IEC 11172-2 (MPEG-1). It contributes the
//! upper bits of `horizontal_size` / `vertical_size` / `bit_rate` /
//! `vbv_buffer_size` and exposes the new MPEG-2 fields
//! (profile/level, chroma format, progressive/interlaced flag,
//! frame-rate extension numerator/denominator, low_delay).
//!
//! This module deliberately keeps the parsed struct shaped exactly
//! like the bitstream: the higher-level synthesis that combines the
//! lower bits from [`crate::sequence_header::Mpeg2SequenceHeader`]
//! with the upper bits from this struct lives in
//! [`Mpeg2Sequence::from_buf`].

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::sequence_header::{Mpeg2SequenceHeader, SEQUENCE_HEADER_CODE};
use crate::{Error, Result};

/// 32-bit `extension_start_code`, byte string `00 00 01 B5`
/// (§6.3.4).
#[doc(hidden)] // internal: §6.2.2.3 parser plumbing
pub const EXTENSION_START_CODE: u32 = 0x0000_01B5;

/// `extension_start_code_identifier` value for `sequence_extension()`
/// (Table 6-2 entry `0001`).
#[doc(hidden)] // internal: §6.2.2.3 parser plumbing
pub const SEQUENCE_EXTENSION_ID: u32 = 0b0001;

/// `chroma_format` (Table 6-5).
///
/// Code `00` is spec-reserved and is rejected during parsing; the
/// three legal codes map to the standard 4:2:0 / 4:2:2 / 4:4:4
/// sub-samplings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaFormat {
    /// `01` — 4:2:0 chroma sub-sampling.
    Yuv420,
    /// `10` — 4:2:2 chroma sub-sampling.
    Yuv422,
    /// `11` — 4:4:4 (no chroma sub-sampling).
    Yuv444,
}

impl ChromaFormat {
    fn from_code(code: u32) -> Result<Self> {
        match code {
            0b00 => Err(Error::InvalidBitstream(
                "chroma_format: reserved value 00 (Table 6-5)",
            )),
            0b01 => Ok(Self::Yuv420),
            0b10 => Ok(Self::Yuv422),
            0b11 => Ok(Self::Yuv444),
            _ => unreachable!("chroma_format is a 2-bit field"),
        }
    }
}

/// Parsed result of `sequence_extension()` (§6.2.2.3).
///
/// The struct mirrors the bitstream verbatim — i.e. the
/// `*_extension` fields are the *extension portion* (upper bits)
/// only. The convenience helper [`Mpeg2Sequence::from_buf`] composes
/// them with the lower bits in [`Mpeg2SequenceHeader`].
#[derive(Debug, Clone, Copy)]
#[doc(hidden)] // internal: §6.2.2.3 parser plumbing (ChromaFormat above is the stable type)
pub struct Mpeg2SequenceExtension {
    /// 8-bit `profile_and_level_indication` (clause 8). The bit
    /// layout is profile-specific; this crate currently surfaces the
    /// raw byte and leaves interpretation to higher layers.
    pub profile_and_level: u8,
    /// `progressive_sequence` flag. `true` ⇒ every coded picture is
    /// a progressive frame; `false` ⇒ the sequence may contain
    /// field-pictures or interlaced frame-pictures (§6.3.5).
    pub progressive_sequence: bool,
    /// `chroma_format` (Table 6-5).
    pub chroma_format: ChromaFormat,
    /// `horizontal_size_extension` — upper 2 bits of the 14-bit
    /// `horizontal_size`.
    pub horizontal_size_extension: u8,
    /// `vertical_size_extension` — upper 2 bits of the 14-bit
    /// `vertical_size`.
    pub vertical_size_extension: u8,
    /// `bit_rate_extension` — upper 12 bits of the 30-bit `bit_rate`
    /// (units of 400 bit/s).
    pub bit_rate_extension: u16,
    /// `vbv_buffer_size_extension` — upper 8 bits of the 18-bit
    /// `vbv_buffer_size`.
    pub vbv_buffer_size_extension: u8,
    /// `low_delay` flag: `true` ⇒ no B-pictures and big-picture
    /// behaviour per Annex C.7 may apply (§6.3.5).
    pub low_delay: bool,
    /// `frame_rate_extension_n` (2 bits). Combined with
    /// `frame_rate_extension_d` as `(n + 1) ÷ (d + 1)` to scale the
    /// `frame_rate_value` looked up from Table 6-4.
    pub frame_rate_extension_n: u8,
    /// `frame_rate_extension_d` (5 bits).
    pub frame_rate_extension_d: u8,
}

impl Mpeg2SequenceExtension {
    /// Parse a `sequence_extension()` from a slice that starts with
    /// the four start-code bytes `00 00 01 B5`. The trailing
    /// `next_start_code()` byte-align + zero stuffing (§5.2.3) is
    /// not consumed.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let mut br = BitReader::new(buf);
        Self::parse_with_reader(&mut br)
    }

    /// Parse from an existing [`BitReader`] positioned at the start
    /// of `sequence_extension()` (i.e. its 32-bit `extension_start_code`).
    fn parse_with_reader(br: &mut BitReader<'_>) -> Result<Self> {
        // §6.2.2.3: extension_start_code, value 0x000001B5.
        let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
        if code != EXTENSION_START_CODE {
            return Err(Error::InvalidBitstream(
                "extension_start_code: expected 0x000001B5 (§6.3.4)",
            ));
        }

        // 4-bit extension_start_code_identifier; Sequence Extension
        // ID is `0001` per Table 6-2.
        let id = br.read_u32(4).map_err(|_| Error::ShortHeader)?;
        if id != SEQUENCE_EXTENSION_ID {
            return Err(Error::InvalidBitstream(
                "extension_start_code_identifier: expected '0001' Sequence Extension ID (Table 6-2)",
            ));
        }

        let profile_and_level = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
        let progressive_sequence = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
        let chroma_format =
            ChromaFormat::from_code(br.read_u32(2).map_err(|_| Error::ShortHeader)?)?;
        let h_size_ext = br.read_u32(2).map_err(|_| Error::ShortHeader)? as u8;
        let v_size_ext = br.read_u32(2).map_err(|_| Error::ShortHeader)? as u8;
        let bit_rate_extension = br.read_u32(12).map_err(|_| Error::ShortHeader)? as u16;

        // §6.2.2.3 marker_bit, shall be '1'.
        let marker = br.read_u32(1).map_err(|_| Error::ShortHeader)?;
        if marker != 1 {
            return Err(Error::InvalidBitstream(
                "marker_bit in sequence_extension(): expected '1' (§6.2.2.3)",
            ));
        }

        let vbv_buffer_size_extension = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
        let low_delay = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
        let frame_rate_extension_n = br.read_u32(2).map_err(|_| Error::ShortHeader)? as u8;
        let frame_rate_extension_d = br.read_u32(5).map_err(|_| Error::ShortHeader)? as u8;

        Ok(Self {
            profile_and_level,
            progressive_sequence,
            chroma_format,
            horizontal_size_extension: h_size_ext,
            vertical_size_extension: v_size_ext,
            bit_rate_extension,
            vbv_buffer_size_extension,
            low_delay,
            frame_rate_extension_n,
            frame_rate_extension_d,
        })
    }
}

/// Result of [`Mpeg2Sequence::from_buf`] — a sequence header paired
/// with its `sequence_extension()` plus the synthesised full-width
/// 14-bit / 30-bit / 18-bit values.
///
/// The composition rules follow §6.3.3 and §6.3.5:
///
/// * `horizontal_size = (horizontal_size_extension << 12) | horizontal_size_value`
/// * `vertical_size   = (vertical_size_extension   << 12) | vertical_size_value`
/// * `bit_rate        = (bit_rate_extension        << 18) | bit_rate_value`
/// * `vbv_buffer_size = (vbv_buffer_size_extension << 10) | vbv_buffer_size_value`
#[derive(Debug, Clone)]
#[doc(hidden)] // internal: §6.2.2 composed sequence-layer view, parser plumbing
pub struct Mpeg2Sequence {
    /// The parsed `sequence_header()` (lower-bit values, plus all
    /// MPEG-1-compatible fields).
    pub header: Mpeg2SequenceHeader,
    /// The parsed `sequence_extension()` (upper-bit values plus
    /// MPEG-2-only fields).
    pub extension: Mpeg2SequenceExtension,
    /// 14-bit composed `horizontal_size` (samples).
    pub horizontal_size: u16,
    /// 14-bit composed `vertical_size` (lines).
    pub vertical_size: u16,
    /// 30-bit composed `bit_rate` (units of 400 bit/s, §6.3.3).
    pub bit_rate: u32,
    /// 18-bit composed `vbv_buffer_size`. `B = 16 * 1024 *
    /// vbv_buffer_size` bits (§6.3.5).
    pub vbv_buffer_size: u32,
}

impl Mpeg2Sequence {
    /// Parse `sequence_header()` immediately followed by
    /// `sequence_extension()` from a buffer starting at the
    /// `sequence_header_code` (`00 00 01 B3`). Per §5.2.3 the
    /// `next_start_code()` between the two layers is consumed: any
    /// trailing zero bits to reach the next byte boundary, plus any
    /// number of `00` stuffing bytes before the next start code,
    /// are discarded.
    pub fn from_buf(buf: &[u8]) -> Result<Self> {
        // Re-use the existing sequence_header parser through its
        // public entry point so its bitstream-error coverage stays
        // shared. After it returns we recompute the cursor by
        // scanning for the next `00 00 01` byte sequence — that's
        // the spec's `next_start_code()` (§5.2.3): from the byte
        // boundary after the header, skip any number of `00` bytes
        // until a `0x01` byte appears.
        let header = Mpeg2SequenceHeader::parse(buf)?;
        let after_header = sequence_header_byte_length(buf)?;

        // §5.2.3 next_start_code(): byte-align (we are already
        // byte-aligned after the matrix-load arms), then skip
        // any number of zero stuffing bytes until the next start
        // code's first non-zero byte (`01`). The next start code
        // shall be the extension_start_code when present.
        let mut cursor = after_header;
        while cursor < buf.len() && buf[cursor] == 0x00 {
            cursor += 1;
        }
        // Re-anchor to the start-code's first byte: the zero-byte
        // skip stopped on a non-`00` byte which must be the `0x01`
        // start-code marker preceded by (at least) two `00`s.
        if cursor >= buf.len()
            || buf[cursor] != 0x01
            || cursor < 2
            || buf[cursor - 1] != 0x00
            || buf[cursor - 2] != 0x00
        {
            return Err(Error::InvalidBitstream(
                "next_start_code(): missing '00 00 01' prefix after sequence_header() (§5.2.3)",
            ));
        }
        let start_of_extension = cursor - 2;
        if start_of_extension + 4 > buf.len() {
            return Err(Error::ShortHeader);
        }
        if buf[start_of_extension + 3] != 0xB5 {
            return Err(Error::InvalidBitstream(
                "sequence_extension(): expected start code 0x000001B5 immediately after sequence_header() (§6.2.2)",
            ));
        }
        let extension = Mpeg2SequenceExtension::parse(&buf[start_of_extension..])?;

        let horizontal_size = (u16::from(extension.horizontal_size_extension) << 12) | header.width;
        let vertical_size = (u16::from(extension.vertical_size_extension) << 12) | header.height;
        let bit_rate = (u32::from(extension.bit_rate_extension) << 18) | header.bit_rate;
        if bit_rate == 0 {
            // §6.3.3: combined bit_rate value zero is forbidden.
            return Err(Error::InvalidBitstream(
                "bit_rate: forbidden composite value 0 (§6.3.3)",
            ));
        }
        let vbv_buffer_size = (u32::from(extension.vbv_buffer_size_extension) << 10)
            | u32::from(header.vbv_buffer_size);

        Ok(Self {
            header,
            extension,
            horizontal_size,
            vertical_size,
            bit_rate,
            vbv_buffer_size,
        })
    }
}

/// Re-parse the `sequence_header()` purely to discover the byte
/// length it consumes from `buf`. The parser itself does not return
/// this datum, so we recompute it by adding up the fixed bit count
/// (§6.2.2.1: 32 + 12 + 12 + 4 + 4 + 18 + 1 + 10 + 1 + 1 + 1 = 96
/// bits) plus the optional 64-byte matrix loads.
fn sequence_header_byte_length(buf: &[u8]) -> Result<usize> {
    // Mirror the spec's syntax for everything up to the two
    // load-quant-matrix flags, then count the matrices that
    // actually follow.
    let mut br = BitReader::new(buf);

    // Sanity-check the start code so this helper can be called on
    // an arbitrary buffer without depending on a prior parser run.
    let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
    if code != SEQUENCE_HEADER_CODE {
        return Err(Error::InvalidBitstream(
            "sequence_header_code: expected 0x000001B3 (§6.3.3)",
        ));
    }

    // Fixed fields up to and including constrained_parameters_flag:
    // 12 + 12 + 4 + 4 + 18 + 1 + 10 + 1 = 62 bits.
    br.skip(62).map_err(|_| Error::ShortHeader)?;

    let load_intra = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
    if load_intra {
        br.skip(64 * 8).map_err(|_| Error::ShortHeader)?;
    }
    let load_non_intra = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
    if load_non_intra {
        br.skip(64 * 8).map_err(|_| Error::ShortHeader)?;
    }

    // The two flags + (optional) matrices land us back on a byte
    // boundary because the matrices are byte-sized and the
    // pre-matrix bit count (32 + 62 + 1 + 1 = 96) is already a
    // multiple of 8. Confirm and return.
    debug_assert!(br.is_byte_aligned());
    Ok(br.byte_position())
}


