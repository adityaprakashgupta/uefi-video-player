//! Parser for the MPEG-2 video `sequence_display_extension()` element.
//!
//! Implements the bitstream syntax in ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §6.2.2.4 and the field semantics in §6.3.6. The
//! sequence-display extension describes the source material (video
//! format + colourimetry) and the intended display's active rectangle;
//! §6.3.6 opens by observing that *"This specification does not define
//! the display process. The information in this extension does not
//! affect the decoding process and may be ignored by decoders that
//! conform to this specification."* The parser still consumes the bits
//! exactly so the cursor advances correctly to the trailing
//! `next_start_code()` (§5.2.3) and so a re-encoder can preserve the
//! fields.
//!
//! ## Wire shape (§6.2.2.4)
//!
//! ```text
//! sequence_display_extension() {
//!     extension_start_code_identifier        4
//!     video_format                           3
//!     colour_description                     1
//!     if ( colour_description ) {
//!         colour_primaries                   8
//!         transfer_characteristics           8
//!         matrix_coefficients                8
//!     }
//!     display_horizontal_size               14
//!     marker_bit                             1
//!     display_vertical_size                 14
//!     next_start_code()
//! }
//! ```
//!
//! The 32-bit `extension_start_code` (value `0x000001B5` per §6.3.4)
//! precedes the syntax above; the parser consumes the four start-code
//! bytes plus the 4-bit identifier (Table 6-2 entry `0010`, see
//! [`SEQUENCE_DISPLAY_EXTENSION_ID`]) so a caller can hand it a slice
//! starting at the start-code prefix exactly as the other
//! `*_extension()` parsers in this crate expect.
//!
//! ## Occurrence constraint (§6.3.5)
//!
//! §6.3.5 binds the extension's appearance across repeat sequence
//! headers: *"If a `sequence_display_extension()` occurs after the
//! first `sequence_header()` all subsequent sequence headers shall be
//! followed by `sequence_display_extension()` in which all data
//! elements are the same as in the first
//! `sequence_display_extension()`. Conversely if no
//! `sequence_display_extension()` occurs between the first
//! `sequence_header()` and the first `picture_header()` then
//! `sequence_display_extension()` shall not occur in the bitstream."*
//! That cross-element rule is enforced by
//! [`crate::SequenceDisplayOrderDriver`]; this module supplies the
//! parsed value the driver compares. The §6.3.12 ordering constraint
//! on `picture_display_extension()` (*"… shall not occur unless a
//! `sequence_display_extension()` followed the previous
//! `sequence_header()`"*) keys off the same presence fact, also
//! enforced by [`crate::SequenceDisplayOrderDriver`].
//!
//! ## Defaults when the extension is absent (§6.3.6)
//!
//! §6.3.6 names a default for every described property when the
//! extension is missing (or `colour_description == 0`):
//!
//! * `video_format` *"may be assumed to be 'Unspecified video
//!   format'"* — [`VideoFormat::Unspecified`], also the
//!   `Default::default()` of [`VideoFormat`].
//! * `colour_primaries` / `transfer_characteristics` /
//!   `matrix_coefficients` are each *"assumed to be that corresponding
//!   to … having the value 1"* — [`ColourDescription::ASSUMED`].
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::sequence_extension::EXTENSION_START_CODE;
use crate::{Error, Result};

/// `extension_start_code_identifier` value for
/// `sequence_display_extension()` (Table 6-2 entry `0010`).
pub const SEQUENCE_DISPLAY_EXTENSION_ID: u32 = 0b0010;

/// `video_format` per Table 6-6 — *"a three bit integer indicating the
/// representation of the pictures before being coded in accordance
/// with this specification"* (§6.3.6).
///
/// Codes `110` and `111` are reserved by Table 6-6; they are preserved
/// as [`VideoFormat::Reserved`] with the raw 3-bit value so the caller
/// has the original code available (the same policy as
/// [`crate::AspectRatio::Reserved`], since §6.3.6 says the field does
/// not affect the decoding process).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoFormat {
    /// `000` — component.
    Component,
    /// `001` — PAL.
    Pal,
    /// `010` — NTSC.
    Ntsc,
    /// `011` — SECAM.
    Secam,
    /// `100` — MAC.
    Mac,
    /// `101` — *"Unspecified video format"*. Also the §6.3.6 value to
    /// assume when no `sequence_display_extension()` is present, hence
    /// the `Default` derive marks this variant.
    #[default]
    Unspecified,
    /// `110` / `111` — reserved by Table 6-6; raw code preserved.
    Reserved(u8),
}

impl VideoFormat {
    /// Decode a 3-bit `video_format` code per Table 6-6.
    pub fn from_code(code: u8) -> Self {
        match code {
            0b000 => Self::Component,
            0b001 => Self::Pal,
            0b010 => Self::Ntsc,
            0b011 => Self::Secam,
            0b100 => Self::Mac,
            0b101 => Self::Unspecified,
            other => Self::Reserved(other),
        }
    }
}

/// The optional colourimetry triple carried when
/// `colour_description == 1` (§6.2.2.4).
///
/// Each component is the raw 8-bit integer the wire carries; the value
/// `0` is the *"(forbidden)"* row of each defining table and is
/// rejected at parse time. Values above the highest described row are
/// *"reserved"* by the same tables and are preserved raw (the field
/// set does not affect the decoding process per §6.3.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColourDescription {
    /// `colour_primaries` — *"describes the chromaticity coordinates
    /// of the source primaries"*, Table 6-7 (`1` = Rec. ITU-R BT.709;
    /// `0` forbidden; `3`, `8..=255` reserved).
    pub colour_primaries: u8,
    /// `transfer_characteristics` — *"describes the opto-electronic
    /// transfer characteristic of the source picture"*, Table 6-8
    /// (`1` = Rec. ITU-R BT.709; `0` forbidden; `3`, `9..=255`
    /// reserved).
    pub transfer_characteristics: u8,
    /// `matrix_coefficients` — *"describes the matrix coefficients
    /// used in deriving luminance and chrominance signals from the
    /// green, blue, and red primaries"*, Table 6-9 (`1` = Rec. ITU-R
    /// BT.709; `0` forbidden; `3`, `8..=255` reserved).
    pub matrix_coefficients: u8,
}

impl ColourDescription {
    /// The §6.3.6 absence default: *"In the case that
    /// `sequence_display_extension()` is not present in the bitstream
    /// or `colour_description` is zero the …"* chromaticity, transfer
    /// characteristics, and matrix coefficients *"are assumed to be
    /// those corresponding to … having the value 1"* (stated once per
    /// field under Tables 6-7, 6-8, and 6-9 respectively).
    pub const ASSUMED: Self = Self {
        colour_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
    };
}

/// Parsed `sequence_display_extension()` (§6.2.2.4 / §6.3.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceDisplayExtension {
    /// `video_format` per Table 6-6.
    pub video_format: VideoFormat,
    /// The colourimetry triple, present iff the wire's
    /// `colour_description` flag was `1`. When `None`, §6.3.6 says to
    /// assume [`ColourDescription::ASSUMED`] — see
    /// [`Self::effective_colour_description`].
    pub colour_description: Option<ColourDescription>,
    /// `display_horizontal_size` — 14-bit width of the *"intended
    /// display's"* active region, *"in the same units as
    /// `horizontal_size` (samples of the encoded frames)"* (§6.3.6).
    pub display_horizontal_size: u16,
    /// `display_vertical_size` — 14-bit height of the intended
    /// display's active region, *"in the same units as `vertical_size`
    /// (lines of the encoded frames)"* (§6.3.6).
    pub display_vertical_size: u16,
}

impl SequenceDisplayExtension {
    /// Parse a `sequence_display_extension()` from a slice starting
    /// with the four start-code bytes `00 00 01 B5`. The trailing
    /// `next_start_code()` (§5.2.3) byte-align is not consumed.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let mut br = BitReader::new(buf);
        Self::parse_with_reader(&mut br)
    }

    /// Parse from an existing [`BitReader`] positioned at the start of
    /// `sequence_display_extension()` (i.e. its 32-bit
    /// `extension_start_code`).
    pub fn parse_with_reader(br: &mut BitReader<'_>) -> Result<Self> {
        // §6.2.2.4 / §6.3.4: extension_start_code = 0x000001B5.
        let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
        if code != EXTENSION_START_CODE {
            return Err(Error::InvalidBitstream(
                "extension_start_code: expected 0x000001B5 (§6.3.4)",
            ));
        }
        // 4-bit extension_start_code_identifier; Sequence Display
        // Extension ID is '0010' per Table 6-2.
        let id = br.read_u32(4).map_err(|_| Error::ShortHeader)?;
        if id != SEQUENCE_DISPLAY_EXTENSION_ID {
            return Err(Error::InvalidBitstream(
                "extension_start_code_identifier: expected '0010' Sequence Display Extension ID (Table 6-2)",
            ));
        }

        // 3-bit video_format (Table 6-6).
        let video_format =
            VideoFormat::from_code(br.read_u32(3).map_err(|_| Error::ShortHeader)? as u8);

        // 1-bit colour_description flag — "if set to '1' indicates the
        // presence of colour_primaries, transfer_characteristics and
        // matrix_coefficients in the bitstream" (§6.3.6).
        let colour_description = if br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1 {
            let colour_primaries = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
            if colour_primaries == 0 {
                return Err(Error::InvalidBitstream(
                    "colour_primaries: value 0 is forbidden (Table 6-7)",
                ));
            }
            let transfer_characteristics = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
            if transfer_characteristics == 0 {
                return Err(Error::InvalidBitstream(
                    "transfer_characteristics: value 0 is forbidden (Table 6-8)",
                ));
            }
            let matrix_coefficients = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
            if matrix_coefficients == 0 {
                return Err(Error::InvalidBitstream(
                    "matrix_coefficients: value 0 is forbidden (Table 6-9)",
                ));
            }
            Some(ColourDescription {
                colour_primaries,
                transfer_characteristics,
                matrix_coefficients,
            })
        } else {
            None
        };

        // 14-bit display_horizontal_size, marker_bit, 14-bit
        // display_vertical_size (§6.2.2.4).
        let display_horizontal_size = br.read_u32(14).map_err(|_| Error::ShortHeader)? as u16;
        let marker = br.read_u32(1).map_err(|_| Error::ShortHeader)?;
        if marker != 1 {
            return Err(Error::InvalidBitstream(
                "marker_bit after display_horizontal_size (§6.2.2.4)",
            ));
        }
        let display_vertical_size = br.read_u32(14).map_err(|_| Error::ShortHeader)? as u16;

        // §6.2.2.4: 32-bit start code + 4-bit identifier + 3 + 1
        // (+ 24 when colour_description) + 14 + 1 + 14 = 69 or 93
        // bits — neither byte-aligned. The trailing next_start_code()
        // (§5.2.3) supplies the zero stuffing back to a byte
        // boundary; we therefore do NOT assert byte-alignment here.
        Ok(Self {
            video_format,
            colour_description,
            display_horizontal_size,
            display_vertical_size,
        })
    }

    /// The colourimetry triple after applying the §6.3.6 absence rule:
    /// the parsed triple when `colour_description` was `1`, otherwise
    /// [`ColourDescription::ASSUMED`] (every component *"assumed to be
    /// … having the value 1"*). A caller modelling a stream with no
    /// `sequence_display_extension()` at all gets the same answer by
    /// reading `ColourDescription::ASSUMED` directly.
    pub fn effective_colour_description(&self) -> ColourDescription {
        self.colour_description
            .unwrap_or(ColourDescription::ASSUMED)
    }
}


