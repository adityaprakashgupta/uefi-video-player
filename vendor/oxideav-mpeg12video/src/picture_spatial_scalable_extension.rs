//! Parser for the MPEG-2 video `picture_spatial_scalable_extension()`
//! element.
//!
//! Implements the bitstream syntax in ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §6.2.3.5 and the field semantics in §6.3.14. The
//! extension is one of the two picture-layer scalable extensions the
//! §6.2.2.2 `extension_and_user_data(2)` dispatcher may encounter when
//! the sequence is spatially scalable (a `sequence_scalable_extension()`
//! with `scalable_mode == spatial` having appeared at `i = 0`). It
//! places the upsampled lower-layer frame relative to the enhancement-
//! layer picture and selects the §7.7 spatial-temporal weight code
//! table.
//!
//! ## Wire shape (§6.2.3.5)
//!
//! ```text
//! picture_spatial_scalable_extension() {
//!     extension_start_code_identifier            4
//!     lower_layer_temporal_reference            10
//!     marker_bit                                 1
//!     lower_layer_horizontal_offset             15
//!     marker_bit                                 1
//!     lower_layer_vertical_offset               15
//!     spatial_temporal_weight_code_table_index   2
//!     lower_layer_progressive_frame              1
//!     lower_layer_deinterlaced_field_select      1
//!     next_start_code()
//! }
//! ```
//!
//! The 32-bit `extension_start_code` (value `0x000001B5` per §6.3.4)
//! precedes the syntax above; the parser consumes the four start-code
//! bytes plus the 4-bit identifier (Table 6-2 entry `1001`, see
//! [`PICTURE_SPATIAL_SCALABLE_EXTENSION_ID`]) so a caller can hand it a
//! slice starting at the start-code prefix exactly as the other
//! `*_extension()` parsers in this crate expect. The element is 83 bits;
//! the trailing `next_start_code()` (§5.2.3) is not consumed.
//!
//! ## Semantic constraints enforced
//!
//! * `extension_start_code` shall be `0x000001B5` and
//!   `extension_start_code_identifier` shall be `'1001'` (Table 6-2).
//! * Both `marker_bit`s (after the temporal reference and between the
//!   two 15-bit offsets) shall be `'1'`.
//!
//! The 15-bit `lower_layer_horizontal_offset` / `lower_layer_vertical_offset`
//! are `simsbf` (two's-complement), so they span `[-16384, 16383]` and are
//! read via [`crate::core_shim::bits::BitReader::read_i32`].
//!
//! The chroma-format-dependent even-offset rules (§6.3.14: *"If the
//! chrominance format is 4:2:0 or 4:2:2 then [the horizontal offset]
//! shall be an even number"*; *"If the chrominance format is 4:2:0 then
//! [the vertical offset] shall be an even number"*) cannot be checked by
//! the bare wire parse, which does not see the active `chroma_format`;
//! they are exposed through
//! [`PictureSpatialScalableExtension::validate`].
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::sequence_extension::{ChromaFormat, EXTENSION_START_CODE};
use crate::{Error, Result};

/// `extension_start_code_identifier` value for
/// `picture_spatial_scalable_extension()` (Table 6-2 entry `1001`).
pub const PICTURE_SPATIAL_SCALABLE_EXTENSION_ID: u32 = 0b1001;

/// Parsed `picture_spatial_scalable_extension()` (§6.2.3.5 / §6.3.14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureSpatialScalableExtension {
    /// `lower_layer_temporal_reference` — *"A 10 bit unsigned integer
    /// value which indicates temporal reference of the lower layer frame
    /// to be used to provide the prediction"* (§6.3.14).
    pub lower_layer_temporal_reference: u16,
    /// `lower_layer_horizontal_offset` — *"This 15 bit signed (twos
    /// complement) integer specifies the horizontal offset (of the top
    /// left hand corner) of the upsampled lower layer frame relative to
    /// the enhancement layer picture"* (§6.3.14).
    pub lower_layer_horizontal_offset: i32,
    /// `lower_layer_vertical_offset` — *"This 15 bit signed (twos
    /// complement) integer specifies the vertical offset (of the top
    /// left hand corner) of the upsampled lower layer picture relative
    /// to the enhancement layer picture"* (§6.3.14).
    pub lower_layer_vertical_offset: i32,
    /// `spatial_temporal_weight_code_table_index` — *"This 2 bit integer
    /// indicates which table of spatial temporal weight codes is to be
    /// used as defined in 7.7"* (§6.3.14 / Table 7-20 / Table 7-21).
    pub spatial_temporal_weight_code_table_index: u8,
    /// `lower_layer_progressive_frame` — *"This flag shall be set to 0
    /// if the lower layer frame is interlaced and shall be set to '1' if
    /// the lower layer frame is progressive"* (§6.3.14).
    pub lower_layer_progressive_frame: bool,
    /// `lower_layer_deinterlaced_field_select` — *"This flag affects the
    /// spatial scalable upsampling process, as defined in 7.7"*
    /// (§6.3.14).
    pub lower_layer_deinterlaced_field_select: bool,
}

impl PictureSpatialScalableExtension {
    /// Parse a `picture_spatial_scalable_extension()` from a slice
    /// starting with the four start-code bytes `00 00 01 B5`. The
    /// trailing `next_start_code()` (§5.2.3) is not consumed.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let mut br = BitReader::new(buf);
        Self::parse_with_reader(&mut br)
    }

    /// Parse from an existing [`BitReader`] positioned at the start of
    /// `picture_spatial_scalable_extension()` (i.e. its 32-bit
    /// `extension_start_code`).
    pub fn parse_with_reader(br: &mut BitReader<'_>) -> Result<Self> {
        // §6.2.3.5 / §6.3.4: extension_start_code = 0x000001B5.
        let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
        if code != EXTENSION_START_CODE {
            return Err(Error::InvalidBitstream(
                "extension_start_code: expected 0x000001B5 (§6.3.4)",
            ));
        }
        // 4-bit extension_start_code_identifier; Picture Spatial
        // Scalable Extension ID is '1001' per Table 6-2.
        let id = br.read_u32(4).map_err(|_| Error::ShortHeader)?;
        if id != PICTURE_SPATIAL_SCALABLE_EXTENSION_ID {
            return Err(Error::InvalidBitstream(
                "extension_start_code_identifier: expected '1001' Picture Spatial Scalable Extension ID (Table 6-2)",
            ));
        }

        let lower_layer_temporal_reference =
            br.read_u32(10).map_err(|_| Error::ShortHeader)? as u16;

        let read_marker = |br: &mut BitReader<'_>| -> Result<()> {
            if br.read_u32(1).map_err(|_| Error::ShortHeader)? != 1 {
                return Err(Error::InvalidBitstream(
                    "marker_bit in picture_spatial_scalable_extension() (§6.2.3.5)",
                ));
            }
            Ok(())
        };

        read_marker(br)?;
        let lower_layer_horizontal_offset = br.read_i32(15).map_err(|_| Error::ShortHeader)?;
        read_marker(br)?;
        let lower_layer_vertical_offset = br.read_i32(15).map_err(|_| Error::ShortHeader)?;

        let spatial_temporal_weight_code_table_index =
            br.read_u32(2).map_err(|_| Error::ShortHeader)? as u8;
        let lower_layer_progressive_frame = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
        let lower_layer_deinterlaced_field_select =
            br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;

        Ok(Self {
            lower_layer_temporal_reference,
            lower_layer_horizontal_offset,
            lower_layer_vertical_offset,
            spatial_temporal_weight_code_table_index,
            lower_layer_progressive_frame,
            lower_layer_deinterlaced_field_select,
        })
    }

    /// Cross-check the chroma-format-dependent §6.3.14 even-offset rules
    /// the bare wire parse cannot see. The caller supplies the active
    /// `chroma_format` from the `sequence_extension()`.
    ///
    /// * *"If the chrominance format is 4:2:0 or 4:2:2 then [the
    ///   `lower_layer_horizontal_offset`] shall be an even number"*.
    /// * *"If the chrominance format is 4:2:0 then [the
    ///   `lower_layer_vertical_offset`] shall be an even number"*.
    pub fn validate(&self, chroma_format: ChromaFormat) -> Result<()> {
        let horizontal_must_be_even =
            matches!(chroma_format, ChromaFormat::Yuv420 | ChromaFormat::Yuv422);
        if horizontal_must_be_even && self.lower_layer_horizontal_offset % 2 != 0 {
            return Err(Error::InvalidBitstream(
                "lower_layer_horizontal_offset: shall be even for 4:2:0 / 4:2:2 (§6.3.14)",
            ));
        }
        let vertical_must_be_even = matches!(chroma_format, ChromaFormat::Yuv420);
        if vertical_must_be_even && self.lower_layer_vertical_offset % 2 != 0 {
            return Err(Error::InvalidBitstream(
                "lower_layer_vertical_offset: shall be even for 4:2:0 (§6.3.14)",
            ));
        }
        Ok(())
    }
}

/// Write a §6.2.3.5 `picture_spatial_scalable_extension()` —
/// `extension_start_code`, the `'1001'` identifier and every field,
/// byte-aligned with zero stuffing (§5.2.3 `next_start_code()`). The
/// 15-bit offsets are written two's-complement (`simsbf`).
pub fn write_picture_spatial_scalable_extension(
    bw: &mut crate::core_shim::bits::BitWriter,
    ext: &PictureSpatialScalableExtension,
) {
    bw.write_u32(EXTENSION_START_CODE, 32);
    bw.write_u32(PICTURE_SPATIAL_SCALABLE_EXTENSION_ID, 4);
    bw.write_u32(u32::from(ext.lower_layer_temporal_reference & 0x3FF), 10);
    bw.write_bit(true); // marker_bit
    bw.write_u32((ext.lower_layer_horizontal_offset as u32) & 0x7FFF, 15);
    bw.write_bit(true); // marker_bit
    bw.write_u32((ext.lower_layer_vertical_offset as u32) & 0x7FFF, 15);
    bw.write_u32(
        u32::from(ext.spatial_temporal_weight_code_table_index & 0b11),
        2,
    );
    bw.write_bit(ext.lower_layer_progressive_frame);
    bw.write_bit(ext.lower_layer_deinterlaced_field_select);
    bw.align_to_byte_zero();
}


