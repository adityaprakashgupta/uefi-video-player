//! Parser for the MPEG-2 video `sequence_scalable_extension()` element.
//!
//! Implements the bitstream syntax in ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §6.2.2.5 and the field semantics in §6.3.7. The
//! extension declares that the video sequence is one layer of a
//! scalable hierarchy and selects the scalability type; §6.3.7: *"The
//! `scalable_mode` indicates the type of scalability used in the video
//! sequence. If no `sequence_scalable_extension()` is present in the
//! bitstream then no scalability is used for that sequence."*
//!
//! ## Wire shape (§6.2.2.5)
//!
//! ```text
//! sequence_scalable_extension() {
//!     extension_start_code_identifier              4
//!     scalable_mode                                2
//!     layer_id                                     4
//!     if ( scalable_mode == "spatial scalability" ) {
//!         lower_layer_prediction_horizontal_size  14
//!         marker_bit                               1
//!         lower_layer_prediction_vertical_size    14
//!         horizontal_subsampling_factor_m          5
//!         horizontal_subsampling_factor_n          5
//!         vertical_subsampling_factor_m            5
//!         vertical_subsampling_factor_n            5
//!     }
//!     if ( scalable_mode == "temporal scalability" ) {
//!         picture_mux_enable                       1
//!         if ( picture_mux_enable )
//!             mux_to_progressive_sequence         1
//!         picture_mux_order                        3
//!         picture_mux_factor                       3
//!     }
//!     next_start_code()
//! }
//! ```
//!
//! The 32-bit `extension_start_code` (value `0x000001B5` per §6.3.4)
//! precedes the syntax above; the parser consumes the four start-code
//! bytes plus the 4-bit identifier (Table 6-2 entry `0101`, see
//! [`SEQUENCE_SCALABLE_EXTENSION_ID`]) so a caller can hand it a
//! slice starting at the start-code prefix exactly as the other
//! `*_extension()` parsers in this crate expect.
//!
//! ## `layer_id` constraints (§6.1 / §6.3.7)
//!
//! §6.3.7: *"The base layer always has `layer_id` = 0. However the
//! base layer of a scalable hierarchy does not carry a
//! `sequence_scalable_extension()` and hence `layer_id`, except in
//! the case of data partitioning. Each successive layer has a
//! `layer_id` which is one greater than the layer for which it is an
//! enhancement."* Combined with §6.1 (*"In all cases apart from Data
//! partitioning, the base layer does not contain a
//! `sequence_scalable_extension()`. Enhancement layers always contain
//! `sequence_scalable_extension()`."*) this pins:
//!
//! * data partitioning — *"`layer_id` shall be zero for partition
//!   zero and `layer_id` shall be one for partition one"* (§6.3.7);
//!   any other value is rejected.
//! * spatial / SNR / temporal scalability — the extension can only
//!   appear in an enhancement layer, whose `layer_id` is at least
//!   one; `layer_id == 0` is rejected.
//!
//! ## Occurrence constraint (§6.1.1.6 / §6.3.7)
//!
//! §6.3.7 opens: *"It is a syntactic restriction that if a
//! `sequence_scalable_extension()` is present in the bitstream
//! following a given `sequence_extension()` then
//! `sequence_scalable_extension()` shall follow every other occurrence
//! of `sequence_extension()`. Thus a bitstream is either scalable or
//! it is not scalable."* §6.1.1.6 states the same repeat-header rule
//! in the `sequence_display_extension()` shape (all data elements
//! equal across repeats, all-or-nothing presence). That cross-element
//! rule needs a sequence-layer driver like
//! [`crate::SequenceDisplayOrderDriver`]; this module supplies the
//! parsed value such a driver would compare. The driver is a
//! follow-up.
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::sequence_extension::EXTENSION_START_CODE;
use crate::{Error, Result};

/// `extension_start_code_identifier` value for
/// `sequence_scalable_extension()` (Table 6-2 entry `0101`).
pub const SEQUENCE_SCALABLE_EXTENSION_ID: u32 = 0b0101;

/// The spatial-scalability parameter block carried when
/// `scalable_mode == "spatial scalability"` (§6.2.2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialScalabilityParams {
    /// `lower_layer_prediction_horizontal_size` — 14-bit *"horizontal
    /// size of the lower layer frame which is used for prediction"*;
    /// *"shall contain the value contained in `horizontal_size` … in
    /// the lower layer bitstream"* (§6.3.7).
    pub lower_layer_prediction_horizontal_size: u16,
    /// `lower_layer_prediction_vertical_size` — 14-bit vertical
    /// counterpart (§6.3.7).
    pub lower_layer_prediction_vertical_size: u16,
    /// `horizontal_subsampling_factor_m` — 5-bit factor for the §7.7.2
    /// spatial scalable upsampling process. *"The value zero is
    /// forbidden"* (§6.3.7).
    pub horizontal_subsampling_factor_m: u8,
    /// `horizontal_subsampling_factor_n` — 5-bit factor (§6.3.7, zero
    /// forbidden).
    pub horizontal_subsampling_factor_n: u8,
    /// `vertical_subsampling_factor_m` — 5-bit factor (§6.3.7, zero
    /// forbidden).
    pub vertical_subsampling_factor_m: u8,
    /// `vertical_subsampling_factor_n` — 5-bit factor (§6.3.7, zero
    /// forbidden).
    pub vertical_subsampling_factor_n: u8,
}

/// The temporal-scalability parameter block carried when
/// `scalable_mode == "temporal scalability"` (§6.2.2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalScalabilityParams {
    /// `picture_mux_enable` — *"If set to 1, `picture_mux_order` and
    /// `picture_mux_factor` are used for remultiplexing prior to
    /// display"* (§6.3.7).
    pub picture_mux_enable: bool,
    /// `mux_to_progressive_sequence` — present iff
    /// `picture_mux_enable` (§6.2.2.5). `'1'`: the two layers'
    /// decoded pictures *"shall be temporally multiplexed to generate
    /// a progressive sequence for display"*; for an interlaced
    /// multiplex the flag *"shall be '0'"* (§6.3.7).
    pub mux_to_progressive_sequence: Option<bool>,
    /// `picture_mux_order` — 3-bit *"number of enhancement layer
    /// pictures prior to the first base layer picture"* (§6.3.7).
    pub picture_mux_order: u8,
    /// `picture_mux_factor` — 3-bit *"number of enhancement layer
    /// pictures between consecutive base layer pictures"* (§6.3.7).
    /// *"The value '000' is reserved"* — rejected at parse time when
    /// `picture_mux_enable` is set (the only case §6.3.7 says the
    /// field is used); preserved raw otherwise.
    pub picture_mux_factor: u8,
}

/// `scalable_mode` per Table 6-10, carrying the mode-conditional
/// parameter block from §6.2.2.5. All four 2-bit codes are defined —
/// Table 6-10 has no reserved row.
///
/// Table 6-10 also binds the macroblock_type tables: B-2/B-3/B-4 for
/// data partitioning and temporal scalability (and when no
/// `sequence_scalable_extension()` is present at all), B-5/B-6/B-7
/// for spatial scalability with a `picture_spatial_scalable_extension()`
/// present (B-2/B-3/B-4 when absent — §6.3.7: such a picture *"shall
/// be decoded in a non-scalable manner"*), and B-8 for SNR
/// scalability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalableMode {
    /// `00` — data partitioning.
    DataPartitioning,
    /// `01` — spatial scalability.
    SpatialScalability(SpatialScalabilityParams),
    /// `10` — SNR scalability.
    SnrScalability,
    /// `11` — temporal scalability.
    TemporalScalability(TemporalScalabilityParams),
}

impl ScalableMode {
    /// The raw 2-bit `scalable_mode` code (Table 6-10).
    pub fn code(&self) -> u8 {
        match self {
            Self::DataPartitioning => 0b00,
            Self::SpatialScalability(_) => 0b01,
            Self::SnrScalability => 0b10,
            Self::TemporalScalability(_) => 0b11,
        }
    }
}

/// Parsed `sequence_scalable_extension()` (§6.2.2.5 / §6.3.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceScalableExtension {
    /// `scalable_mode` (Table 6-10) plus its mode-conditional
    /// parameters.
    pub scalable_mode: ScalableMode,
    /// `layer_id` — 4-bit *"integer which identifies the layers in a
    /// scalable hierarchy"* (§6.3.7). See the module docs for the
    /// per-mode value constraints enforced at parse time.
    pub layer_id: u8,
}

impl SequenceScalableExtension {
    /// Parse a `sequence_scalable_extension()` from a slice starting
    /// with the four start-code bytes `00 00 01 B5`. The trailing
    /// `next_start_code()` (§5.2.3) byte-align is not consumed.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let mut br = BitReader::new(buf);
        Self::parse_with_reader(&mut br)
    }

    /// Parse from an existing [`BitReader`] positioned at the start of
    /// `sequence_scalable_extension()` (i.e. its 32-bit
    /// `extension_start_code`).
    pub fn parse_with_reader(br: &mut BitReader<'_>) -> Result<Self> {
        // §6.2.2.5 / §6.3.4: extension_start_code = 0x000001B5.
        let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
        if code != EXTENSION_START_CODE {
            return Err(Error::InvalidBitstream(
                "extension_start_code: expected 0x000001B5 (§6.3.4)",
            ));
        }
        // 4-bit extension_start_code_identifier; Sequence Scalable
        // Extension ID is '0101' per Table 6-2.
        let id = br.read_u32(4).map_err(|_| Error::ShortHeader)?;
        if id != SEQUENCE_SCALABLE_EXTENSION_ID {
            return Err(Error::InvalidBitstream(
                "extension_start_code_identifier: expected '0101' Sequence Scalable Extension ID (Table 6-2)",
            ));
        }

        // 2-bit scalable_mode (Table 6-10) + 4-bit layer_id.
        let mode_code = br.read_u32(2).map_err(|_| Error::ShortHeader)? as u8;
        let layer_id = br.read_u32(4).map_err(|_| Error::ShortHeader)? as u8;

        let scalable_mode = match mode_code {
            0b00 => ScalableMode::DataPartitioning,
            0b01 => ScalableMode::SpatialScalability(Self::parse_spatial_params(br)?),
            0b10 => ScalableMode::SnrScalability,
            0b11 => ScalableMode::TemporalScalability(Self::parse_temporal_params(br)?),
            _ => unreachable!("2-bit field"),
        };

        // §6.3.7 layer_id constraints (see module docs):
        match scalable_mode {
            ScalableMode::DataPartitioning => {
                // "In the case of data partitioning layer_id shall be
                // zero for partition zero and layer_id shall be one
                // for partition one."
                if layer_id > 1 {
                    return Err(Error::InvalidBitstream(
                        "layer_id: data partitioning uses 0 (partition zero) or 1 (partition one) (§6.3.7)",
                    ));
                }
            }
            _ => {
                // §6.1: apart from data partitioning the base layer
                // (layer_id = 0) does not contain a
                // sequence_scalable_extension(); §6.3.7: each
                // enhancement layer's layer_id is one greater than
                // the layer it enhances, hence at least one here.
                if layer_id == 0 {
                    return Err(Error::InvalidBitstream(
                        "layer_id: 0 names the base layer, which does not carry sequence_scalable_extension() outside data partitioning (§6.1 / §6.3.7)",
                    ));
                }
            }
        }

        // §6.2.2.5: 42 bits (data partitioning / SNR), 91 bits
        // (spatial), or 49 / 50 bits (temporal) — the trailing
        // next_start_code() (§5.2.3) supplies the zero stuffing back
        // to a byte boundary; we therefore do NOT assert
        // byte-alignment here.
        Ok(Self {
            scalable_mode,
            layer_id,
        })
    }

    /// The `if ( scalable_mode == "spatial scalability" )` block of
    /// §6.2.2.5.
    fn parse_spatial_params(br: &mut BitReader<'_>) -> Result<SpatialScalabilityParams> {
        let lower_layer_prediction_horizontal_size =
            br.read_u32(14).map_err(|_| Error::ShortHeader)? as u16;
        let marker = br.read_u32(1).map_err(|_| Error::ShortHeader)?;
        if marker != 1 {
            return Err(Error::InvalidBitstream(
                "marker_bit after lower_layer_prediction_horizontal_size (§6.2.2.5)",
            ));
        }
        let lower_layer_prediction_vertical_size =
            br.read_u32(14).map_err(|_| Error::ShortHeader)? as u16;

        // §6.3.7 marks zero forbidden for all four subsampling
        // factors (each feeds the §7.7.2 upsampling ratios as a
        // numerator or denominator).
        let mut factors = [0u8; 4];
        const FACTOR_REJECTS: [&str; 4] = [
            "horizontal_subsampling_factor_m: the value zero is forbidden (§6.3.7)",
            "horizontal_subsampling_factor_n: the value zero is forbidden (§6.3.7)",
            "vertical_subsampling_factor_m: the value zero is forbidden (§6.3.7)",
            "vertical_subsampling_factor_n: the value zero is forbidden (§6.3.7)",
        ];
        for (factor, reject) in factors.iter_mut().zip(FACTOR_REJECTS) {
            *factor = br.read_u32(5).map_err(|_| Error::ShortHeader)? as u8;
            if *factor == 0 {
                return Err(Error::InvalidBitstream(reject));
            }
        }

        Ok(SpatialScalabilityParams {
            lower_layer_prediction_horizontal_size,
            lower_layer_prediction_vertical_size,
            horizontal_subsampling_factor_m: factors[0],
            horizontal_subsampling_factor_n: factors[1],
            vertical_subsampling_factor_m: factors[2],
            vertical_subsampling_factor_n: factors[3],
        })
    }

    /// The `if ( scalable_mode == "temporal scalability" )` block of
    /// §6.2.2.5.
    fn parse_temporal_params(br: &mut BitReader<'_>) -> Result<TemporalScalabilityParams> {
        let picture_mux_enable = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
        // §6.2.2.5: mux_to_progressive_sequence is present iff
        // picture_mux_enable.
        let mux_to_progressive_sequence = if picture_mux_enable {
            Some(br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1)
        } else {
            None
        };
        let picture_mux_order = br.read_u32(3).map_err(|_| Error::ShortHeader)? as u8;
        let picture_mux_factor = br.read_u32(3).map_err(|_| Error::ShortHeader)? as u8;
        // §6.3.7: "The value '000' is reserved." The field is only
        // used (for inverting the encoder's temporal demultiplex)
        // when picture_mux_enable is set — reject the reserved code
        // there; with picture_mux_enable clear the field is unused
        // and the raw value is preserved.
        if picture_mux_enable && picture_mux_factor == 0 {
            return Err(Error::InvalidBitstream(
                "picture_mux_factor: the value '000' is reserved (§6.3.7)",
            ));
        }
        Ok(TemporalScalabilityParams {
            picture_mux_enable,
            mux_to_progressive_sequence,
            picture_mux_order,
            picture_mux_factor,
        })
    }
}

/// Write a §6.2.2.5 `sequence_scalable_extension()` — the
/// `extension_start_code`, the `'0101'` identifier, `scalable_mode`,
/// `layer_id` and the mode-specific fields — byte-aligned with zero
/// stuffing (§5.2.3 `next_start_code()`).
pub fn write_sequence_scalable_extension(
    bw: &mut crate::core_shim::bits::BitWriter,
    ext: &SequenceScalableExtension,
) {
    bw.write_u32(EXTENSION_START_CODE, 32);
    bw.write_u32(SEQUENCE_SCALABLE_EXTENSION_ID, 4);
    bw.write_u32(u32::from(ext.scalable_mode.code()), 2);
    bw.write_u32(u32::from(ext.layer_id & 0xF), 4);
    match ext.scalable_mode {
        ScalableMode::DataPartitioning | ScalableMode::SnrScalability => {}
        ScalableMode::SpatialScalability(p) => {
            bw.write_u32(u32::from(p.lower_layer_prediction_horizontal_size), 14);
            bw.write_bit(true); // marker_bit
            bw.write_u32(u32::from(p.lower_layer_prediction_vertical_size), 14);
            bw.write_u32(u32::from(p.horizontal_subsampling_factor_m), 5);
            bw.write_u32(u32::from(p.horizontal_subsampling_factor_n), 5);
            bw.write_u32(u32::from(p.vertical_subsampling_factor_m), 5);
            bw.write_u32(u32::from(p.vertical_subsampling_factor_n), 5);
        }
        ScalableMode::TemporalScalability(p) => {
            bw.write_bit(p.picture_mux_enable);
            if p.picture_mux_enable {
                bw.write_bit(p.mux_to_progressive_sequence.unwrap_or(false));
            }
            bw.write_u32(u32::from(p.picture_mux_order), 3);
            bw.write_u32(u32::from(p.picture_mux_factor), 3);
        }
    }
    bw.align_to_byte_zero();
}


