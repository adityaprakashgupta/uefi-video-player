//! Parser for the macroblock-layer `quantizer_scale` per ISO/IEC
//! 11172-2:1993 (MPEG-1 Video) §2.4.2.7 (syntax) with the field
//! semantics from §2.4.3.6.
//!
//! Round 9 fills the macroblock-layer gap that sits between round 7's
//! [`crate::MacroblockType`] and the motion-vector / coded-block-pattern
//! fields. Within `macroblock()` the spec reads, immediately after
//! `macroblock_type`:
//!
//! ```text
//! macroblock_type                                     1-6   vlclbf
//! if ( macroblock_quant )
//!     quantizer_scale                                 5     uimsbf
//! ```
//!
//! `macroblock_quant` is one of the boolean flags derived from
//! `macroblock_type` (Tables B.2a..B.2d, §2.4.3.6). When it is set a
//! fresh 5-bit `quantizer_scale` overrides the value the decoder has
//! been carrying since the slice layer; when it is clear the field is
//! absent and the previously established scale persists.
//!
//! Per §2.4.3.6 `quantizer_scale` is *"an unsigned integer in the range
//! 1 to 31 used to scale the reconstruction level of the retrieved DCT
//! coefficient levels. The value zero is forbidden. The decoder shall
//! use this value until another `quantizer_scale` is encountered either
//! at the slice layer or the macroblock layer."*
//!
//! This module decodes the wire field only; threading the live
//! quantiser value through the decode state (the slice-layer
//! `quantizer_scale` of §2.4.2.6 vs. the macroblock-layer override of
//! §2.4.2.7) and the dequantisation arithmetic itself are out of scope
//! for round 9. The field is returned together with the post-field bit
//! position so callers can chain into the motion-vector fields without
//! losing the partial-byte cursor.
//!
//! Spec citations refer to ISO/IEC 11172-2:1993 (MPEG-1 Video)
//! §2.4.2.7 and §2.4.3.6.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::macroblock_type::MacroblockType;
use crate::{Error, Result};

/// The smallest legal `quantizer_scale`. `0` is forbidden (§2.4.3.6).
pub const QUANTIZER_SCALE_MIN: u8 = 1;

/// The largest legal `quantizer_scale`. The field is 5 bits, so the
/// maximum representable value `31` is also the spec maximum (§2.4.3.6).
pub const QUANTIZER_SCALE_MAX: u8 = 31;

/// The macroblock-layer `quantizer_scale` decision and (when present)
/// the decoded value.
///
/// `quantizer_scale` is `Some(v)` with `v ∈ 1..=31` exactly when
/// `macroblock_quant` was set; otherwise it is `None` and the decoder
/// keeps using the value established by an earlier slice- or
/// macroblock-layer `quantizer_scale` (§2.4.3.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizerScale {
    /// The decoded 5-bit `quantizer_scale` in `1..=31` when
    /// `macroblock_quant` was set; `None` when the field was absent.
    pub quantizer_scale: Option<u8>,
    /// Bit position (relative to the start of the buffer the
    /// [`BitReader`] was created from) right after the field. When the
    /// field was absent this equals the reader's position on entry —
    /// no bits are consumed.
    pub bit_position_after: u64,
}

impl QuantizerScale {
    /// Parse the macroblock-layer `quantizer_scale` field conditional on
    /// `macroblock_quant`.
    ///
    /// When `macroblock_quant` is `false` no bits are read and
    /// [`QuantizerScale::quantizer_scale`] is `None`. When it is `true`
    /// the next 5 bits are read as an unsigned integer; the forbidden
    /// value `0` is rejected (§2.4.3.6).
    ///
    /// Errors:
    /// * [`Error::InvalidBitstream`] if `macroblock_quant` was set but
    ///   the decoded `quantizer_scale` is the forbidden value `0`.
    /// * [`Error::ShortHeader`] if `macroblock_quant` was set but the
    ///   bitstream ends before the 5-bit field could be read.
    pub fn parse(br: &mut BitReader<'_>, macroblock_quant: bool) -> Result<Self> {
        if !macroblock_quant {
            return Ok(Self {
                quantizer_scale: None,
                bit_position_after: br.bit_position(),
            });
        }

        let value = br.read_u32(5).map_err(|_| Error::ShortHeader)? as u8;
        if value == 0 {
            return Err(Error::InvalidBitstream(
                "quantizer_scale: forbidden value 0 (§2.4.3.6)",
            ));
        }
        debug_assert!(
            (QUANTIZER_SCALE_MIN..=QUANTIZER_SCALE_MAX).contains(&value),
            "a non-zero 5-bit field is always within 1..=31"
        );

        Ok(Self {
            quantizer_scale: Some(value),
            bit_position_after: br.bit_position(),
        })
    }

    /// Parse the field using the `macroblock_quant` flag carried by a
    /// previously decoded [`MacroblockType`]. Convenience wrapper that
    /// pairs the two macroblock-layer fields the spec reads back to
    /// back (§2.4.2.7).
    pub fn parse_after_type(br: &mut BitReader<'_>, mb_type: &MacroblockType) -> Result<Self> {
        Self::parse(br, mb_type.macroblock_quant)
    }
}


