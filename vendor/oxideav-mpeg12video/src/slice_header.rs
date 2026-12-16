//! Parser for the MPEG-1 / MPEG-2 video `slice()` header bits per
//! ISO/IEC 13818-2 (Recommendation ITU-T H.262) §6.2.4 with the field
//! semantics from §6.3.16.
//!
//! Round 5 limits its scope to the *header* of a slice — everything
//! the spec spells out *before* the macroblock loop:
//!
//! 1. The 32-bit `slice_start_code`. Per §6.3.16 the first 24 bits are
//!    the start-code prefix `00 00 01`; the trailing byte is the
//!    `slice_vertical_position` and shall be in the range
//!    `0x01..=0xAF` inclusive (Table 6-1).
//! 2. The optional 3-bit `slice_vertical_position_extension`, gated on
//!    a `sequence_header()` carrying `vertical_size > 2800`. The
//!    caller must pass that fact in (via [`SliceContext::vertical_size`])
//!    so the parser knows whether the bit is present.
//! 3. The optional 7-bit `priority_breakpoint`, gated on
//!    `sequence_scalable_extension()` being present *and*
//!    `scalable_mode == "data partitioning"` (§6.3.16). Round 5 does
//!    not yet parse `sequence_scalable_extension()`, so the caller
//!    must signal this through [`SliceContext::priority_breakpoint_present`].
//! 4. The mandatory 5-bit `quantiser_scale_code`, with the
//!    spec-defined forbidden-zero check (§6.3.16).
//! 5. The optional intra-slice prelude `intra_slice_flag` +
//!    `intra_slice` + `reserved_bits` + the `extra_information_slice`
//!    byte loop. The prelude is present iff `nextbits() == '1'`.
//!    `reserved_bits` is required to be zero (§6.3.16).
//! 6. The terminating `extra_bit_slice` bit (required to be `'0'`).
//!
//! The macroblock loop that follows is **out of scope for round 5**;
//! the parser stops as soon as the terminating `extra_bit_slice` is
//! consumed and returns a [`SliceHeader`] together with the byte
//! position at which the body begins (`body_bit_position` measured in
//! *bits* from the start of the slice, since the body is not
//! byte-aligned in MPEG-2 streams).
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::{Error, Result};

/// Lower bound of the valid range of `slice_vertical_position` per
/// Table 6-1: `0x01`. `0x00` is `picture_start_code`.
pub const SLICE_VERTICAL_POSITION_MIN: u8 = 0x01;

/// Upper bound of the valid range of `slice_vertical_position` per
/// Table 6-1: `0xAF`. `0xB0`+ are reserved or other start codes.
pub const SLICE_VERTICAL_POSITION_MAX: u8 = 0xAF;

/// Caller-supplied context that decides which optional fields appear
/// in the slice header. Both bits flow from layers *above* `slice()`
/// in the bitstream — the slice header itself does not signal them —
/// so the caller is required to forward them in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SliceContext {
    /// The full 14-bit `vertical_size` synthesised by
    /// [`crate::Mpeg2Sequence`] (§6.3.3 + §6.3.5). The 3-bit
    /// `slice_vertical_position_extension` is present iff this value
    /// is strictly greater than 2800 (§6.2.4).
    pub vertical_size: u32,
    /// `true` when a `sequence_scalable_extension()` is present *and*
    /// its `scalable_mode == "data partitioning"` (§6.2.4). Round 5
    /// does not parse the scalable extension, so the parser cannot
    /// derive this internally; the caller passes it in. Defaults to
    /// `false`, which matches every non-scalable MPEG-2 stream.
    pub priority_breakpoint_present: bool,
}

impl SliceContext {
    /// Convenience constructor for the dominant non-scalable case:
    /// vertical size ≤ 2800 and no data-partitioning scalable
    /// extension, i.e. neither `slice_vertical_position_extension`
    /// nor `priority_breakpoint` is in the bitstream.
    pub const fn non_scalable(vertical_size: u32) -> Self {
        Self {
            vertical_size,
            priority_breakpoint_present: false,
        }
    }
}

/// Parsed result of the `slice()` header bits — everything before the
/// macroblock loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceHeader {
    /// Byte taken from the low 8 bits of the `slice_start_code`. The
    /// spec guarantees `0x01..=0xAF` (Table 6-1, §6.3.16).
    pub slice_vertical_position: u8,
    /// Optional 3-bit extension surfaced only when
    /// `vertical_size > 2800` (§6.2.4 / §6.3.16). The composite
    /// `mb_row` is `((extension as u32) << 7) + svp - 1` per §6.3.16.
    pub slice_vertical_position_extension: Option<u8>,
    /// Optional 7-bit `priority_breakpoint`, present only when the
    /// surrounding sequence is data-partitioned (§6.3.16 / Table
    /// 7-30 — Table 7-30 itself is *not* decoded here; the raw value
    /// is surfaced for the higher layer).
    pub priority_breakpoint: Option<u8>,
    /// 5-bit `quantiser_scale_code` in `1..=31` (§6.3.16, zero
    /// forbidden).
    pub quantiser_scale_code: u8,
    /// `intra_slice_flag`, surfaced only when the conditional
    /// `nextbits() == '1'` prelude is present (§6.2.4). When the
    /// prelude is absent §6.3.16 says `intra_slice` "shall be
    /// assumed to have the value zero".
    pub intra_slice_flag: Option<bool>,
    /// `intra_slice`, surfaced only when the conditional prelude is
    /// present. See `intra_slice_flag` above for the absent-case
    /// semantics.
    pub intra_slice: Option<bool>,
    /// Bytes accumulated by the `while ( nextbits() == '1' )`
    /// `extra_information_slice` loop. Per §6.3.16 a conforming
    /// stream "shall not contain this syntax element"; we preserve
    /// the bytes anyway for round-trip fidelity. The loop only runs
    /// when the intra-slice prelude was present (`nextbits() == '1'`
    /// is checked inside that block in §6.2.4).
    pub extra_information_slice: Vec<u8>,
    /// Position (in *bits*, counted from the start of the slice
    /// buffer the parser was handed) at which the first
    /// `macroblock()` begins. The slice header is **not** byte-aligned
    /// in MPEG-2 streams, so a byte cursor would lose the partial-byte
    /// remainder. Round-5 callers can use this to seed a downstream
    /// macroblock-layer parser.
    pub body_bit_position: u64,
}

impl SliceHeader {
    /// Parse the `slice()` header from a slice that starts with the
    /// four bytes of `slice_start_code` (`00 00 01 XX` with
    /// `XX ∈ 0x01..=0xAF`).
    ///
    /// `ctx` carries the two pieces of state the header itself does
    /// not signal: `vertical_size` (for
    /// `slice_vertical_position_extension`) and
    /// `priority_breakpoint_present` (for the data-partitioning
    /// `priority_breakpoint`). See [`SliceContext`].
    pub fn parse(buf: &[u8], ctx: SliceContext) -> Result<Self> {
        let mut br = BitReader::new(buf);

        // §6.3.16: 32-bit slice_start_code with the prefix 0x000001
        // in the top three bytes and slice_vertical_position in the
        // low byte. We validate the prefix and the SVP range
        // separately so the error message points at the right field.
        let prefix = br.read_u32(24).map_err(|_| Error::ShortHeader)?;
        if prefix != 0x00_00_01 {
            return Err(Error::InvalidBitstream(
                "slice_start_code: expected 24-bit prefix 0x000001 (§6.3.16)",
            ));
        }
        let slice_vertical_position = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
        if !(SLICE_VERTICAL_POSITION_MIN..=SLICE_VERTICAL_POSITION_MAX)
            .contains(&slice_vertical_position)
        {
            return Err(Error::InvalidBitstream(
                "slice_vertical_position: outside 0x01..=0xAF (Table 6-1, §6.3.16)",
            ));
        }

        // §6.2.4: 3-bit slice_vertical_position_extension iff
        // vertical_size > 2800. When present, §6.3.16 constrains
        // slice_vertical_position to 1..=128 — checked here.
        let slice_vertical_position_extension = if ctx.vertical_size > 2800 {
            let ext = br.read_u32(3).map_err(|_| Error::ShortHeader)? as u8;
            if !(1..=128).contains(&slice_vertical_position) {
                return Err(Error::InvalidBitstream(
                    "slice_vertical_position: shall be in [1:128] when the extension is present (§6.3.16)",
                ));
            }
            Some(ext)
        } else {
            None
        };

        // §6.2.4: 7-bit priority_breakpoint iff sequence_scalable_extension()
        // is present with scalable_mode == "data partitioning". The
        // caller carries this fact in `ctx`.
        let priority_breakpoint = if ctx.priority_breakpoint_present {
            Some(br.read_u32(7).map_err(|_| Error::ShortHeader)? as u8)
        } else {
            None
        };

        // §6.3.16: 5-bit quantiser_scale_code in 1..=31 (zero
        // forbidden).
        let quantiser_scale_code = br.read_u32(5).map_err(|_| Error::ShortHeader)? as u8;
        if quantiser_scale_code == 0 {
            return Err(Error::InvalidBitstream(
                "quantiser_scale_code: forbidden value 0 (§6.3.16)",
            ));
        }

        // §6.2.4: `if ( nextbits() == '1' ) { intra_slice_flag,
        // intra_slice, reserved_bits, while ( nextbits() == '1' )
        // { extra_bit_slice; extra_information_slice } }`.
        let (intra_slice_flag, intra_slice, extra_information_slice) =
            if br.peek_u32(1).map_err(|_| Error::ShortHeader)? == 1 {
                // intra_slice_flag is the very '1' we just peeked at,
                // consumed here.
                let intra_slice_flag = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
                debug_assert!(
                    intra_slice_flag,
                    "intra_slice_flag must be 1 to reach this branch (§6.2.4)"
                );
                let intra_slice = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
                let reserved_bits = br.read_u32(7).map_err(|_| Error::ShortHeader)?;
                if reserved_bits != 0 {
                    return Err(Error::InvalidBitstream(
                        "reserved_bits: shall have the value zero (§6.3.16)",
                    ));
                }
                let mut bytes = Vec::new();
                loop {
                    let bit = br.read_u32(1).map_err(|_| Error::ShortHeader)?;
                    if bit == 0 {
                        // This zero bit *is* the terminating
                        // `extra_bit_slice == '0'` of §6.2.4. The
                        // outer while-loop and the trailing extra_bit_slice
                        // share the same bit string.
                        return Ok(Self {
                            slice_vertical_position,
                            slice_vertical_position_extension,
                            priority_breakpoint,
                            quantiser_scale_code,
                            intra_slice_flag: Some(intra_slice_flag),
                            intra_slice: Some(intra_slice),
                            extra_information_slice: bytes,
                            body_bit_position: br.bit_position(),
                        });
                    }
                    let extra = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
                    bytes.push(extra);
                }
            } else {
                (None, None, Vec::new())
            };

        // §6.2.4: terminating `extra_bit_slice` with value '0' when
        // the conditional prelude was absent. (When the prelude was
        // present we already returned above, because the same zero
        // bit doubles as the loop terminator and the extra_bit_slice.)
        let bit = br.read_u32(1).map_err(|_| Error::ShortHeader)?;
        if bit != 0 {
            return Err(Error::InvalidBitstream(
                "extra_bit_slice: expected terminating '0' (§6.3.16)",
            ));
        }

        Ok(Self {
            slice_vertical_position,
            slice_vertical_position_extension,
            priority_breakpoint,
            quantiser_scale_code,
            intra_slice_flag,
            intra_slice,
            extra_information_slice,
            body_bit_position: br.bit_position(),
        })
    }

    /// Compute `mb_row` per §6.3.16. The math is `mb_row =
    /// (extension << 7) + svp - 1` when the extension is present and
    /// `mb_row = svp - 1` otherwise.
    pub fn mb_row(&self) -> u32 {
        match self.slice_vertical_position_extension {
            Some(ext) => (u32::from(ext) << 7) + u32::from(self.slice_vertical_position) - 1,
            None => u32::from(self.slice_vertical_position) - 1,
        }
    }
}


