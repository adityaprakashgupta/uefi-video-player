//! Parser for `coded_block_pattern()` per ISO/IEC 13818-2
//! (Recommendation ITU-T H.262) §6.2.5.3, with the field semantics
//! from §6.3.17.4 and the Annex B Table B-9 variable-length codes.
//!
//! Round 8 advances the macroblock loop one syntax element past
//! round 7's `macroblock_type`. `coded_block_pattern()` is present in
//! the bitstream exactly when `macroblock_pattern` (derived from
//! `macroblock_type`, §6.3.17.1) is `1`. It tells the decoder which of
//! the macroblock's blocks carry coded transform coefficients.
//!
//! The syntax (§6.2.5.3) is:
//!
//! ```text
//! coded_block_pattern() {
//!     coded_block_pattern_420                    3-9 bits  vlclbf  (Table B-9)
//!     if (chroma_format == 4:2:2)
//!         coded_block_pattern_1                  2 bits    uimsbf
//!     if (chroma_format == 4:4:4)
//!         coded_block_pattern_2                  6 bits    uimsbf
//! }
//! ```
//!
//! `coded_block_pattern_420` is a VLC decoded against Table B-9 into a
//! 6-bit value `cbp` (0..=63). For 4:2:2 and 4:4:4 chroma the pattern
//! is extended by a fixed-length `coded_block_pattern_1` (2 bits) or
//! `coded_block_pattern_2` (6 bits) respectively.
//!
//! §6.3.17.4 derives the 12-entry `pattern_code[i]` array used by the
//! block loop:
//!
//! ```text
//! for (i = 0; i < 12; i++)
//!     pattern_code[i] = macroblock_intra ? 1 : 0;
//! if (macroblock_pattern) {
//!     for (i = 0; i < 6; i++)
//!         if (cbp & (1 << (5 - i))) pattern_code[i] = 1;
//!     if (chroma_format == 4:2:2)
//!         for (i = 6; i < 8; i++)
//!             if (coded_block_pattern_1 & (1 << (7 - i))) pattern_code[i] = 1;
//!     if (chroma_format == 4:4:4)
//!         for (i = 8; i < 12; i++)
//!             if (coded_block_pattern_2 & (1 << (11 - i))) pattern_code[i] = 1;
//! }
//! ```
//!
//! This module decodes the wire fields (`cbp`,
//! `coded_block_pattern_1`, `coded_block_pattern_2`) and exposes the
//! §6.3.17.4 derivation through [`CodedBlockPattern::pattern_code`].
//! The block loop itself (`block()`, the DCT coefficient VLCs, and the
//! IDCT) is out of scope for round 8.
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)) §6.2.5.3, §6.3.17.4, and
//! Annex B Table B-9.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// The Annex B Table B-9 codewords are kept in the spec's MSB-first
// visual grouping (e.g. `0b0010_111` for the 7-bit `cbp = 5` code) so
// an audit can read each constant straight against the printed table.
// clippy's `unusual_byte_groupings` lint would prefer uniform 4-bit
// groups, which would obscure that mapping.

use crate::core_shim::bits::BitReader;

use crate::sequence_extension::ChromaFormat;
use crate::{Error, Result};

/// The decoded `coded_block_pattern()` fields per §6.2.5.3.
///
/// `cbp` is the 6-bit value derived from `coded_block_pattern_420`
/// (Table B-9). The optional `coded_block_pattern_1` /
/// `coded_block_pattern_2` extensions are `Some` only for 4:2:2 /
/// 4:4:4 chroma respectively (and `None` otherwise).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodedBlockPattern {
    /// The 6-bit `cbp` (0..=63) decoded from `coded_block_pattern_420`
    /// via Table B-9.
    pub cbp: u8,
    /// `coded_block_pattern_1` (2-bit FLC), present only for 4:2:2.
    pub coded_block_pattern_1: Option<u8>,
    /// `coded_block_pattern_2` (6-bit FLC), present only for 4:4:4.
    pub coded_block_pattern_2: Option<u8>,
    /// Bit position (relative to the start of the buffer the
    /// [`BitReader`] was created from) right after the consumed
    /// `coded_block_pattern()`. Lets callers chain into the block loop
    /// without losing the partial-byte cursor.
    pub bit_position_after: u64,
}

/// One Table B-9 row: a right-justified MSB-first VLC code, its bit
/// length, and the resulting 6-bit `cbp`.
#[derive(Clone, Copy)]
struct Row {
    /// VLC code right-justified into a `u16` — e.g. `0010 111` becomes
    /// `0b0_0010_111` with `bits == 7`.
    code: u16,
    /// Length of `code` in bits (`3..=9` across Table B-9).
    bits: u8,
    /// The `cbp` value (0..=63) this codeword decodes to.
    cbp: u8,
}

/// Table B-9 — variable length codes for `coded_block_pattern`.
///
/// All 64 `cbp` values (0..=63) are listed, transcribed verbatim from
/// the spec's two-column layout (left column then right column). The
/// `cbp = 0` entry (`0000 0000 1`) carries the spec NOTE that it shall
/// not be used with 4:2:0 chrominance; the syntax still defines its
/// codeword, so the walker accepts it — higher-layer 4:2:0 conformance
/// checking is left to the caller.
const TABLE_B9: &[Row] = &[
    // Left column (top to bottom).
    Row {
        code: 0b111,
        bits: 3,
        cbp: 60,
    },
    Row {
        code: 0b1101,
        bits: 4,
        cbp: 4,
    },
    Row {
        code: 0b1100,
        bits: 4,
        cbp: 8,
    },
    Row {
        code: 0b1011,
        bits: 4,
        cbp: 16,
    },
    Row {
        code: 0b1010,
        bits: 4,
        cbp: 32,
    },
    Row {
        code: 0b1001_1,
        bits: 5,
        cbp: 12,
    },
    Row {
        code: 0b1001_0,
        bits: 5,
        cbp: 48,
    },
    Row {
        code: 0b1000_1,
        bits: 5,
        cbp: 20,
    },
    Row {
        code: 0b1000_0,
        bits: 5,
        cbp: 40,
    },
    Row {
        code: 0b0111_1,
        bits: 5,
        cbp: 28,
    },
    Row {
        code: 0b0111_0,
        bits: 5,
        cbp: 44,
    },
    Row {
        code: 0b0110_1,
        bits: 5,
        cbp: 52,
    },
    Row {
        code: 0b0110_0,
        bits: 5,
        cbp: 56,
    },
    Row {
        code: 0b0101_1,
        bits: 5,
        cbp: 1,
    },
    Row {
        code: 0b0101_0,
        bits: 5,
        cbp: 61,
    },
    Row {
        code: 0b0100_1,
        bits: 5,
        cbp: 2,
    },
    Row {
        code: 0b0100_0,
        bits: 5,
        cbp: 62,
    },
    Row {
        code: 0b0011_11,
        bits: 6,
        cbp: 24,
    },
    Row {
        code: 0b0011_10,
        bits: 6,
        cbp: 36,
    },
    Row {
        code: 0b0011_01,
        bits: 6,
        cbp: 3,
    },
    Row {
        code: 0b0011_00,
        bits: 6,
        cbp: 63,
    },
    Row {
        code: 0b0010_111,
        bits: 7,
        cbp: 5,
    },
    Row {
        code: 0b0010_110,
        bits: 7,
        cbp: 9,
    },
    Row {
        code: 0b0010_101,
        bits: 7,
        cbp: 17,
    },
    Row {
        code: 0b0010_100,
        bits: 7,
        cbp: 33,
    },
    Row {
        code: 0b0010_011,
        bits: 7,
        cbp: 6,
    },
    Row {
        code: 0b0010_010,
        bits: 7,
        cbp: 10,
    },
    Row {
        code: 0b0010_001,
        bits: 7,
        cbp: 18,
    },
    Row {
        code: 0b0010_000,
        bits: 7,
        cbp: 34,
    },
    Row {
        code: 0b0001_1111,
        bits: 8,
        cbp: 7,
    },
    Row {
        code: 0b0001_1110,
        bits: 8,
        cbp: 11,
    },
    Row {
        code: 0b0001_1101,
        bits: 8,
        cbp: 19,
    },
    // Right column (top to bottom).
    Row {
        code: 0b0001_1100,
        bits: 8,
        cbp: 35,
    },
    Row {
        code: 0b0001_1011,
        bits: 8,
        cbp: 13,
    },
    Row {
        code: 0b0001_1010,
        bits: 8,
        cbp: 49,
    },
    Row {
        code: 0b0001_1001,
        bits: 8,
        cbp: 21,
    },
    Row {
        code: 0b0001_1000,
        bits: 8,
        cbp: 41,
    },
    Row {
        code: 0b0001_0111,
        bits: 8,
        cbp: 14,
    },
    Row {
        code: 0b0001_0110,
        bits: 8,
        cbp: 50,
    },
    Row {
        code: 0b0001_0101,
        bits: 8,
        cbp: 22,
    },
    Row {
        code: 0b0001_0100,
        bits: 8,
        cbp: 42,
    },
    Row {
        code: 0b0001_0011,
        bits: 8,
        cbp: 15,
    },
    Row {
        code: 0b0001_0010,
        bits: 8,
        cbp: 51,
    },
    Row {
        code: 0b0001_0001,
        bits: 8,
        cbp: 23,
    },
    Row {
        code: 0b0001_0000,
        bits: 8,
        cbp: 43,
    },
    Row {
        code: 0b0000_1111,
        bits: 8,
        cbp: 25,
    },
    Row {
        code: 0b0000_1110,
        bits: 8,
        cbp: 37,
    },
    Row {
        code: 0b0000_1101,
        bits: 8,
        cbp: 26,
    },
    Row {
        code: 0b0000_1100,
        bits: 8,
        cbp: 38,
    },
    Row {
        code: 0b0000_1011,
        bits: 8,
        cbp: 29,
    },
    Row {
        code: 0b0000_1010,
        bits: 8,
        cbp: 45,
    },
    Row {
        code: 0b0000_1001,
        bits: 8,
        cbp: 53,
    },
    Row {
        code: 0b0000_1000,
        bits: 8,
        cbp: 57,
    },
    Row {
        code: 0b0000_0111,
        bits: 8,
        cbp: 30,
    },
    Row {
        code: 0b0000_0110,
        bits: 8,
        cbp: 46,
    },
    Row {
        code: 0b0000_0101,
        bits: 8,
        cbp: 54,
    },
    Row {
        code: 0b0000_0100,
        bits: 8,
        cbp: 58,
    },
    Row {
        code: 0b0000_0011_1,
        bits: 9,
        cbp: 31,
    },
    Row {
        code: 0b0000_0011_0,
        bits: 9,
        cbp: 47,
    },
    Row {
        code: 0b0000_0010_1,
        bits: 9,
        cbp: 55,
    },
    Row {
        code: 0b0000_0010_0,
        bits: 9,
        cbp: 59,
    },
    Row {
        code: 0b0000_0001_1,
        bits: 9,
        cbp: 27,
    },
    Row {
        code: 0b0000_0001_0,
        bits: 9,
        cbp: 39,
    },
    Row {
        code: 0b0000_0000_1,
        bits: 9,
        cbp: 0,
    },
];

/// Walk Table B-9 longest-first so a shorter codeword can never be
/// matched on the leading bits of a longer one.
fn match_cbp(br: &mut BitReader<'_>) -> Result<Row> {
    // Distinct code widths across Table B-9, descending. Walking
    // longest-first guarantees an exact full-width equality match.
    for &width in &[9u8, 8, 7, 6, 5, 4, 3] {
        if br.bits_remaining() < u64::from(width) {
            continue;
        }
        let peeked = br
            .peek_u32(u32::from(width))
            .map_err(|_| Error::ShortHeader)? as u16;
        for &row in TABLE_B9.iter().filter(|r| r.bits == width) {
            if row.code == peeked {
                br.consume(u32::from(width))
                    .map_err(|_| Error::ShortHeader)?;
                return Ok(row);
            }
        }
    }
    Err(Error::InvalidBitstream(
        "coded_block_pattern: no Table B-9 codeword matches the bit prefix (§6.2.5.3)",
    ))
}

/// Emit the §6.2.5.3 `coded_block_pattern_420` Table B-9 VLC for the
/// 6-bit `cbp` value (bit `5 - i` set means block `i` is coded). The
/// 4:2:2 / 4:4:4 extension fields are the caller's responsibility.
///
/// # Panics
/// Panics if `cbp` has no Table B-9 codeword (only `cbp == 0` is
/// unlisted — a macroblock with no coded blocks is signalled via
/// `macroblock_pattern == 0`, not an all-zero cbp).
pub fn encode_cbp420(bw: &mut crate::core_shim::bits::BitWriter, cbp: u8) {
    let row = TABLE_B9
        .iter()
        .find(|r| r.cbp == cbp)
        .expect("cbp must have a Table B-9 codeword (cbp != 0)");
    bw.write_u32(u32::from(row.code), u32::from(row.bits));
}

/// Emit a whole §6.2.5.3 `coded_block_pattern()` for a **non-intra**
/// macroblock with `macroblock_pattern == 1`: the Table B-9
/// `coded_block_pattern_420` VLC for blocks `0..=5`, then the 4:2:2
/// two-bit `coded_block_pattern_1` (blocks 6..=7, mask bit `7 - i`) or
/// the 4:4:4 six-bit `coded_block_pattern_2` per §6.3.17.4.
///
/// `coded[i]` says whether block `i` (Figures 6-10/6-11/6-12 numbering)
/// carries coded coefficients; its length must equal the chroma
/// format's block count (6 / 8 / 12).
///
/// Errors:
/// * an all-clear `coded` — a macroblock with no coded block is
///   signalled through `macroblock_pattern == 0`, never through an
///   empty pattern (and the `cbp == 0` codeword carries the Table B-9
///   NOTE "shall not be used with 4:2:0 chrominance structure");
/// * a 4:4:4 pattern with block 6 or 7 set: the printed §6.3.17.4
///   derivation drives only `pattern_code[8..12]` from
///   `coded_block_pattern_2` (mask bits `11 - i`, i.e. bits 3..0),
///   leaving non-intra blocks 6 and 7 with no wire representation, so
///   the encoder refuses to emit a pattern it cannot signal (callers
///   drop those residuals or code the macroblock intra).
pub fn encode_coded_block_pattern(
    bw: &mut crate::core_shim::bits::BitWriter,
    coded: &[bool],
    chroma_format: ChromaFormat,
) -> crate::Result<()> {
    let nblocks = crate::mpeg2_macroblock_blocks::block_count(chroma_format);
    debug_assert_eq!(coded.len(), nblocks, "coded[] must cover every block");
    if coded.iter().all(|&b| !b) {
        return Err(Error::InvalidBitstream(
            "coded_block_pattern: empty pattern — signal macroblock_pattern = 0 instead (§6.3.17.4)",
        ));
    }
    let mut cbp = 0u8;
    for (i, &c) in coded.iter().enumerate().take(6) {
        if c {
            cbp |= 1 << (5 - i);
        }
    }
    match chroma_format {
        ChromaFormat::Yuv420 => {
            if cbp == 0 {
                return Err(Error::InvalidBitstream(
                    "coded_block_pattern: cbp 0 shall not be used with 4:2:0 (Table B-9 NOTE)",
                ));
            }
            encode_cbp420(bw, cbp);
        }
        ChromaFormat::Yuv422 => {
            // §6.3.17.4: pattern_code[i] for i in 6..8 reads
            // coded_block_pattern_1 bit (7 - i) — block 6 → bit 1,
            // block 7 → bit 0.
            let cbp1 = (u32::from(coded[6]) << 1) | u32::from(coded[7]);
            encode_cbp420(bw, cbp);
            bw.write_u32(cbp1, 2);
        }
        ChromaFormat::Yuv444 => {
            if coded[6] || coded[7] {
                return Err(Error::InvalidBitstream(
                    "coded_block_pattern: 4:4:4 blocks 6/7 have no non-intra wire representation (§6.3.17.4)",
                ));
            }
            // §6.3.17.4: pattern_code[i] for i in 8..12 reads
            // coded_block_pattern_2 bit (11 - i) — bits 3..0; bits 5
            // and 4 of the six-bit field select nothing and stay 0.
            let mut cbp2 = 0u32;
            for (i, &c) in coded.iter().enumerate().take(12).skip(8) {
                if c {
                    cbp2 |= 1 << (11 - i);
                }
            }
            encode_cbp420(bw, cbp);
            bw.write_u32(cbp2, 6);
        }
    }
    Ok(())
}

impl CodedBlockPattern {
    /// Parse one `coded_block_pattern()` starting at the current
    /// position of `br`. `chroma_format` (from
    /// `sequence_extension()`) selects whether the 4:2:2 / 4:4:4
    /// fixed-length extensions follow the `coded_block_pattern_420`
    /// VLC. Consumes from `br` on success.
    ///
    /// Errors:
    /// * [`Error::InvalidBitstream`] if no Table B-9 codeword matches
    ///   the upcoming bits.
    /// * [`Error::ShortHeader`] if the bitstream ends before the VLC
    ///   (or a required FLC extension) could be read.
    pub fn parse(br: &mut BitReader<'_>, chroma_format: ChromaFormat) -> Result<Self> {
        let row = match_cbp(br)?;

        let coded_block_pattern_1 = if chroma_format == ChromaFormat::Yuv422 {
            Some(br.read_u32(2).map_err(|_| Error::ShortHeader)? as u8)
        } else {
            None
        };
        let coded_block_pattern_2 = if chroma_format == ChromaFormat::Yuv444 {
            Some(br.read_u32(6).map_err(|_| Error::ShortHeader)? as u8)
        } else {
            None
        };

        Ok(Self {
            cbp: row.cbp,
            coded_block_pattern_1,
            coded_block_pattern_2,
            bit_position_after: br.bit_position(),
        })
    }

    /// Derive the 12-entry `pattern_code[i]` array per §6.3.17.4.
    ///
    /// `macroblock_intra` and `macroblock_pattern` come from the
    /// macroblock's `macroblock_type` ([`crate::MacroblockType`]).
    ///
    /// * For an intra macroblock every entry starts at `1`.
    /// * When `macroblock_pattern` is set, the low six entries are
    ///   driven by `cbp` (bit `5 - i`), and — for 4:2:2 / 4:4:4
    ///   chroma — entries 6..8 / 8..12 are driven by
    ///   `coded_block_pattern_1` / `coded_block_pattern_2`.
    ///
    /// `pattern_code[i] == true` means block `i` carries coded
    /// coefficients.
    pub fn pattern_code(&self, macroblock_intra: bool, macroblock_pattern: bool) -> [bool; 12] {
        let mut pattern_code = [macroblock_intra; 12];

        if macroblock_pattern {
            for (i, slot) in pattern_code.iter_mut().enumerate().take(6) {
                if self.cbp & (1 << (5 - i)) != 0 {
                    *slot = true;
                }
            }
            if let Some(cbp1) = self.coded_block_pattern_1 {
                // i in 6..8 → mask bit (7 - i): bit 1 then bit 0.
                for (i, slot) in pattern_code.iter_mut().enumerate().take(8).skip(6) {
                    if cbp1 & (1 << (7 - i)) != 0 {
                        *slot = true;
                    }
                }
            }
            if let Some(cbp2) = self.coded_block_pattern_2 {
                // i in 8..12 → mask bit (11 - i): bits 3,2,1,0.
                for (i, slot) in pattern_code.iter_mut().enumerate().take(12).skip(8) {
                    if cbp2 & (1 << (11 - i)) != 0 {
                        *slot = true;
                    }
                }
            }
        }

        pattern_code
    }
}


