//! MPEG-1 intra-block DC prelude per **ISO/IEC 11172-2:1993
//! §2.4.2.8 / §2.4.3.7** — the `dct_dc_size_luminance` /
//! `dct_dc_size_chrominance` VLC walkers (**Annex B Tables B.5a /
//! B.5b**), the `dct_dc_differential` → `dct_zz[0]` reconstruction
//! formula, and the §2.4.4.1 8x8 `scan[m][n]` zig-zag ordering used
//! by every block-layer iterator.
//!
//! This module is the *prelude* to the residual block layer: the
//! pieces below feed into the wider `dct_coeff_first` /
//! `dct_coeff_next` (Tables B.5c..B.5f) decoder still ahead. They
//! are bounded and useful on their own — every MPEG-1 intra block
//! starts with one of these DC fields, and the `SCAN` matrix is
//! shared with every non-intra block as well.
//!
//! All spec citations refer to **ISO/IEC 11172-2:1993** (MPEG-1
//! Video). The companion MPEG-2 sibling fields (`dct_dc_size_*` /
//! the 13818-2 §6.3.17.5 zig-zag arrays) use different tables and
//! are intentionally not covered here — this module is MPEG-1 only.
//!
//! ## Layout of `SCAN`
//!
//! The spec prints `scan[m][n]` (page 32) with `m` the *vertical*
//! index and `n` the *horizontal* index — i.e. `scan[0][0] = 0`,
//! `scan[0][7] = 28`, `scan[7][7] = 63`. We store it row-major as
//! `[[u8; 8]; 8]` with the same `[row][col]` indexing.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// The VLC constants in Tables B.5a / B.5b are short (1..=9 bits)
// and printed in the spec as run-together bit strings rather than
// nibble-aligned groups; the bit groupings here mirror the spec
// printout for ease of audit.

use crate::core_shim::bits::BitReader;

use crate::{Error, Result};

// =============================================================
// §2.4.4.1 zig-zag scan order
// =============================================================

/// `scan[m][n]` per ISO/IEC 11172-2:1993 §2.4.4.1 page 32.
///
/// Stored row-major: `SCAN[m][n]` is the spec's `scan[m][n]` with
/// `m` the vertical index and `n` the horizontal index.
///
/// The matrix maps a zig-zag-ordered position `(m, n)` of the
/// 8x8 block to its position in the raster-ordered `dct_recon`
/// matrix. The §2.4.4.1 dequantiser uses it as `i = SCAN[m][n]`
/// to fetch the matching `dct_zz[i]`.
pub const SCAN: [[u8; 8]; 8] = [
    [0, 1, 5, 6, 14, 15, 27, 28],
    [2, 4, 7, 13, 16, 26, 29, 42],
    [3, 8, 12, 17, 25, 30, 41, 43],
    [9, 11, 18, 24, 31, 40, 44, 53],
    [10, 19, 23, 32, 39, 45, 52, 54],
    [20, 22, 33, 38, 46, 51, 55, 60],
    [21, 34, 37, 47, 50, 56, 59, 61],
    [35, 36, 48, 49, 57, 58, 62, 63],
];

/// Inverse of [`SCAN`]: maps a zig-zag *index* `i` in `0..=63` to
/// the `(m, n)` cell in the raster matrix it loads.
///
/// Derived from [`SCAN`] at compile time. Useful for encoders /
/// trace tools that want to write a coefficient list out in
/// zig-zag order. Indexed as `INVERSE_SCAN[i] = (row, col)`.
pub const INVERSE_SCAN: [(u8, u8); 64] = build_inverse_scan();

const fn build_inverse_scan() -> [(u8, u8); 64] {
    let mut out = [(0u8, 0u8); 64];
    let mut m = 0usize;
    while m < 8 {
        let mut n = 0usize;
        while n < 8 {
            let i = SCAN[m][n] as usize;
            out[i] = (m as u8, n as u8);
            n += 1;
        }
        m += 1;
    }
    out
}

// =============================================================
// §2.4.2.8 / §2.4.3.7 — dct_dc_size VLC walkers (Tables B.5a / B.5b)
// =============================================================

/// Which intra-block kind the DC field belongs to.
///
/// MPEG-1 §2.4.2.8 has separate VLC tables for luminance
/// (Y) blocks (`dct_dc_size_luminance`, Table B.5a) and
/// chrominance (Cb, Cr) blocks (`dct_dc_size_chrominance`,
/// Table B.5b).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcComponent {
    /// Luminance (Y) block — decode against Table B.5a.
    Luminance,
    /// Chrominance (Cb or Cr) block — decode against Table B.5b.
    Chrominance,
}

/// One entry of a `dct_dc_size_*` VLC table. The code is stored
/// right-justified in a `u16` and the spec mapping is *code →
/// `dc_size`* (the number of trailing differential bits).
#[derive(Debug, Clone, Copy)]
struct DcSizeEntry {
    /// MSB-first bit-string, right-justified into a `u16`.
    code: u16,
    /// Code length in bits.
    bits: u8,
    /// Decoded `dct_dc_size_*` value, `0..=8` for luminance and
    /// `0..=8` for chrominance per Tables B.5a / B.5b.
    size: u8,
}

/// **Table B.5a** — `dct_dc_size_luminance` VLC (page 44 of the
/// spec). Sizes `0..=8` cover 0..=11-bit DC differentials.
const TABLE_B5A: &[DcSizeEntry] = &[
    DcSizeEntry {
        code: 0b100,
        bits: 3,
        size: 0,
    },
    DcSizeEntry {
        code: 0b00,
        bits: 2,
        size: 1,
    },
    DcSizeEntry {
        code: 0b01,
        bits: 2,
        size: 2,
    },
    DcSizeEntry {
        code: 0b101,
        bits: 3,
        size: 3,
    },
    DcSizeEntry {
        code: 0b110,
        bits: 3,
        size: 4,
    },
    DcSizeEntry {
        code: 0b1110,
        bits: 4,
        size: 5,
    },
    DcSizeEntry {
        code: 0b1_1110,
        bits: 5,
        size: 6,
    },
    DcSizeEntry {
        code: 0b11_1110,
        bits: 6,
        size: 7,
    },
    DcSizeEntry {
        code: 0b111_1110,
        bits: 7,
        size: 8,
    },
];

/// **Table B.5b** — `dct_dc_size_chrominance` VLC (page 44 of the
/// spec). Sizes `0..=8` cover 0..=11-bit DC differentials. The
/// chrominance table is uniformly one bit longer than the
/// luminance table for the same size (the leading `'1'` prefix is
/// shifted right by one).
const TABLE_B5B: &[DcSizeEntry] = &[
    DcSizeEntry {
        code: 0b00,
        bits: 2,
        size: 0,
    },
    DcSizeEntry {
        code: 0b01,
        bits: 2,
        size: 1,
    },
    DcSizeEntry {
        code: 0b10,
        bits: 2,
        size: 2,
    },
    DcSizeEntry {
        code: 0b110,
        bits: 3,
        size: 3,
    },
    DcSizeEntry {
        code: 0b1110,
        bits: 4,
        size: 4,
    },
    DcSizeEntry {
        code: 0b1_1110,
        bits: 5,
        size: 5,
    },
    DcSizeEntry {
        code: 0b11_1110,
        bits: 6,
        size: 6,
    },
    DcSizeEntry {
        code: 0b111_1110,
        bits: 7,
        size: 7,
    },
    DcSizeEntry {
        code: 0b1111_1110,
        bits: 8,
        size: 8,
    },
];

/// Upper bound on `dct_dc_size_*` per Tables B.5a / B.5b
/// (`0..=8`). The matching `dct_dc_differential` is `dc_size` bits
/// wide.
pub const MAX_DC_SIZE: u8 = 8;

/// Walk Tables B.5a / B.5b for the next `dct_dc_size_*` codeword
/// starting at `br`. Consumes the matched bits on success.
///
/// Both tables are prefix-free; the walker tries widths from
/// longest to shortest to keep the equality check unambiguous on
/// shorter prefixes of longer codewords.
fn read_dc_size(br: &mut BitReader<'_>, component: DcComponent) -> Result<u8> {
    let (table, widths): (&[DcSizeEntry], &[u8]) = match component {
        DcComponent::Luminance => (TABLE_B5A, &[7u8, 6, 5, 4, 3, 2]),
        DcComponent::Chrominance => (TABLE_B5B, &[8u8, 7, 6, 5, 4, 3, 2]),
    };
    for &width in widths {
        if br.bits_remaining() < u64::from(width) {
            continue;
        }
        let peeked = br
            .peek_u32(u32::from(width))
            .map_err(|_| Error::ShortHeader)? as u16;
        for &entry in table.iter().filter(|e| e.bits == width) {
            if entry.code == peeked {
                br.consume(u32::from(width))
                    .map_err(|_| Error::ShortHeader)?;
                return Ok(entry.size);
            }
        }
    }
    Err(Error::InvalidBitstream(
        "dct_dc_size: no Table B.5a / B.5b codeword matches the bit prefix (§2.4.2.8)",
    ))
}

// =============================================================
// §2.4.3.7 — dct_dc_differential → dct_zz[0] reconstruction
// =============================================================

/// Reconstruct `dct_zz[0]` from a `dct_dc_size_*` value and the
/// following `dct_dc_differential` bits per **ISO/IEC 11172-2:1993
/// §2.4.3.7** (page 30).
///
/// Per the spec, if `dc_size == 0` the differential is *not* in
/// the bitstream and `dct_zz[0]` is `0`. Otherwise the
/// `dc_size`-bit unsigned integer is read MSB-first and converted
/// into a signed value:
///
/// ```text
/// if (dct_dc_differential & (1 << (dc_size - 1)))
///     dct_zz[0] =  dct_dc_differential ;
/// else
///     dct_zz[0] = ((-1) << dc_size) | (dct_dc_differential + 1) ;
/// ```
///
/// (The same formula is used for luminance and chrominance — only
/// the size-determining VLC differs.)
///
/// The signed result range is `[-(2^dc_size - 1), 2^dc_size - 1]`
/// — for `dc_size == 8` that is `[-255, 255]`.
fn reconstruct_dc_differential(dc_size: u8, dct_dc_differential: u32) -> i32 {
    if dc_size == 0 {
        return 0;
    }
    // dct_dc_differential is constrained to `dc_size` bits — the
    // caller (read_dc_differential) reads exactly that many bits
    // and the high bits are zero. The branch tests the MSB.
    let msb = 1u32 << (dc_size - 1);
    if dct_dc_differential & msb != 0 {
        // Positive branch: the value is already the magnitude.
        dct_dc_differential as i32
    } else {
        // Negative branch: spec rewrites as
        // `((-1) << dc_size) | (dct_dc_differential + 1)` which is
        // the two's-complement extension of the sign bit down to
        // `dc_size` bits, plus one. We compute it in i64 to avoid
        // any overflow concerns on the `+ 1` then cast.
        let extension: i64 = -(1i64 << dc_size);
        let value: i64 = extension | i64::from(dct_dc_differential + 1);
        value as i32
    }
}

/// Read the `dct_dc_differential` field (`dc_size` bits, MSB-first
/// unsigned) and reconstruct `dct_zz[0]` per §2.4.3.7.
fn read_dc_differential(br: &mut BitReader<'_>, dc_size: u8) -> Result<i32> {
    if dc_size == 0 {
        return Ok(0);
    }
    // dc_size is bounded by MAX_DC_SIZE = 8 in practice, so a
    // `u32` read is always wide enough. The guard is defensive.
    debug_assert!(dc_size <= MAX_DC_SIZE);
    let raw = br
        .peek_u32(u32::from(dc_size))
        .map_err(|_| Error::ShortHeader)?;
    br.consume(u32::from(dc_size))
        .map_err(|_| Error::ShortHeader)?;
    Ok(reconstruct_dc_differential(dc_size, raw))
}

// =============================================================
// Encoder side — §2.4.2.8 / §2.4.3.7 emission
// =============================================================

/// The minimal `dct_dc_size_*` for a signed `dct_zz[0]` differential:
/// `0` for zero, else the smallest `size` with
/// `|value| <= 2^size - 1` (§2.4.3.7 value ranges).
fn dc_size_for_value(dct_zz_0: i32) -> u8 {
    if dct_zz_0 == 0 {
        return 0;
    }
    let mag = dct_zz_0.unsigned_abs();
    let mut size = 1u8;
    while (1u32 << size) - 1 < mag {
        size += 1;
        debug_assert!(
            size <= MAX_DC_SIZE,
            "dct_zz[0] {dct_zz_0} exceeds the Table B.5a/B.5b size range"
        );
    }
    size
}

/// Emit a §2.4.2.8 intra-block DC prelude: the `dct_dc_size_*` VLC
/// (Table B.5a / B.5b by `component`) followed by the `dc_size`-bit
/// `dct_dc_differential` that reconstructs `dct_zz_0` exactly.
///
/// `dct_zz_0` is the signed DC differential the §2.4.4.1 predictor
/// chain requires (`(dct_recon[0][0] - dct_dc_<comp>_past) / 8`), in
/// the Table B.5a/B.5b range `[-255, +255]`. The function is the exact
/// inverse of the §2.4.3.7 reconstruction read back by
/// [`DcCoefficient::parse`]: positive values are transmitted verbatim;
/// a negative value `v` is transmitted as `v + 2^size - 1` (inverting
/// `dct_zz[0] = ((-1) << size) | (differential + 1)`).
///
/// # Panics (debug)
/// Debug-asserts `|dct_zz_0| <= 255`.
pub fn encode_dc_coefficient(
    bw: &mut crate::core_shim::bits::BitWriter,
    component: DcComponent,
    dct_zz_0: i32,
) {
    let size = dc_size_for_value(dct_zz_0);
    let table = match component {
        DcComponent::Luminance => TABLE_B5A,
        DcComponent::Chrominance => TABLE_B5B,
    };
    let entry = table
        .iter()
        .find(|e| e.size == size)
        .expect("size <= MAX_DC_SIZE has a table row");
    bw.write_u32(u32::from(entry.code), u32::from(entry.bits));
    if size == 0 {
        return;
    }
    let differential = if dct_zz_0 > 0 {
        dct_zz_0
    } else {
        dct_zz_0 + (1i32 << size) - 1
    };
    bw.write_u32(differential as u32, u32::from(size));
}

// =============================================================
// Public entry point
// =============================================================

/// One parsed `(dct_dc_size_*, dct_dc_differential)` pair, the
/// per-component intra-block prelude per §2.4.2.8 + §2.4.3.7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DcCoefficient {
    /// Which DC VLC table was used (Y vs Cb / Cr).
    pub component: DcComponent,
    /// `dct_dc_size_*` value in `0..=8`.
    pub dc_size: u8,
    /// Raw `dct_dc_differential` bits (`dc_size` bits wide,
    /// MSB-first). `0` when `dc_size == 0` (the field is absent).
    pub dct_dc_differential: u32,
    /// Reconstructed `dct_zz[0]` per §2.4.3.7. Range
    /// `[-(2^dc_size - 1), 2^dc_size - 1]`.
    pub dct_zz_0: i32,
    /// Bit position (relative to the start of the buffer the
    /// reader was handed) right after the last consumed bit of
    /// this DC field.
    pub bit_position_after: u64,
}

impl DcCoefficient {
    /// Parse the intra-block DC prelude (VLC + differential) for
    /// the given `component`. Returns the typed record on success.
    pub fn parse(br: &mut BitReader<'_>, component: DcComponent) -> Result<Self> {
        let dc_size = read_dc_size(br, component)?;
        // Capture the raw differential before reconstruction so
        // the caller can inspect / re-emit it bit-exactly.
        let raw = if dc_size == 0 {
            0u32
        } else {
            br.peek_u32(u32::from(dc_size))
                .map_err(|_| Error::ShortHeader)?
        };
        let dct_zz_0 = read_dc_differential(br, dc_size)?;
        Ok(Self {
            component,
            dc_size,
            dct_dc_differential: raw,
            dct_zz_0,
            bit_position_after: br.bit_position(),
        })
    }
}




