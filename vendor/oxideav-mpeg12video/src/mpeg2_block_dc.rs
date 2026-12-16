//! MPEG-2 intra-block DC prelude per **ISO/IEC 13818-2 (ITU-T H.262)
//! §7.2.1** — the `dct_dc_size_luminance` / `dct_dc_size_chrominance`
//! VLC walkers (**Annex B Tables B-12 / B-13**), the
//! `dc_dct_differential` → `dct_diff` reconstruction formula, and
//! the three-component DC predictor state (`dc_dct_pred[cc]`) with
//! the §7.2.1 reset semantics derived from `intra_dc_precision`
//! (Table 7-2).
//!
//! This module is the MPEG-2 sibling of the MPEG-1 `block_dc`
//! module (the MPEG-1 form lives in `block_dc::DcCoefficient` and
//! reads Tables B.5a / B.5b). The two stream types diverge in three
//! places:
//!
//! 1. **VLC range.** MPEG-1 (Tables B.5a / B.5b) caps `dct_dc_size`
//!    at 8 (matching the 8-bit-per-sample pixel range). MPEG-2
//!    (Tables B-12 / B-13) extends the range to 11 to accommodate the
//!    `intra_dc_precision == 3` case where DC is coded at 11 bits.
//! 2. **DC predictor.** MPEG-1 maintains the DC predictor across
//!    intra macroblocks only and resets it at slice boundaries and on
//!    non-intra macroblocks. MPEG-2 §7.2.1 carries an explicit
//!    per-component predictor `dc_dct_pred[cc]` whose **reset value**
//!    depends on `intra_dc_precision` (Table 7-2:
//!    `intra_dc_precision ∈ {0,1,2,3} → reset ∈ {128, 256, 512, 1024}`)
//!    and which is reset on (a) the start of a slice, (b) any
//!    non-intra macroblock, and (c) any skipped macroblock
//!    (`macroblock_address_increment > 1`).
//! 3. **Reconstruction.** Both specs differ in spelling. MPEG-1 §2.4.3.7
//!    uses an MSB-test branch; MPEG-2 §7.2.1 uses a `half_range`
//!    threshold (`half_range = 2 ^ (dct_dc_size - 1)`), and the
//!    bitstream constraint is that the recovered `QFS[0]` (predictor
//!    plus differential) must lie in `[0, 2^(8 + intra_dc_precision) - 1]`.
//!
//! All spec citations refer to **ISO/IEC 13818-2:1995** (ITU-T H.262).
//! The §7.2.1 reconstruction is exercised together with the §7.2.2
//! walker (`mpeg2_dct_coeff`) and the §7.3 inverse scan
//! (`mpeg2_inverse_scan`) to build a complete `QF[v][u]` block from
//! the bitstream.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// The VLC constants in Tables B-12 / B-13 are short (2..=11 bits)
// and printed in the spec as run-together bit strings rather than
// nibble-aligned groups; the bit groupings here mirror the spec
// printout for ease of audit.

use crate::core_shim::bits::BitReader;

use crate::{Error, Result};

// =============================================================
// §7.2.1 — dct_dc_size VLC walkers (Tables B-12 / B-13)
// =============================================================

/// Which DC VLC table to use for the current block.
///
/// §7.2.1: *"If `cc` is zero then Table B-12 shall be used for
/// `dct_dc_size`. If `cc` is non-zero then Table B-13 shall be
/// used for `dct_dc_size`."* `cc` is the colour-component index
/// from Table 7-1 (`cc == 0` for Y; `cc == 1` for Cb; `cc == 2`
/// for Cr). The crate's `Component` enum elsewhere captures the
/// luma/chroma split — we name the variants by component kind to
/// keep call sites readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcComponent {
    /// Luminance (Y) — `cc == 0`. Decode against Table B-12.
    Luminance,
    /// Chrominance (Cb or Cr) — `cc != 0`. Decode against Table B-13.
    Chrominance,
}

/// One entry of a `dct_dc_size_*` VLC table. The code is stored
/// right-justified in a `u16` and the spec mapping is *code →
/// `dct_dc_size`* (the number of trailing differential bits).
#[derive(Debug, Clone, Copy)]
struct DcSizeEntry {
    /// MSB-first bit-string, right-justified into a `u16`.
    code: u16,
    /// Code length in bits.
    bits: u8,
    /// Decoded `dct_dc_size_*` value in `0..=11`.
    size: u8,
}

/// **Table B-12** — `dct_dc_size_luminance` VLC (ISO/IEC 13818-2
/// page 161). Sizes `0..=11` cover DC differentials of width 0
/// through 11 bits respectively. The first 9 codes (sizes 0..=8)
/// are identical bit-for-bit to MPEG-1's Table B.5a; sizes 9, 10,
/// and 11 extend the table with prefixes `1111 1110`, `1111 1111 0`,
/// and `1111 1111 1` (all sharing the `1111 1110` longer-prefix
/// pattern).
const TABLE_B12: &[DcSizeEntry] = &[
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
    DcSizeEntry {
        code: 0b1111_1110,
        bits: 8,
        size: 9,
    },
    DcSizeEntry {
        code: 0b1_1111_1110,
        bits: 9,
        size: 10,
    },
    DcSizeEntry {
        code: 0b1_1111_1111,
        bits: 9,
        size: 11,
    },
];

/// **Table B-13** — `dct_dc_size_chrominance` VLC (ISO/IEC 13818-2
/// page 161). Sizes `0..=11` cover DC differentials of width 0
/// through 11 bits respectively. The first 9 codes (sizes 0..=8)
/// are identical bit-for-bit to MPEG-1's Table B.5b; sizes 9, 10,
/// and 11 extend the table with prefixes `1111 1111 0`,
/// `1111 1111 10`, and `1111 1111 11`.
const TABLE_B13: &[DcSizeEntry] = &[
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
    DcSizeEntry {
        code: 0b1_1111_1110,
        bits: 9,
        size: 9,
    },
    DcSizeEntry {
        code: 0b11_1111_1110,
        bits: 10,
        size: 10,
    },
    DcSizeEntry {
        code: 0b11_1111_1111,
        bits: 10,
        size: 11,
    },
];

/// Upper bound on `dct_dc_size_*` per Tables B-12 / B-13
/// (`0..=11`). The matching `dc_dct_differential` is `dct_dc_size`
/// bits wide. (MPEG-1's analogue tops out at 8; the +3 sizes carry
/// the extra precision MPEG-2 needs when
/// `intra_dc_precision != 0`.)
pub const MAX_DC_SIZE: u8 = 11;

/// Walk Tables B-12 / B-13 for the next `dct_dc_size_*` codeword
/// starting at `br`. Consumes the matched bits on success.
///
/// Both tables are prefix-free; the walker tries widths from
/// longest to shortest to keep the equality check unambiguous on
/// shorter prefixes of longer codewords.
fn read_dc_size(br: &mut BitReader<'_>, component: DcComponent) -> Result<u8> {
    let (table, widths): (&[DcSizeEntry], &[u8]) = match component {
        DcComponent::Luminance => (TABLE_B12, &[9u8, 8, 7, 6, 5, 4, 3, 2]),
        DcComponent::Chrominance => (TABLE_B13, &[10u8, 9, 8, 7, 6, 5, 4, 3, 2]),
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
        "dct_dc_size: no Table B-12 / B-13 codeword matches the bit prefix (§7.2.1)",
    ))
}

// =============================================================
// §7.2.1 — dc_dct_differential → dct_diff reconstruction
// =============================================================

/// Reconstruct the signed `dct_diff` from a `dct_dc_size` value and
/// the following `dc_dct_differential` bits per **ISO/IEC 13818-2:1995
/// §7.2.1**:
///
/// ```text
/// if ( dct_dc_size == 0 ) {
///     dct_diff = 0;
/// } else {
///     half_range = 2 ^ ( dct_dc_size - 1 );
///     if ( dc_dct_differential >= half_range )
///         dct_diff = dc_dct_differential;
///     else
///         dct_diff = (dc_dct_differential + 1) - (2 * half_range);
/// }
/// ```
///
/// The signed result range is `[-(2^dct_dc_size - 1), 2^dct_dc_size - 1]`
/// — for `dct_dc_size == 11` that is `[-2047, 2047]`. Per §7.2.1 the
/// recovered `QFS[0] = dc_dct_pred[cc] + dct_diff` is required by the
/// bitstream to lie in `[0, 2^(8 + intra_dc_precision) - 1]`, but the
/// `dct_diff` itself can be negative.
///
/// (Mathematically equivalent to the MPEG-1 §2.4.3.7 MSB-test form,
/// just spelled differently — the bitstream constraint is the same.)
fn reconstruct_dc_diff(dct_dc_size: u8, dc_dct_differential: u32) -> i32 {
    if dct_dc_size == 0 {
        return 0;
    }
    debug_assert!(dct_dc_size <= MAX_DC_SIZE);
    let half_range: u32 = 1u32 << (dct_dc_size - 1);
    if dc_dct_differential >= half_range {
        dc_dct_differential as i32
    } else {
        // (differential + 1) - 2 * half_range. Compute in i64 to
        // avoid the obvious unsigned overflow when `differential ==
        // 0` and the spec wants a negative result.
        let signed = i64::from(dc_dct_differential) + 1 - 2 * i64::from(half_range);
        signed as i32
    }
}

/// Read the `dc_dct_differential` field (`dct_dc_size` bits,
/// MSB-first unsigned) and reconstruct the signed `dct_diff` per
/// §7.2.1.
fn read_dc_differential(br: &mut BitReader<'_>, dct_dc_size: u8) -> Result<i32> {
    if dct_dc_size == 0 {
        return Ok(0);
    }
    debug_assert!(dct_dc_size <= MAX_DC_SIZE);
    let raw = br
        .peek_u32(u32::from(dct_dc_size))
        .map_err(|_| Error::ShortHeader)?;
    br.consume(u32::from(dct_dc_size))
        .map_err(|_| Error::ShortHeader)?;
    Ok(reconstruct_dc_diff(dct_dc_size, raw))
}

// =============================================================
// Encoder — §7.2.1 dct_dc_size VLC + dc_dct_differential emission
// =============================================================

/// Find the §7.2.1 entry that codes `dct_dc_size = size` in Table B-12
/// (luminance) or B-13 (chrominance), returning `(code, bits)`.
fn dc_size_entry(component: DcComponent, size: u8) -> (u16, u8) {
    let table = match component {
        DcComponent::Luminance => TABLE_B12,
        DcComponent::Chrominance => TABLE_B13,
    };
    let entry = table
        .iter()
        .find(|e| e.size == size)
        .expect("every dct_dc_size 0..=11 has a Table B-12/B-13 codeword");
    (entry.code, entry.bits)
}

/// Smallest `dct_dc_size` (`0..=11`) able to carry the signed
/// `dct_diff`. `dct_diff == 0` needs size 0; otherwise the minimal
/// `size` with `|dct_diff| <= 2^size - 1`.
fn dc_size_for_diff(dct_diff: i32) -> u8 {
    if dct_diff == 0 {
        return 0;
    }
    let mag = dct_diff.unsigned_abs();
    let mut size = 1u8;
    while (1u32 << size) - 1 < mag {
        size += 1;
        debug_assert!(
            size <= MAX_DC_SIZE,
            "dct_diff {dct_diff} exceeds MAX_DC_SIZE range"
        );
    }
    size
}

/// Emit a §7.2.1 intra DC prelude: the `dct_dc_size_*` VLC (Table
/// B-12 / B-13 by `component`) followed by the `dct_dc_size`-bit
/// `dc_dct_differential` field that reconstructs `dct_diff` exactly.
///
/// `dct_diff` is the signed DC differential `QFS[0] - dc_dct_pred[cc]`
/// the encoder must transmit. The function is the exact inverse of
/// [`reconstruct_dc_diff`]: for a non-zero `dct_diff` it picks the
/// minimal `dct_dc_size`, writes its codeword, then the
/// `dc_dct_differential` value (`dct_diff` itself when positive, or
/// `dct_diff + 2^size - 1` when negative).
pub fn encode_intra_dc(
    bw: &mut crate::core_shim::bits::BitWriter,
    component: DcComponent,
    dct_diff: i32,
) {
    let size = dc_size_for_diff(dct_diff);
    let (code, bits) = dc_size_entry(component, size);
    bw.write_u32(u32::from(code), u32::from(bits));
    if size == 0 {
        return;
    }
    // Invert reconstruct_dc_diff: for dct_diff >= half_range we sent the
    // value verbatim; for dct_diff < half_range the wire value is
    // dct_diff + (2^size - 1).
    let half_range = 1i32 << (size - 1);
    let differential = if dct_diff >= half_range {
        dct_diff
    } else {
        dct_diff + (1i32 << size) - 1
    };
    bw.write_u32(differential as u32, u32::from(size));
}

// =============================================================
// §7.2.1 / Table 7-2 — dc_dct_pred[cc] state + reset values
// =============================================================

/// Reset value for `dc_dct_pred[cc]` per **Table 7-2** of
/// ISO/IEC 13818-2:1995. `intra_dc_precision` is the 2-bit field
/// from `picture_coding_extension()` (Table 6-13).
///
/// | `intra_dc_precision` | bits | reset value |
/// |----------------------|------|-------------|
/// | 0 | 8 | 128 |
/// | 1 | 9 | 256 |
/// | 2 | 10 | 512 |
/// | 3 | 11 | 1024 |
///
/// Returns `Err` if `intra_dc_precision` is outside `0..=3`
/// (Table 6-13 only defines those four values).
pub fn dc_pred_reset_value(intra_dc_precision: u8) -> Result<i32> {
    match intra_dc_precision {
        0 => Ok(128),
        1 => Ok(256),
        2 => Ok(512),
        3 => Ok(1024),
        _ => Err(Error::InvalidBitstream(
            "intra_dc_precision: only the 2-bit values 0..=3 are defined (Table 6-13)",
        )),
    }
}

/// Maximum legal `QFS[0]` for a given `intra_dc_precision` per the
/// §7.2.1 bitstream constraint:
///
/// > It is a requirement of the bitstream that `QFS[0]` shall lie in
/// > the range `0 to ((2^(8 + intra_dc_precision)) - 1)`.
///
/// For `intra_dc_precision ∈ {0,1,2,3}` that is `{255, 511, 1023,
/// 2047}`.
pub fn qfs_zero_max(intra_dc_precision: u8) -> Result<i32> {
    let bits = match intra_dc_precision {
        0 => 8,
        1 => 9,
        2 => 10,
        3 => 11,
        _ => {
            return Err(Error::InvalidBitstream(
                "intra_dc_precision: only the 2-bit values 0..=3 are defined (Table 6-13)",
            ));
        }
    };
    Ok((1i32 << bits) - 1)
}

/// Per-component DC predictor state per **ISO/IEC 13818-2:1995
/// §7.2.1**: three predictors `dc_dct_pred[cc]` indexed by the
/// colour-component `cc` of Table 7-1 (`cc == 0` for Y; `cc == 1`
/// for Cb; `cc == 2` for Cr).
///
/// The predictors are reset to `dc_pred_reset_value(intra_dc_precision)`
/// at:
///
/// * the start of a slice
/// * whenever a non-intra macroblock is decoded
/// * whenever a macroblock is skipped (i.e.
///   `macroblock_address_increment > 1`)
///
/// Each call to `Self::decode` for a block in an intra macroblock
/// reads a fresh `(dct_dc_size, dc_dct_differential)` pair from the
/// stream, adds `dct_diff` to the per-component predictor, asserts
/// the §7.2.1 `[0, qfs_zero_max(p)]` range constraint on the
/// resulting `QFS[0]`, then updates the predictor to that `QFS[0]`
/// and returns the decoded value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DcPredictors {
    /// Predictor for `cc == 0` (Y).
    pub luma: i32,
    /// Predictor for `cc == 1` (Cb).
    pub cb: i32,
    /// Predictor for `cc == 2` (Cr).
    pub cr: i32,
    /// `intra_dc_precision` (Table 6-13, value 0..=3). Pinned so the
    /// predictor knows which reset value Table 7-2 selects and which
    /// `[0, max]` constraint §7.2.1 enforces on `QFS[0]`.
    pub intra_dc_precision: u8,
}

impl DcPredictors {
    /// Construct a predictor set primed to the §7.2.1 reset value
    /// for the given `intra_dc_precision`. Returns `Err` for
    /// `intra_dc_precision > 3`.
    pub fn new(intra_dc_precision: u8) -> Result<Self> {
        let reset = dc_pred_reset_value(intra_dc_precision)?;
        Ok(Self {
            luma: reset,
            cb: reset,
            cr: reset,
            intra_dc_precision,
        })
    }

    /// Reset all three predictors to the Table 7-2 value. Called by
    /// the slice-layer driver at the start of every slice, on every
    /// non-intra macroblock, and on every skipped macroblock per
    /// §7.2.1.
    pub fn reset(&mut self) {
        // intra_dc_precision was validated by `new`; reset cannot
        // fail in steady state.
        let reset = dc_pred_reset_value(self.intra_dc_precision)
            .expect("intra_dc_precision pinned by Self::new");
        self.luma = reset;
        self.cb = reset;
        self.cr = reset;
    }

    /// Read the predictor cell for a colour component per Table 7-1.
    pub fn get(&self, component: ColourComponent) -> i32 {
        match component {
            ColourComponent::Y => self.luma,
            ColourComponent::Cb => self.cb,
            ColourComponent::Cr => self.cr,
        }
    }

    /// Update the predictor cell for a colour component (Y, Cb, Cr
    /// each have their own cell per §7.2.1).
    pub fn set(&mut self, component: ColourComponent, value: i32) {
        match component {
            ColourComponent::Y => self.luma = value,
            ColourComponent::Cb => self.cb = value,
            ColourComponent::Cr => self.cr = value,
        }
    }
}

/// Which colour component the DC block is for, per Table 7-1.
/// Tables B-12 / B-13 only distinguish `cc == 0` (luma) from
/// `cc != 0` (chroma) — but the predictor cells are per-component,
/// so the caller needs to spell out Cb vs Cr.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColourComponent {
    /// `cc == 0` — luminance (Y).
    Y,
    /// `cc == 1` — Cb chrominance.
    Cb,
    /// `cc == 2` — Cr chrominance.
    Cr,
}

impl ColourComponent {
    /// Project to the Tables B-12 / B-13 table selector.
    pub fn dc_component(self) -> DcComponent {
        match self {
            ColourComponent::Y => DcComponent::Luminance,
            ColourComponent::Cb | ColourComponent::Cr => DcComponent::Chrominance,
        }
    }
}

// =============================================================
// Public entry point: parse + predictor update
// =============================================================

/// One parsed `(dct_dc_size, dc_dct_differential)` pair plus the
/// resulting `QFS[0]` after the §7.2.1 predictor update, for one
/// intra block of one colour component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DcCoefficient {
    /// Which colour component this block belongs to (Y, Cb, Cr).
    pub component: ColourComponent,
    /// `dct_dc_size` value, `0..=11` per Tables B-12 / B-13.
    pub dct_dc_size: u8,
    /// Raw `dc_dct_differential` bits (`dct_dc_size` bits wide,
    /// MSB-first). `0` when `dct_dc_size == 0` (the field is
    /// absent from the bitstream).
    pub dc_dct_differential: u32,
    /// Reconstructed signed `dct_diff` per the §7.2.1 formula.
    /// Range `[-(2^dct_dc_size - 1), 2^dct_dc_size - 1]`.
    pub dct_diff: i32,
    /// Final `QFS[0]` = `dc_dct_pred[cc] + dct_diff` (after the
    /// per-component predictor update from this block). Constrained
    /// to `[0, qfs_zero_max(intra_dc_precision)]`.
    pub qfs_zero: i32,
    /// Bit position (relative to the start of the buffer the reader
    /// was handed) right after the last consumed bit of this DC
    /// field.
    pub bit_position_after: u64,
}

/// Decode one intra block's §7.2.1 DC prelude: pull the
/// `dct_dc_size` VLC from Tables B-12 / B-13, read the
/// `dc_dct_differential` field, reconstruct `dct_diff`, add the
/// per-component predictor, assert the §7.2.1 `[0, max]` bitstream
/// constraint on the resulting `QFS[0]`, and update the predictor.
///
/// The choice of Table B-12 vs Table B-13 is driven by
/// `component.dc_component()`. The predictor cell that's read +
/// updated is selected by `component` itself (so that Cb and Cr
/// each have their own predictor state, even though both share
/// Table B-13 for the size VLC).
pub fn decode_dc_block(
    br: &mut BitReader<'_>,
    predictors: &mut DcPredictors,
    component: ColourComponent,
) -> Result<DcCoefficient> {
    let dc_component = component.dc_component();

    // (1) Pull dct_dc_size from Table B-12 / B-13.
    let dct_dc_size = read_dc_size(br, dc_component)?;

    // (2) Peek the raw differential bits before reconstruction so
    // we can both return the unsigned wire value and the signed
    // reconstructed `dct_diff`. The reader needs to advance the
    // same number of bits either way.
    let raw_diff = if dct_dc_size == 0 {
        0u32
    } else {
        br.peek_u32(u32::from(dct_dc_size))
            .map_err(|_| Error::ShortHeader)?
    };
    let dct_diff = read_dc_differential(br, dct_dc_size)?;

    // (3) §7.2.1 predictor update: dct_diff is added to
    // `dc_dct_pred[cc]`, the resulting QFS[0] becomes the new
    // predictor. Cb and Cr each have their own predictor cell, so
    // we route the read + write through `ColourComponent`.
    let _ = dc_component; // table-selection only — silence unused-binding warnings in `--release`
    let predictor = predictors.get(component);
    let qfs_zero = predictor + dct_diff;

    // (4) §7.2.1 bitstream constraint: QFS[0] must lie in
    // [0, 2^(8 + intra_dc_precision) - 1].
    let max = qfs_zero_max(predictors.intra_dc_precision)?;
    if qfs_zero < 0 || qfs_zero > max {
        return Err(Error::InvalidBitstream(
            "QFS[0] outside the §7.2.1 [0, 2^(8 + intra_dc_precision) - 1] range",
        ));
    }

    // (5) Predictor update: dc_dct_pred[cc] = QFS[0].
    predictors.set(component, qfs_zero);

    Ok(DcCoefficient {
        component,
        dct_dc_size,
        dc_dct_differential: raw_diff,
        dct_diff,
        qfs_zero,
        bit_position_after: br.bit_position(),
    })
}


