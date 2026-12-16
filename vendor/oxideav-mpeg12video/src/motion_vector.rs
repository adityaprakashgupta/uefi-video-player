//! Parsers for the `motion_vectors()` / `motion_vector()` syntax of
//! ISO/IEC 13818-2 (Recommendation ITU-T H.262) §6.2.5.2 and §6.2.5.2.1
//! together with the underlying Annex B Tables B-10 (`motion_code`) and
//! B-11 (`dmvector`).
//!
//! Round 10 closed `macroblock_modes()`; round 11 fills the next gap in
//! the macroblock body — the motion-vector fields proper. The residual
//! block layer (the Tables B-12..B-16 DCT-coefficient VLCs and the IDCT)
//! remains out of scope.
//!
//! The §6.2.5.2 wrapper picks one or two `motion_vector(r, s)` calls
//! based on `motion_vector_count` and toggles the optional
//! `motion_vertical_field_select[r][s]` flag based on `mv_format` and
//! `dmv`. The §6.2.5.2.1 inner reads, for each component `t ∈ {0, 1}`:
//!
//! ```text
//! motion_code[r][s][t]                       1-11   vlclbf   (Table B-10)
//! if (f_code[s][t] != 1 && motion_code[r][s][t] != 0)
//!     motion_residual[r][s][t]                1-8    uimsbf   (r_size = f_code-1 bits)
//! if (dmv == 1)
//!     dmvector[t]                             1-2    vlclbf   (Table B-11)
//! ```
//!
//! The numerical reconstruction of `vector'[r][s][t]` from
//! `motion_code` + `motion_residual` + prior PMV (§7.6.3.1) is **not**
//! performed by this module — it is the next-round concern. This
//! module's contract ends at "the bits the syntax says are present have
//! been read into typed Option-tagged fields and the cursor has
//! advanced exactly that far". Reconstruction needs PMV state we don't
//! carry yet.
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)) §6.2.5.2, §6.2.5.2.1,
//! §6.3.17.2, §6.3.17.3, and Annex B Tables B-10 and B-11.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// Bit-group widths match the spec's MSB-first visual layout of
// Tables B-10 and B-11 (e.g. `0b0000_0011_001` for the 11-bit
// motion_code -16 entry), so an audit can read each constant
// against the printed table at a glance. clippy's
// `unusual_byte_groupings` lint prefers equal-size 4-bit groups,
// which would obscure the spec mapping.

use crate::core_shim::bits::BitReader;

use crate::macroblock_modes::{MotionType, MvFormat};
use crate::{Error, Result};

/// One row of Table B-10: a right-justified MSB-first VLC code, its bit
/// length, and the signed `motion_code` value it decodes to.
#[derive(Debug, Clone, Copy)]
struct MotionCodeEntry {
    /// VLC code right-justified into a `u16`.
    code: u16,
    /// Length of `code` in bits (`1..=11` for Table B-10).
    bits: u8,
    /// Signed motion code value, range `-16..=16`.
    value: i8,
}

/// Table B-10 in spec order. The walker scans longest-first so that a
/// shorter code can never falsely match the high bits of a longer one.
const TABLE_B10: &[MotionCodeEntry] = &[
    // --- 11-bit codes (negative half) ---
    MotionCodeEntry {
        code: 0b0000_0011_001,
        bits: 11,
        value: -16,
    },
    MotionCodeEntry {
        code: 0b0000_0011_011,
        bits: 11,
        value: -15,
    },
    MotionCodeEntry {
        code: 0b0000_0011_101,
        bits: 11,
        value: -14,
    },
    MotionCodeEntry {
        code: 0b0000_0011_111,
        bits: 11,
        value: -13,
    },
    MotionCodeEntry {
        code: 0b0000_0100_001,
        bits: 11,
        value: -12,
    },
    MotionCodeEntry {
        code: 0b0000_0100_011,
        bits: 11,
        value: -11,
    },
    // --- 10-bit codes (negative half) ---
    MotionCodeEntry {
        code: 0b0000_0100_11,
        bits: 10,
        value: -10,
    },
    MotionCodeEntry {
        code: 0b0000_0101_01,
        bits: 10,
        value: -9,
    },
    MotionCodeEntry {
        code: 0b0000_0101_11,
        bits: 10,
        value: -8,
    },
    // --- 8-bit codes (negative half) ---
    MotionCodeEntry {
        code: 0b0000_0111,
        bits: 8,
        value: -7,
    },
    MotionCodeEntry {
        code: 0b0000_1001,
        bits: 8,
        value: -6,
    },
    MotionCodeEntry {
        code: 0b0000_1011,
        bits: 8,
        value: -5,
    },
    // --- 7-bit code ---
    MotionCodeEntry {
        code: 0b0000_111,
        bits: 7,
        value: -4,
    },
    // --- 5-bit code ---
    MotionCodeEntry {
        code: 0b0001_1,
        bits: 5,
        value: -3,
    },
    // --- 4-bit code ---
    MotionCodeEntry {
        code: 0b0011,
        bits: 4,
        value: -2,
    },
    // --- 3-bit codes ---
    MotionCodeEntry {
        code: 0b011,
        bits: 3,
        value: -1,
    },
    // --- 1-bit code: zero ---
    MotionCodeEntry {
        code: 0b1,
        bits: 1,
        value: 0,
    },
    // --- 3-bit code ---
    MotionCodeEntry {
        code: 0b010,
        bits: 3,
        value: 1,
    },
    // --- 4-bit code ---
    MotionCodeEntry {
        code: 0b0010,
        bits: 4,
        value: 2,
    },
    // --- 5-bit code ---
    MotionCodeEntry {
        code: 0b0001_0,
        bits: 5,
        value: 3,
    },
    // --- 7-bit code ---
    MotionCodeEntry {
        code: 0b0000_110,
        bits: 7,
        value: 4,
    },
    // --- 8-bit codes (positive half) ---
    MotionCodeEntry {
        code: 0b0000_1010,
        bits: 8,
        value: 5,
    },
    MotionCodeEntry {
        code: 0b0000_1000,
        bits: 8,
        value: 6,
    },
    MotionCodeEntry {
        code: 0b0000_0110,
        bits: 8,
        value: 7,
    },
    // --- 10-bit codes (positive half) ---
    MotionCodeEntry {
        code: 0b0000_0101_10,
        bits: 10,
        value: 8,
    },
    MotionCodeEntry {
        code: 0b0000_0101_00,
        bits: 10,
        value: 9,
    },
    MotionCodeEntry {
        code: 0b0000_0100_10,
        bits: 10,
        value: 10,
    },
    // --- 11-bit codes (positive half) ---
    MotionCodeEntry {
        code: 0b0000_0100_010,
        bits: 11,
        value: 11,
    },
    MotionCodeEntry {
        code: 0b0000_0100_000,
        bits: 11,
        value: 12,
    },
    MotionCodeEntry {
        code: 0b0000_0011_110,
        bits: 11,
        value: 13,
    },
    MotionCodeEntry {
        code: 0b0000_0011_100,
        bits: 11,
        value: 14,
    },
    MotionCodeEntry {
        code: 0b0000_0011_010,
        bits: 11,
        value: 15,
    },
    MotionCodeEntry {
        code: 0b0000_0011_000,
        bits: 11,
        value: 16,
    },
];

/// Walk Table B-10 longest-first and return the matching entry's signed
/// `motion_code` value. Bits are consumed iff a match is found.
///
/// MPEG-1 Table B.4 of ISO/IEC 11172-2:1993 lists the same 33-entry
/// codeword → signed-value mapping as MPEG-2 Annex B Table B-10. This
/// `pub(crate)` accessor lets the MPEG-1 parser ([`crate::mpeg1_motion_vector`])
/// reuse the walker by Table B.4 citation without duplicating the data
/// constants.
pub(crate) fn match_motion_code(br: &mut BitReader<'_>) -> Result<i8> {
    match_b10(br).map(|entry| entry.value)
}

/// Walk Table B-10 longest-first and return the matching entry. Bits are
/// consumed iff a match is found.
fn match_b10(br: &mut BitReader<'_>) -> Result<MotionCodeEntry> {
    for &width in &[11u8, 10, 8, 7, 5, 4, 3, 1] {
        if br.bits_remaining() < u64::from(width) {
            continue;
        }
        let peeked = br
            .peek_u32(u32::from(width))
            .map_err(|_| Error::ShortHeader)? as u16;
        for &entry in TABLE_B10.iter().filter(|e| e.bits == width) {
            if entry.code == peeked {
                br.consume(u32::from(width))
                    .map_err(|_| Error::ShortHeader)?;
                return Ok(entry);
            }
        }
    }
    Err(Error::InvalidBitstream(
        "motion_code: no Table B-10 codeword matches the bit prefix (§6.2.5.2.1)",
    ))
}

/// Walk Table B-11 (`dmvector[t]`) and return the signed value.
/// Table B-11 entries (per §B.4 of the 1995 spec):
///
/// ```text
/// 11 -> -1
///  0 ->  0
/// 10 -> +1
/// ```
fn match_b11(br: &mut BitReader<'_>) -> Result<i8> {
    // First bit '0' is the standalone `0` value.
    let first = br.read_bit().map_err(|_| Error::ShortHeader)?;
    if !first {
        return Ok(0);
    }
    let second = br.read_bit().map_err(|_| Error::ShortHeader)?;
    Ok(if second { -1 } else { 1 })
}

/// A decoded `motion_vector(r, s)` per §6.2.5.2.1 — the per-component
/// `motion_code` / `motion_residual` / `dmvector` triplets for the
/// horizontal (`t = 0`) and vertical (`t = 1`) components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionVector {
    /// `motion_code[r][s][0]` decoded against Table B-10 (`-16..=16`).
    pub motion_code_horiz: i8,
    /// `motion_residual[r][s][0]` when `f_code[s][0] != 1 &&
    /// motion_code != 0`, else `None`. Bit-width is `f_code[s][0] - 1`
    /// (range `1..=8`).
    pub motion_residual_horiz: Option<u8>,
    /// `dmvector[0]` when the surrounding macroblock is Dual-Prime
    /// (`dmv == 1`), else `None`. Values in `{-1, 0, +1}`.
    pub dmvector_horiz: Option<i8>,
    /// `motion_code[r][s][1]`.
    pub motion_code_vert: i8,
    /// `motion_residual[r][s][1]`.
    pub motion_residual_vert: Option<u8>,
    /// `dmvector[1]`.
    pub dmvector_vert: Option<i8>,
    /// Bit position right after the consumed bits of this
    /// `motion_vector(r, s)` call.
    pub bit_position_after: u64,
}

impl MotionVector {
    /// Parse a `motion_vector(r, s)` from the bitstream per §6.2.5.2.1.
    ///
    /// `f_code_horiz` is `f_code[s][0]`, `f_code_vert` is `f_code[s][1]`;
    /// `dmv` is the macroblock-level Dual-Prime flag (derived from the
    /// `frame_motion_type` / `field_motion_type` via Tables 6-17 / 6-18).
    ///
    /// The §6.3.11 forbidden-zero / value-15-unused contract on
    /// `f_code[s][t]` is the upstream parser's responsibility; this
    /// function only enforces that the residual width is non-zero (i.e.
    /// `f_code >= 2`) before reading bits, mirroring the spec's
    /// `f_code != 1` gate.
    ///
    /// Errors:
    /// * [`Error::InvalidBitstream`] if a `motion_code` prefix does not
    ///   match any Table B-10 codeword.
    /// * [`Error::ShortHeader`] if the bitstream ends before a required
    ///   field could be read.
    pub fn parse(
        br: &mut BitReader<'_>,
        f_code_horiz: u8,
        f_code_vert: u8,
        dmv: bool,
    ) -> Result<Self> {
        let (motion_code_horiz, motion_residual_horiz, dmvector_horiz) =
            Self::parse_component(br, f_code_horiz, dmv)?;
        let (motion_code_vert, motion_residual_vert, dmvector_vert) =
            Self::parse_component(br, f_code_vert, dmv)?;

        Ok(Self {
            motion_code_horiz,
            motion_residual_horiz,
            dmvector_horiz,
            motion_code_vert,
            motion_residual_vert,
            dmvector_vert,
            bit_position_after: br.bit_position(),
        })
    }

    /// One `t`-loop iteration of `motion_vector(r, s)` from §6.2.5.2.1.
    fn parse_component(
        br: &mut BitReader<'_>,
        f_code: u8,
        dmv: bool,
    ) -> Result<(i8, Option<u8>, Option<i8>)> {
        let entry = match_b10(br)?;
        let motion_code = entry.value;

        // motion_residual present iff f_code != 1 && motion_code != 0.
        let motion_residual = if f_code != 1 && motion_code != 0 {
            // r_size = f_code - 1, the bit width of motion_residual.
            // f_code is constrained by §6.3.11 to `1..=9` (15 = unused);
            // here we treat any f_code <= 9 as legal and reject the
            // overflowing widths defensively.
            if !(2..=9).contains(&f_code) {
                return Err(Error::InvalidBitstream(
                    "motion_vector: f_code outside the §6.3.11 1..=9 range cannot drive motion_residual width",
                ));
            }
            let r_size = u32::from(f_code - 1);
            let residual = br.read_u32(r_size).map_err(|_| Error::ShortHeader)? as u8;
            Some(residual)
        } else {
            None
        };

        let dmvector = if dmv { Some(match_b11(br)?) } else { None };

        Ok((motion_code, motion_residual, dmvector))
    }
}

// =============================================================
// Encoder — §6.2.5.2.1 motion_vector emission
// =============================================================

/// Emit the Table B-10 `motion_code` VLC for the signed value
/// `motion_code` (`-16..=16`) into `bw`.
fn encode_motion_code(bw: &mut crate::core_shim::bits::BitWriter, motion_code: i8) {
    let entry = TABLE_B10
        .iter()
        .find(|e| e.value == motion_code)
        .expect("every motion_code -16..=16 has a Table B-10 codeword");
    bw.write_u32(u32::from(entry.code), u32::from(entry.bits));
}

/// Emit the Table B-11 `dmvector[t]` value (`{-1, 0, +1}`): `0` →
/// 1-bit `0`; `+1` → `10`; `-1` → `11`. Used by the dual-prime
/// (§6.3.17.2) motion-vector encode path.
pub fn encode_dmvector(bw: &mut crate::core_shim::bits::BitWriter, dmvector: i8) {
    match dmvector {
        0 => bw.write_bit(false),
        1 => {
            bw.write_bit(true);
            bw.write_bit(false);
        }
        -1 => {
            bw.write_bit(true);
            bw.write_bit(true);
        }
        _ => panic!("dmvector must be in {{-1, 0, +1}}"),
    }
}

/// Split a desired per-component `delta` (half-sample units, already in
/// the §7.6.3.1 `[low, high]` range) into the `(motion_code,
/// motion_residual)` pair that [`crate::pmv::compute_delta`]
/// reconstructs back to `delta`, for the given `f_code`.
///
/// Inverts the §7.6.3.1 formula:
/// * `f == 1` or `delta == 0` → `motion_code = delta`, no residual.
/// * otherwise → `motion_code = sign(delta) * ((|delta| - 1) / f + 1)`,
///   `motion_residual = (|delta| - 1) mod f`.
///
/// # Panics (debug)
/// Debug-asserts `f_code` in `1..=9` and the resulting `motion_code` in
/// `-16..=16`.
pub fn split_delta(delta: i32, f_code: u8) -> (i8, Option<u8>) {
    debug_assert!((1..=9).contains(&f_code));
    let r_size = u32::from(f_code - 1);
    let f: i32 = 1i32 << r_size;
    if f == 1 || delta == 0 {
        debug_assert!((-16..=16).contains(&delta));
        return (delta as i8, None);
    }
    let abs = delta.unsigned_abs() as i32;
    let q = (abs - 1) / f + 1;
    let residual = ((abs - 1) % f) as u8;
    let motion_code = if delta < 0 { -q } else { q };
    debug_assert!((-16..=16).contains(&motion_code));
    (motion_code as i8, Some(residual))
}

/// Emit one motion-vector component `(motion_code, motion_residual)` for
/// the half-sample `delta` and `f_code` per §6.2.5.2.1: the Table B-10
/// `motion_code`, then the `(f_code - 1)`-bit `motion_residual` when the
/// §6.2.5.2.1 gate (`f_code != 1 && motion_code != 0`) requires it.
pub fn encode_motion_component(bw: &mut crate::core_shim::bits::BitWriter, delta: i32, f_code: u8) {
    let (motion_code, residual) = split_delta(delta, f_code);
    encode_motion_code(bw, motion_code);
    if f_code != 1 && motion_code != 0 {
        let r_size = u32::from(f_code - 1);
        let r = residual.expect("residual present when f_code != 1 && motion_code != 0");
        bw.write_u32(u32::from(r), r_size);
    }
}

/// Emit a full `motion_vector(r, s)` for the horizontal + vertical
/// half-sample deltas `(dx, dy)` and per-component f_codes, with no
/// dual-prime `dmvector`. The `_` parameter mirrors the decoder's
/// signature shape.
pub fn encode_motion_vector(
    bw: &mut crate::core_shim::bits::BitWriter,
    dx: i32,
    dy: i32,
    f_code_horiz: u8,
    f_code_vert: u8,
) {
    encode_motion_component(bw, dx, f_code_horiz);
    encode_motion_component(bw, dy, f_code_vert);
}

/// `s`-index — the `motion_vectors(s)` argument selecting between the
/// forward (`s = 0`) and backward (`s = 1`) reference (Table 7-7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionVectorsKind {
    /// Forward prediction (`s = 0`).
    Forward,
    /// Backward prediction (`s = 1`). Only used inside B-pictures.
    Backward,
}

/// Caller-supplied state that gates which fields of `motion_vectors(s)`
/// are present (§6.2.5.2). All four `f_code` values are picked up here
/// rather than per-call so the caller threads them straight from a
/// parsed `picture_coding_extension()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionVectorsContext {
    /// `f_code[0][0]` — forward horizontal `f_code`.
    pub f_code_fwd_horiz: u8,
    /// `f_code[0][1]` — forward vertical `f_code`.
    pub f_code_fwd_vert: u8,
    /// `f_code[1][0]` — backward horizontal `f_code`.
    pub f_code_bwd_horiz: u8,
    /// `f_code[1][1]` — backward vertical `f_code`.
    pub f_code_bwd_vert: u8,
}

impl MotionVectorsContext {
    /// Pick the `(f_code_horiz, f_code_vert)` pair for the given `s`.
    fn for_kind(&self, kind: MotionVectorsKind) -> (u8, u8) {
        match kind {
            MotionVectorsKind::Forward => (self.f_code_fwd_horiz, self.f_code_fwd_vert),
            MotionVectorsKind::Backward => (self.f_code_bwd_horiz, self.f_code_bwd_vert),
        }
    }
}

/// One entry of `motion_vectors(s)`'s `r`-loop: an optional
/// `motion_vertical_field_select[r][s]` flag plus a parsed
/// [`MotionVector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionVectorEntry {
    /// `motion_vertical_field_select[r][s]` — top reference field
    /// (`false` = 0) or bottom reference field (`true` = 1); `None`
    /// when the flag is absent (`motion_vector_count == 1` &&
    /// `mv_format == frame`, or `dmv == 1`). §6.2.5.2.
    pub vertical_field_select: Option<bool>,
    /// The parsed `motion_vector(r, s)` per §6.2.5.2.1.
    pub motion_vector: MotionVector,
}

/// The full `motion_vectors(s)` element per §6.2.5.2: one or two
/// `MotionVectorEntry` rows plus the post-cursor bit position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotionVectors {
    /// `s` — forward (`0`) or backward (`1`) — for which this
    /// `motion_vectors(s)` was parsed.
    pub kind: MotionVectorsKind,
    /// One or two `(motion_vertical_field_select, motion_vector)` rows
    /// driven by `motion_vector_count` (Table 6-17 / 6-18).
    pub entries: Vec<MotionVectorEntry>,
    /// Bit position right after the consumed bits.
    pub bit_position_after: u64,
}

impl MotionVectors {
    /// Parse a `motion_vectors(s)` from §6.2.5.2.
    ///
    /// `kind` is the spec's `s` index. `motion_type` carries the
    /// derived `motion_vector_count` / `mv_format` / `dmv` values from
    /// Tables 6-17 / 6-18 that gate the syntax. `ctx` carries the
    /// `f_code[s][t]` matrix from `picture_coding_extension()`.
    pub fn parse(
        br: &mut BitReader<'_>,
        kind: MotionVectorsKind,
        motion_type: &MotionType,
        ctx: &MotionVectorsContext,
    ) -> Result<Self> {
        let (f_code_horiz, f_code_vert) = ctx.for_kind(kind);
        let mut entries: Vec<MotionVectorEntry> = Vec::with_capacity(2);

        match motion_type.motion_vector_count {
            1 => {
                // §6.2.5.2: vertical_field_select present iff
                // (mv_format == field) && (dmv != 1).
                let vfs_present = motion_type.mv_format == MvFormat::Field && !motion_type.dmv;
                let vertical_field_select = if vfs_present {
                    Some(br.read_bit().map_err(|_| Error::ShortHeader)?)
                } else {
                    None
                };
                let mv = MotionVector::parse(br, f_code_horiz, f_code_vert, motion_type.dmv)?;
                entries.push(MotionVectorEntry {
                    vertical_field_select,
                    motion_vector: mv,
                });
            }
            2 => {
                // §6.2.5.2: both rows carry vertical_field_select
                // unconditionally; dmv is incompatible with count == 2
                // because Tables 6-17 / 6-18 only emit dmv with
                // count == 1.
                for _ in 0..2 {
                    let vertical_field_select =
                        Some(br.read_bit().map_err(|_| Error::ShortHeader)?);
                    let mv = MotionVector::parse(br, f_code_horiz, f_code_vert, motion_type.dmv)?;
                    entries.push(MotionVectorEntry {
                        vertical_field_select,
                        motion_vector: mv,
                    });
                }
            }
            other => {
                let _ = other;
                return Err(Error::InvalidBitstream(
                    "motion_vectors: motion_vector_count must be 1 or 2 (Tables 6-17 / 6-18)",
                ));
            }
        }

        Ok(Self {
            kind,
            entries,
            bit_position_after: br.bit_position(),
        })
    }
}


