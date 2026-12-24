//! B-VOP macroblock-header bit-walk — Tables B.3 / B.4 / B.5 from
//! ISO/IEC 14496-2:2004 §B.1.1.
//!
//! The §6.2.6 syntax for a coded macroblock in a B-VOP starts with the
//! 1-or-2-bit `modb` codeword (Table B.3) and then optionally pulls in
//! `mb_type` (Table B.4 in the non-scalable case, Table B.5 in the
//! ref_select_code == "00" && scalability == 1 case) and a fixed-length
//! `cbpb` coded-block pattern across the macroblock's non-transparent
//! blocks. After the cbpb (when present and non-zero) the spec
//! optionally pulls in the 1-or-2-bit `dbquant` differential
//! (Table 6-33).
//!
//! This module decodes exactly that prefix plus — since round 41 —
//! the §6.2.6 `if (interlaced) interlaced_information()` body that
//! follows `dbquant`; `parse_b_vop_mb_header` stops there. Since
//! round 42 the motion-vector bodies that follow are covered by the
//! separate [`decode_b_vop_mb_motion_vectors`] walker (see its docs
//! for the §6.2.6 Table B.4-branch dispatch and the interlaced
//! field-prediction second invocations). `transparent_mb()` /
//! `co_located_not_coded` branches are gated out ahead of either call.
//!
//! ## Spec references
//!
//! All numbers come from ISO/IEC 14496-2:2004 (3rd edition), read by
//! the agent from
//! `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`:
//!
//! * §6.2.6 `macroblock()` — B-VOP branch (the `else { if (modb …) }`
//!   sub-tree that starts at `modb 1-2 vlclbf`), including its
//!   `motion_vector("forward" / "backward" / "direct")` lines and
//!   their `if (interlaced && field_prediction)` second invocations.
//! * §6.3.6 — `modb`, `mb_type`, `cbpb`, `dbquant` semantics for B-VOPs.
//! * §7.7.2.1 / §7.7.2.2 + Tables 7-14 / 7-15 — field-differential
//!   ordering (top field first, bottom field second; forward pair
//!   before backward pair).
//! * Table B.3 — VLC for `modb` (`1` / `01` / `00`).
//! * Table B.4 — `mb_type` for B-VOPs (ref_select_code != '00' or
//!   scalability == 0): codes `1 / 01 / 001 / 0001` → direct /
//!   interpolate / backward / forward, all with `dbquant` except direct.
//! * Table B.5 — `mb_type` for B-VOPs (ref_select_code == '00' &&
//!   scalability != 0): codes `01 / 001 / 1` → interpolate / backward /
//!   forward, all with `dbquant`. (No "direct" row.)
//! * Table 6-33 — `dbquant` codes (`10 → -2`, `0 → 0`, `11 → +2`).
//!
//! ## Out of scope (this round)
//!
//! * The §7.7.2.2 motion-vector *reconstruction* (PMV add, the
//!   even-vertical field recovery `MVy fi = 2 * (MVDy fi + (Py / 2))`)
//!   and motion compensation — the walker surfaces differentials only.
//! * The Table B.5 scalable enhancement-layer MV line (§6.2.6's
//!   separate `ref_select_code == '00' && scalability` branch carries
//!   its own dbquant + single-forward-MV gating).
//! * `transparent_mb()` / `co_located_not_coded` — both come from a
//!   wider VOP-level state machine and are the caller's job to gate.
//! * Sprite / grayscale / data-partitioned / FGS overlays — out of the
//!   rectangular-shape clean-room scope.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::{BitReader, BitReaderError};
use crate::interlaced_information::{
    InterlacedInfoContext, InterlacedInformation, parse_interlaced_information,
};
use crate::motion::{
    FieldMvPair, MotionParseError, MotionVectorDelta, MvMode, decode_field_motion_vector_pair,
    decode_motion_vector_delta,
};
use crate::vol::VolHeader;
use crate::vop::VopCodingType;

/// Decoded B-VOP macroblock type, per Tables B.4 (non-scalable) and
/// B.5 (scalable enhancement layer with `ref_select_code == 00`).
///
/// "Direct" is only emitted from Table B.4 — Table B.5 has no direct
/// row (spec §7.9.2.8.3: "the direct mode shall not be used" in
/// enhancement layers of spatial scalability).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum BVopMbType {
    /// Table B.4 row `1`. No `dbquant`, no `mvdf`, no `mvdb`. The MV
    /// itself is reconstructed from the co-located P-VOP forward MV
    /// (the "direct mode" body the spec describes in §7.6.5).
    Direct,
    /// Table B.4 row `0001` / Table B.5 row `1`. Carries `dbquant` and
    /// a forward MV delta (`mvdf`). No backward delta.
    Forward,
    /// Table B.4 row `001` / Table B.5 row `001`. Carries `dbquant`
    /// and a backward MV delta (`mvdb`). No forward delta.
    Backward,
    /// Table B.4 row `01` / Table B.5 row `01`. Carries `dbquant`,
    /// `mvdf`, and `mvdb` — bidirectional / "interpolated" prediction.
    Interpolated,
}

impl BVopMbType {
    /// Whether the type-row carries a forward motion-vector delta
    /// (`mvdf` present). Direct has neither delta; Forward and
    /// Interpolated have a forward delta.
    pub fn has_forward_mv(self) -> bool {
        matches!(self, BVopMbType::Forward | BVopMbType::Interpolated)
    }

    /// Whether the type-row carries a backward motion-vector delta
    /// (`mvdb` present). Direct has neither; Backward and Interpolated
    /// have a backward delta.
    pub fn has_backward_mv(self) -> bool {
        matches!(self, BVopMbType::Backward | BVopMbType::Interpolated)
    }

    /// Whether the type-row optionally carries a `dbquant` delta (the
    /// spec gates `dbquant` further on `cbpb != 0`, so this is a
    /// necessary-not-sufficient predicate). Direct never carries
    /// `dbquant`; the other three rows can.
    pub fn may_have_dbquant(self) -> bool {
        !matches!(self, BVopMbType::Direct)
    }
}

/// Default macroblock type when `modb == '1'` and `mb_type` is therefore
/// absent from the bitstream. Per §6.3.6:
///
/// > "The default macroblock type for the enhancement layer of
/// > spatially scalable bitstreams (i.e. `ref_select_code == '00' &&
/// > scalability == '1'`) is "forward mc + Q". Otherwise, the default
/// > macroblock type is "direct"."
///
/// See also §7.9.2.8.3.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn default_b_mb_type(scalable: bool) -> BVopMbType {
    if scalable {
        BVopMbType::Forward
    } else {
        BVopMbType::Direct
    }
}

/// `dbquant` differential per Table 6-33.
///
/// The 1-or-2-bit `dbquant` field decodes as:
///   * `0`   → `0`
///   * `10`  → `-2`
///   * `11`  → `+2`
///
/// Returns the consumed bit count alongside the signed delta so the
/// caller can advance the bit reader the right amount.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_dbquant(br: &mut BitReader<'_>) -> Result<(u8, i8), BVopMbParseError> {
    if br.read_bool()? {
        // 1x — read one more bit to discriminate `10` (-2) vs `11` (+2).
        let sign = br.read_bool()?;
        Ok((2, if sign { 2 } else { -2 }))
    } else {
        // 0 — value is 0, one bit consumed.
        Ok((1, 0))
    }
}

/// Typed view of a B-VOP macroblock header prefix.
///
/// The structure captures the bits up to and including `dbquant` and
/// — when the §6.2.6 dispatch is reached — the
/// `interlaced_information()` body. The motion-vector bodies (`mvdf`,
/// `mvdb`, "direct" MV, interlaced field-prediction extra MVs) are
/// out of scope this round and the bit reader is left positioned at
/// their start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopMbHeader {
    /// Raw `modb` code from Table B.3:
    ///   * `0b1` (`1`)  — mb_type absent (default type) + no cbpb.
    ///   * `0b01` (`01`) — mb_type present, no cbpb.
    ///   * `0b00` (`00`) — mb_type present, cbpb present.
    pub modb: u8,
    /// Decoded `mb_type`. When `modb == 0b1` this is the spec's
    /// default type ("forward mc + q" for the scalable enhancement
    /// branch, "direct" otherwise — see [`default_b_mb_type`]).
    pub mb_type: BVopMbType,
    /// Whether an explicit `mb_type` codeword was present in the
    /// bitstream. The §6.2.6 `modb` discriminator distinguishes
    /// `"1"` (no `mb_type` — `mb_type` here is the *default* type) from
    /// `"01"` / `"00"` (an explicit `mb_type` followed). Both `"1"` and
    /// `"01"` store the numeric raw value `1` in some encodings, so the
    /// `modb` field alone cannot separate them — this flag is the
    /// reliable discriminator (`false` ⟺ `modb == "1"`). The
    /// §7.6.9.6 skipped-macroblock override keys on it: a skipped
    /// co-located MB with `mb_type_present == false` (`modb == "1"`)
    /// reconstructs as direct mode with a zero delta, otherwise as
    /// forward mode with the zero MV.
    pub mb_type_present: bool,
    /// `cbpb` — coded block pattern across the macroblock's
    /// non-transparent blocks. `Some(value)` only when `modb == 0b00`
    /// (Table B.3 with `cbpb` column set). For 4:2:0 rectangular VOL
    /// (`block_count == 6`) this is a 6-bit value where bit 5
    /// corresponds to the top-left luminance block and bit 0 to the
    /// chroma-Cr block (MSB-first per spec §6.3.6).
    pub cbpb: Option<u8>,
    /// Whether a forward MV delta (`mvdf`) follows in the bitstream
    /// (i.e. body work for the next round). Derived purely from
    /// `mb_type` via [`BVopMbType::has_forward_mv`] — surfaced here
    /// for the caller's convenience.
    pub mvdf_present: bool,
    /// Whether a backward MV delta (`mvdb`) follows. Derived from
    /// `mb_type` via [`BVopMbType::has_backward_mv`].
    pub mvdb_present: bool,
    /// `dbquant` differential per Table 6-33, when present (i.e. the
    /// `mb_type != direct && cbpb != 0` gate in §6.2.6 was satisfied).
    /// `None` otherwise.
    pub dbquant_delta: Option<i8>,
    /// The §6.2.6.3 `interlaced_information()` body, decoded when the
    /// §6.2.6 `if (interlaced) interlaced_information()` line is
    /// reached. That line sits inside two enclosing gates: the
    /// `if (modb != '1')` subtree (a `modb == '1'` macroblock skips
    /// everything after `modb`, including this body) and the
    /// `if (ref_select_code != '00' || !scalability)` branch (the
    /// Table B.4 path — the scalable enhancement-layer Table B.5
    /// branch carries **no** `interlaced_information()` line in
    /// §6.2.6). `None` when the VOL is progressive (`interlaced ==
    /// 0`), when `modb == '1'`, or on the Table B.5 path; `Some(_)`
    /// otherwise — possibly a zero-bit body (a Direct macroblock with
    /// `cbpb == 0` fires neither §6.2.6.3 gate).
    pub interlaced_info: Option<InterlacedInformation>,
}

/// Errors produced by the B-VOP macroblock header parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BVopMbParseError {
    /// The supplied bit reader ran out mid-field.
    Truncated,
    /// The `modb` prefix did not match `1` / `01` / `00`. Cannot happen
    /// given a non-empty bit stream — every 2-bit window matches one
    /// of the three rows — but kept for defensive completeness.
    InvalidModb {
        /// The next-2-bits window we tried to match.
        window: u8,
    },
    /// The `mb_type` prefix did not match any code in the active
    /// table. The 4-bit window we tried to match is reported.
    InvalidMbType {
        /// The next-4-bits window we tried to match against Table B.4
        /// or Table B.5.
        window: u8,
    },
    /// Caller invoked the B-VOP parser on a non-B-VOP coding type.
    NotBVop(VopCodingType),
    /// The VOL shape is non-rectangular; `mb_binary_shape_coding()`
    /// would be needed first. The VOL header parser already rejects
    /// non-rectangular shapes, so this error is a defensive double
    /// check.
    UnsupportedShape(u8),
    /// The VOL `chroma_format` is not 4:2:0. The §6.2.6 NOTE pins
    /// `block_count = 6` for 4:2:0; other chroma formats need a
    /// different cbpb width and a different `block_count` and are out
    /// of scope this round.
    UnsupportedChromaFormat(u8),
    /// A §6.2.6.2 `motion_vector(mode)` body failed to decode (or
    /// `field_prediction` was supplied for a direct macroblock, which
    /// the §6.2.6.3 `mb_type != "1"` clause forbids).
    Motion(MotionParseError),
}

impl core::fmt::Display for BVopMbParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BVopMbParseError::Truncated => write!(f, "B-VOP macroblock header truncated"),
            BVopMbParseError::InvalidModb { window } => {
                write!(f, "invalid modb prefix (next-2-bits = 0b{window:02b})")
            }
            BVopMbParseError::InvalidMbType { window } => {
                write!(
                    f,
                    "invalid B-VOP mb_type prefix (next-4-bits = 0b{window:04b})"
                )
            }
            BVopMbParseError::NotBVop(k) => {
                write!(f, "B-VOP parser invoked on non-B VOP type ({k:?})")
            }
            BVopMbParseError::UnsupportedShape(s) => {
                write!(
                    f,
                    "B-VOP macroblock parsing requires rectangular shape (shape={s})"
                )
            }
            BVopMbParseError::UnsupportedChromaFormat(c) => {
                write!(
                    f,
                    "B-VOP macroblock parsing requires 4:2:0 chroma (chroma_format={c})"
                )
            }
            BVopMbParseError::Motion(e) => {
                write!(f, "B-VOP motion-vector body: {e}")
            }
        }
    }
}


impl From<BitReaderError> for BVopMbParseError {
    fn from(_: BitReaderError) -> Self {
        BVopMbParseError::Truncated
    }
}

impl From<MotionParseError> for BVopMbParseError {
    fn from(e: MotionParseError) -> Self {
        BVopMbParseError::Motion(e)
    }
}

/// Active mb_type table — determined by the
/// `ref_select_code == '00' && scalability` predicate from §6.2.6.
///
/// Non-scalable streams (the round-94 default path) read Table B.4;
/// the spatially-scalable enhancement-layer path reads Table B.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum BMbTypeTable {
    /// Table B.4 — ref_select_code != '00' || scalability == 0.
    B4,
    /// Table B.5 — ref_select_code == '00' && scalability != 0.
    B5,
}

// ---------------------------------------------------------------------------
// VLC tables — verbatim from ISO/IEC 14496-2:2004 §B.1.1.
//
// Each entry is (code_bits, code_len, BVopMbType). The tables are
// short (3..=4 rows) so a linear prefix scan is fast enough.
// ---------------------------------------------------------------------------

/// Table B.4 — non-scalable B-VOP `mb_type`. Codes are read MSB-first.
const MB_TYPE_B4_TABLE: &[(u8, u8, BVopMbType)] = &[
    // 1     → direct (no dbquant, no mvdf, no mvdb)
    (0b1, 1, BVopMbType::Direct),
    // 01    → interpolate mc+q (dbquant + mvdf + mvdb)
    (0b01, 2, BVopMbType::Interpolated),
    // 001   → backward mc+q (dbquant + mvdb)
    (0b001, 3, BVopMbType::Backward),
    // 0001  → forward mc+q (dbquant + mvdf)
    (0b0001, 4, BVopMbType::Forward),
];

/// Table B.5 — scalable enhancement-layer B-VOP `mb_type`. No direct
/// mode; codes are read MSB-first.
const MB_TYPE_B5_TABLE: &[(u8, u8, BVopMbType)] = &[
    // 1   → forward mc+q (dbquant + mvdf)
    (0b1, 1, BVopMbType::Forward),
    // 01  → interpolate mc+q (dbquant + mvdf + mvdb)
    (0b01, 2, BVopMbType::Interpolated),
    // 001 → backward mc+q (dbquant + mvdb)
    (0b001, 3, BVopMbType::Backward),
];

/// Decode a `modb` code (Table B.3). Returns `(consumed_bits, raw_modb,
/// mb_type_present, cbpb_present)`.
///
/// Bit windowing:
///   * If the next bit is `1` → modb = `1`, 1 bit consumed.
///   * If the next bits are `01` → modb = `01`, 2 bits consumed.
///   * If the next bits are `00` → modb = `00`, 2 bits consumed.
fn decode_modb(br: &mut BitReader<'_>) -> Result<(u8, u8, bool, bool), BVopMbParseError> {
    if br.read_bool()? {
        // `1` — neither mb_type nor cbpb follow.
        Ok((1, 0b1, false, false))
    } else if br.read_bool()? {
        // `01` — mb_type present, cbpb absent.
        Ok((2, 0b01, true, false))
    } else {
        // `00` — both mb_type and cbpb present.
        Ok((2, 0b00, true, true))
    }
}

/// Decode a B-VOP `mb_type` codeword against the chosen table. Returns
/// the matched `BVopMbType`.
fn decode_mb_type(
    br: &mut BitReader<'_>,
    table: BMbTypeTable,
) -> Result<BVopMbType, BVopMbParseError> {
    let rows: &[(u8, u8, BVopMbType)] = match table {
        BMbTypeTable::B4 => MB_TYPE_B4_TABLE,
        BMbTypeTable::B5 => MB_TYPE_B5_TABLE,
    };
    let remaining = br.remaining_bits().min(4);
    if remaining == 0 {
        return Err(BVopMbParseError::Truncated);
    }
    let window = br.next_bits(remaining)? as u8;
    let window_len = remaining as u8;
    for &(code, len, ty) in rows {
        if len <= window_len {
            let shift = window_len - len;
            if (window >> shift) == code {
                br.skip_bits(len as usize)?;
                return Ok(ty);
            }
        }
    }
    Err(BVopMbParseError::InvalidMbType { window })
}

/// Parse a B-VOP macroblock header prefix from `br`.
///
/// The caller must have already gated this on the `co_located_not_coded`
/// / `transparent_mb()` / `binary_only` checks the §6.2.6 syntax
/// applies before the `modb` field. Round-94 scope is rectangular
/// shape + 4:2:0 chroma; both are validated up-front and yield a
/// typed error if violated.
///
/// On return, the bit reader is positioned immediately after the
/// `interlaced_information()` body (when reached), after `dbquant`
/// (when present), or immediately after the final preceding field.
/// The caller continues with `motion_vector("…")` in a later round.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_b_vop_mb_header(
    br: &mut BitReader<'_>,
    vol: &VolHeader,
    vop_coding_type: VopCodingType,
    table: BMbTypeTable,
) -> Result<BVopMbHeader, BVopMbParseError> {
    if vop_coding_type != VopCodingType::B {
        return Err(BVopMbParseError::NotBVop(vop_coding_type));
    }
    if vol.video_object_layer_shape != 0 {
        // Defensive: VOL parser already rejects non-rectangular shapes.
        return Err(BVopMbParseError::UnsupportedShape(
            vol.video_object_layer_shape,
        ));
    }
    // chroma_format check — when a vol_control_parameters block was
    // present the spec carries it explicitly (Table 6-15). Without
    // the block the format defaults to 4:2:0 (the only non-reserved
    // value per §6.2.3). The round-94 cbpb decode is pinned to
    // block_count == 6 (4:2:0 rectangular).
    if let Some(ctrl) = vol.vol_control
        && ctrl.chroma_format != 0b01
    {
        return Err(BVopMbParseError::UnsupportedChromaFormat(
            ctrl.chroma_format,
        ));
    }

    let (_modb_bits, modb, mb_type_present, cbpb_present) = decode_modb(br)?;

    let scalable = matches!(table, BMbTypeTable::B5);
    let mb_type = if mb_type_present {
        decode_mb_type(br, table)?
    } else {
        default_b_mb_type(scalable)
    };

    // cbpb — 6 bits for 4:2:0 rectangular (block_count == 6 per §6.2.6
    // NOTE). The bits run leftmost = top-left block, rightmost = last
    // non-transparent block.
    let cbpb = if cbpb_present {
        Some(br.read_bits(6)? as u8)
    } else {
        None
    };

    // dbquant — present iff mb_type carries dbquant AND cbpb != 0
    // (§6.2.6 syntax line `if (mb_type != "1" && cbpb!=0) dbquant`).
    // Mapping `mb_type != "1"` ↔ "not direct" matches both Table B.4
    // and Table B.5 (in B.5 the row '1' is "forward mc+q" which still
    // carries dbquant per the table; but the syntax gate uses the raw
    // mb_type bit pattern). We follow the table-derived predicate via
    // BVopMbType::may_have_dbquant.
    let dbquant_delta = if mb_type.may_have_dbquant() && matches!(cbpb, Some(v) if v != 0) {
        let (_bits, delta) = parse_dbquant(br)?;
        Some(delta)
    } else {
        None
    };

    // §6.2.6: `if (interlaced) interlaced_information()` — fires
    // immediately after the (optional) `dbquant` and before the
    // motion-vector bodies, but only inside the `if (modb != '1')`
    // subtree (gated here via `mb_type_present` — the raw `modb`
    // values 0b1 and 0b01 are numerically identical) and only on the
    // `ref_select_code != '00' || !scalability` branch (Table B.4
    // path). The scalable enhancement-layer branch (Table B.5) has no
    // `interlaced_information()` line in §6.2.6. The §6.2.6.3 first
    // gate's `cbp != 0` predicate is `cbpb != 0` — a `modb == '01'`
    // macroblock carries no `cbpb`, meaning no block is coded, so the
    // absent case collapses to `cbp == 0`. Note the dispatch fires
    // for Direct macroblocks too (the §6.2.6 line is unconditional
    // within the branch); §6.2.6.3 then suppresses `field_prediction`
    // via its `mb_type != "1"` clause.
    let interlaced_info = if vol.interlaced && mb_type_present && matches!(table, BMbTypeTable::B4)
    {
        let any_block_coded = matches!(cbpb, Some(v) if v != 0);
        let ctx = InterlacedInfoContext::b_vop(mb_type, any_block_coded);
        Some(parse_interlaced_information(br, &ctx)?)
    } else {
        None
    };

    Ok(BVopMbHeader {
        modb,
        mb_type,
        mb_type_present,
        cbpb,
        mvdf_present: mb_type.has_forward_mv(),
        mvdb_present: mb_type.has_backward_mv(),
        dbquant_delta,
        interlaced_info,
    })
}

// ---------------------------------------------------------------------------
// §6.2.6 B-VOP macroblock-level motion-vector bodies
// ---------------------------------------------------------------------------
//
// The §6.2.6 Table B.4 branch follows the `interlaced_information()` body
// with three guarded motion-vector blocks, in this syntax order:
//
//   if (mb_type == '01' || mb_type == '0001') {
//         motion_vector("forward")
//         if (interlaced && field_prediction)
//               motion_vector("forward")
//   }
//   if (mb_type == '01' || mb_type == '001') {
//         motion_vector("backward")
//         if (interlaced && field_prediction)
//               motion_vector("backward")
//   }
//   if (mb_type == "1")
//         motion_vector("direct")
//
// Mapping the raw codes through Table B.4: '01' = interpolate, '001' =
// backward, '0001' = forward, '1' = direct — i.e. the forward block fires
// exactly when `BVopMbType::has_forward_mv()`, the backward block exactly
// when `BVopMbType::has_backward_mv()`, and an interpolated macroblock
// reads its forward body (or field pair) before its backward one.
//
// §7.7.2.2 fixes the field-pair ordering (Table 7-14: PMV 0 = top field
// forward, 1 = bottom field forward, 2 = top field backward, 3 = bottom
// field backward; the field-bidirectional pseudo code walks `MVD[0..3]`
// against `PMV[0..3]` in that order), so a field-predicted interpolated
// macroblock's four bodies decode as forward-top, forward-bottom,
// backward-top, backward-bottom.
//
// The direct body has no residual components (§6.2.6.2's `mode ==
// "direct"` branch reads only the two `mv_data` VLCs), which is the
// fcode-1 reconstruction; §7.6.9.5.1 calls it the single delta vector
// `MVD` shared by all four direct-mode block vectors.

/// One decoded prediction direction of a B-VOP macroblock — a single
/// frame differential, or the top/bottom field pair when
/// `field_prediction == 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum BVopMvBody {
    /// Frame prediction — one §6.2.6.2 body.
    Frame(MotionVectorDelta),
    /// Field prediction — two §6.2.6.2 bodies, top then bottom
    /// (§7.7.2.1 / §7.7.2.2).
    Field(FieldMvPair),
}

/// All motion-vector bodies of one §6.2.6 B-VOP macroblock (Table B.4
/// branch), as decoded by [`decode_b_vop_mb_motion_vectors`].
///
/// Exactly one of the three patterns is populated per Table B.4 row:
/// forward only (`mb_type == '0001'`), backward only (`'001'`), forward
/// + backward (`'01'`, interpolated), or direct only (`'1'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct BVopMotionVectors {
    /// `mvdf` — present for Forward and Interpolated macroblocks.
    pub forward: Option<BVopMvBody>,
    /// `mvdb` — present for Backward and Interpolated macroblocks.
    pub backward: Option<BVopMvBody>,
    /// `mvdb`-direct — the single §7.6.9.5.1 delta vector, present for
    /// Direct macroblocks only. Never a field pair (§6.2.6 has no
    /// second invocation on the direct line).
    pub direct: Option<MotionVectorDelta>,
}

/// Decode the §6.2.6 B-VOP macroblock-level motion-vector bodies that
/// follow the [`parse_b_vop_mb_header`] prefix on the Table B.4
/// (non-scalable / `ref_select_code != '00'`) branch.
///
/// `field_prediction` is the §6.2.6.3 bit from the header's
/// `interlaced_information()` body
/// (`BVopMbHeader::interlaced_info` →
/// `InterlacedInformation::field_prediction.is_some()`); pass `false`
/// for progressive VOLs or frame-predicted macroblocks. When `true`,
/// each populated direction decodes the §6.2.6 second invocation into
/// a [`FieldMvPair`]. A `true` flag with a Direct macroblock is
/// rejected without consuming bits — the §6.2.6.3 `mb_type != "1"`
/// clause never codes `field_prediction` for direct.
///
/// The forward bodies use `vop_fcode_forward`, the backward bodies
/// `vop_fcode_backward` (§6.2.6.2 residual gating). The caller must
/// skip this walker entirely for `modb == '1'` macroblocks — the
/// whole `if (modb != '1')` subtree, motion vectors included, is
/// absent from the bitstream.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_b_vop_mb_motion_vectors(
    br: &mut BitReader<'_>,
    mb_type: BVopMbType,
    field_prediction: bool,
    vop_fcode_forward: u8,
    vop_fcode_backward: u8,
) -> Result<BVopMotionVectors, BVopMbParseError> {
    if field_prediction && mb_type == BVopMbType::Direct {
        return Err(BVopMbParseError::Motion(
            MotionParseError::InvalidFieldPredictionContext,
        ));
    }

    let decode_direction =
        |br: &mut BitReader<'_>, mode: MvMode, fcode: u8| -> Result<BVopMvBody, BVopMbParseError> {
            if field_prediction {
                Ok(BVopMvBody::Field(decode_field_motion_vector_pair(
                    br, mode, fcode,
                )?))
            } else {
                Ok(BVopMvBody::Frame(decode_motion_vector_delta(
                    br, mode, fcode,
                )?))
            }
        };

    // §6.2.6 syntax order: forward block, then backward block, then
    // direct.
    let forward = if mb_type.has_forward_mv() {
        Some(decode_direction(br, MvMode::Forward, vop_fcode_forward)?)
    } else {
        None
    };
    let backward = if mb_type.has_backward_mv() {
        Some(decode_direction(br, MvMode::Backward, vop_fcode_backward)?)
    } else {
        None
    };
    let direct = if mb_type == BVopMbType::Direct {
        // The direct body never reads residuals (§6.2.6.2), so its
        // reconstruction is the fcode-1 case regardless of the VOP
        // header fcodes.
        Some(decode_motion_vector_delta(br, MvMode::Direct, 1)?)
    } else {
        None
    };

    Ok(BVopMotionVectors {
        forward,
        backward,
        direct,
    })
}


