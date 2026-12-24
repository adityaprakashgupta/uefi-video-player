//! Parser for `macroblock_type` — the leading VLC of
//! `macroblock_modes()` per ISO/IEC 13818-2 (Recommendation ITU-T
//! H.262) §6.2.5.1, with the field semantics from §6.3.17.1 and the
//! Annex B Table B-2 / B-3 / B-4 codeword sets.
//!
//! Round 7 advances the macroblock loop one field past round 6's
//! `macroblock_address_increment`. Given a
//! [`crate::core_shim::bits::BitReader`] sitting at the first bit of
//! `macroblock_modes()` (i.e. right after a parsed
//! [`crate::MbAddressIncrement`]), the parser walks the
//! `macroblock_type` VLC for the current `picture_coding_type` and
//! returns the six derived flags the spec lists in §6.3.17.1:
//!
//! * `macroblock_quant` — when set, a `quantiser_scale_code` follows
//!   in the bitstream (§6.2.5 macroblock()).
//! * `macroblock_motion_forward` / `macroblock_motion_backward` —
//!   control whether `motion_vectors(0)` / `motion_vectors(1)` are
//!   present and which prediction is formed.
//! * `macroblock_pattern` — when set, `coded_block_pattern()` follows.
//! * `macroblock_intra` — selects intra coding for the macroblock.
//! * `spatial_temporal_weight_code_flag` — `0` for the non-scalable
//!   B-2 / B-3 / B-4 tables; set per-row by the scalable Tables
//!   B-5 / B-6 / B-7. It indicates whether a `spatial_temporal_weight_code`
//!   follows in `macroblock_modes()` (§6.3.17.1).
//!
//! Round 7 covered the non-scalable tables B-2 (I-pictures), B-3
//! (P-pictures) and B-4 (B-pictures). Per Table 6-10 those are the
//! tables a decoder selects when no `sequence_scalable_extension()` is
//! present (or for data-partitioning / temporal scalability, or for a
//! spatial-scalable sequence whose current picture lacks a
//! `picture_spatial_scalable_extension()`). Round 294 adds the
//! **scalable Tables B-5 (I, spatial), B-6 (P, spatial), B-7
//! (B, spatial) and B-8 (I/P/B, SNR scalability)** now that the
//! `sequence_scalable_extension()` (r283) and
//! `picture_spatial_scalable_extension()` (r291) parsers make scalable
//! streams reachable. [`MacroblockType::parse`] keeps its non-scalable
//! Table 6-10 default; [`MacroblockType::parse_with_table`] takes an
//! explicit [`MacroblockTypeTable`] (which [`MacroblockTypeTable::select`]
//! derives from `scalable_mode` + picture type + the
//! spatial-scalable-extension-present flag per Table 6-10).
//!
//! The fields *after* `macroblock_type` inside `macroblock_modes()`
//! (`spatial_temporal_weight_code`, `frame_motion_type`,
//! `field_motion_type`, `dct_type`) are likewise deferred — they
//! depend on `picture_coding_extension()` state (`frame_pred_frame_dct`,
//! `picture_structure`) that is best threaded through in a later round.
//!
//! D-pictures (ISO/IEC 11172-2 `picture_coding_type == 4`) carry the
//! single-row Table B.2d of 11172-2: the one codeword `'1'` selecting
//! a plain intra macroblock (no quant, no motion, no pattern). The
//! non-scalable family serves it for
//! [`crate::PictureCodingType::DcIntra`]; the 13818-2 scalable
//! families reject the pairing (D-pictures do not occur in MPEG-2
//! streams, Table 6-12).
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)) §6.2.5.1, §6.3.17.1, Table
//! 6-10, and Annex B Tables B-2, B-3, B-4.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// Bit-group widths follow the spec's MSB-first visual layout of the
// Annex B tables (e.g. `0b0000_01` for the 6-bit P-picture
// "Intra, Quant" code) so an audit can read each constant against the
// printed table at a glance. clippy's `unusual_byte_groupings` lint
// prefers equal-size 4-bit groups, which would obscure the spec
// mapping.

use crate::core_shim::bits::BitReader;

use crate::picture_header::PictureCodingType;
use crate::{Error, Result};

/// The flags derived from a `macroblock_type` VLC per §6.3.17.1.
///
/// For the non-scalable Tables B-2 / B-3 / B-4 the
/// `spatial_temporal_weight_code_flag` is always `false` and
/// `spatial_temporal_weight_class` is `Some(0)`. The scalable Tables
/// B-5 / B-6 / B-7 set both columns per-row (and may leave the class
/// unresolved — `None` — when `spatial_temporal_weight_code_flag` is
/// `true`, because the class is then derived from the
/// `spatial_temporal_weight_code` via Table 7-21). Table B-8 (SNR
/// scalability) always reports class `Some(0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacroblockType {
    /// `macroblock_quant`: a `quantiser_scale_code` follows in the
    /// bitstream (§6.2.5).
    pub macroblock_quant: bool,
    /// `macroblock_motion_forward`: forward motion vectors are present
    /// / forward prediction is formed.
    pub macroblock_motion_forward: bool,
    /// `macroblock_motion_backward`: backward motion vectors are
    /// present / backward prediction is formed.
    pub macroblock_motion_backward: bool,
    /// `macroblock_pattern`: a `coded_block_pattern()` follows in the
    /// bitstream (§6.2.5).
    pub macroblock_pattern: bool,
    /// `macroblock_intra`: the macroblock is intra-coded.
    pub macroblock_intra: bool,
    /// `spatial_temporal_weight_code_flag`: `false` for the
    /// non-scalable Tables B-2 / B-3 / B-4 and for the Table B-8
    /// SNR-scalability rows; set per-row by the spatial-scalable
    /// Tables B-5 / B-6 / B-7. When `true` a `spatial_temporal_weight_code`
    /// follows in `macroblock_modes()` (§6.3.17.1).
    pub spatial_temporal_weight_code_flag: bool,
    /// `spatial_temporal_weight_class` derived directly from the
    /// macroblock_type table (§6.3.17.1, "permitted
    /// spatial_temporal_weight_classes" column):
    ///
    /// * `Some(0)` — non-scalable, SNR-scalable, or a spatial-scalable
    ///   row with no compatible prediction (the macroblock is
    ///   temporal-only / intra).
    /// * `Some(4)` — a spatial-scalable "Compatible" / "Coded,
    ///   Compatible" row whose prediction is spatial-only.
    /// * `None` — a spatial-scalable row with
    ///   `spatial_temporal_weight_code_flag == true`; the class is one
    ///   of `{1, 2, 3}` and is resolved later from the
    ///   `spatial_temporal_weight_code` via Table 7-21.
    pub spatial_temporal_weight_class: Option<u8>,
    /// Bit position (relative to the start of the buffer the
    /// [`BitReader`] was created from) right after the consumed
    /// `macroblock_type` VLC. Lets callers chain into the next
    /// `macroblock_modes()` field without losing the partial-byte
    /// cursor.
    pub bit_position_after: u64,
}

/// One Annex B table row: a right-justified MSB-first VLC code, its
/// bit length, and the spec flag columns.
///
/// The two trailing columns (`stwcf` / `weight_class`) only vary on
/// the scalable Tables B-5 .. B-8. For the non-scalable Tables
/// B-2 / B-3 / B-4 they are constructed with [`Row::plain`], which
/// fixes `stwcf == false` and `weight_class == Some(0)` (the §6.3.17.1
/// non-scalable defaults). The longer scalable tables list the column
/// explicitly.
#[derive(Clone, Copy)]
struct Row {
    /// VLC code right-justified into a `u16` — e.g. the bit string
    /// `0000 01` becomes `0b00_0001` (decimal 1) with `bits == 6`.
    /// Table B-7 needs up to 9 bits, so a `u16` is used.
    code: u16,
    /// Length of `code` in bits (`1..=9` across B-2 .. B-8).
    bits: u8,
    /// `macroblock_quant` column.
    quant: bool,
    /// `macroblock_motion_forward` column.
    fwd: bool,
    /// `macroblock_motion_backward` column.
    bwd: bool,
    /// `macroblock_pattern` column.
    pattern: bool,
    /// `macroblock_intra` column.
    intra: bool,
    /// `spatial_temporal_weight_code_flag` column (`false` for
    /// B-2 / B-3 / B-4 / B-8; per-row for B-5 / B-6 / B-7).
    stwcf: bool,
    /// `spatial_temporal_weight_class` column. `Some(c)` when the
    /// table pins a single class (`0` or `4`); `None` when
    /// `stwcf == true` and the class is one of `{1, 2, 3}` to be
    /// resolved from `spatial_temporal_weight_code` (Table 7-21).
    weight_class: Option<u8>,
}

impl Row {
    /// Construct a non-scalable (B-2 / B-3 / B-4) row: the two
    /// spatial-temporal columns take their §6.3.17.1 non-scalable
    /// defaults (`stwcf == false`, `weight_class == Some(0)`).
    const fn plain(
        code: u16,
        bits: u8,
        quant: bool,
        fwd: bool,
        bwd: bool,
        pattern: bool,
        intra: bool,
    ) -> Self {
        Self {
            code,
            bits,
            quant,
            fwd,
            bwd,
            pattern,
            intra,
            stwcf: false,
            weight_class: Some(0),
        }
    }

    /// Construct a scalable (B-5 / B-6 / B-7 / B-8) row with the two
    /// extra columns spelled out.
    #[allow(clippy::too_many_arguments)]
    const fn scalable(
        code: u16,
        bits: u8,
        quant: bool,
        fwd: bool,
        bwd: bool,
        pattern: bool,
        intra: bool,
        stwcf: bool,
        weight_class: Option<u8>,
    ) -> Self {
        Self {
            code,
            bits,
            quant,
            fwd,
            bwd,
            pattern,
            intra,
            stwcf,
            weight_class,
        }
    }
}

/// ISO/IEC 11172-2 Table B.2d — `macroblock_type` in dc intra-coded
/// pictures (D-pictures).
///
/// ```text
/// VLC  quant fwd bwd pat intra  Description
/// 1     0     0   0   0   1     Intra
/// ```
const TABLE_B2D_D: &[Row] = &[
    //          code bits quant  fwd    bwd    pat    intra
    Row::plain(0b1, 1, false, false, false, false, true),
];

/// Table B-2 — `macroblock_type` in I-pictures.
///
/// ```text
/// VLC  quant fwd bwd pat intra  Description
/// 1     0     0   0   0   1     Intra
/// 01    1     0   0   0   1     Intra, Quant
/// ```
const TABLE_B2_I: &[Row] = &[
    //          code      bits quant fwd    bwd    pat    intra
    Row::plain(0b1, 1, false, false, false, false, true),
    Row::plain(0b01, 2, true, false, false, false, true),
];

/// Table B-3 — `macroblock_type` in P-pictures.
///
/// ```text
/// VLC      quant fwd bwd pat intra  Description
/// 1         0     1   0   1   0     MC, Coded
/// 01        0     0   0   1   0     No MC, Coded
/// 001       0     1   0   0   0     MC, Not Coded
/// 0001 1    0     0   0   0   1     Intra
/// 0001 0    1     1   0   1   0     MC, Coded, Quant
/// 0000 1    1     0   0   1   0     No MC, Coded, Quant
/// 0000 01   1     0   0   0   1     Intra, Quant
/// ```
const TABLE_B3_P: &[Row] = &[
    //          code        bits quant fwd    bwd    pat    intra
    Row::plain(0b1, 1, false, true, false, true, false), // MC, Coded
    Row::plain(0b01, 2, false, false, false, true, false), // No MC, Coded
    Row::plain(0b001, 3, false, true, false, false, false), // MC, Not Coded
    Row::plain(0b0001_1, 5, false, false, false, false, true), // Intra
    Row::plain(0b0001_0, 5, true, true, false, true, false), // MC, Coded, Quant
    Row::plain(0b0000_1, 5, true, false, false, true, false), // No MC, Coded, Quant
    Row::plain(0b0000_01, 6, true, false, false, false, true), // Intra, Quant
];

/// Table B-4 — `macroblock_type` in B-pictures.
///
/// ```text
/// VLC      quant fwd bwd pat intra  Description
/// 10        0     1   1   0   0     Interp, Not Coded
/// 11        0     1   1   1   0     Interp, Coded
/// 010       0     0   1   0   0     Bwd, Not Coded
/// 011       0     0   1   1   0     Bwd, Coded
/// 0010      0     1   0   0   0     Fwd, Not Coded
/// 0011      0     1   0   1   0     Fwd, Coded
/// 0001 1    0     0   0   0   1     Intra
/// 0001 0    1     1   1   1   0     Interp, Coded, Quant
/// 0000 11   1     1   0   1   0     Fwd, Coded, Quant
/// 0000 10   1     0   1   1   0     Bwd, Coded, Quant
/// 0000 01   1     0   0   0   1     Intra, Quant
/// ```
const TABLE_B4_B: &[Row] = &[
    //          code        bits quant fwd    bwd    pat    intra
    Row::plain(0b10, 2, false, true, true, false, false), // Interp, Not Coded
    Row::plain(0b11, 2, false, true, true, true, false),  // Interp, Coded
    Row::plain(0b010, 3, false, false, true, false, false), // Bwd, Not Coded
    Row::plain(0b011, 3, false, false, true, true, false), // Bwd, Coded
    Row::plain(0b0010, 4, false, true, false, false, false), // Fwd, Not Coded
    Row::plain(0b0011, 4, false, true, false, true, false), // Fwd, Coded
    Row::plain(0b0001_1, 5, false, false, false, false, true), // Intra
    Row::plain(0b0001_0, 5, true, true, true, true, false), // Interp, Coded, Quant
    Row::plain(0b0000_11, 6, true, true, false, true, false), // Fwd, Coded, Quant
    Row::plain(0b0000_10, 6, true, false, true, true, false), // Bwd, Coded, Quant
    Row::plain(0b0000_01, 6, true, false, false, false, true), // Intra, Quant
];

/// Table B-5 — `macroblock_type` in I-pictures with spatial
/// scalability.
///
/// Columns after `intra` are `spatial_temporal_weight_code_flag`
/// (`stwcf`) and the permitted `spatial_temporal_weight_class`.
///
/// ```text
/// VLC    quant fwd bwd pat intra stwcf  class  Description
/// 1       0     0   0   1   0     0     4      Coded, Compatible
/// 01      1     0   0   1   0     0     4      Coded, Compatible, Quant
/// 0011    0     0   0   0   1     0     0      Intra
/// 0010    1     0   0   0   1     0     0      Intra, Quant
/// 0001    0     0   0   0   0     0     4      Not Coded, Compatible
/// ```
const TABLE_B5_I_SPATIAL: &[Row] = &[
    //             code      bits quant fwd    bwd    pat    intra  stwcf  class
    Row::scalable(0b1, 1, false, false, false, true, false, false, Some(4)),
    Row::scalable(0b01, 2, true, false, false, true, false, false, Some(4)),
    Row::scalable(0b0011, 4, false, false, false, false, true, false, Some(0)),
    Row::scalable(0b0010, 4, true, false, false, false, true, false, Some(0)),
    Row::scalable(0b0001, 4, false, false, false, false, false, false, Some(4)),
];

/// Table B-6 — `macroblock_type` in P-pictures with spatial
/// scalability.
///
/// ```text
/// VLC       quant fwd bwd pat intra stwcf  class    Description
/// 10         0     1   0   1   0     0     0        MC, Coded
/// 011        0     1   0   1   0     1     1,2,3    MC, Coded, Compatible
/// 0000 100   0     0   0   1   0     0     0        No MC, Coded
/// 0001 11    0     0   0   1   0     1     1,2,3    No MC, Coded, Compatible
/// 0010       0     1   0   0   0     0     0        MC, Not Coded
/// 0000 111   0     0   0   0   1     0     0        Intra
/// 0011       0     1   0   0   0     1     1,2,3    MC, Not coded, Compatible
/// 010        1     1   0   1   0     0     0        MC, Coded, Quant
/// 0001 00    1     0   0   1   0     0     0        No MC, Coded, Quant
/// 0000 110   1     0   0   0   1     0     0        Intra, Quant
/// 11         1     1   0   1   0     1     1,2,3    MC, Coded, Compatible, Quant
/// 0001 01    1     0   0   1   0     1     1,2,3    No MC, Coded, Compatible, Quant
/// 0001 10    0     0   0   0   0     1     1,2,3    No MC, Not Coded, Compatible
/// 0000 101   0     0   0   1   0     0     4        Coded, Compatible
/// 0000 010   1     0   0   1   0     0     4        Coded, Compatible, Quant
/// 0000 011   0     0   0   0   0     0     4        Not Coded, Compatible
/// ```
const TABLE_B6_P_SPATIAL: &[Row] = &[
    //             code         bits quant fwd    bwd    pat    intra  stwcf  class
    Row::scalable(0b10, 2, false, true, false, true, false, false, Some(0)),
    Row::scalable(0b011, 3, false, true, false, true, false, true, None),
    Row::scalable(
        0b0000_100,
        7,
        false,
        false,
        false,
        true,
        false,
        false,
        Some(0),
    ),
    Row::scalable(0b0001_11, 6, false, false, false, true, false, true, None),
    Row::scalable(0b0010, 4, false, true, false, false, false, false, Some(0)),
    Row::scalable(
        0b0000_111,
        7,
        false,
        false,
        false,
        false,
        true,
        false,
        Some(0),
    ),
    Row::scalable(0b0011, 4, false, true, false, false, false, true, None),
    Row::scalable(0b010, 3, true, true, false, true, false, false, Some(0)),
    Row::scalable(
        0b0001_00,
        6,
        true,
        false,
        false,
        true,
        false,
        false,
        Some(0),
    ),
    Row::scalable(
        0b0000_110,
        7,
        true,
        false,
        false,
        false,
        true,
        false,
        Some(0),
    ),
    Row::scalable(0b11, 2, true, true, false, true, false, true, None),
    Row::scalable(0b0001_01, 6, true, false, false, true, false, true, None),
    Row::scalable(0b0001_10, 6, false, false, false, false, false, true, None),
    Row::scalable(
        0b0000_101,
        7,
        false,
        false,
        false,
        true,
        false,
        false,
        Some(4),
    ),
    Row::scalable(
        0b0000_010,
        7,
        true,
        false,
        false,
        true,
        false,
        false,
        Some(4),
    ),
    Row::scalable(
        0b0000_011,
        7,
        false,
        false,
        false,
        false,
        false,
        false,
        Some(4),
    ),
];

/// Table B-7 — `macroblock_type` in B-pictures with spatial
/// scalability.
///
/// ```text
/// VLC         quant fwd bwd pat intra stwcf class   Description
/// 10           0     1   1   0   0     0    0       Interp, Not coded
/// 11           0     1   1   1   0     0    0       Interp, Coded
/// 010          0     0   1   0   0     0    0       Back, Not coded
/// 011          0     0   1   1   0     0    0       Back, Coded
/// 0010         0     1   0   0   0     0    0       For, Not coded
/// 0011         0     1   0   1   0     0    0       For, Coded
/// 0001 10      0     0   1   0   0     1    1,2,3   Back, Not Coded, Compatible
/// 0001 11      0     0   1   1   0     1    1,2,3   Back, Coded, Compatible
/// 0001 00      0     1   0   0   0     1    1,2,3   For, Not Coded, Compatible
/// 0001 01      0     1   0   1   0     1    1,2,3   For, Coded, Compatible
/// 0000 110     0     0   0   0   1     0    0       Intra
/// 0000 111     1     1   1   1   0     0    0       Interp, Coded, Quant
/// 0000 100     1     1   0   1   0     0    0       For, Coded, Quant
/// 0000 101     1     0   1   1   0     0    0       Back, Coded, Quant
/// 0000 0100    1     0   0   0   1     0    0       Intra, Quant
/// 0000 0101    1     1   0   1   0     1    1,2,3   For, Coded, Compatible, Quant
/// 0000 0110 0  1     0   1   1   0     1    1,2,3   Back, Coded, Compatible, Quant
/// 0000 0111 0  0     0   0   0   0     0    4       Not Coded, Compatible
/// 0000 0110 1  1     0   0   1   0     0    4       Coded, Compatible, Quant
/// 0000 0111 1  0     0   0   1   0     0    4       Coded, Compatible
/// ```
const TABLE_B7_B_SPATIAL: &[Row] = &[
    //             code          bits quant fwd    bwd    pat    intra  stwcf  class
    Row::scalable(0b10, 2, false, true, true, false, false, false, Some(0)),
    Row::scalable(0b11, 2, false, true, true, true, false, false, Some(0)),
    Row::scalable(0b010, 3, false, false, true, false, false, false, Some(0)),
    Row::scalable(0b011, 3, false, false, true, true, false, false, Some(0)),
    Row::scalable(0b0010, 4, false, true, false, false, false, false, Some(0)),
    Row::scalable(0b0011, 4, false, true, false, true, false, false, Some(0)),
    Row::scalable(0b0001_10, 6, false, false, true, false, false, true, None),
    Row::scalable(0b0001_11, 6, false, false, true, true, false, true, None),
    Row::scalable(0b0001_00, 6, false, true, false, false, false, true, None),
    Row::scalable(0b0001_01, 6, false, true, false, true, false, true, None),
    Row::scalable(
        0b0000_110,
        7,
        false,
        false,
        false,
        false,
        true,
        false,
        Some(0),
    ),
    Row::scalable(0b0000_111, 7, true, true, true, true, false, false, Some(0)),
    Row::scalable(
        0b0000_100,
        7,
        true,
        true,
        false,
        true,
        false,
        false,
        Some(0),
    ),
    Row::scalable(
        0b0000_101,
        7,
        true,
        false,
        true,
        true,
        false,
        false,
        Some(0),
    ),
    Row::scalable(
        0b0000_0100,
        8,
        true,
        false,
        false,
        false,
        true,
        false,
        Some(0),
    ),
    Row::scalable(0b0000_0101, 8, true, true, false, true, false, true, None),
    Row::scalable(0b0000_0110_0, 9, true, false, true, true, false, true, None),
    Row::scalable(
        0b0000_0111_0,
        9,
        false,
        false,
        false,
        false,
        false,
        false,
        Some(4),
    ),
    Row::scalable(
        0b0000_0110_1,
        9,
        true,
        false,
        false,
        true,
        false,
        false,
        Some(4),
    ),
    Row::scalable(
        0b0000_0111_1,
        9,
        false,
        false,
        false,
        true,
        false,
        false,
        Some(4),
    ),
];

/// Table B-8 — `macroblock_type` in I-, P- and B-pictures with SNR
/// scalability. The same three codewords serve every picture type
/// (the NOTE in Annex B: "There is no differentiation between picture
/// types, since macroblocks are processed identically"). The
/// `spatial_temporal_weight_code_flag` is always `0`; the NOTE under
/// the table records that this table never sets it.
///
/// ```text
/// VLC   quant fwd bwd pat intra stwcf class  Description
/// 1      0     0   0   1   0     0     0      Coded
/// 01     1     0   0   1   0     0     0      Coded, Quant
/// 001    0     0   0   0   0     0     0      Not Coded
/// ```
const TABLE_B8_SNR: &[Row] = &[
    //          code   bits quant fwd    bwd    pat    intra
    Row::plain(0b1, 1, false, false, false, true, false), // Coded
    Row::plain(0b01, 2, true, false, false, true, false), // Coded, Quant
    Row::plain(0b001, 3, false, false, false, false, false), // Not Coded
];

/// Which Annex B `macroblock_type` table family applies, per Table
/// 6-10. The picture-type variants of each family are resolved inside
/// [`table_for`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacroblockTypeTable {
    /// Tables B-2 / B-3 / B-4 — the non-scalable tables. Selected when
    /// no `sequence_scalable_extension()` is present, for
    /// `data partitioning` and `temporal scalability`, and for a
    /// spatial-scalable sequence whose current picture carries no
    /// `picture_spatial_scalable_extension()` (Table 6-10).
    NonScalable,
    /// Tables B-5 / B-6 / B-7 — spatial scalability, selected when
    /// `scalable_mode == spatial scalability` and the current picture
    /// carries a `picture_spatial_scalable_extension()` (Table 6-10).
    SpatialScalable,
    /// Table B-8 — SNR scalability (Table 6-10). One codeword set for
    /// every picture type.
    SnrScalable,
}

impl MacroblockTypeTable {
    /// Resolve the §6.2.5.1 / Table 6-10 table family from the three
    /// inputs that drive the selection:
    ///
    /// * `scalable_mode` — `None` when no `sequence_scalable_extension()`
    ///   is present; otherwise the 2-bit `scalable_mode` code (`00` =
    ///   data partitioning, `01` = spatial, `10` = SNR, `11` =
    ///   temporal) from §6.3.5 Table 6-10.
    /// * `picture_spatial_scalable_extension_present` — whether the
    ///   current picture carries a `picture_spatial_scalable_extension()`.
    ///   Only consulted for the spatial-scalability mode.
    ///
    /// Per Table 6-10 a spatial-scalable sequence whose current picture
    /// has no `picture_spatial_scalable_extension()` is decoded with
    /// the non-scalable tables ("that picture shall be decoded in a
    /// non-scalable manner").
    pub fn select(
        scalable_mode: Option<u8>,
        picture_spatial_scalable_extension_present: bool,
    ) -> Self {
        match scalable_mode {
            // No sequence_scalable_extension(): always non-scalable.
            None => Self::NonScalable,
            // 00 data partitioning, 11 temporal scalability → B-2/B-3/B-4.
            Some(0b00) | Some(0b11) => Self::NonScalable,
            // 01 spatial scalability: B-5/B-6/B-7 only when the picture
            // carries the spatial-scalable extension; otherwise
            // non-scalable.
            Some(0b01) => {
                if picture_spatial_scalable_extension_present {
                    Self::SpatialScalable
                } else {
                    Self::NonScalable
                }
            }
            // 10 SNR scalability → B-8.
            Some(0b10) => Self::SnrScalable,
            // scalable_mode is a 2-bit field; no other value is reachable.
            Some(_) => Self::NonScalable,
        }
    }
}

/// Select the `macroblock_type` row table for a `(table family,
/// picture coding type)` pair per Table 6-10 (plus the ISO/IEC
/// 11172-2 Table B.2d single-row set for dc intra-coded pictures).
fn table_for(
    table: MacroblockTypeTable,
    picture_coding_type: PictureCodingType,
) -> Result<&'static [Row]> {
    Ok(match table {
        MacroblockTypeTable::NonScalable => match picture_coding_type {
            PictureCodingType::Intra => TABLE_B2_I,
            PictureCodingType::Predictive => TABLE_B3_P,
            PictureCodingType::Bidirectional => TABLE_B4_B,
            PictureCodingType::DcIntra => TABLE_B2D_D,
        },
        MacroblockTypeTable::SpatialScalable => match picture_coding_type {
            PictureCodingType::Intra => TABLE_B5_I_SPATIAL,
            PictureCodingType::Predictive => TABLE_B6_P_SPATIAL,
            PictureCodingType::Bidirectional => TABLE_B7_B_SPATIAL,
            // D-pictures exist only in ISO/IEC 11172-2, which has no
            // scalability — no Table 6-10 row selects this pairing.
            PictureCodingType::DcIntra => {
                return Err(Error::InvalidBitstream(
                    "macroblock_type: D-pictures do not occur in scalable ISO/IEC 13818-2 streams (Table 6-12)",
                ));
            }
        },
        // Table B-8 is picture-type-independent.
        MacroblockTypeTable::SnrScalable => TABLE_B8_SNR,
    })
}

/// Widths to probe for a given table family, longest-first, so a
/// shorter codeword can never be matched on the high bits of a longer
/// one. The non-scalable / SNR tables top out at 6 bits; the spatial
/// tables (B-7) reach 9 bits.
fn widths_for(table: MacroblockTypeTable) -> &'static [u8] {
    match table {
        MacroblockTypeTable::NonScalable | MacroblockTypeTable::SnrScalable => &[6, 5, 4, 3, 2, 1],
        MacroblockTypeTable::SpatialScalable => &[9, 8, 7, 6, 5, 4, 3, 2, 1],
    }
}

/// Walk the selected table longest-first so a shorter codeword can
/// never be matched on the high bits of a longer one.
fn match_row(br: &mut BitReader<'_>, table: &'static [Row], widths: &[u8]) -> Result<Row> {
    for &width in widths {
        if br.bits_remaining() < u64::from(width) {
            continue;
        }
        let peeked = br
            .peek_u32(u32::from(width))
            .map_err(|_| Error::ShortHeader)? as u16;
        for &row in table.iter().filter(|r| r.bits == width) {
            if row.code == peeked {
                br.consume(u32::from(width))
                    .map_err(|_| Error::ShortHeader)?;
                return Ok(row);
            }
        }
    }
    Err(Error::InvalidBitstream(
        "macroblock_type: no Annex B (B-2 .. B-8) codeword matches the bit prefix (§6.2.5.1)",
    ))
}

impl MacroblockType {
    /// Parse one `macroblock_type` VLC starting at the current
    /// position of `br`, selecting the table from
    /// `picture_coding_type` per Table 6-10 (non-scalable streams).
    /// Consumes from `br` on success.
    ///
    /// Errors:
    /// * [`Error::InvalidBitstream`] if no codeword in the selected
    ///   table matches the upcoming bits.
    /// * [`Error::ShortHeader`] if the bitstream ends before a full
    ///   codeword could be read.
    pub fn parse(br: &mut BitReader<'_>, picture_coding_type: PictureCodingType) -> Result<Self> {
        Self::parse_with_table(br, picture_coding_type, MacroblockTypeTable::NonScalable)
    }

    /// Parse one `macroblock_type` VLC starting at the current position
    /// of `br`, using an explicit [`MacroblockTypeTable`] family
    /// (Table 6-10). Use [`MacroblockTypeTable::select`] to derive the
    /// family from `scalable_mode` and the
    /// `picture_spatial_scalable_extension()`-present flag, then pass it
    /// here. [`MacroblockType::parse`] is the
    /// [`MacroblockTypeTable::NonScalable`] shorthand.
    ///
    /// Consumes from `br` on success.
    ///
    /// Errors:
    /// * [`Error::InvalidBitstream`] if no codeword in the selected
    ///   table matches the upcoming bits.
    /// * [`Error::ShortHeader`] if the bitstream ends before a full
    ///   codeword could be read.
    pub fn parse_with_table(
        br: &mut BitReader<'_>,
        picture_coding_type: PictureCodingType,
        table: MacroblockTypeTable,
    ) -> Result<Self> {
        let rows = table_for(table, picture_coding_type)?;
        let row = match_row(br, rows, widths_for(table))?;
        Ok(Self {
            macroblock_quant: row.quant,
            macroblock_motion_forward: row.fwd,
            macroblock_motion_backward: row.bwd,
            macroblock_pattern: row.pattern,
            macroblock_intra: row.intra,
            spatial_temporal_weight_code_flag: row.stwcf,
            spatial_temporal_weight_class: row.weight_class,
            bit_position_after: br.bit_position(),
        })
    }
}


