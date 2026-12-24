//! §7.3.5 / Table 7-2 — per-8×8-block inverse-transform selection.
//!
//! Once the inverse-quantised coefficient block `F[v][u]` (laid out in the
//! `PQF[v][u]` packing produced by the §7.4.2 modified inverse scan) is
//! ready, the decoder must decide *which* inverse transform reconverts it
//! to the texture `f[y][x]`. ISO/IEC 14496-2:2004 §7.3.5 specifies three
//! transforms and the decision rule that picks between them (Table 7-2):
//!
//! * the textbook 8×8 inverse DCT (Annex A §A.1 / [`crate::idct::idct_8x8`]),
//! * the inverse shape-adaptive DCT (Annex A §A.3.2 /
//!   [`crate::inverse_sadct::inverse_sadct`]),
//! * the inverse ∆DC-SA-DCT (Annex A §A.4.2 /
//!   [`crate::inverse_sadct::inverse_delta_dc_sadct`]).
//!
//! Until this module, all three transform bodies existed but the §7.3.5
//! decision that routes a given block to one of them was unwritten. This
//! module is that routing: it transcribes Table 7-2 into [`select_transform`]
//! and applies the chosen transform in [`inverse_transform_block`].
//!
//! ## Table 7-2 (verbatim decision rule)
//!
//! | decision rule | DCT tool |
//! | --- | --- |
//! | `(video_object_layer_shape == "rectangular") \|\| (sadct_disable == 1) \|\| (opaque_pels == 64)` | 8×8-DCT |
//! | `(video_object_layer_shape != "rectangular") && (sadct_disable == 0) && (opaque_pels < 64) && (vop_coding_type != "B") && ((derived_mb_type == 3) \|\| (derived_mb_type == 4))` | ∆DC-SA-DCT |
//! | `(video_object_layer_shape != "rectangular") && (sadct_disable == 0) && (opaque_pels < 64) && (((vop_coding_type == "P") && (derived_mb_type != 3) && (derived_mb_type != 4)) \|\| (vop_coding_type == "B"))` | SA-DCT |
//!
//! The first row's `opaque_pels == 64` clause subsumes the common
//! rectangular / fully-opaque case onto the plain 8×8-DCT regardless of
//! `sadct_disable`. The remaining two rows partition the `opaque_pels < 64`
//! non-rectangular `sadct_disable == 0` space by VOP coding type and
//! `derived_mb_type`:
//!
//! * ∆DC-SA-DCT applies to **intra** blocks (`derived_mb_type ∈ {3, 4}`,
//!   i.e. [`DerivedMbType::Intra`] / [`DerivedMbType::IntraQ`]) of a
//!   non-B VOP — the extended SA-DCT that carries the block mean as a
//!   re-scaled DC term (Annex A §A.4.2).
//! * SA-DCT applies to **inter** blocks of a P-VOP (`derived_mb_type ∉
//!   {3, 4}`) and to **every** block of a B-VOP — the plain shape-adaptive
//!   transform (Annex A §A.3.2).
//!
//! Note that a B-VOP intra block (the `vop_coding_type == "B"` arm of the
//! SA-DCT row) takes plain SA-DCT, **not** ∆DC-SA-DCT: the ∆DC variant is
//! gated on `vop_coding_type != "B"`. The two rows are mutually exclusive
//! and jointly exhaustive over the `opaque_pels < 64` non-rectangular
//! `sadct_disable == 0` space, so the selection is total.
//!
//! ## References
//!
//! * §7.3.5 / Table 7-2 — the decision rule (ISO/IEC 14496-2:2004).
//! * Annex A §A.1 — the 8×8 inverse DCT.
//! * Annex A §A.3.2 — the inverse SA-DCT.
//! * Annex A §A.4.2 — the inverse ∆DC-SA-DCT.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::idct::idct_8x8;
use crate::inverse_sadct::{inverse_delta_dc_sadct, inverse_sadct};
use crate::macroblock::DerivedMbType;
use crate::sample_padding::SamplePresence;
use crate::vop::VopCodingType;

/// `video_object_layer_shape == "rectangular"` (Table 6-16 value `0`).
///
/// The §7.3.5 decision only distinguishes rectangular from non-rectangular,
/// so the full Table 6-16 value is reduced to this boolean at the call
/// site. Round 2's VOL parser stores the raw `u8`; rectangular is `0`.
pub const SHAPE_RECTANGULAR: u8 = 0;

/// The three §7.3.5 inverse transforms a block may be routed to.
///
/// The variants correspond one-to-one to the "DCT tool" column of
/// Table 7-2 and to the three transform bodies already implemented in
/// the crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InverseTransform {
    /// The textbook 8×8 inverse DCT (Annex A §A.1).
    ///
    /// Selected for rectangular VOLs, `sadct_disable == 1`, or any block
    /// whose 64 pels are all opaque — Table 7-2 row 1.
    Dct8x8,
    /// The inverse shape-adaptive DCT (Annex A §A.3.2).
    ///
    /// Selected for `opaque_pels < 64` blocks of a non-rectangular
    /// `sadct_disable == 0` VOL that are either inter blocks of a P-VOP or
    /// any block of a B-VOP — Table 7-2 row 3.
    Sadct,
    /// The inverse ∆DC-SA-DCT (Annex A §A.4.2).
    ///
    /// Selected for `opaque_pels < 64` intra blocks (`derived_mb_type ∈
    /// {3, 4}`) of a non-B, non-rectangular `sadct_disable == 0` VOL —
    /// Table 7-2 row 2.
    DeltaDcSadct,
}

/// The inputs to the §7.3.5 / Table 7-2 decision rule.
///
/// Every field is a header- or shape-derived quantity already produced
/// upstream in the decode pipeline:
///
/// * `shape` and `sadct_disable` come from the VOL header
///   ([`crate::vol::VolHeader::video_object_layer_shape`] reduced via
///   [`SHAPE_RECTANGULAR`], and the §6.2.3 `sadct_disable` flag);
/// * `coding_type` comes from the VOP header
///   ([`crate::vop::VopCodingType`]);
/// * `derived_mb_type` comes from the macroblock layer
///   ([`crate::macroblock::DerivedMbType`]);
/// * `opaque_pels` is the §7.4.2 / Annex A §A.3.2 count of opaque samples
///   in the 8×8 block, derived from the decoded binary shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransformSelection {
    /// Whether the VOL is rectangular (Table 6-16 value `0`).
    ///
    /// `true` forces the 8×8-DCT row of Table 7-2 unconditionally; the
    /// SA-DCT family only exists for non-rectangular (arbitrary-shape)
    /// VOLs.
    pub rectangular: bool,
    /// The §6.2.3 `sadct_disable` flag. `true` (the spec's `== 1`) forces
    /// the 8×8-DCT for all blocks; `false` enables the adaptive family.
    pub sadct_disable: bool,
    /// The §6.3.5 `vop_coding_type` of the current VOP.
    pub coding_type: VopCodingType,
    /// The §6.3.6 `derived_mb_type` of the macroblock owning the block.
    /// `None` is treated as a non-intra inter type (the B-VOP / skipped
    /// case carries no `mcbpc`-derived type); see [`select_transform`].
    pub derived_mb_type: Option<DerivedMbType>,
    /// `opaque_pels` — the count of opaque samples in the 8×8 block,
    /// `0..=64`. `64` means the block is fully opaque.
    pub opaque_pels: u8,
}

/// Apply Table 7-2 and return the chosen inverse transform.
///
/// The three rows are evaluated in spec order. The first row is the
/// "fall-through to plain DCT" predicate (`rectangular || sadct_disable ||
/// opaque_pels == 64`); when it holds, the SA-DCT family does not apply.
/// Only when it fails — a non-rectangular `sadct_disable == 0` block with
/// `opaque_pels < 64` — do rows 2 and 3 partition the choice by VOP coding
/// type and `derived_mb_type`.
///
/// ## `derived_mb_type` treatment
///
/// Table 7-2 references `derived_mb_type == 3` / `== 4` (intra / intra+Q).
/// `DerivedMbType::value` returns exactly those integers for the intra
/// variants, so the predicate is expressed against
/// [`DerivedMbType::is_intra`]. A `None` `derived_mb_type` (a block whose
/// macroblock carries no decoded type, e.g. a not-coded / skipped MB) is
/// treated as non-intra: such a block carries no texture to transform,
/// but should it be routed here it falls to the inter SA-DCT arm rather
/// than the intra ∆DC arm, matching the `derived_mb_type != 3 && != 4`
/// branch.
///
/// ## Totality
///
/// For a non-rectangular `sadct_disable == 0` `opaque_pels < 64` block the
/// two SA-DCT rows are exhaustive: a non-B intra block takes ∆DC-SA-DCT
/// (row 2), and everything else — P-VOP inter, B-VOP intra, B-VOP inter —
/// takes SA-DCT (row 3). The I-VOP case cannot reach here, because an
/// arbitrary-shape I-VOP block with `opaque_pels < 64` is intra and
/// `vop_coding_type != "B"`, hence ∆DC-SA-DCT.
pub fn select_transform(sel: &TransformSelection) -> InverseTransform {
    // Table 7-2, row 1 — the plain 8×8-DCT predicate.
    if sel.rectangular || sel.sadct_disable || sel.opaque_pels == 64 {
        return InverseTransform::Dct8x8;
    }

    // From here: non-rectangular, sadct_disable == 0, opaque_pels < 64.
    let is_intra = sel
        .derived_mb_type
        .map(DerivedMbType::is_intra)
        .unwrap_or(false);

    // Table 7-2, row 2 — ∆DC-SA-DCT: intra block of a non-B VOP.
    if sel.coding_type != VopCodingType::B && is_intra {
        return InverseTransform::DeltaDcSadct;
    }

    // Table 7-2, row 3 — SA-DCT: P-VOP inter block, or any B-VOP block.
    InverseTransform::Sadct
}

/// Apply the §7.3.5-selected inverse transform to one 8×8 coefficient
/// block, returning the texture `f[y][x]`.
///
/// `pqf` is the inverse-quantised coefficient block `F[v][u]` in the
/// `PQF[v][u]` packing (rectangular path: the natural row/column layout
/// after the §7.4.1 inverse scan; SA-DCT path: the §7.4.2 modified
/// inverse-scan packing). `f_shape` is the decoded binary shape of the
/// block — required by both SA-DCT bodies and ignored by the plain DCT.
///
/// The return value is the raw inverse-transform output, *before* the
/// §7.3 prediction add and the §7.3 step-3 display clip — exactly what
/// [`crate::idct::idct_8x8`], [`crate::inverse_sadct::inverse_sadct`] and
/// [`crate::inverse_sadct::inverse_delta_dc_sadct`] each return. The
/// plain-DCT arm applies the §7.4.5 `[-2^bpp, 2^bpp-1]` saturation (it is
/// intrinsic to [`idct_8x8`]); the two SA-DCT arms return the rounded
/// transform output unsaturated, matching their respective Annex A
/// definitions.
pub fn inverse_transform_block(
    transform: InverseTransform,
    pqf: &[[i32; 8]; 8],
    f_shape: &[[SamplePresence; 8]; 8],
    bits_per_pixel: u32,
) -> [[i32; 8]; 8] {
    match transform {
        InverseTransform::Dct8x8 => idct_8x8(pqf, bits_per_pixel),
        InverseTransform::Sadct => inverse_sadct(pqf, f_shape),
        InverseTransform::DeltaDcSadct => inverse_delta_dc_sadct(pqf, f_shape),
    }
}

/// Convenience: select via Table 7-2 and apply the chosen transform in one
/// call.
///
/// Equivalent to `inverse_transform_block(select_transform(sel), pqf,
/// f_shape, bits_per_pixel)`; useful at the per-block reconstruction site
/// where the selection inputs and the coefficient block are both in hand.
pub fn select_and_inverse_transform(
    sel: &TransformSelection,
    pqf: &[[i32; 8]; 8],
    f_shape: &[[SamplePresence; 8]; 8],
    bits_per_pixel: u32,
) -> [[i32; 8]; 8] {
    inverse_transform_block(select_transform(sel), pqf, f_shape, bits_per_pixel)
}


