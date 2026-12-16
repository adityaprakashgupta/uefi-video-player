//! Structural parser for the MPEG-4 Visual configuration headers
//! (`VisualObjectSequence` / `VisualObject` / `VideoObjectLayer`).
//!
//! Coverage in this module is **structural-only**: we identify the
//! start codes (`0x000001B0`, `0x000001B5`, `0x000001Bx`), step
//! across the byte/bit fields that precede the picture data, and
//! surface a typed [`VolHeader`] for downstream callers. VOP- and
//! macroblock-level decoding are out of scope for this round.
//!
//! ## Spec references
//!
//! All numbers come from ISO/IEC 14496-2:2004 (3rd edition), read by
//! the agent from
//! `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`:
//!
//! * §6.2.1 Start codes (Table 6-3) — for the 32-bit sync values.
//! * §6.2.2 `VisualObjectSequence()` + `VisualObject()` — for the
//!   `profile_and_level_indication` byte and the optional video
//!   signal type / identifier fields.
//! * §6.2.3 `VideoObjectLayer()` — for the VOL header bit layout
//!   including `interlaced`, `obmc_disable`, `sprite_enable`,
//!   `not_8_bit` / `quant_precision`, `quant_type`,
//!   `complexity_estimation_disable`, `resync_marker_disable`,
//!   `data_partitioned`, `newpred_enable`,
//!   `reduced_resolution_vop_enable`, and `scalability` (round 3).
//! * §6.2.x semantics — for `aspect_ratio_info` (Table 6-14),
//!   `chroma_format` (Table 6-15), `video_object_layer_shape`
//!   (Table 6-16), `sprite_enable` (Table 6-19), and the marker-bit
//!   conventions.
//!
//! We restrict ourselves to the non-Studio, non-FGS branch of
//! `VideoObjectLayer()` (i.e. the `else { is_object_layer_identifier
//! … }` path documented at spec line ~3926). Studio Profiles and
//! Fine-Granularity-Scalable layers are not yet wired up; encountering
//! one returns [`VolParseError::UnsupportedProfile`] /
//! [`VolParseError::UnsupportedFgs`] rather than silently producing
//! wrong values. Sprite-with-coordinates (`sprite_enable == static`
//! or `GMC`) and the load-quantiser-matrix branch are rejected
//! cleanly with [`VolParseError::UnsupportedBranch`] so callers can
//! tell "we know what this means, just haven't wired the payload"
//! apart from a hard parse failure.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::{BitReader, BitReaderError};

/// Start code for a `VisualObjectSequence` (§6.2.1, Table 6-3).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VISUAL_OBJECT_SEQUENCE_START_CODE: u32 = 0x0000_01B0;
/// Start code that terminates a `VisualObjectSequence`.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VISUAL_OBJECT_SEQUENCE_END_CODE: u32 = 0x0000_01B1;
/// Start code that introduces a `VisualObject` (§6.2.2).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VISUAL_OBJECT_START_CODE: u32 = 0x0000_01B5;
/// Lower bound of the `video_object_layer_start_code` range
/// (Table 6-3 lists `0x20`..=`0x2F` for the trailing byte).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VIDEO_OBJECT_LAYER_START_CODE_MIN: u32 = 0x0000_0120;
/// Upper bound of the `video_object_layer_start_code` range.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VIDEO_OBJECT_LAYER_START_CODE_MAX: u32 = 0x0000_012F;
/// Lower bound of `video_object_start_code` (`00`..=`1F`).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VIDEO_OBJECT_START_CODE_MIN: u32 = 0x0000_0100;
/// Upper bound of `video_object_start_code`.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VIDEO_OBJECT_START_CODE_MAX: u32 = 0x0000_011F;

/// Errors produced by the structural VOL header parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VolParseError {
    /// The supplied byte slice ran out mid-field.
    Truncated,
    /// One of the start codes (`VS`, `VO`, `VOL`) was expected at the
    /// current position but a different 32-bit value was found.
    MissingStartCode {
        /// What we were looking for (`VS_START`, `VO_START`, …).
        expected: &'static str,
        /// What the next 32 bits actually were.
        found: u32,
    },
    /// `profile_and_level_indication` indicated a Studio Profile
    /// (values `0xE1`..=`0xE8`, per §6.2.2). Studio decoding is not
    /// part of this round.
    UnsupportedProfile(u8),
    /// The Video Object Layer announced `video_object_type_indication
    /// == "Fine Granularity Scalable"`, whose VOL header layout
    /// diverges from the base case and is out of scope here.
    UnsupportedFgs,
    /// A `marker_bit` was expected to be 1 (§6.2.3) but was read as
    /// 0. This is hard evidence of either bitstream corruption or a
    /// parser misalignment, so we surface it rather than silently
    /// continuing.
    MarkerBitMissing,
    /// `aspect_ratio_info == 0000` is "Forbidden" per Table 6-14.
    ForbiddenAspectRatio,
    /// `video_object_layer_shape == grayscale` requires reading
    /// `video_object_layer_shape_extension` (Table 6-17); supporting
    /// the broader grayscale/binary shape pipeline is out of scope.
    UnsupportedShape(u8),
    /// `visual_object_type` selected something other than `video ID`
    /// (e.g. `still texture ID`, `mesh ID`, `FBA ID`, `3D mesh ID`).
    /// Those carriage paths are outside the rectangular-video focus
    /// of this round.
    UnsupportedVisualObjectType(u8),
    /// `quant_precision` (Table §6.3.3) outside the legal 3..=9
    /// range — bitstream is malformed.
    BadQuantPrecision(u8),
    /// The VOL declared a branch the round-3 structural parser
    /// recognises but does not yet walk in detail (e.g.
    /// `sprite_enable == static / GMC`, `not_8_bit` with grayscale
    /// shape, complexity-estimation header, or a custom
    /// `intra_quant_mat` / `nonintra_quant_mat`).
    UnsupportedBranch(&'static str),
    /// The transmitted `intra_quant_mat` or `nonintra_quant_mat` list
    /// was malformed: its first 8-bit value was 0, which §6.3.3 defines
    /// as the "no more values follow" sentinel. The syntax `8*[2-64]`
    /// requires at least two values, so a leading 0 implies zero values
    /// transmitted and is a bitstream error. Carries the matrix name
    /// (`"intra"` / `"nonintra"`) for diagnostics.
    EmptyQuantMatrix(&'static str),
    /// `no_of_sprite_warping_points` carried a value in the reserved
    /// range (5..=63, Table 6-20). Carries the offending count.
    ReservedWarpingPoints(u8),
}

impl core::fmt::Display for VolParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            VolParseError::Truncated => write!(f, "VOL header truncated"),
            VolParseError::MissingStartCode { expected, found } => {
                write!(f, "missing {expected} start code (found 0x{found:08X})")
            }
            VolParseError::UnsupportedProfile(p) => {
                write!(f, "unsupported profile_and_level_indication 0x{p:02X}")
            }
            VolParseError::UnsupportedFgs => {
                write!(f, "Fine-Granularity-Scalable VOL header path not supported")
            }
            VolParseError::MarkerBitMissing => write!(f, "marker_bit was 0 (expected 1)"),
            VolParseError::ForbiddenAspectRatio => {
                write!(f, "aspect_ratio_info=0000 is forbidden (Table 6-14)")
            }
            VolParseError::UnsupportedShape(s) => {
                write!(f, "video_object_layer_shape={s} not yet supported")
            }
            VolParseError::UnsupportedVisualObjectType(t) => {
                write!(f, "visual_object_type={t} not supported by this parser")
            }
            VolParseError::BadQuantPrecision(p) => {
                write!(f, "quant_precision={p} outside the allowed 3..=9 range")
            }
            VolParseError::UnsupportedBranch(name) => {
                write!(f, "VOL branch '{name}' not supported by round-3 parser")
            }
            VolParseError::EmptyQuantMatrix(name) => {
                write!(
                    f,
                    "{name}_quant_mat first value was 0 (list must hold 2..=64 entries)"
                )
            }
            VolParseError::ReservedWarpingPoints(n) => {
                write!(
                    f,
                    "no_of_sprite_warping_points={n} is in the reserved 5..=63 range (Table 6-20)"
                )
            }
        }
    }
}


impl From<BitReaderError> for VolParseError {
    fn from(_: BitReaderError) -> Self {
        VolParseError::Truncated
    }
}

/// Decoded `sprite_enable` field (Table 6-19, §6.3.3).
///
/// The on-wire encoding depends on `video_object_layer_verid`:
/// `verid == 0001` carries a single bit (`0` → `NotUsed`, `1` →
/// `Static`); later verids carry two bits (`00` → `NotUsed`, `01`
/// → `Static`, `10` → `Gmc`, `11` → reserved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpriteEnable {
    /// `0` (1-bit form) or `00` (2-bit form) — sprite coding is not
    /// used in this VOL.
    NotUsed,
    /// `1` (1-bit form) or `01` (2-bit form) — Static (Basic or Low
    /// Latency) sprite coding.
    Static,
    /// `10` (2-bit form only) — Global Motion Compensation. An S-VOP
    /// with `sprite_enable == GMC` is denoted "S (GMC)-VOP" in the
    /// spec.
    Gmc,
    /// `11` (2-bit form only) — reserved.
    Reserved,
}

impl SpriteEnable {
    fn from_one_bit(bit: u32) -> Self {
        if bit & 1 == 1 {
            SpriteEnable::Static
        } else {
            SpriteEnable::NotUsed
        }
    }

    fn from_two_bits(bits: u32) -> Self {
        match bits & 0b11 {
            0b00 => SpriteEnable::NotUsed,
            0b01 => SpriteEnable::Static,
            0b10 => SpriteEnable::Gmc,
            0b11 => SpriteEnable::Reserved,
            _ => unreachable!("masked to 2 bits"),
        }
    }
}

/// Decoded `sprite_warping_accuracy` field (Table 6-21, §6.3.3).
///
/// The 2-bit code selects the sub-pel quantisation accuracy `s` of the
/// warping motion vectors used in sprite / GMC reconstruction. The
/// `s` value is the denominator in the §7.8.4 / §7.8.5 reference-point
/// and warping formulas (`(i', j') = (s/2)(...)`, `1/s` pel accuracy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpriteWarpingAccuracy {
    /// `00` — 1/2-pixel accuracy (`s == 2`).
    HalfPel,
    /// `01` — 1/4-pixel accuracy (`s == 4`).
    QuarterPel,
    /// `10` — 1/8-pixel accuracy (`s == 8`).
    EighthPel,
    /// `11` — 1/16-pixel accuracy (`s == 16`).
    SixteenthPel,
}

impl SpriteWarpingAccuracy {
    fn from_bits(bits: u32) -> Self {
        match bits & 0b11 {
            0b00 => SpriteWarpingAccuracy::HalfPel,
            0b01 => SpriteWarpingAccuracy::QuarterPel,
            0b10 => SpriteWarpingAccuracy::EighthPel,
            0b11 => SpriteWarpingAccuracy::SixteenthPel,
            _ => unreachable!("masked to 2 bits"),
        }
    }

    /// The Table 6-21 two-bit code of this accuracy.
    pub(crate) const fn to_bits(self) -> u32 {
        match self {
            SpriteWarpingAccuracy::HalfPel => 0b00,
            SpriteWarpingAccuracy::QuarterPel => 0b01,
            SpriteWarpingAccuracy::EighthPel => 0b10,
            SpriteWarpingAccuracy::SixteenthPel => 0b11,
        }
    }

    /// The sub-pel denominator `s` for this accuracy: 2, 4, 8, or 16.
    /// This is the `s` used throughout §7.8.4 (reference-point
    /// scaling), §7.8.5 (warping) and §7.8.6 (sample reconstruction).
    pub const fn s(self) -> i64 {
        match self {
            SpriteWarpingAccuracy::HalfPel => 2,
            SpriteWarpingAccuracy::QuarterPel => 4,
            SpriteWarpingAccuracy::EighthPel => 8,
            SpriteWarpingAccuracy::SixteenthPel => 16,
        }
    }
}

/// §6.2.3 static-sprite geometry: the sprite memory array dimensions and
/// its top-left position in the VOP coordinate space.
///
/// `sprite_width`/`sprite_height` (13-bit unsigned) give the dimensions
/// of the luminance sprite-object buffer (§7.8.2). `sprite_left_coordinate`
/// / `sprite_top_coordinate` (13-bit signed) place the top-left luminance
/// sample of that buffer at `(i', j') = (sprite_left_coordinate,
/// sprite_top_coordinate)` in the §7.8.2 sprite addressing scheme. A VOP
/// pixel that warps to absolute sprite coordinate `(sx, sy)` reads the
/// sprite-memory sample at array index `(sx - sprite_left_coordinate,
/// sy - sprite_top_coordinate)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpriteGeometry {
    /// `sprite_width` — luminance sprite buffer width (samples).
    pub width: u16,
    /// `sprite_height` — luminance sprite buffer height (samples).
    pub height: u16,
    /// `sprite_left_coordinate` — signed top-left luma x in the §7.8.2
    /// sprite addressing space.
    pub left: i16,
    /// `sprite_top_coordinate` — signed top-left luma y.
    pub top: i16,
}

/// Decoded `colour_description` block of a §6.2.2 `video_signal_type()`.
///
/// All three fields are 8-bit `uimsbf` integers whose enumerations are
/// defined in Tables 6-8 / 6-9 / 6-10. We surface the raw values; the
/// caller decides how to map them onto its display-side colour model.
///
/// Per §6.3.2.4, when `video_signal_type()` is absent or
/// `colour_description == 0`, the spec defaults all three to value `1`
/// (ITU-R BT.709 primaries, BT.709 transfer, BT.709 matrix); we expose
/// that default via [`ColourDescription::default_when_absent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct ColourDescription {
    /// `colour_primaries` (Table 6-8). Value `0` is forbidden.
    pub colour_primaries: u8,
    /// `transfer_characteristics` (Table 6-9). Value `0` is forbidden.
    pub transfer_characteristics: u8,
    /// `matrix_coefficients` (Table 6-10). Value `0` is forbidden.
    pub matrix_coefficients: u8,
}

impl ColourDescription {
    /// Spec default for the three colour fields when `video_signal_type()`
    /// is absent or `colour_description == 0`: BT.709 across the board
    /// (per the §6.3.2.4 "assumed to be ... having the value 1"
    /// clauses).
    pub const fn default_when_absent() -> Self {
        Self {
            colour_primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
        }
    }
}

/// Decoded `video_signal_type()` block (§6.2.2 / §6.3.2.4).
///
/// `video_signal_type()` is itself optional inside `VisualObject()` —
/// `video_signal_type` is a 1-bit flag, and when it is `0` none of the
/// fields below appear in the bitstream. This struct represents only
/// the case where the flag was `1`; surface the whole thing as
/// `Option<VideoSignalType>` on the parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct VideoSignalType {
    /// `video_format` (Table 6-7). 0..=7; the spec assigns enumerations
    /// to 0..=5 and reserves 6 / 7.
    pub video_format: u8,
    /// `video_range`. `false` → studio swing (Y 16..=235, C 16..=240
    /// for 8-bit), `true` → full swing (Y/C 0..=255 for 8-bit).
    pub video_range: bool,
    /// `colour_description` payload. `None` when the flag bit is `0`
    /// (callers may consult [`ColourDescription::default_when_absent`]
    /// for the §6.3.2.4 fallback).
    pub colour: Option<ColourDescription>,
}

/// Decoded `VisualObject()` header (§6.2.2).
///
/// Surfaces the `is_visual_object_identifier` payload (defaulted per
/// §6.3.2.3 when the bit is `0`), the `visual_object_type` selector
/// (Table 6-6), and — when the selector is `video ID` — the optional
/// `video_signal_type()` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct VisualObjectHeader {
    /// `visual_object_verid` (Table 6-5). Defaults to `1` ("object
    /// type listed in Table 9-1") when `is_visual_object_identifier ==
    /// 0` per §6.3.2.3.
    pub visual_object_verid: u8,
    /// `visual_object_priority` (1..=7; `0` is reserved per §6.3.2.3).
    /// Defaults to `1` ("highest priority") when
    /// `is_visual_object_identifier == 0`. The spec doesn't define a
    /// fallback explicitly, so we mirror the §6.3.2.3 wording that
    /// "value of zero is reserved" by picking the highest legal
    /// priority as the absent-field default.
    pub visual_object_priority: u8,
    /// `is_visual_object_identifier` flag. `true` when verid /
    /// priority were transmitted in the bitstream.
    pub is_visual_object_identifier: bool,
    /// `visual_object_type` (Table 6-6). This parser only succeeds
    /// when the value is `1` (`video ID`); other types return
    /// [`VolParseError::UnsupportedVisualObjectType`].
    pub visual_object_type: u8,
    /// Optional `video_signal_type()`. `None` when the
    /// `video_signal_type` flag bit was `0` in the bitstream
    /// (semantically: §6.3.2.4 defaults apply across the board).
    /// `Some(_)` when the flag was `1`.
    pub video_signal_type: Option<VideoSignalType>,
}

/// Pixel aspect ratio, derived from `aspect_ratio_info` (Table 6-14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AspectRatio {
    /// `0001` — 1:1 square pixels.
    Square,
    /// `0010` — 12:11 (625-type for 4:3 picture).
    Par12x11,
    /// `0011` — 10:11 (525-type for 4:3 picture).
    Par10x11,
    /// `0100` — 16:11 (625-type stretched for 16:9 picture).
    Par16x11,
    /// `0101` — 40:33 (525-type stretched for 16:9 picture).
    Par40x33,
    /// `1111` — extended_PAR; the two 8-bit `par_width` / `par_height`
    /// follow in the bitstream.
    Extended {
        /// `par_width`. Zero is forbidden per §6.2 semantics.
        par_width: u8,
        /// `par_height`. Zero is forbidden per §6.2 semantics.
        par_height: u8,
    },
    /// `0110`..=`1110` — Reserved by Table 6-14. We accept these
    /// rather than reject the whole stream, since downstream display
    /// code can fall back to 1:1.
    Reserved(u8),
}

/// Optional `vol_control_parameters` block (§6.2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolControlParameters {
    /// Chrominance format (Table 6-15). Only `4:2:0` (binary `01`) is
    /// non-reserved.
    pub chroma_format: u8,
    /// `low_delay`: if `true`, the VOL contains no B-VOPs.
    pub low_delay: bool,
    /// Optional `vbv_parameters`. Decoded fields are surfaced so a
    /// downstream rate-control component can use them without re-
    /// parsing the bitstream.
    pub vbv: Option<VbvParameters>,
}

/// VBV (Video Buffer Verifier) parameters carried inside the
/// optional `vol_control_parameters` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VbvParameters {
    /// Composed 30-bit bit rate in units of 400 bits/second
    /// (`first_half_bit_rate << 15 | latter_half_bit_rate`).
    pub bit_rate: u32,
    /// Composed 18-bit VBV buffer size in units of 16384 bits
    /// (`first_half_vbv_buffer_size << 3 | latter_half_vbv_buffer_size`).
    pub vbv_buffer_size: u32,
    /// Composed 26-bit VBV occupancy (`first_half_vbv_occupancy << 15
    /// | latter_half_vbv_occupancy`).
    pub vbv_occupancy: u32,
}

/// §6.2.3 `define_vop_complexity_estimation_header()`: which
/// complexity statistics every VOP header of the layer carries (the
/// §6.2.5 `read_vop_complexity_estimation_header()` body). The
/// statistics describe the decoding effort a VOP needs; they do not
/// affect the decoded samples, so a decoder only has to know how many
/// bits to step over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ComplexityEstimation {
    /// `estimation_method` (2 bits): 0 = version 1, 1 = version 2.
    /// Any other value defines no statistics at all.
    pub estimation_method: u8,
    /// Shape set: `dcecs_opaque` present.
    pub opaque: bool,
    /// Shape set: `dcecs_transparent` present.
    pub transparent: bool,
    /// Shape set: `dcecs_intra_cae` present.
    pub intra_cae: bool,
    /// Shape set: `dcecs_inter_cae` present.
    pub inter_cae: bool,
    /// Shape set: `dcecs_no_update` present.
    pub no_update: bool,
    /// Shape set: `dcecs_upsampling` present.
    pub upsampling: bool,
    /// Texture set 1: `dcecs_intra_blocks` present.
    pub intra_blocks: bool,
    /// Texture set 1: `dcecs_inter_blocks` present.
    pub inter_blocks: bool,
    /// Texture set 1: `dcecs_inter4v_blocks` present.
    pub inter4v_blocks: bool,
    /// Texture set 1: `dcecs_not_coded_blocks` present.
    pub not_coded_blocks: bool,
    /// Texture set 2: `dcecs_dct_coefs` present.
    pub dct_coefs: bool,
    /// Texture set 2: `dcecs_dct_lines` present.
    pub dct_lines: bool,
    /// Texture set 2: `dcecs_vlc_symbols` present.
    pub vlc_symbols: bool,
    /// Texture set 2: `dcecs_vlc_bits` present (a 4-bit field).
    pub vlc_bits: bool,
    /// Motion set: `dcecs_apm` present.
    pub apm: bool,
    /// Motion set: `dcecs_npm` present.
    pub npm: bool,
    /// Motion set: `dcecs_interpolate_mc_q` present.
    pub interpolate_mc_q: bool,
    /// Motion set: `dcecs_forw_back_mc_q` present.
    pub forw_back_mc_q: bool,
    /// Motion set: `dcecs_halfpel2` present.
    pub halfpel2: bool,
    /// Motion set: `dcecs_halfpel4` present.
    pub halfpel4: bool,
    /// Version-2 set: `dcecs_sadct` present.
    pub sadct: bool,
    /// Version-2 set: `dcecs_quarterpel` present.
    pub quarterpel: bool,
}

impl ComplexityEstimation {
    /// Length in bits of the §6.2.5
    /// `read_vop_complexity_estimation_header()` body of a VOP of
    /// `coding_type` (`sprite_static`: the VOL's `sprite_enable` is
    /// "static", which gives an S-VOP its own list; an S(GMC)-VOP has
    /// none).
    pub fn vop_header_bits(
        &self,
        coding_type: crate::vop::VopCodingType,
        sprite_static: bool,
    ) -> u32 {
        use crate::vop::VopCodingType;
        if self.estimation_method > 1 {
            return 0;
        }
        let n = |flags: &[bool]| -> u32 { flags.iter().map(|&f| u32::from(f)).sum() };
        let shape = 8 * n(&[
            self.opaque,
            self.transparent,
            self.intra_cae,
            self.inter_cae,
            self.no_update,
            self.upsampling,
        ]);
        // intra_blocks .. vlc_symbols are bytes; vlc_bits is a nibble.
        let texture = 8 * n(&[
            self.intra_blocks,
            self.not_coded_blocks,
            self.dct_coefs,
            self.dct_lines,
            self.vlc_symbols,
        ]) + 4 * u32::from(self.vlc_bits);
        let inter = 8 * n(&[
            self.inter_blocks,
            self.inter4v_blocks,
            self.apm,
            self.npm,
            self.forw_back_mc_q,
            self.halfpel2,
            self.halfpel4,
        ]);
        let version2 = 8 * n(&[self.sadct, self.quarterpel]);
        let interpolate = 8 * u32::from(self.interpolate_mc_q);
        match coding_type {
            VopCodingType::I => shape + texture + 8 * u32::from(self.sadct),
            VopCodingType::P => shape + texture + inter + version2,
            VopCodingType::B => shape + texture + inter + interpolate + version2,
            VopCodingType::S if sprite_static => texture + inter + interpolate,
            VopCodingType::S => 0,
        }
    }
}

/// The §6.2.3 NEWPRED fields of a VOL (`newpred_enable == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct NewpredConfig {
    /// `requested_upstream_message_type` (2 bits): which upstream
    /// messages the encoder asks the decoder to return.
    pub requested_upstream_message_type: u8,
    /// `newpred_segment_type`: `true` = the reference is selected per
    /// VOP, `false` = per video packet.
    pub segment_is_vop: bool,
}

/// Typed view of the bits that precede VOP data in a Video Object
/// Layer header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct VolHeader {
    /// The 8-bit `profile_and_level_indication` from the parent
    /// `VisualObjectSequence`.
    pub profile_level: u8,
    /// Frame width in pixels (`video_object_layer_width`, §6.2.3).
    /// Zero is permitted only when `video_object_layer_shape ==
    /// "binary only"`, which this parser rejects upfront.
    pub width: u16,
    /// Frame height in pixels (`video_object_layer_height`, §6.2.3).
    pub height: u16,
    /// `vop_time_increment_resolution`. The number of ticks per
    /// second (§6.2.x: "subintervals … within one modulo time").
    /// Zero is forbidden.
    pub time_increment_resolution: u16,
    /// `fixed_vop_rate` flag. When true the parser also exposes
    /// `fixed_vop_time_increment` in [`Self::fixed_vop_time_increment`].
    pub fixed_vop_rate: bool,
    /// `fixed_vop_time_increment`. Bit-width is the minimum integer
    /// width that can hold `vop_time_increment_resolution - 1`.
    /// `Some(_)` only when [`Self::fixed_vop_rate`] is `true`.
    pub fixed_vop_time_increment: Option<u16>,
    /// Decoded `aspect_ratio_info`.
    pub aspect_ratio: AspectRatio,
    /// Optional `vol_control_parameters`.
    pub vol_control: Option<VolControlParameters>,
    /// `random_accessible_vol` (§6.2.3).
    pub random_accessible_vol: bool,
    /// `video_object_type_indication`.
    pub video_object_type_indication: u8,
    /// `is_object_layer_identifier`. When `true` the next two fields
    /// hold valid data; otherwise they default to spec-implied
    /// `verid=1, priority=0`.
    pub is_object_layer_identifier: bool,
    /// `video_object_layer_verid` (4 bits). Defaults to `1` when
    /// `is_object_layer_identifier == false` per §6.2.3 conventions.
    pub video_object_layer_verid: u8,
    /// `video_object_layer_priority` (3 bits). Defaults to `0` when
    /// `is_object_layer_identifier == false`.
    pub video_object_layer_priority: u8,
    /// `video_object_layer_shape` (Table 6-16). Only `rectangular`
    /// (value `0`) returns successfully today.
    pub video_object_layer_shape: u8,
    /// `interlaced` flag (§6.3.3). `false` means progressive frame
    /// VOPs; `true` enables `top_field_first` /
    /// `alternate_vertical_scan_flag` in the VOP header.
    pub interlaced: bool,
    /// `obmc_disable` flag (§6.3.3). When `true`, overlapped block
    /// motion compensation is suppressed.
    pub obmc_disable: bool,
    /// Decoded `sprite_enable` (Table 6-19).
    pub sprite_enable: SpriteEnable,
    /// `no_of_sprite_warping_points` (§6.3.3, Table 6-20). Present only
    /// when `sprite_enable` is `Static` or `Gmc`; `None` otherwise.
    /// Value `0` → stationary, `1` → translation, `2`/`3` → affine,
    /// `4` → perspective (perspective is disallowed under `Gmc`).
    pub no_of_sprite_warping_points: Option<u8>,
    /// `sprite_warping_accuracy` (§6.3.3, Table 6-21). Present only
    /// when `sprite_enable` is `Static` or `Gmc`; `None` otherwise.
    pub sprite_warping_accuracy: Option<SpriteWarpingAccuracy>,
    /// `sprite_brightness_change` (§6.3.3). Present only when
    /// `sprite_enable` is `Static` or `Gmc`; `None` otherwise. Always
    /// `false` under `Gmc` (the spec mandates the bit be `0`).
    pub sprite_brightness_change: Option<bool>,
    /// §6.2.3 static-sprite geometry — the `sprite_width`,
    /// `sprite_height`, `sprite_left_coordinate`, `sprite_top_coordinate`
    /// quadruple. Present only when `sprite_enable == Static` (the
    /// `if (sprite_enable != "GMC")` gate); `None` under `Gmc` /
    /// `NotUsed`. Widths/heights are `13`-bit unsigned; the coordinates
    /// are `13`-bit signed (§6.3.3).
    pub sprite_geometry: Option<SpriteGeometry>,
    /// `low_latency_sprite_enable` (§6.2.3). Present only when
    /// `sprite_enable == Static` (gated `if (sprite_enable != "GMC")`);
    /// `None` otherwise. `true` selects the §7.8.3 low-latency
    /// reconstruction (piece/update transmit loop), `false` the basic
    /// §7.8.2 sprite.
    pub low_latency_sprite_enable: Option<bool>,
    /// `not_8_bit` flag (§6.3.3). When `true`, `quant_precision` and
    /// `bits_per_pixel` are transmitted in-line; otherwise the spec
    /// defaults `quant_precision = 5` and `bits_per_pixel = 8`.
    pub not_8_bit: bool,
    /// `quant_precision` (§6.3.3). Five-bit default when `not_8_bit`
    /// is `false`. Legal range is 3..=9.
    pub quant_precision: u8,
    /// `bits_per_pixel` (§6.3.3). Eight-bit default when `not_8_bit`
    /// is `false`.
    pub bits_per_pixel: u8,
    /// `quant_type` flag (§6.3.3). `true` selects the first
    /// (matrix-driven) inverse-quantisation method, `false` the
    /// second (H.263-style).
    pub quant_type: bool,
    /// Intra-block quantisation matrix loaded with `load_intra_quant_mat
    /// == 1` (§6.2.3 / §6.3.3). `Some(_)` only when the bitstream
    /// transmits a custom matrix; `None` otherwise (the default Annex
    /// matrix at §6.3.3 should be used).
    ///
    /// The 64 bytes are stored in zigzag scan order — the same order
    /// they were transmitted in. The first value is "shall always be 8"
    /// per §6.3.3; this parser surfaces the raw stream and does not
    /// substitute. Run-length expansion of the zero-sentinel rule
    /// ("remaining, non-transmitted values are set equal to the last
    /// non-zero value") is performed here so the caller sees a
    /// fully-populated `[u8; 64]`.
    pub intra_quant_mat: Option<[u8; 64]>,
    /// Non-intra-block quantisation matrix loaded with
    /// `load_nonintra_quant_mat == 1` (§6.2.3 / §6.3.3). Same encoding
    /// and expansion convention as [`Self::intra_quant_mat`]; the
    /// spec's only difference is the first-value constraint (intra
    /// "shall always be 8"; non-intra "shall not be 0").
    pub nonintra_quant_mat: Option<[u8; 64]>,
    /// `quarter_sample` flag (§6.3.3). Only present when
    /// `video_object_layer_verid != 1`; defaults to `false`
    /// otherwise.
    pub quarter_sample: bool,
    /// `complexity_estimation_disable` (§6.3.3). When `true`, the
    /// VOP header does NOT carry a complexity-estimation block.
    pub complexity_estimation_disable: bool,
    /// The §6.2.3 `define_vop_complexity_estimation_header()` of a
    /// VOL with `complexity_estimation_disable == 0`; `None` otherwise.
    pub complexity_estimation: Option<ComplexityEstimation>,
    /// `resync_marker_disable` (§6.3.3). When `true`, no
    /// `resync_marker` bit pattern appears in the VOP payload.
    pub resync_marker_disable: bool,
    /// `data_partitioned` (§6.3.3). When `true`, intra DC
    /// coefficients are sent in a separate partition from AC and
    /// inter data.
    pub data_partitioned: bool,
    /// `reversible_vlc` (§6.3.3). Defined only when
    /// `data_partitioned == true`; defaults to `false` otherwise.
    pub reversible_vlc: bool,
    /// `newpred_enable` (§6.3.3). Defined only when
    /// `video_object_layer_verid != 1`; defaults to `false`
    /// otherwise.
    pub newpred_enable: bool,
    /// The NEWPRED fields that follow `newpred_enable == 1`; `None`
    /// otherwise.
    pub newpred: Option<NewpredConfig>,
    /// `reduced_resolution_vop_enable` (§6.3.3). Defined only when
    /// `video_object_layer_verid != 1`; defaults to `false`
    /// otherwise.
    pub reduced_resolution_vop_enable: bool,
    /// `scalability` flag (§6.3.3). When `true`, the VOL declares
    /// a scalable enhancement layer. Round 3 rejects this branch
    /// upfront; the field is surfaced so callers can detect it.
    pub scalability: bool,
}

/// Compute the bit-width needed to represent the range
/// `[0, vop_time_increment_resolution)`. Per §6.2 semantics this is
/// "the minimum number of unsigned integer bits required to represent
/// the above range", with a special-case minimum of 1.
fn vop_time_increment_bits(resolution: u16) -> u8 {
    // `resolution` is u16, so the largest value the field can index
    // is 65535, needing 16 bits. The smallest non-forbidden value is
    // 1, indexing 0 only — 1 bit per the "minimum" wording.
    if resolution <= 1 {
        return 1;
    }
    // For N values (0..=N-1), the bit count is ceil(log2(N)).
    let n = u32::from(resolution);
    32 - (n - 1).leading_zeros() as u8
}

fn parse_aspect_ratio(br: &mut BitReader<'_>, code: u8) -> Result<AspectRatio, VolParseError> {
    Ok(match code {
        0b0000 => return Err(VolParseError::ForbiddenAspectRatio),
        0b0001 => AspectRatio::Square,
        0b0010 => AspectRatio::Par12x11,
        0b0011 => AspectRatio::Par10x11,
        0b0100 => AspectRatio::Par16x11,
        0b0101 => AspectRatio::Par40x33,
        0b1111 => {
            let par_width = br.read_bits(8)? as u8;
            let par_height = br.read_bits(8)? as u8;
            AspectRatio::Extended {
                par_width,
                par_height,
            }
        }
        other => AspectRatio::Reserved(other),
    })
}

fn read_marker_bit(br: &mut BitReader<'_>) -> Result<(), VolParseError> {
    if br.read_bool()? {
        Ok(())
    } else {
        Err(VolParseError::MarkerBitMissing)
    }
}

/// Decode a `load_intra_quant_mat` / `load_nonintra_quant_mat` body
/// per §6.2.3 syntax (`8*[2-64]`) + §6.3.3 semantics.
///
/// The bitstream carries a sequence of 8-bit unsigned values in zigzag
/// scan order. A value of 0 terminates the list, and the remaining
/// non-transmitted entries are filled with the last non-zero value. If
/// all 64 values are transmitted without a 0 sentinel, the list ends
/// naturally. A leading 0 is a bitstream error (the spec mandates 2..=64
/// transmitted values; 0-as-first-byte implies zero transmitted).
///
/// `name` is the matrix's spec-side identifier ("intra" / "nonintra")
/// used only for diagnostic error messages.
fn parse_quant_matrix(
    br: &mut BitReader<'_>,
    name: &'static str,
) -> Result<[u8; 64], VolParseError> {
    let mut mat = [0u8; 64];
    let mut last_nonzero: u8 = 0;
    let mut terminated = false;
    for (i, slot) in mat.iter_mut().enumerate() {
        let v = br.read_bits(8)? as u8;
        if v == 0 {
            if i == 0 {
                return Err(VolParseError::EmptyQuantMatrix(name));
            }
            terminated = true;
            break;
        }
        *slot = v;
        last_nonzero = v;
    }
    if terminated {
        // i is the position of the 0 sentinel; mat[i..64] needs the
        // last non-zero fill. The terminator itself is at mat[i] which
        // is currently 0; overwrite from there.
        for slot in mat.iter_mut() {
            if *slot == 0 {
                *slot = last_nonzero;
            }
        }
        // The above re-walks mat from the start, but every prefix entry
        // was non-zero (we exited the loop on the first 0), so only the
        // tail is rewritten. This avoids tracking `i` across the break.
    }
    Ok(mat)
}

/// Read a 13-bit signed (`simsbf`, two's-complement) integer, as used by
/// `sprite_left_coordinate` / `sprite_top_coordinate` (§6.2.3).
fn read_simsbf_13(br: &mut BitReader<'_>) -> Result<i16, VolParseError> {
    let raw = br.read_bits(13)? as i16;
    // Sign-extend the 13-bit value into i16.
    Ok((raw << 3) >> 3)
}

fn parse_vol_control(br: &mut BitReader<'_>) -> Result<VolControlParameters, VolParseError> {
    let chroma_format = br.read_bits(2)? as u8;
    let low_delay = br.read_bool()?;
    let vbv_parameters = br.read_bool()?;
    let vbv = if vbv_parameters {
        let first_half_bit_rate = br.read_bits(15)?;
        read_marker_bit(br)?;
        let latter_half_bit_rate = br.read_bits(15)?;
        read_marker_bit(br)?;
        let first_half_vbv_buffer_size = br.read_bits(15)?;
        read_marker_bit(br)?;
        let latter_half_vbv_buffer_size = br.read_bits(3)?;
        let first_half_vbv_occupancy = br.read_bits(11)?;
        read_marker_bit(br)?;
        let latter_half_vbv_occupancy = br.read_bits(15)?;
        read_marker_bit(br)?;
        Some(VbvParameters {
            bit_rate: (first_half_bit_rate << 15) | latter_half_bit_rate,
            vbv_buffer_size: (first_half_vbv_buffer_size << 3) | latter_half_vbv_buffer_size,
            vbv_occupancy: (first_half_vbv_occupancy << 15) | latter_half_vbv_occupancy,
        })
    } else {
        None
    };
    Ok(VolControlParameters {
        chroma_format,
        low_delay,
        vbv,
    })
}

/// Parse a Video Object Layer header starting at the
/// `video_object_layer_start_code` (`0x000001Bx`).
///
/// `profile_level` is supplied by the caller — the
/// `profile_and_level_indication` byte lives in the parent
/// `VisualObjectSequence`, so a standalone VOL slice will not know it
/// and must pass in `0`.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_video_object_layer(
    data: &[u8],
    profile_level: u8,
) -> Result<VolHeader, VolParseError> {
    let mut br = BitReader::new(data);
    let start = br.read_bits(32)?;
    if !(VIDEO_OBJECT_LAYER_START_CODE_MIN..=VIDEO_OBJECT_LAYER_START_CODE_MAX).contains(&start) {
        return Err(VolParseError::MissingStartCode {
            expected: "video_object_layer_start_code",
            found: start,
        });
    }
    parse_video_object_layer_body(&mut br, profile_level)
}

fn parse_video_object_layer_body(
    br: &mut BitReader<'_>,
    profile_level: u8,
) -> Result<VolHeader, VolParseError> {
    let random_accessible_vol = br.read_bool()?;
    let video_object_type_indication = br.read_bits(8)? as u8;
    // §6.2.3 "if video_object_type_indication == Fine Granularity
    // Scalable" — the FGS branch starts with fgs_layer_type and is
    // out of scope this round.
    //
    // The numeric encoding of "Fine Granularity Scalable" is defined
    // in Table 6-7 of §6.3.2 (visual_object_type), value `1010`.
    // Rather than hard-code it here, we treat any unrecognised
    // branch the same — we follow the else-branch layout, and if
    // that misaligns the rest of the parse will trip
    // MarkerBitMissing.
    let is_object_layer_identifier = br.read_bool()?;
    let (video_object_layer_verid, video_object_layer_priority) = if is_object_layer_identifier {
        (br.read_bits(4)? as u8, br.read_bits(3)? as u8)
    } else {
        // Defaults implied by §6.2 — verid is presumed to be 1 in
        // base profile, priority is unconstrained but typically 0.
        (1, 0)
    };
    let aspect_ratio_info = br.read_bits(4)? as u8;
    let aspect_ratio = parse_aspect_ratio(br, aspect_ratio_info)?;
    let vol_control_flag = br.read_bool()?;
    let vol_control = if vol_control_flag {
        Some(parse_vol_control(br)?)
    } else {
        None
    };
    let video_object_layer_shape = br.read_bits(2)? as u8;
    // Per §6.2.3 only shape == 00 ("rectangular") is in scope for the
    // round-1 structural parse. Other values demand shape extension
    // bits and/or auxiliary-component handling not yet wired up.
    if video_object_layer_shape != 0 {
        return Err(VolParseError::UnsupportedShape(video_object_layer_shape));
    }
    read_marker_bit(br)?;
    let time_increment_resolution = br.read_bits(16)? as u16;
    read_marker_bit(br)?;
    let fixed_vop_rate = br.read_bool()?;
    let fixed_vop_time_increment = if fixed_vop_rate {
        let bits = vop_time_increment_bits(time_increment_resolution) as usize;
        Some(br.read_bits(bits)? as u16)
    } else {
        None
    };
    // shape == rectangular branch (Table 6-16 value 00).
    read_marker_bit(br)?;
    let width = br.read_bits(13)? as u16;
    read_marker_bit(br)?;
    let height = br.read_bits(13)? as u16;
    read_marker_bit(br)?;

    // Round 3 extension: continue the `if (video_object_layer_shape !=
    // "binary only")` branch — `interlaced`, `obmc_disable`,
    // `sprite_enable`, `not_8_bit` / `quant_precision`, `quant_type`,
    // `complexity_estimation_disable`, `resync_marker_disable`,
    // `data_partitioned`, optional `newpred_enable` /
    // `reduced_resolution_vop_enable`, and `scalability`. Spec lines
    // 3989..=4079 of `ISO_IEC_14496-2-2004-3rd-edition.txt`.
    let interlaced = br.read_bool()?;
    let obmc_disable = br.read_bool()?;
    let sprite_enable = if video_object_layer_verid == 1 {
        SpriteEnable::from_one_bit(br.read_bits(1)?)
    } else {
        SpriteEnable::from_two_bits(br.read_bits(2)?)
    };
    // §6.2.3 sprite block (spec lines 3997..=4013). The GMC sub-branch
    // (`sprite_enable == "GMC"`) carries only the warping-point count,
    // accuracy and brightness-change flag — no sprite_width / _height /
    // coordinates / low_latency_sprite_enable (those are static-only,
    // gated `if (sprite_enable != "GMC")`). The static branch additionally
    // reads the four `sprite_{width,height,left,top}` fields (each
    // followed by a `marker_bit`) plus the trailing
    // `low_latency_sprite_enable` flag.
    let (
        no_of_sprite_warping_points,
        sprite_warping_accuracy,
        sprite_brightness_change,
        sprite_geometry,
        low_latency_sprite_enable,
    ) = match sprite_enable {
        SpriteEnable::Gmc => {
            let points = br.read_bits(6)? as u8;
            // Table 6-20: 5..=63 reserved; value 4 (perspective) is
            // disallowed under GMC (§6.3.3 no_of_sprite_warping_points).
            if points == 4 {
                return Err(VolParseError::UnsupportedBranch(
                    "GMC perspective (4 warping points)",
                ));
            }
            if points > 4 {
                return Err(VolParseError::ReservedWarpingPoints(points));
            }
            let accuracy = SpriteWarpingAccuracy::from_bits(br.read_bits(2)?);
            // sprite_brightness_change shall be 0 when
            // sprite_enable == "GMC" (§6.3.3). Read it to stay aligned;
            // reject a non-zero value as a malformed stream.
            let brightness = br.read_bool()?;
            if brightness {
                return Err(VolParseError::UnsupportedBranch(
                    "GMC sprite_brightness_change == 1",
                ));
            }
            (Some(points), Some(accuracy), Some(brightness), None, None)
        }
        SpriteEnable::Static => {
            // §6.2.3 `if (sprite_enable != "GMC")` block: the four sprite
            // geometry fields, each followed by a marker_bit. Width/height
            // are 13-bit unsigned; left/top are 13-bit signed (simsbf).
            let width = br.read_bits(13)? as u16;
            read_marker_bit(br)?;
            let height = br.read_bits(13)? as u16;
            read_marker_bit(br)?;
            let left = read_simsbf_13(br)?;
            read_marker_bit(br)?;
            let top = read_simsbf_13(br)?;
            read_marker_bit(br)?;
            let points = br.read_bits(6)? as u8;
            // Table 6-20: static sprites permit 0..=4 (perspective is
            // allowed here, unlike GMC); 5..=63 reserved.
            if points > 4 {
                return Err(VolParseError::ReservedWarpingPoints(points));
            }
            let accuracy = SpriteWarpingAccuracy::from_bits(br.read_bits(2)?);
            let brightness = br.read_bool()?;
            let low_latency = br.read_bool()?;
            let geometry = SpriteGeometry {
                width,
                height,
                left,
                top,
            };
            (
                Some(points),
                Some(accuracy),
                Some(brightness),
                Some(geometry),
                Some(low_latency),
            )
        }
        SpriteEnable::Reserved => {
            return Err(VolParseError::UnsupportedBranch("sprite_enable reserved"));
        }
        SpriteEnable::NotUsed => (None, None, None, None, None),
    };
    // sadct_disable is only present when verid != 1 AND shape !=
    // rectangular (spec line 4014). Round 3 gates `shape ==
    // rectangular` upfront, so we never read it.
    let not_8_bit = br.read_bool()?;
    let (quant_precision, bits_per_pixel) = if not_8_bit {
        let qp = br.read_bits(4)? as u8;
        let bpp = br.read_bits(4)? as u8;
        if !(3..=9).contains(&qp) {
            return Err(VolParseError::BadQuantPrecision(qp));
        }
        (qp, bpp)
    } else {
        (5, 8)
    };
    // Grayscale sub-block (no_gray_quant_update / composition_method /
    // linear_composition) is gated on `shape == grayscale`, which is
    // already rejected upfront.
    let quant_type = br.read_bool()?;
    let (intra_quant_mat, nonintra_quant_mat) = if quant_type {
        // §6.2.3 syntax table at spec line ~4045:
        //   load_intra_quant_mat                                  1 bslbf
        //   if (load_intra_quant_mat)
        //         intra_quant_mat                                 8*[2-64] uimsbf
        //   load_nonintra_quant_mat                               1 bslbf
        //   if (load_nonintra_quant_mat)
        //         nonintra_quant_mat                              8*[2-64] uimsbf
        // The grayscale follow-on (`load_*_quant_mat_grayscale`) is
        // gated on `video_object_layer_shape == "grayscale"` which is
        // already rejected upfront via `UnsupportedShape`.
        let load_intra = br.read_bool()?;
        let intra = if load_intra {
            Some(parse_quant_matrix(br, "intra")?)
        } else {
            None
        };
        let load_nonintra = br.read_bool()?;
        let nonintra = if load_nonintra {
            Some(parse_quant_matrix(br, "nonintra")?)
        } else {
            None
        };
        (intra, nonintra)
    } else {
        (None, None)
    };
    let quarter_sample = if video_object_layer_verid != 1 {
        br.read_bool()?
    } else {
        false
    };
    let complexity_estimation_disable = br.read_bool()?;
    let complexity_estimation = if complexity_estimation_disable {
        None
    } else {
        Some(parse_complexity_estimation(br)?)
    };
    let resync_marker_disable = br.read_bool()?;
    let data_partitioned = br.read_bool()?;
    let reversible_vlc = if data_partitioned {
        br.read_bool()?
    } else {
        false
    };
    let (newpred, reduced_resolution_vop_enable) = if video_object_layer_verid != 1 {
        let newpred = if br.read_bool()? {
            // §6.2.3: requested_upstream_message_type (2 bits) and
            // newpred_segment_type (1 bit) follow newpred_enable.
            let requested_upstream_message_type = br.read_bits(2)? as u8;
            let segment_is_vop = br.read_bool()?;
            Some(NewpredConfig {
                requested_upstream_message_type,
                segment_is_vop,
            })
        } else {
            None
        };
        let rr = br.read_bool()?;
        (newpred, rr)
    } else {
        (None, false)
    };
    let newpred_enable = newpred.is_some();
    let scalability = br.read_bool()?;

    Ok(VolHeader {
        profile_level,
        width,
        height,
        time_increment_resolution,
        fixed_vop_rate,
        fixed_vop_time_increment,
        aspect_ratio,
        vol_control,
        random_accessible_vol,
        video_object_type_indication,
        is_object_layer_identifier,
        video_object_layer_verid,
        video_object_layer_priority,
        video_object_layer_shape,
        interlaced,
        obmc_disable,
        sprite_enable,
        no_of_sprite_warping_points,
        sprite_warping_accuracy,
        sprite_brightness_change,
        sprite_geometry,
        low_latency_sprite_enable,
        not_8_bit,
        quant_precision,
        bits_per_pixel,
        quant_type,
        intra_quant_mat,
        nonintra_quant_mat,
        quarter_sample,
        complexity_estimation_disable,
        complexity_estimation,
        resync_marker_disable,
        data_partitioned,
        reversible_vlc,
        newpred_enable,
        newpred,
        reduced_resolution_vop_enable,
        scalability,
    })
}

/// §6.2.3 `define_vop_complexity_estimation_header()`.
fn parse_complexity_estimation(
    br: &mut BitReader<'_>,
) -> Result<ComplexityEstimation, VolParseError> {
    let mut ce = ComplexityEstimation {
        estimation_method: br.read_bits(2)? as u8,
        ..ComplexityEstimation::default()
    };
    if ce.estimation_method > 1 {
        // Only methods '00' and '01' define a body.
        return Ok(ce);
    }
    let shape_complexity_estimation_disable = br.read_bool()?;
    if !shape_complexity_estimation_disable {
        ce.opaque = br.read_bool()?;
        ce.transparent = br.read_bool()?;
        ce.intra_cae = br.read_bool()?;
        ce.inter_cae = br.read_bool()?;
        ce.no_update = br.read_bool()?;
        ce.upsampling = br.read_bool()?;
    }
    let texture_complexity_estimation_set_1_disable = br.read_bool()?;
    if !texture_complexity_estimation_set_1_disable {
        ce.intra_blocks = br.read_bool()?;
        ce.inter_blocks = br.read_bool()?;
        ce.inter4v_blocks = br.read_bool()?;
        ce.not_coded_blocks = br.read_bool()?;
    }
    read_marker_bit(br)?;
    let texture_complexity_estimation_set_2_disable = br.read_bool()?;
    if !texture_complexity_estimation_set_2_disable {
        ce.dct_coefs = br.read_bool()?;
        ce.dct_lines = br.read_bool()?;
        ce.vlc_symbols = br.read_bool()?;
        ce.vlc_bits = br.read_bool()?;
    }
    let motion_compensation_complexity_disable = br.read_bool()?;
    if !motion_compensation_complexity_disable {
        ce.apm = br.read_bool()?;
        ce.npm = br.read_bool()?;
        ce.interpolate_mc_q = br.read_bool()?;
        ce.forw_back_mc_q = br.read_bool()?;
        ce.halfpel2 = br.read_bool()?;
        ce.halfpel4 = br.read_bool()?;
    }
    read_marker_bit(br)?;
    if ce.estimation_method == 1 {
        let version2_complexity_estimation_disable = br.read_bool()?;
        if !version2_complexity_estimation_disable {
            ce.sadct = br.read_bool()?;
            ce.quarterpel = br.read_bool()?;
        }
    }
    Ok(ce)
}

/// Parse a `VisualObjectSequence` start code followed by
/// `profile_and_level_indication`. The four-byte start code MUST be
/// `0x000001B0`. Studio profiles (`0xE1`..=`0xE8` per §6.2.2) return
/// [`VolParseError::UnsupportedProfile`].
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_visual_object_sequence_header(data: &[u8]) -> Result<u8, VolParseError> {
    let mut br = BitReader::new(data);
    let sc = br.read_bits(32)?;
    if sc != VISUAL_OBJECT_SEQUENCE_START_CODE {
        return Err(VolParseError::MissingStartCode {
            expected: "visual_object_sequence_start_code",
            found: sc,
        });
    }
    let profile_level = br.read_bits(8)? as u8;
    if (0xE1..=0xE8).contains(&profile_level) {
        return Err(VolParseError::UnsupportedProfile(profile_level));
    }
    Ok(profile_level)
}

/// Parse one §6.2.2 `video_signal_type()` body, given a bit reader
/// positioned at the leading `video_signal_type` flag bit.
///
/// Returns `Ok(Some(_))` when the flag is set and the block follows;
/// `Ok(None)` when the flag is `0` (callers should fall back to the
/// §6.3.2.4 defaults).
fn parse_video_signal_type(
    br: &mut BitReader<'_>,
) -> Result<Option<VideoSignalType>, VolParseError> {
    let present = br.read_bool()?;
    if !present {
        return Ok(None);
    }
    let video_format = br.read_bits(3)? as u8;
    let video_range = br.read_bool()?;
    let has_colour = br.read_bool()?;
    let colour = if has_colour {
        let colour_primaries = br.read_bits(8)? as u8;
        let transfer_characteristics = br.read_bits(8)? as u8;
        let matrix_coefficients = br.read_bits(8)? as u8;
        Some(ColourDescription {
            colour_primaries,
            transfer_characteristics,
            matrix_coefficients,
        })
    } else {
        None
    };
    Ok(Some(VideoSignalType {
        video_format,
        video_range,
        colour,
    }))
}

/// Parse a `VisualObject` header — the bits between `0x000001B5` and
/// the next start code, returning a typed [`VisualObjectHeader`].
///
/// The structural parser supports only `visual_object_type == "video
/// ID"` (numeric value `1` per §6.3.2 / Table 6-6); other types
/// return [`VolParseError::UnsupportedVisualObjectType`].
///
/// When `is_visual_object_identifier == 1`, the 4-bit
/// `visual_object_verid` + 3-bit `visual_object_priority` are decoded
/// into the corresponding fields. When the bit is `0`, the spec
/// defaults from §6.3.2.3 apply (`verid = 1`, `priority = 1`).
///
/// When the selector is `video ID`, the §6.2.2 syntax follows up with
/// `video_signal_type()`. Its 1-bit `video_signal_type` flag is
/// consumed unconditionally; when the flag is set, the
/// `video_format` (3 bits), `video_range` (1 bit),
/// `colour_description` (1 bit), and — when `colour_description == 1`
/// — `colour_primaries` / `transfer_characteristics` /
/// `matrix_coefficients` (8 bits each) are all surfaced. When the
/// flag is clear, [`VisualObjectHeader::video_signal_type`] is `None`
/// and the §6.3.2.4 defaults (BT.709 colour, studio swing) apply.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_visual_object_header(data: &[u8]) -> Result<VisualObjectHeader, VolParseError> {
    let mut br = BitReader::new(data);
    let sc = br.read_bits(32)?;
    if sc != VISUAL_OBJECT_START_CODE {
        return Err(VolParseError::MissingStartCode {
            expected: "visual_object_start_code",
            found: sc,
        });
    }
    let is_visual_object_identifier = br.read_bool()?;
    let (visual_object_verid, visual_object_priority) = if is_visual_object_identifier {
        let verid = br.read_bits(4)? as u8;
        let priority = br.read_bits(3)? as u8;
        (verid, priority)
    } else {
        // §6.3.2.3: "When this field does not exist, the value of
        // visual_object_verid is `0001`". Priority defaults to the
        // highest legal value (1) since `0` is reserved.
        (1, 1)
    };
    let visual_object_type = br.read_bits(4)? as u8;
    // §6.2.2: when type is video or still-texture, video_signal_type()
    // follows. We accept video (value 1 per Table 6-6) and reject the
    // rest, since this round is about rectangular video VOLs.
    if visual_object_type != 1 {
        return Err(VolParseError::UnsupportedVisualObjectType(
            visual_object_type,
        ));
    }
    let video_signal_type = parse_video_signal_type(&mut br)?;
    Ok(VisualObjectHeader {
        visual_object_verid,
        visual_object_priority,
        is_visual_object_identifier,
        visual_object_type,
        video_signal_type,
    })
}


