//! Structural parsers for the MPEG-4 Visual §6.2.4 Group-of-VOP
//! header and the §6.2.5 Video Object Plane (VOP) header.
//!
//! Coverage in this module is **structural-only**: we identify the
//! relevant start codes (`0x000001B3` for GOV, `0x000001B6` for VOP),
//! walk the fixed bit-fields that precede the macroblock payload, and
//! surface typed [`GovHeader`] / [`VopHeader`] views. Macroblock-level
//! decode (motion vectors, DCT coefficient decode, MB headers) is
//! explicitly out of scope here — round 2 of the clean-room rebuild
//! stops at the VOP header, exactly where the macroblock layer starts.
//!
//! ## Spec references
//!
//! Every numeric value below is sourced from ISO/IEC 14496-2:2004
//! (3rd edition), read by the agent from
//! `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`:
//!
//! * §6.2.4 syntax table — `Group_of_VideoObjectPlane()` (`time_code`
//!   18 bits via Table 6-23; `closed_gov`; `broken_link`).
//! * §6.2.5 syntax table — `VideoObjectPlane()` for the bit layout
//!   beginning at the `vop_start_code` and ending before
//!   `motion_shape_texture()`.
//! * §6.3.5 semantics — `vop_coding_type` (Table 6-24),
//!   `modulo_time_base`, `vop_time_increment`, `vop_coded`,
//!   `vop_rounding_type`, `intra_dc_vlc_thr` (Table 6-25),
//!   `vop_quant`, `vop_fcode_forward`, `vop_fcode_backward`.
//!
//! ## Scope deliberately deferred
//!
//! The round-2 parser assumes the **non-Studio, non-FGS, non-scalable,
//! progressive-rectangular** branch of the VOP syntax. The following
//! optional fields, although present in the spec syntax table, are
//! intentionally skipped here because they require state from the VOL
//! header that the round-1 [`VolHeader`] does **not**
//! yet expose:
//!
//! * `newpred_enable` — needs a VOL flag round 1 did not parse.
//! * `reduced_resolution_vop_enable` — same.
//! * Non-rectangular shape branch (`vop_width` / `vop_height` /
//!   `vop_horizontal_mc_spatial_ref` / `vop_vertical_mc_spatial_ref` /
//!   `change_conv_ratio_disable` / `vop_constant_alpha`) — round 1
//!   rejects non-rectangular shapes upfront.
//! * `complexity_estimation_disable` block.
//! * `interlaced` branch (`top_field_first` /
//!   `alternate_vertical_scan_flag`).
//! * `sprite_enable` branches.
//! * `quant_precision != 5` — defaults to 5-bit `vop_quant`.
//!
//! The parser therefore takes a small [`VopContext`] argument carrying
//! the bits the VOL would otherwise have surfaced. The caller is
//! responsible for populating it. Defaults match the most common
//! Simple-Profile case: `interlaced=false`, `quant_precision=5`,
//! `sprite_enable=Disabled`, `complexity_estimation_disable=true`,
//! `newpred_enable=false`, `reduced_resolution_vop_enable=false`,
//! `scalability=false`.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::{BitReader, BitReaderError};
use crate::sprite::{SpriteTrajectory, SpriteTrajectoryError, decode_sprite_trajectory};
use crate::vol::{SpriteEnable, VolHeader, VolParseError};

/// Start code for a `Group_of_VideoObjectPlane()` (§6.2.4 / §6.3.4 —
/// `0x000001B3`).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const GROUP_OF_VOP_START_CODE: u32 = 0x0000_01B3;
/// Start code for a `VideoObjectPlane()` (§6.2.5 / §6.3.5 —
/// `0x000001B6`).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub const VOP_START_CODE: u32 = 0x0000_01B6;

/// VOP coding type (§6.3.5 Table 6-24).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VopCodingType {
    /// `00` — intra-coded VOP.
    I,
    /// `01` — predictive-coded VOP.
    P,
    /// `10` — bidirectionally-predictive-coded VOP.
    B,
    /// `11` — sprite-coded VOP.
    S,
}

impl VopCodingType {
    /// Decode the 2-bit `vop_coding_type` field per Table 6-24.
    pub fn from_bits(bits: u32) -> Self {
        match bits & 0b11 {
            0b00 => VopCodingType::I,
            0b01 => VopCodingType::P,
            0b10 => VopCodingType::B,
            0b11 => VopCodingType::S,
            _ => unreachable!("masked to 2 bits"),
        }
    }

    /// The 2-bit `vop_coding_type` field value (Table 6-24) — the
    /// inverse of [`Self::from_bits`].
    pub fn to_bits(self) -> u32 {
        match self {
            VopCodingType::I => 0b00,
            VopCodingType::P => 0b01,
            VopCodingType::B => 0b10,
            VopCodingType::S => 0b11,
        }
    }
}

/// Decoded `time_code` field (§6.2.4, Table 6-23).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct TimeCode {
    /// `time_code_hours`. Range 0..=23 per the table.
    pub hours: u8,
    /// `time_code_minutes`. Range 0..=59.
    pub minutes: u8,
    /// `time_code_seconds`. Range 0..=59.
    pub seconds: u8,
}

/// Typed view of a §6.2.4 `Group_of_VideoObjectPlane` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct GovHeader {
    /// Decoded `time_code`.
    pub time_code: TimeCode,
    /// `closed_gov` (§6.3.4).
    pub closed_gov: bool,
    /// `broken_link` (§6.3.4).
    pub broken_link: bool,
}

/// Context bits the caller must supply because they live in the VOL
/// header (which round 1 does not yet expose to round 2's liking) or in
/// out-of-scope branches.
///
/// All fields default to the values that produce the most common
/// Simple-Profile decode path. A caller wiring up a real VOL once
/// round 1's `VolHeader` exposes the missing bits should populate these
/// from there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct VopContext {
    /// `quant_precision` (§6.3.3 — number of bits used to transmit
    /// `vop_quant`). Default `5`. Valid range 3..=9 per §6.3.3.
    pub quant_precision: u8,
    /// `interlaced` flag from the VOL header. When `true`, the VOP
    /// header carries `top_field_first` + `alternate_vertical_scan_flag`
    /// after `intra_dc_vlc_thr`.
    pub interlaced: bool,
    /// Whether the VOL declared `sprite_enable == "GMC"`. When true and
    /// the VOP is S-coded, the parser walks the §6.2.5 `sprite_trajectory()`
    /// branch (the GMC global-motion-compensation path).
    pub sprite_gmc: bool,
    /// Whether the VOL declared `sprite_enable == "static"`: an S-VOP
    /// then carries the §6.2.5 static block and no macroblock data.
    pub sprite_static: bool,
    /// `low_latency_sprite_enable` (§6.3.3) of a static-sprite VOL.
    /// A basic static sprite (`false`) carries only the trajectory /
    /// brightness block in its S-VOPs; the low-latency piece loop is
    /// rejected.
    pub low_latency_sprite_enable: bool,
    /// `no_of_sprite_warping_points` (Table 6-20) from the VOL header,
    /// `0` when sprite coding is off. Gates the `sprite_trajectory()`
    /// parse — `> 0` triggers it.
    pub no_of_sprite_warping_points: u8,
    /// `sprite_brightness_change` (§6.3.3) from the VOL header. `false`
    /// when sprite coding is off, and always `false` under GMC.
    pub sprite_brightness_change: bool,
    /// Whether the VOL declared `scalability == 1`. Round 2 rejects.
    pub scalability: bool,
    /// Whether the VOL declared `newpred_enable == 1`. Round 2 rejects.
    pub newpred_enable: bool,
    /// Whether the VOL declared `reduced_resolution_vop_enable == 1`.
    /// Round 2 rejects.
    pub reduced_resolution_vop_enable: bool,
    /// Whether `complexity_estimation_disable` is set in the VOL.
    pub complexity_estimation_disable: bool,
    /// The VOL's `define_vop_complexity_estimation_header()` (when
    /// `complexity_estimation_disable == 0`): the statistics every
    /// coded VOP header carries, which the parser steps over.
    pub complexity_estimation: Option<crate::vol::ComplexityEstimation>,
}

impl Default for VopContext {
    fn default() -> Self {
        Self {
            quant_precision: 5,
            interlaced: false,
            sprite_gmc: false,
            sprite_static: false,
            low_latency_sprite_enable: false,
            no_of_sprite_warping_points: 0,
            sprite_brightness_change: false,
            scalability: false,
            newpred_enable: false,
            reduced_resolution_vop_enable: false,
            complexity_estimation_disable: true,
            complexity_estimation: None,
        }
    }
}

impl VopContext {
    /// Build a [`VopContext`] by projecting the round-3 fields out of a
    /// parsed [`VolHeader`]. The caller no longer needs to keep the
    /// fields in sync by hand — `parse_video_object_plane_header(..,
    /// VopContext::from_vol(&vol))` is the canonical pipeline.
    pub fn from_vol(vol: &VolHeader) -> Self {
        Self {
            quant_precision: vol.quant_precision,
            interlaced: vol.interlaced,
            sprite_gmc: matches!(vol.sprite_enable, SpriteEnable::Gmc),
            sprite_static: matches!(vol.sprite_enable, SpriteEnable::Static),
            low_latency_sprite_enable: vol.low_latency_sprite_enable.unwrap_or(false),
            no_of_sprite_warping_points: vol.no_of_sprite_warping_points.unwrap_or(0),
            sprite_brightness_change: vol.sprite_brightness_change.unwrap_or(false),
            scalability: vol.scalability,
            newpred_enable: vol.newpred_enable,
            reduced_resolution_vop_enable: vol.reduced_resolution_vop_enable,
            complexity_estimation_disable: vol.complexity_estimation_disable,
            complexity_estimation: vol.complexity_estimation,
        }
    }
}

/// The §6.2.5 static-sprite S-VOP block: `sprite_trajectory()` (up to
/// four warping points, Table 6-20) and the optional
/// `brightness_change_factor()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct StaticSpriteVop {
    /// `no_of_sprite_warping_points` (0..=4).
    pub warping_points: u8,
    /// `[du[i], dv[i]]` per warping point (unused tail entries zero).
    pub trajectory: [[i32; 2]; 4],
    /// `brightness_change_factor` when `sprite_brightness_change == 1`.
    pub brightness_change: Option<i32>,
}

/// Decoded §6.2.5 Video Object Plane header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct VopHeader {
    /// `vop_coding_type`.
    pub coding_type: VopCodingType,
    /// Number of leading `1` bits in `modulo_time_base` before the
    /// terminating `0` — the count of full-second ticks elapsed since
    /// the synchronisation point.
    pub modulo_time_base: u32,
    /// `vop_time_increment`. Bit-width is the minimum number of unsigned
    /// integer bits required to represent the range
    /// `[0, vop_time_increment_resolution)`, with a single `0` bit when
    /// the resolution is `1`. The composed display time, in ticks, is
    /// `modulo_time_base * vop_time_increment_resolution + time_increment`.
    pub time_increment: u16,
    /// Combined composition: `modulo_time_base * resolution +
    /// vop_time_increment`, returned in ticks. This is the
    /// "VOP time" measured in clock ticks since the synchronisation
    /// point — useful for callers without context on the resolution.
    pub composed_ticks: u64,
    /// `vop_coded` flag. When `false` the remaining VOP-header fields
    /// are absent and the rest of the [`VopHeader`] is filled with
    /// spec-defined defaults (see §6.3.5 vop_coded).
    pub coded: bool,
    /// `vop_rounding_type` — present only for `P` and `S(GMC)` coded
    /// types. Defaults to `0` otherwise per §6.3.5 vop_rounding_type.
    pub rounding_type: u8,
    /// `intra_dc_vlc_thr` (Table 6-25 index). 3-bit code in 0..=7.
    pub intra_dc_vlc_thr: u8,
    /// `vop_quant`. Width is determined by `quant_precision` from the
    /// VOL header; the default precision is 5 bits, giving a range of
    /// 1..=31.
    pub quant: u16,
    /// `vop_fcode_forward`. Present only when `vop_coding_type != I`.
    /// Defaults to `0` (meaning "not present") for I-VOPs.
    pub fcode_fwd: u8,
    /// `vop_fcode_backward`. Present only when `vop_coding_type == B`.
    /// Defaults to `0` otherwise.
    pub fcode_bwd: u8,
    /// Decoded §6.2.5 `sprite_trajectory()` for an S(GMC)-VOP, when the
    /// VOL declared `sprite_enable == "GMC"` and
    /// `no_of_sprite_warping_points > 0`. `None` for every non-GMC VOP
    /// and for the stationary (0-point) GMC case.
    pub sprite_trajectory: Option<SpriteTrajectory>,
    /// The §6.2.5 static-sprite block of an S-VOP in a
    /// `sprite_enable == "static"` VOL (`None` otherwise). Such a VOP
    /// ends after this block: it has no `vop_quant`, no f_code and no
    /// macroblock data — it is reconstructed by warping the sprite
    /// memory (§7.8).
    pub static_sprite: Option<StaticSpriteVop>,
    /// §6.3.5 `top_field_first` — present only when the VOL coded
    /// `interlaced == 1`: the top field (containing the top line) of
    /// the reconstructed VOP displays first. Defaults to `false` for
    /// progressive VOLs.
    pub top_field_first: bool,
    /// §6.3.5 `alternate_vertical_scan_flag` — present only when the
    /// VOL coded `interlaced == 1`: selects the Figure 7-4 (b)
    /// alternate-vertical inverse scan for the VOP's blocks. Defaults
    /// to `false` for progressive VOLs.
    pub alternate_vertical_scan: bool,
    /// §6.3.5 `vop_id` of a NEWPRED VOL (`newpred_enable == 1`):
    /// incremented by one per coded VOP, never zero. `None` otherwise.
    pub vop_id: Option<u16>,
    /// §6.3.5 `vop_id_for_prediction`: the `vop_id` of the VOP this
    /// one is predicted from instead of the previous one, when
    /// `vop_id_for_prediction_indication == 1`. `None` otherwise.
    pub vop_id_for_prediction: Option<u16>,
}

/// Width of `vop_id` / `vop_id_for_prediction` (§6.3.5): the smaller
/// of the `vop_time_increment` length plus 3, and 15.
pub fn vop_id_bits(resolution: u16) -> u8 {
    (vop_time_increment_bits(resolution) + 3).min(15)
}

/// §6.2.5 NEWPRED block of a VOP or video packet header: `vop_id`,
/// `vop_id_for_prediction_indication`, the optional
/// `vop_id_for_prediction`, and the closing marker bit. Returns
/// `(vop_id, vop_id_for_prediction)`.
pub(crate) fn parse_newpred_ids(
    br: &mut BitReader<'_>,
    resolution: u16,
) -> Result<(u16, Option<u16>), crate::bitreader::BitReaderError> {
    let bits = usize::from(vop_id_bits(resolution));
    let vop_id = br.read_bits(bits)? as u16;
    let for_prediction = if br.read_bool()? {
        Some(br.read_bits(bits)? as u16)
    } else {
        None
    };
    // marker_bit — its value does not change the parse.
    br.read_bool()?;
    Ok((vop_id, for_prediction))
}

/// Errors produced by the VOP / GOV header parsers. We reuse
/// [`VolParseError`] from round 1 for the start-code / truncated /
/// marker-bit cases so callers can keep a single error surface, and
/// add this enum for the new VOP-specific failure modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VopParseError {
    /// The supplied byte slice ran out mid-field.
    Truncated,
    /// Start code at the head of the slice was not the expected
    /// `0x000001B3` / `0x000001B6`.
    MissingStartCode {
        /// What we were looking for.
        expected: &'static str,
        /// What the next 32 bits actually were.
        found: u32,
    },
    /// A `marker_bit` field was `0` (§6.2 marker convention).
    MarkerBitMissing,
    /// The supplied `quant_precision` is outside the §6.3.3 range
    /// `[3, 9]`.
    BadQuantPrecision(u8),
    /// `vop_fcode_forward` / `vop_fcode_backward` was transmitted as
    /// `0` — §6.3.5 forbids that value.
    ForbiddenFcode,
    /// The VOP belongs to a branch the round-2 parser deliberately
    /// rejects (Sprite, FGS, scalability, newpred, reduced-resolution,
    /// or a complexity-estimation header). Carry-back enum text is
    /// enough; the offending bit is named.
    UnsupportedBranch(&'static str),
    /// A §6.2.5 `sprite_trajectory()` body (S(GMC)-VOP) failed to
    /// decode. See [`SpriteTrajectoryError`].
    SpriteTrajectory(SpriteTrajectoryError),
}

impl From<SpriteTrajectoryError> for VopParseError {
    fn from(err: SpriteTrajectoryError) -> Self {
        VopParseError::SpriteTrajectory(err)
    }
}

impl core::fmt::Display for VopParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            VopParseError::Truncated => write!(f, "VOP header truncated"),
            VopParseError::MissingStartCode { expected, found } => {
                write!(f, "missing {expected} (found 0x{found:08X})")
            }
            VopParseError::MarkerBitMissing => write!(f, "marker_bit was 0 (expected 1)"),
            VopParseError::BadQuantPrecision(p) => {
                write!(f, "quant_precision {p} is outside the allowed 3..=9 range")
            }
            VopParseError::ForbiddenFcode => {
                write!(f, "vop_fcode_forward/backward of 0 is forbidden")
            }
            VopParseError::UnsupportedBranch(name) => {
                write!(f, "VOP branch '{name}' not supported by round-2 parser")
            }
            VopParseError::SpriteTrajectory(err) => {
                write!(f, "sprite_trajectory decode failed: {err}")
            }
        }
    }
}


impl From<BitReaderError> for VopParseError {
    fn from(_: BitReaderError) -> Self {
        VopParseError::Truncated
    }
}

impl From<VopParseError> for VolParseError {
    fn from(err: VopParseError) -> Self {
        // Map the structural overlap onto the round-1 surface so callers
        // who already match on `VolParseError` keep working.
        match err {
            VopParseError::Truncated => VolParseError::Truncated,
            VopParseError::MissingStartCode { expected, found } => {
                VolParseError::MissingStartCode { expected, found }
            }
            VopParseError::MarkerBitMissing => VolParseError::MarkerBitMissing,
            // The rest don't have a 1:1 round-1 equivalent. Pick the
            // closest variant — "UnsupportedShape" is the wrong axis but
            // the next-closest round-1 surface is the FGS rejection. We
            // surface the original via Display so debug output stays
            // informative.
            VopParseError::BadQuantPrecision(_)
            | VopParseError::ForbiddenFcode
            | VopParseError::SpriteTrajectory(_)
            | VopParseError::UnsupportedBranch(_) => VolParseError::UnsupportedFgs,
        }
    }
}

fn read_marker(br: &mut BitReader<'_>) -> Result<(), VopParseError> {
    if br.read_bool()? {
        Ok(())
    } else {
        Err(VopParseError::MarkerBitMissing)
    }
}

/// Compute the bit-width of `vop_time_increment` from the
/// `vop_time_increment_resolution` carried in the VOL. Per §6.3.5: the
/// minimum number of unsigned integer bits required to represent
/// `[0, resolution)`, with a special case of one zero bit when
/// `resolution == 1`.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn vop_time_increment_bits(resolution: u16) -> u8 {
    if resolution <= 1 {
        return 1;
    }
    let n = u32::from(resolution);
    32 - (n - 1).leading_zeros() as u8
}

/// Parse a §6.2.4 `Group_of_VideoObjectPlane` header starting at the
/// `group_of_vop_start_code` (`0x000001B3`).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_group_of_vop_header(data: &[u8]) -> Result<GovHeader, VopParseError> {
    let mut br = BitReader::new(data);
    let sc = br.read_bits(32)?;
    if sc != GROUP_OF_VOP_START_CODE {
        return Err(VopParseError::MissingStartCode {
            expected: "group_of_vop_start_code",
            found: sc,
        });
    }
    parse_group_of_vop_body(&mut br)
}

fn parse_group_of_vop_body(br: &mut BitReader<'_>) -> Result<GovHeader, VopParseError> {
    // Table 6-23: 5 hours + 6 minutes + 1 marker + 6 seconds = 18 bits.
    let hours = br.read_bits(5)? as u8;
    let minutes = br.read_bits(6)? as u8;
    read_marker(br)?;
    let seconds = br.read_bits(6)? as u8;
    let closed_gov = br.read_bool()?;
    let broken_link = br.read_bool()?;
    Ok(GovHeader {
        time_code: TimeCode {
            hours,
            minutes,
            seconds,
        },
        closed_gov,
        broken_link,
    })
}

impl VopHeader {
    /// Parse a VOP header directly against the [`VolHeader`] it
    /// belongs to. Equivalent to
    /// `parse_video_object_plane_header(payload,
    /// vol.time_increment_resolution, VopContext::from_vol(vol))`,
    /// but reads more naturally at call sites that already have the
    /// `VolHeader` in scope. The convenience constructor is the
    /// recommended entry point now that round 3 promotes the
    /// context bits onto [`VolHeader`].
    pub fn from_vol(vol: &VolHeader, payload: &[u8]) -> Result<Self, VopParseError> {
        parse_video_object_plane_header(
            payload,
            vol.time_increment_resolution,
            VopContext::from_vol(vol),
        )
    }
}

/// Parse a §6.2.5 `VideoObjectPlane` header starting at the
/// `vop_start_code` (`0x000001B6`).
///
/// `resolution` is the `vop_time_increment_resolution` declared in the
/// VOL header and is needed to determine the bit-width of
/// `vop_time_increment`. `ctx` carries the few additional VOL bits the
/// VOP syntax depends on; see [`VopContext`] for defaults.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_video_object_plane_header(
    data: &[u8],
    resolution: u16,
    ctx: VopContext,
) -> Result<VopHeader, VopParseError> {
    let mut br = BitReader::new(data);
    let sc = br.read_bits(32)?;
    if sc != VOP_START_CODE {
        return Err(VopParseError::MissingStartCode {
            expected: "vop_start_code",
            found: sc,
        });
    }
    parse_video_object_plane_body(&mut br, resolution, ctx)
}

/// Parse a §6.2.5 VOP header **body** (everything after the 32-bit
/// `vop_start_code`) from an existing bit reader, leaving the reader
/// positioned at the first bit that follows the header.
///
/// For a rectangular, non-scalable VOL that first bit is the start of
/// `motion_shape_texture()` — the macroblock layer (§6.2.5: the
/// `combined_motion_shape_texture()` data follows `vop_fcode_backward`
/// directly). This is the entry point the frame-level bitstream
/// drivers use; [`parse_video_object_plane_header`] wraps it for
/// callers holding a byte slice that starts at the start code.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn parse_vop_header_body(
    br: &mut BitReader<'_>,
    resolution: u16,
    ctx: VopContext,
) -> Result<VopHeader, VopParseError> {
    parse_video_object_plane_body(br, resolution, ctx)
}

fn parse_video_object_plane_body(
    br: &mut BitReader<'_>,
    resolution: u16,
    ctx: VopContext,
) -> Result<VopHeader, VopParseError> {
    if !(3..=9).contains(&ctx.quant_precision) {
        return Err(VopParseError::BadQuantPrecision(ctx.quant_precision));
    }
    let coding_type = VopCodingType::from_bits(br.read_bits(2)?);
    // modulo_time_base: variable-length unary terminator '0'. Per §6.3.5
    // each leading '1' denotes one elapsed second; a single '0'
    // terminates. We bound the loop by the remaining bit budget so a
    // pathological stream of '1's cannot loop forever.
    let mut modulo_time_base: u32 = 0;
    loop {
        let bit = br.read_bool()?;
        if !bit {
            break;
        }
        modulo_time_base = modulo_time_base
            .checked_add(1)
            .ok_or(VopParseError::Truncated)?;
        // Practical upper bound: a single VOP wrapping > 4 billion
        // seconds is not a meaningful encoding. Cap at u32::MAX.
    }
    read_marker(br)?;
    let bits = vop_time_increment_bits(resolution) as usize;
    let time_increment = br.read_bits(bits)? as u16;
    read_marker(br)?;
    let coded = br.read_bool()?;

    // composed_ticks = modulo_time_base * resolution + time_increment.
    // Use u64 to keep the product safe even with a 65535-tick resolution
    // and a 4-billion modulo count.
    let composed_ticks = u64::from(modulo_time_base)
        .saturating_mul(u64::from(resolution))
        .saturating_add(u64::from(time_increment));

    if !coded {
        // Spec §6.2.5: when vop_coded == 0 the parser returns. We
        // surface a typed view with the defaults that downstream
        // reconstruction needs (rounding_control = 0 per §6.3.5).
        return Ok(VopHeader {
            coding_type,
            modulo_time_base,
            time_increment,
            composed_ticks,
            coded: false,
            rounding_type: 0,
            intra_dc_vlc_thr: 0,
            quant: 0,
            fcode_fwd: 0,
            fcode_bwd: 0,
            sprite_trajectory: None,
            static_sprite: None,
            top_field_first: false,
            alternate_vertical_scan: false,
            vop_id: None,
            vop_id_for_prediction: None,
        });
    }

    // §6.2.5: the NEWPRED block follows vop_coded.
    let (vop_id, vop_id_for_prediction) = if ctx.newpred_enable {
        let (id, for_prediction) = parse_newpred_ids(br, resolution)?;
        (Some(id), for_prediction)
    } else {
        (None, None)
    };
    if ctx.scalability {
        // An enhancement layer's VOP header continues with
        // ref_select_code and the scalability fields.
        return Err(VopParseError::UnsupportedBranch(
            "scalability (enhancement-layer VOP)",
        ));
    }

    // vop_rounding_type: present only for P and S(GMC) coded VOPs in
    // the non-binary-only shape branch. Round 2's VOL shape is always
    // rectangular per round-1 gating, which is "not binary only", so
    // the only gate left is the coding-type test.
    let mut rounding_type: u8 = 0;
    let need_rounding = matches!(coding_type, VopCodingType::P)
        || (matches!(coding_type, VopCodingType::S) && ctx.sprite_gmc);
    if need_rounding {
        rounding_type = br.read_bits(1)? as u8;
    }

    // §6.2.5 vop_reduced_resolution: present on the I- and P-VOPs of
    // a rectangular VOL with reduced_resolution_vop_enable. A VOP
    // that sets it is coded at half resolution (§7.6.10: 32×32
    // macroblocks, upsampled prediction error, block-boundary filter).
    if ctx.reduced_resolution_vop_enable
        && matches!(coding_type, VopCodingType::I | VopCodingType::P)
        && br.read_bool()?
    {
        return Err(VopParseError::UnsupportedBranch(
            "vop_reduced_resolution == 1 (reduced-resolution VOP, subclause 7.6.10)",
        ));
    }

    // §6.2.5 read_vop_complexity_estimation_header(): decoding-effort
    // statistics; the decoded samples do not depend on them.
    if let Some(ce) = ctx.complexity_estimation {
        let bits = ce.vop_header_bits(coding_type, ctx.sprite_static);
        br.skip_bits(bits as usize)?;
    }

    // intra_dc_vlc_thr (Table 6-25). 3 bits, 0..=7.
    let intra_dc_vlc_thr = br.read_bits(3)? as u8;
    let (top_field_first, alternate_vertical_scan) = if ctx.interlaced {
        (br.read_bool()?, br.read_bool()?)
    } else {
        (false, false)
    };

    // §6.2.5 static-sprite S-VOP: sprite_trajectory() (when
    // no_of_sprite_warping_points > 0), brightness_change_factor()
    // (when sprite_brightness_change), the low-latency piece loop, then
    // `next_start_code(); return()` — no vop_quant, no f_code, no
    // macroblock data.
    if matches!(coding_type, VopCodingType::S) && ctx.sprite_static {
        if ctx.low_latency_sprite_enable {
            // The piece loop carries sprite_shape_texture() macroblock
            // bodies that update the sprite memory (§7.8.3).
            return Err(VopParseError::UnsupportedBranch(
                "low_latency_sprite_enable",
            ));
        }
        let block = crate::sprite_piece::parse_static_sprite_vop_block(
            br,
            ctx.no_of_sprite_warping_points,
            ctx.sprite_brightness_change,
            false,
            |_, _| Ok(()),
        )
        .map_err(|_| VopParseError::Truncated)?;
        return Ok(VopHeader {
            coding_type,
            modulo_time_base,
            time_increment,
            composed_ticks,
            coded: true,
            rounding_type: 0,
            intra_dc_vlc_thr,
            quant: 0,
            fcode_fwd: 0,
            fcode_bwd: 0,
            sprite_trajectory: None,
            static_sprite: Some(StaticSpriteVop {
                warping_points: block.warping_points,
                trajectory: block.trajectory,
                brightness_change: block.brightness_change,
            }),
            top_field_first,
            alternate_vertical_scan,
            vop_id,
            vop_id_for_prediction,
        });
    }

    // §6.2.5 S(GMC)-VOP sprite branch (spec lines 4328..=4333). For
    // `sprite_enable == "GMC"` the trajectory is followed (when
    // no_of_sprite_warping_points > 0) by an optional
    // brightness_change_factor() — mandated absent under GMC since
    // sprite_brightness_change must be 0 (§6.3.3). Unlike the static
    // path there is NO `next_start_code(); return()` here: a GMC S-VOP
    // continues to vop_quant / vop_fcode_forward / motion_shape_texture()
    // exactly like a P-VOP.
    let sprite_trajectory = if matches!(coding_type, VopCodingType::S) && ctx.sprite_gmc {
        let traj = if ctx.no_of_sprite_warping_points > 0 {
            Some(decode_sprite_trajectory(
                br,
                ctx.no_of_sprite_warping_points,
            )?)
        } else {
            None
        };
        if ctx.sprite_brightness_change {
            // brightness_change_factor() is present. The spec forbids
            // sprite_brightness_change == 1 under GMC, so reaching here
            // means the VOL was inconsistent; reject rather than guess.
            return Err(VopParseError::UnsupportedBranch(
                "GMC brightness_change_factor",
            ));
        }
        traj
    } else {
        None
    };

    // vop_quant: `quant_precision` bits, default 5.
    let quant = br.read_bits(ctx.quant_precision as usize)? as u16;

    // vop_fcode_forward — present only when vop_coding_type != I.
    let fcode_fwd = if !matches!(coding_type, VopCodingType::I) {
        let f = br.read_bits(3)? as u8;
        if f == 0 {
            return Err(VopParseError::ForbiddenFcode);
        }
        f
    } else {
        0
    };

    // vop_fcode_backward — present only when vop_coding_type == B.
    let fcode_bwd = if matches!(coding_type, VopCodingType::B) {
        let f = br.read_bits(3)? as u8;
        if f == 0 {
            return Err(VopParseError::ForbiddenFcode);
        }
        f
    } else {
        0
    };

    Ok(VopHeader {
        coding_type,
        modulo_time_base,
        time_increment,
        composed_ticks,
        coded: true,
        rounding_type,
        intra_dc_vlc_thr,
        quant,
        fcode_fwd,
        fcode_bwd,
        sprite_trajectory,
        static_sprite: None,
        top_field_first,
        alternate_vertical_scan,
        vop_id,
        vop_id_for_prediction,
    })
}


