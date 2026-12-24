//! VP8 key-frame header parsing (RFC 6386 §9, §19).
//!
//! The key-frame header consists of:
//! - a 3-byte uncompressed "frame tag" (frame type, version, show flag, first
//!   partition length),
//! - the 7-byte uncompressed key-frame start code (`0x9d 0x01 0x2a`) plus
//!   14-bit width/height with 2-bit upscaling codes,
//! - a boolean-coded section: colour space, clamping, segmentation, loop-filter
//!   parameters, token-partition count, quantiser indices, and the DCT token
//!   probability updates.
//!
//! Ported from the production-verified `oximedia-image` `webp/vp8` decoder
//! (same workspace; a WebP lossy frame is a VP8 key frame), adapted to this
//! crate's [`CodecError`] error type.

#[allow(unused_imports)]
use alloc::{borrow::ToOwned, format, string::{String, ToString}, vec, vec::Vec};
use super::bool_decoder::BoolDecoder;
use super::state::Vp8State;
use super::tables::{COEFF_UPDATE_PROBS, DEFAULT_COEFF_PROBS};
use super::tables_inter::MV_UPDATE_PROBS;
use crate::error::{CodecError, CodecResult};

/// Number of independently-decodable segments (RFC 6386 §10).
pub const MAX_SEGMENTS: usize = 4;
/// Number of macroblock "reference frame" loop-filter delta slots.
pub const MAX_REF_LF_DELTAS: usize = 4;
/// Number of macroblock "mode" loop-filter delta slots.
pub const MAX_MODE_LF_DELTAS: usize = 4;

/// Per-segment quantiser / loop-filter feature data.
#[derive(Debug, Clone, Default)]
pub struct SegmentHeader {
    /// Whether segmentation is enabled for this frame.
    pub enabled: bool,
    /// Whether the per-MB segment map is transmitted this frame.
    pub update_map: bool,
    /// Absolute (true) vs delta (false) interpretation of segment features.
    pub abs_delta: bool,
    /// Per-segment quantiser values (absolute or delta).
    pub quantizer: [i32; MAX_SEGMENTS],
    /// Per-segment loop-filter levels (absolute or delta).
    pub filter_strength: [i32; MAX_SEGMENTS],
    /// Probabilities for the per-MB segment-id tree.
    pub tree_probs: [u8; 3],
}

/// In-loop deblocking-filter header (RFC 6386 §9.4, §15).
#[derive(Debug, Clone, Default)]
pub struct LoopFilterHeader {
    /// `true` selects the simple filter, `false` the normal filter.
    pub simple: bool,
    /// Base filter level for the frame.
    pub level: i32,
    /// Sharpness control (0..7) feeding the interior-limit derivation.
    pub sharpness: i32,
    /// Whether per-MB loop-filter deltas are in use.
    pub delta_enabled: bool,
    /// Per-reference-frame loop-filter level deltas.
    pub ref_deltas: [i32; MAX_REF_LF_DELTAS],
    /// Per-prediction-mode loop-filter level deltas.
    pub mode_deltas: [i32; MAX_MODE_LF_DELTAS],
}

/// Quantiser-index header (RFC 6386 §9.6).
#[derive(Debug, Clone, Default)]
pub struct QuantHeader {
    /// Base AC quantiser index for the luma plane.
    pub y_ac_qi: i32,
    /// Delta applied to the luma DC quantiser index.
    pub y_dc_delta: i32,
    /// Delta applied to the Y2 (WHT) DC quantiser index.
    pub y2_dc_delta: i32,
    /// Delta applied to the Y2 (WHT) AC quantiser index.
    pub y2_ac_delta: i32,
    /// Delta applied to the chroma DC quantiser index.
    pub uv_dc_delta: i32,
    /// Delta applied to the chroma AC quantiser index.
    pub uv_ac_delta: i32,
}

/// Inter-frame-only header fields (RFC 6386 §9.7, §9.10).
///
/// VP8 key frames do not carry any of this data — for a key-frame-parsed
/// [`Vp8Header`] every field here is left at its [`Default`] (false/0)
/// value, which is never read as meaningful because
/// [`Vp8Header::is_keyframe`] is `true`. Grouped into its own struct rather
/// than flattened onto [`Vp8Header`] to keep the "only meaningful when
/// `!is_keyframe`" scoping explicit at the type level without resorting to
/// `Option` (every field here is unconditionally present in an inter-frame
/// bitstream, so wrapping in `Option` would not add information).
#[derive(Debug, Clone, Default)]
pub struct InterFrameHeader {
    /// Whether this frame refreshes the golden-frame reference buffer.
    pub refresh_golden: bool,
    /// Whether this frame refreshes the altref reference buffer.
    pub refresh_alt: bool,
    /// Buffer-copy selector for the golden frame when `!refresh_golden`
    /// (0 = none, 1 = copy last frame, 2 = copy altref frame).
    pub copy_to_golden: u8,
    /// Buffer-copy selector for the altref frame when `!refresh_alt`
    /// (0 = none, 1 = copy last frame, 2 = copy golden frame).
    pub copy_to_alt: u8,
    /// Sign-bias flag for the golden frame (RFC 6386 §9.7).
    pub sign_bias_golden: bool,
    /// Sign-bias flag for the altref frame (RFC 6386 §9.7).
    pub sign_bias_alt: bool,
    /// Whether this frame's entropy-probability updates persist beyond it.
    /// `false` means the decoder must snapshot-and-restore (RFC 6386 §9.9;
    /// see [`super::state::Vp8State::saved_entropy`]).
    ///
    /// This is the one field of this struct that is **also meaningful for a
    /// key frame**: RFC 6386 §19.2 codes `refresh_entropy_probs` in both
    /// branches of the frame header (rfc6386.txt line 6822 for
    /// `if (key_frame)`, line 6848 for the `else`), and dixie.c's
    /// snapshot/restore pair (lines 8159-8163 / 8205-8209) is not gated on
    /// frame type. [`Vp8Header::parse`] therefore fills it in too, leaving
    /// every other field of this struct at its default; see that function.
    pub refresh_entropy_probs: bool,
    /// Whether this frame refreshes the last-frame reference buffer.
    pub refresh_last: bool,
    /// Probability that a macroblock is intra-predicted (RFC 6386 §9.10).
    pub prob_intra: u8,
    /// Probability that an inter macroblock predicts from the last frame
    /// rather than golden/altref (RFC 6386 §9.10).
    pub prob_last: u8,
    /// Probability that an inter macroblock not predicting from the last
    /// frame predicts from the golden frame rather than altref (RFC 6386
    /// §9.10).
    pub prob_gf: u8,
}

/// Fully-parsed VP8 key-frame header plus decoder-ready probability state.
pub struct Vp8Header {
    /// Decoded frame width in pixels.
    pub width: u32,
    /// Decoded frame height in pixels.
    pub height: u32,
    /// Bitstream version / profile, frame-tag bits 1..3 (RFC 6386 §9.1,
    /// rfc6386.txt lines 1690-1713). Selects the reconstruction filter —
    /// see [`super::mc::ReconFilter::from_version`]. Present in both frame
    /// types' tags, and (unlike the dimensions) *not* re-sent by inter
    /// frames' callers: every frame carries its own.
    pub version: u8,
    /// Horizontal upscaling code (0 = none). Display-time hint only
    /// (RFC 6386 §9.1); reconstruction is unaffected.
    pub horizontal_scale: u8,
    /// Vertical upscaling code (0 = none). Display-time hint only.
    pub vertical_scale: u8,
    /// Colour-space flag (0 = YUV; only 0 is defined by RFC 6386 §9.2).
    pub color_space: u8,
    /// Pixel-clamping flag (0 = decoder must clamp). This intra-only decoder
    /// always clamps, which satisfies both settings.
    pub clamping_required: bool,
    /// Segmentation header.
    pub segment: SegmentHeader,
    /// Loop-filter header.
    pub loop_filter: LoopFilterHeader,
    /// Quantiser header.
    pub quant: QuantHeader,
    /// DCT-token probability table after any header updates.
    pub coeff_probs: [[[[u8; 11]; 3]; 8]; 4],
    /// Whether the per-MB `mb_skip_coeff` flag is coded (skipping enabled).
    pub mb_no_skip_coeff: bool,
    /// Probability used by the `mb_skip_coeff` flag when skipping is enabled.
    pub prob_skip_false: u8,
    /// Byte offset of the first DCT-token partition, relative to the start of
    /// the VP8 payload.
    pub partitions_start: usize,
    /// Length of the first (header) partition in bytes.
    pub first_partition_size: usize,
    /// Number of DCT-token partitions (1, 2, 4 or 8).
    pub num_token_partitions: usize,
    /// `true` for a key frame, `false` for an inter frame. Key frames are
    /// produced by [`Vp8Header::parse`], inter frames by
    /// [`Vp8Header::parse_interframe`].
    pub is_keyframe: bool,
    /// Inter-frame-only fields; see [`InterFrameHeader`]. All-default
    /// (false/0) when `is_keyframe` is `true`.
    pub inter: InterFrameHeader,
}

impl Vp8Header {
    /// Parses a VP8 key-frame header from `data` (a raw VP8 frame payload).
    ///
    /// Returns the parsed header and the boolean decoder positioned
    /// immediately after the header section, ready to decode macroblock
    /// prediction modes.
    ///
    /// # Errors
    /// Fails if the payload is too short, is not a key frame, has a bad start
    /// code, or declares unsupported parameters.
    pub fn parse(data: &[u8]) -> CodecResult<(Self, BoolDecoder<'_>)> {
        if data.len() < 10 {
            return Err(CodecError::InvalidBitstream(
                "VP8: payload too small for a key-frame header".to_string(),
            ));
        }

        // --- 3-byte uncompressed frame tag (RFC 6386 §9.1) ---
        let tag = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
        let key_frame = (tag & 1) == 0;
        let version = ((tag >> 1) & 0x7) as u8;
        let _show_frame = ((tag >> 4) & 1) != 0;
        let first_partition_size = ((tag >> 5) & 0x7_FFFF) as usize;

        if !key_frame {
            return Err(CodecError::InvalidBitstream(
                "VP8: not a key frame (key-frame decoder)".to_string(),
            ));
        }
        if version > 3 {
            return Err(CodecError::InvalidBitstream(
                "VP8: unsupported bitstream version".to_string(),
            ));
        }

        // --- 7-byte uncompressed key-frame header (RFC 6386 §9.1) ---
        // Start code: 0x9d 0x01 0x2a.
        if data[3] != 0x9d || data[4] != 0x01 || data[5] != 0x2a {
            return Err(CodecError::InvalidBitstream(
                "VP8: bad key-frame start code".to_string(),
            ));
        }
        let dim0 = u32::from(data[6]) | (u32::from(data[7]) << 8);
        let dim1 = u32::from(data[8]) | (u32::from(data[9]) << 8);
        let width = dim0 & 0x3FFF;
        let horizontal_scale = (dim0 >> 14) as u8;
        let height = dim1 & 0x3FFF;
        let vertical_scale = (dim1 >> 14) as u8;

        if width == 0 || height == 0 {
            return Err(CodecError::InvalidBitstream(
                "VP8: zero frame dimension".to_string(),
            ));
        }

        // First partition starts after the 10-byte uncompressed header.
        let header_end = 10usize;
        let partitions_start = header_end
            .checked_add(first_partition_size)
            .ok_or_else(|| {
                CodecError::InvalidBitstream("VP8: first partition size overflow".to_string())
            })?;
        if first_partition_size == 0 || partitions_start > data.len() {
            return Err(CodecError::InvalidBitstream(
                "VP8: first partition exceeds payload".to_string(),
            ));
        }

        // The boolean decoder operates on the first (header) partition only.
        let header_partition = &data[header_end..partitions_start];
        let mut bd = BoolDecoder::new(header_partition);

        // --- colour space and clamping (RFC 6386 §9.2) ---
        let color_space = u8::from(bd.get_flag());
        let clamping_required = !bd.get_flag(); // 0 => decoder must clamp

        // --- segmentation header (RFC 6386 §9.3, §10) ---
        let segment = parse_segmentation(&mut bd);

        // --- loop-filter header (RFC 6386 §9.4) ---
        let loop_filter = parse_loop_filter(&mut bd);

        // --- token partition count (RFC 6386 §9.5) ---
        let log2_partitions = bd.get_literal(2);
        let num_token_partitions = 1usize << log2_partitions;

        // --- quantiser indices (RFC 6386 §9.6) ---
        let quant = parse_quant(&mut bd);

        // --- refresh flags (key frame: golden / altref refresh forced) ---
        // For a key frame only `refresh_entropy_probs` is coded here (RFC
        // 6386 §19.2, rfc6386.txt line 6822). It is returned rather than
        // discarded: dixie.c snapshots/restores the entropy context on this
        // bit for *both* frame types (lines 8159-8163, 8205-8209), so the
        // caller needs it — see `InterFrameHeader::refresh_entropy_probs`.
        let refresh_entropy_probs = bd.get_flag();

        // --- DCT-token probability updates (RFC 6386 §9.9, §13.4) ---
        // A key frame's persistent entropy context is the RFC defaults
        // (§9.9: "replaced with their defaults at the beginning of every key
        // frame") — this call's `base` argument is that reset, applied
        // before the shared update loop runs.
        let coeff_probs = update_coeff_probs(&mut bd, &DEFAULT_COEFF_PROBS);

        // --- mb_no_skip_coeff / prob_skip_false (RFC 6386 §9.10/§9.11; §19.2
        // lines 6852-6854 — coded identically for both frame types) ---
        let (mb_no_skip_coeff, prob_skip_false) = parse_skip_prob(&mut bd);

        let header = Self {
            width,
            height,
            version,
            horizontal_scale,
            vertical_scale,
            color_space,
            clamping_required,
            segment,
            loop_filter,
            quant,
            coeff_probs,
            mb_no_skip_coeff,
            prob_skip_false,
            partitions_start,
            first_partition_size,
            num_token_partitions,
            is_keyframe: true,
            inter: InterFrameHeader {
                // The only inter-frame-shaped field a key frame codes; every
                // other one keeps its `Default` (see `InterFrameHeader`).
                refresh_entropy_probs,
                ..InterFrameHeader::default()
            },
        };
        Ok((header, bd))
    }
}

/// Parses the segmentation sub-header (RFC 6386 §9.3).
fn parse_segmentation(bd: &mut BoolDecoder<'_>) -> SegmentHeader {
    let mut seg = SegmentHeader {
        tree_probs: [255, 255, 255],
        ..SegmentHeader::default()
    };
    seg.enabled = bd.get_flag();
    if !seg.enabled {
        return seg;
    }
    seg.update_map = bd.get_flag();
    let update_data = bd.get_flag();
    if update_data {
        seg.abs_delta = bd.get_flag();
        // Quantiser feature: signed 7-bit magnitude per segment.
        for q in &mut seg.quantizer {
            *q = if bd.get_flag() {
                bd.get_signed_literal(7)
            } else {
                0
            };
        }
        // Loop-filter feature: signed 6-bit magnitude per segment.
        for f in &mut seg.filter_strength {
            *f = if bd.get_flag() {
                bd.get_signed_literal(6)
            } else {
                0
            };
        }
    }
    if seg.update_map {
        for p in &mut seg.tree_probs {
            *p = if bd.get_flag() {
                bd.get_literal(8) as u8
            } else {
                255
            };
        }
    }
    seg
}

/// Parses the loop-filter sub-header (RFC 6386 §9.4).
fn parse_loop_filter(bd: &mut BoolDecoder<'_>) -> LoopFilterHeader {
    let mut lf = LoopFilterHeader {
        simple: bd.get_flag(),
        level: bd.get_literal(6) as i32,
        sharpness: bd.get_literal(3) as i32,
        ..LoopFilterHeader::default()
    };
    lf.delta_enabled = bd.get_flag();
    if lf.delta_enabled {
        // `loop_filter_delta_update`
        if bd.get_flag() {
            for d in &mut lf.ref_deltas {
                if bd.get_flag() {
                    *d = bd.get_signed_literal(6);
                }
            }
            for d in &mut lf.mode_deltas {
                if bd.get_flag() {
                    *d = bd.get_signed_literal(6);
                }
            }
        }
    }
    lf
}

/// Parses the quantiser sub-header (RFC 6386 §9.6).
fn parse_quant(bd: &mut BoolDecoder<'_>) -> QuantHeader {
    // Reads a flagged signed 4-bit delta (used for every delta field).
    fn delta(bd: &mut BoolDecoder<'_>) -> i32 {
        if bd.get_flag() {
            bd.get_signed_literal(4)
        } else {
            0
        }
    }
    QuantHeader {
        y_ac_qi: bd.get_literal(7) as i32,
        y_dc_delta: delta(bd),
        y2_dc_delta: delta(bd),
        y2_ac_delta: delta(bd),
        uv_dc_delta: delta(bd),
        uv_ac_delta: delta(bd),
    }
}

/// Applies the DCT-token probability update loop on top of `base` (RFC 6386
/// §9.9 `token_prob_update()`; §19.2 bitstream syntax, rfc6386.txt lines
/// 7187-7199; dixie.c `decode_entropy_header` lines 7738-7747). Identical
/// bitstream syntax for both frame types — only what `base` starts from
/// differs: a key frame always starts from [`DEFAULT_COEFF_PROBS`] (§9.9:
/// "replaced with their defaults at the beginning of every key frame"), an
/// inter frame starts from the persistent
/// [`super::state::Vp8State::entropy`]`.coeff_probs` carried over from the
/// previous frame. Shared verbatim by [`Vp8Header::parse`] (keyframe,
/// unchanged behaviour) and [`Vp8Header::parse_interframe`].
fn update_coeff_probs(
    bd: &mut BoolDecoder<'_>,
    base: &[[[[u8; 11]; 3]; 8]; 4],
) -> [[[[u8; 11]; 3]; 8]; 4] {
    let mut coeff_probs = *base;
    for (i, plane) in COEFF_UPDATE_PROBS.iter().enumerate() {
        for (j, band) in plane.iter().enumerate() {
            for (k, ctx) in band.iter().enumerate() {
                for (t, &update_prob) in ctx.iter().enumerate() {
                    if bd.get_bool(update_prob) {
                        coeff_probs[i][j][k][t] = bd.get_literal(8) as u8;
                    }
                }
            }
        }
    }
    coeff_probs
}

/// Parses `mb_no_skip_coeff` and (if set) `prob_skip_false` (RFC 6386
/// §9.10/§9.11; §19.2 bitstream syntax, rfc6386.txt lines 6852-6854 — this
/// pair is coded identically regardless of frame type, immediately after
/// the coefficient-probability update loop and before the `!key_frame`
/// block). Shared by [`Vp8Header::parse`] and
/// [`Vp8Header::parse_interframe`].
fn parse_skip_prob(bd: &mut BoolDecoder<'_>) -> (bool, u8) {
    let mb_no_skip_coeff = bd.get_flag();
    let prob_skip_false = if mb_no_skip_coeff {
        bd.get_literal(8) as u8
    } else {
        0
    };
    (mb_no_skip_coeff, prob_skip_false)
}

/// Parses the segmentation sub-header for an **inter** frame (RFC 6386
/// §9.3), threading the persistent feature-data/tree-probs through
/// `state.segment` instead of resetting them every frame.
///
/// Verified against dixie.c `decode_segmentation_header` (rfc6386.txt lines
/// 7925-7983): `enabled` is read fresh every frame; when enabled,
/// `update_map`/`update_data` gate (respectively) whether `tree_probs` and
/// whether `abs_delta`/`quant_deltas`/`lf_deltas` are touched *at all* this
/// frame — the persistence boundary is that outer gate, not the individual
/// per-item flags. Within an update pass, every item is unconditionally
/// reassigned (`bool_maybe_get_int`, lines 7593-7595: the flag gates the
/// *value* — new data or a hard `0`/`255` default — never "leave the
/// previous value"). That inner per-item behaviour is identical to the
/// key-frame-only [`parse_segmentation`] above (correct there too, since a
/// key frame's "previous" is always the just-reset zero); only the outer
/// gate differs, because a key frame always starts from a freshly zeroed
/// struct, while an inter frame with the outer flag clear must skip the
/// block entirely and keep whatever was already in `state.segment`.
fn parse_segmentation_inter(bd: &mut BoolDecoder<'_>, state: &mut Vp8State) -> SegmentHeader {
    state.segment.enabled = bd.get_flag();
    let mut update_map = false;
    if state.segment.enabled {
        update_map = bd.get_flag();
        let update_data = bd.get_flag();
        if update_data {
            state.segment.abs_delta = bd.get_flag();
            // Quantiser feature: signed 7-bit magnitude per segment.
            for q in &mut state.segment.quant_deltas {
                *q = if bd.get_flag() {
                    bd.get_signed_literal(7) as i8
                } else {
                    0
                };
            }
            // Loop-filter feature: signed 6-bit magnitude per segment.
            for f in &mut state.segment.lf_deltas {
                *f = if bd.get_flag() {
                    bd.get_signed_literal(6) as i8
                } else {
                    0
                };
            }
        }
        if update_map {
            for p in &mut state.segment.tree_probs {
                *p = if bd.get_flag() {
                    bd.get_literal(8) as u8
                } else {
                    255
                };
            }
        }
    }
    // `!enabled`: dixie.c sets update_map = update_data = 0 and reads no
    // further bits (lines 7978-7982) -- `state.segment`'s persistent fields
    // are simply left untouched.
    SegmentHeader {
        enabled: state.segment.enabled,
        update_map,
        abs_delta: state.segment.abs_delta,
        quantizer: state.segment.quant_deltas.map(i32::from),
        filter_strength: state.segment.lf_deltas.map(i32::from),
        tree_probs: state.segment.tree_probs,
    }
}

/// Parses the loop-filter sub-header for an **inter** frame (RFC 6386
/// §9.4), threading the persistent per-index ref/mode deltas through
/// `state.lf_deltas` instead of resetting them every frame (see the module
/// doc on [`super::state::LoopFilterDeltas`]).
///
/// Verified against dixie.c `decode_loopfilter_header` (rfc6386.txt lines
/// 7900-7922): `use_simple`/`level`/`sharpness`/`delta_enabled` are read
/// fresh every frame; `ref_delta`/`mode_delta` are only touched at all when
/// `delta_enabled && mode_ref_lf_delta_update`, and (as with segmentation
/// above) every index within that pass is unconditionally reassigned
/// (`bool_maybe_get_int`: flag clear means the delta becomes `0`, not
/// "unchanged") — the persistence boundary is the outer
/// `mode_ref_lf_delta_update` gate, exactly mirroring
/// [`parse_segmentation_inter`]'s `update_data`/`update_map` gates. This is
/// the fix for the "P1-era code builds a fresh `LoopFilterHeader` per
/// frame" latent bug: [`parse_loop_filter`] above is correct only for key
/// frames, where "previous" always means "just reset to zero".
fn parse_loop_filter_inter(bd: &mut BoolDecoder<'_>, state: &mut Vp8State) -> LoopFilterHeader {
    let simple = bd.get_flag();
    let level = bd.get_literal(6) as i32;
    let sharpness = bd.get_literal(3) as i32;
    state.lf_deltas.enabled = bd.get_flag();
    if state.lf_deltas.enabled {
        let delta_update = bd.get_flag(); // mode_ref_lf_delta_update
        if delta_update {
            for d in &mut state.lf_deltas.ref_deltas {
                *d = if bd.get_flag() {
                    bd.get_signed_literal(6) as i8
                } else {
                    0
                };
            }
            for d in &mut state.lf_deltas.mode_deltas {
                *d = if bd.get_flag() {
                    bd.get_signed_literal(6) as i8
                } else {
                    0
                };
            }
        }
    }
    LoopFilterHeader {
        simple,
        level,
        sharpness,
        delta_enabled: state.lf_deltas.enabled,
        ref_deltas: state.lf_deltas.ref_deltas.map(i32::from),
        mode_deltas: state.lf_deltas.mode_deltas.map(i32::from),
    }
}

impl Vp8Header {
    /// Parses a VP8 **inter**-frame header from `data` (a raw VP8 frame
    /// payload), threading persistent cross-frame state through `state`.
    ///
    /// Unlike a key frame, an inter-frame payload carries no start code or
    /// dimensions (RFC 6386 §9.1/§19.2: the 7-byte start-code+dimensions
    /// block after the 3-byte frame tag is `if (key_frame) { ... }` only,
    /// rfc6386.txt lines 6808-6811) — the caller supplies the current frame
    /// dimensions (known from the most recently decoded key frame).
    ///
    /// Returns the parsed header and the boolean decoder positioned
    /// immediately after the header section, ready to decode macroblock
    /// prediction modes — same contract as [`Vp8Header::parse`].
    ///
    /// Field order verified against RFC 6386 §19.2's bitstream-syntax table
    /// (rfc6386.txt lines 6804-6870, `token_prob_update()` 7187-7199,
    /// `mv_prob_update()` 7206-7219) and cross-checked against the embedded
    /// dixie.c reference decoder (`decode_reference_header` lines
    /// 7791-7808, `decode_entropy_header` lines 7722-7778, and the
    /// independent `split_ivf.py` static parser used to produce this
    /// package's conformance fixtures' `layout.txt` files).
    ///
    /// # Errors
    /// Fails if the payload is too short, is actually a key frame, declares
    /// an unsupported bitstream version, has a zero frame dimension, or the
    /// first partition size is zero or exceeds the payload.
    pub(crate) fn parse_interframe<'d>(
        data: &'d [u8],
        width: u32,
        height: u32,
        state: &mut Vp8State,
    ) -> CodecResult<(Self, BoolDecoder<'d>)> {
        if data.len() < 3 {
            return Err(CodecError::InvalidBitstream(
                "VP8: payload too small for an inter-frame tag".to_string(),
            ));
        }

        // --- 3-byte uncompressed frame tag (RFC 6386 §9.1) ---
        let tag = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
        let key_frame = (tag & 1) == 0;
        let version = ((tag >> 1) & 0x7) as u8;
        let _show_frame = ((tag >> 4) & 1) != 0;
        let first_partition_size = ((tag >> 5) & 0x7_FFFF) as usize;

        if key_frame {
            return Err(CodecError::InvalidBitstream(
                "VP8: expected an inter frame, got a key frame".to_string(),
            ));
        }
        if version > 3 {
            return Err(CodecError::InvalidBitstream(
                "VP8: unsupported bitstream version".to_string(),
            ));
        }
        if width == 0 || height == 0 {
            return Err(CodecError::InvalidBitstream(
                "VP8: zero frame dimension".to_string(),
            ));
        }

        // Inter frames have no start code / dimensions block: the header
        // (compressed) partition starts right after the 3-byte tag (dixie.c
        // `FRAME_HEADER_SZ = 3`, only key frames add `KEYFRAME_HEADER_SZ =
        // 7` more, rfc6386.txt lines 7712-7716).
        let header_end = 3usize;
        let partitions_start = header_end
            .checked_add(first_partition_size)
            .ok_or_else(|| {
                CodecError::InvalidBitstream("VP8: first partition size overflow".to_string())
            })?;
        if first_partition_size == 0 || partitions_start > data.len() {
            return Err(CodecError::InvalidBitstream(
                "VP8: first partition exceeds payload".to_string(),
            ));
        }

        state.ensure_segment_map_size(
            (width as usize).div_ceil(16) * (height as usize).div_ceil(16),
        );

        // The boolean decoder operates on the first (header) partition only.
        let header_partition = &data[header_end..partitions_start];
        let mut bd = BoolDecoder::new(header_partition);

        // --- segmentation header (RFC 6386 §9.3, §10) ---
        let segment = parse_segmentation_inter(&mut bd, state);

        // --- loop-filter header (RFC 6386 §9.4) ---
        let loop_filter = parse_loop_filter_inter(&mut bd, state);

        // --- token partition count (RFC 6386 §9.5) ---
        let log2_partitions = bd.get_literal(2);
        let num_token_partitions = 1usize << log2_partitions;

        // --- quantiser indices (RFC 6386 §9.6) --- identical bitstream
        // shape for both frame types (dixie.c `decode_quantizer_header`,
        // lines 7811-7827, does not branch on `is_keyframe` at all: every
        // field is always fully respecified this frame, so there is no
        // persistence to model and the key-frame helper is reused verbatim).
        let quant = parse_quant(&mut bd);

        // --- refresh golden/altref/copy/sign-bias/entropy/last (RFC 6386
        // §9.7-§9.8; §19.2 lines 6839-6849) ---
        let refresh_golden = bd.get_flag();
        let refresh_alt = bd.get_flag();
        let copy_to_golden = if refresh_golden {
            0
        } else {
            bd.get_literal(2) as u8
        };
        let copy_to_alt = if refresh_alt {
            0
        } else {
            bd.get_literal(2) as u8
        };
        let sign_bias_golden = bd.get_flag();
        let sign_bias_alt = bd.get_flag();
        state.sign_bias.golden = sign_bias_golden;
        state.sign_bias.altref = sign_bias_alt;

        let refresh_entropy_probs = bd.get_flag();
        if !refresh_entropy_probs {
            // Snapshot BEFORE any of this frame's own probability updates
            // below (RFC 6386 §9.9; dixie.c lines 8159-8163: the snapshot
            // runs immediately after this bit and before
            // `decode_entropy_header`). The matching restore is
            // `Vp8State::end_of_frame_entropy_restore` -- not called here;
            // see that function's doc comment for the call-site-wiring
            // scope boundary.
            state.saved_entropy = Some(state.entropy.clone());
        }
        let refresh_last = bd.get_flag();

        // --- DCT-token probability updates (RFC 6386 §9.9, §13.4) ---
        // Base is the *persistent* (carried-over) table -- unlike a key
        // frame, an inter frame does not reset to defaults first.
        state.entropy.coeff_probs = update_coeff_probs(&mut bd, &state.entropy.coeff_probs);
        let coeff_probs = state.entropy.coeff_probs;

        // --- mb_no_skip_coeff / prob_skip_false (RFC 6386 §9.10) ---
        let (mb_no_skip_coeff, prob_skip_false) = parse_skip_prob(&mut bd);

        // --- prob_intra / prob_last / prob_gf (RFC 6386 §9.10) ---
        let prob_intra = bd.get_literal(8) as u8;
        let prob_last = bd.get_literal(8) as u8;
        let prob_gf = bd.get_literal(8) as u8;

        // --- intra_16x16 (ymode) probability update (RFC 6386 §9.10) ---
        if bd.get_flag() {
            for p in &mut state.entropy.ymode_prob {
                *p = bd.get_literal(8) as u8;
            }
        }

        // --- intra_chroma (uv mode) probability update (RFC 6386 §9.10) ---
        if bd.get_flag() {
            for p in &mut state.entropy.uv_mode_prob {
                *p = bd.get_literal(8) as u8;
            }
        }

        // --- motion-vector probability update (RFC 6386 §17.2
        // `update_mvcontexts`, rfc6386.txt lines 6239-6256; bitstream syntax
        // `mv_prob_update()` lines 7206-7219) ---
        // `*p = x ? x<<1 : 1` (line 6252): a decoded literal of 0 does NOT
        // mean "leave unchanged" -- once the per-position update flag has
        // selected a new value, that value is unconditionally assigned (the
        // same flag-gates-a-value shape as the segmentation/loop-filter
        // deltas above). 0 doubled is still 0, which is not a legal VP8
        // probability (the boolean coder requires 1..=255), so the RFC
        // substitutes 1 for that one case.
        for c in 0..2 {
            for i in 0..MV_UPDATE_PROBS[c].len() {
                if bd.get_bool(MV_UPDATE_PROBS[c][i]) {
                    let x = bd.get_literal(7) as u8;
                    state.entropy.mv_probs[c][i] = if x != 0 { x << 1 } else { 1 };
                }
            }
        }

        // RFC 6386 §9.2: colour-space/clamping/scale are key-frame-only
        // fields (§9.2: "Information in this subsection does not appear in
        // interframes"); these are inert defaults for an inter-parsed
        // header (display-hint / redundant-safety fields, unused by
        // reconstruction -- see their doc comments above).
        let header = Self {
            width,
            height,
            version,
            horizontal_scale: 0,
            vertical_scale: 0,
            color_space: 0,
            clamping_required: true,
            segment,
            loop_filter,
            quant,
            coeff_probs,
            mb_no_skip_coeff,
            prob_skip_false,
            partitions_start,
            first_partition_size,
            num_token_partitions,
            is_keyframe: false,
            inter: InterFrameHeader {
                refresh_golden,
                refresh_alt,
                copy_to_golden,
                copy_to_alt,
                sign_bias_golden,
                sign_bias_alt,
                refresh_entropy_probs,
                refresh_last,
                prob_intra,
                prob_last,
                prob_gf,
            },
        };
        Ok((header, bd))
    }
}


