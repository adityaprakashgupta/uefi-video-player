//! Top-level MPEG-4 Visual elementary-stream decoder.
//!
//! [`Mpeg4VideoDecoder`] is the single entry point that turns a raw
//! ISO/IEC 14496-2 video elementary stream (the byte stream of §6.2.1
//! `VisualObjectSequence()` — start-code-delimited configuration
//! headers followed by VOPs) into display-order decoded frames. It
//! stitches together every layer this crate already implements:
//!
//! 1. **Start-code scan** (§6.2.1 / Table 6-3): the stream is split at
//!    each byte-aligned `00 00 01 xx` boundary and each unit is
//!    dispatched on its start-code value.
//! 2. **Configuration headers** (§6.2): `visual_object_sequence`
//!    (profile/level), `visual_object`, `video_object`,
//!    `video_object_layer` — parsed by [`crate::vol`].
//! 3. **Frame headers** (§6.2.4 / §6.2.5): `group_of_vop` (time-code
//!    sync reset) and `video_object_plane` — parsed by [`crate::vop`],
//!    leaving the bit reader at the macroblock layer.
//! 4. **Macroblock walks** (§6.2.6): the [`crate::vop_decode`]
//!    bitstream drivers for I- / P- / S(GMC)- / B-VOPs.
//! 5. **Frame assembly + reorder** (§7.6.1 / §6.1.3.8): the
//!    [`crate::sequence::SequenceDecoder`] owns the reference-frame
//!    chain and emits frames in display order.
//!
//! ## The §6.3.5 time model
//!
//! `modulo_time_base` seconds accumulate against the synchronisation
//! point of the previously decoded I-/P-/S(GMC)-VOP (or the last GOV
//! `time_code`); a B-VOP's `modulo_time_base` is instead relative to
//! the previous anchor **in display order** — the *past* anchor, whose
//! sync value the decoder keeps one slot behind the running one. From
//! the composed VOP times the §7.6.7 `TRB` / `TRD` temporal references
//! of each B-VOP fall out as plain tick differences.
//!
//! ## Scope
//!
//! Rectangular, progressive, non-scalable streams on the half-sample
//! prediction path — the [`crate::vop_decode`] gates apply. An uncoded
//! VOP (`vop_coded == 0`) reconstructs as a copy of the forward
//! reference per §6.3.5.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::BitReader;
use crate::block::InterMacroblock;
use crate::bvop_prediction::BVopSampleMode;
use crate::compat::{DecodeOptions, InverseTransformSelection};
use crate::frame_decode::{FrameDecodeError, PVopMbContent, SGmcMbContent};
use crate::framestore::DecodedFrame;
use crate::pvop_mv::PvopMbMotion;
use crate::sequence::SequenceDecoder;
use crate::vol::{
    SpriteEnable, VIDEO_OBJECT_LAYER_START_CODE_MAX, VIDEO_OBJECT_LAYER_START_CODE_MIN,
    VIDEO_OBJECT_START_CODE_MAX, VIDEO_OBJECT_START_CODE_MIN, VISUAL_OBJECT_SEQUENCE_END_CODE,
    VISUAL_OBJECT_SEQUENCE_START_CODE, VISUAL_OBJECT_START_CODE, VolHeader, VolParseError,
    parse_video_object_layer, parse_visual_object_header, parse_visual_object_sequence_header,
};
use crate::vop::{
    GROUP_OF_VOP_START_CODE, VOP_START_CODE, VopCodingType, VopContext, VopHeader, VopParseError,
    parse_group_of_vop_header, parse_vop_header_body,
};
use crate::vop_decode::{
    AnchorMbMotion, VopDecodeError, decode_b_vop_interlaced_macroblocks, decode_b_vop_macroblocks,
    decode_i_vop_macroblocks, decode_p_vop_macroblocks, decode_s_gmc_vop_macroblocks,
    vop_mb_dimensions,
};

/// §6.2.1 `user_data_start_code`.
const USER_DATA_START_CODE: u32 = 0x0000_01B2;

/// The four bytes a user-data payload must begin with for the
/// inverse-transform stream evidence (see [`encoder_build_of`]).
const ENCODER_SIGNATURE: &[u8; 4] = b"XviD";

/// The inverse-transform stream evidence of one user-data payload (the
/// bytes after the four start-code bytes): `Some(build)` when the
/// payload begins with the signature bytes immediately followed by at
/// least one ASCII decimal digit — `build` being the maximal digit
/// run read as an unsigned decimal number — and `None` otherwise.
///
/// The match is anchored at payload offset 0 and case-sensitive; a
/// digit run that does not fit 32 bits is no match; bytes after the
/// digit run are ignored.
///
/// The payload is one §6.2.2.1 `user_data()`: its bytes run to the
/// next start-code prefix, so a signature split over two units (or
/// over two calls of the decoder) is never assembled.
fn encoder_build_of(payload: &[u8]) -> Option<u32> {
    let rest = payload.strip_prefix(ENCODER_SIGNATURE)?;
    let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    rest[..digits].iter().try_fold(0u32, |build, &digit| {
        build.checked_mul(10)?.checked_add(u32::from(digit - b'0'))
    })
}

/// Errors raised by the elementary-stream decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamDecodeError {
    /// A configuration header failed to parse.
    Vol(VolParseError),
    /// A GOV / VOP header failed to parse.
    Vop(VopParseError),
    /// A VOP's macroblock layer failed to decode.
    VopDecode(VopDecodeError),
    /// Frame assembly / the reference chain failed.
    Frame(FrameDecodeError),
    /// A VOP arrived before any `video_object_layer` header.
    MissingVol,
    /// A §6.2.5.2 short-header picture failed to parse or decode.
    ShortHeader(crate::short_header::ShortHeaderError),
    /// A P-/S(GMC)-/B-VOP (or an uncoded VOP) arrived without the
    /// anchor frame(s) it references.
    MissingAnchor,
    /// A B-VOP's §7.6.7 temporal references were inconsistent
    /// (`TRD <= 0` or `TRB` outside `(0, TRD)`), meaning the bracketing
    /// anchor times do not straddle the B-VOP time.
    BadTemporalReference {
        /// Computed `TRB` (B-VOP minus past anchor, ticks).
        trb: i64,
        /// Computed `TRD` (future anchor minus past anchor, ticks).
        trd: i64,
    },
    /// §7.14 NEWPRED: a VOP names, in `vop_id_for_prediction`, a
    /// reference VOP that is not in the reference memory (never
    /// decoded, decoded before the last I-VOP, or pushed out of the
    /// memory by newer VOPs).
    MissingNewpredReference {
        /// The `vop_id` the VOP asked to be predicted from.
        vop_id: u16,
    },
}

impl core::fmt::Display for StreamDecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            StreamDecodeError::Vol(e) => write!(f, "stream decode: configuration header: {e}"),
            StreamDecodeError::Vop(e) => write!(f, "stream decode: VOP header: {e}"),
            StreamDecodeError::VopDecode(e) => write!(f, "stream decode: macroblock layer: {e}"),
            StreamDecodeError::Frame(e) => write!(f, "stream decode: frame assembly: {e:?}"),
            StreamDecodeError::ShortHeader(e) => write!(f, "stream decode: {e}"),
            StreamDecodeError::MissingVol => {
                write!(f, "stream decode: VOP before any video_object_layer header")
            }
            StreamDecodeError::MissingAnchor => {
                write!(f, "stream decode: VOP references a missing anchor frame")
            }
            StreamDecodeError::BadTemporalReference { trb, trd } => write!(
                f,
                "stream decode: inconsistent B-VOP temporal references (TRB {trb}, TRD {trd})"
            ),
            StreamDecodeError::MissingNewpredReference { vop_id } => write!(
                f,
                "stream decode: NEWPRED reference vop_id {vop_id} is not in the reference memory"
            ),
        }
    }
}


impl From<crate::short_header::ShortHeaderError> for StreamDecodeError {
    fn from(e: crate::short_header::ShortHeaderError) -> Self {
        StreamDecodeError::ShortHeader(e)
    }
}

impl From<VolParseError> for StreamDecodeError {
    fn from(e: VolParseError) -> Self {
        StreamDecodeError::Vol(e)
    }
}

impl From<VopParseError> for StreamDecodeError {
    fn from(e: VopParseError) -> Self {
        StreamDecodeError::Vop(e)
    }
}

impl From<VopDecodeError> for StreamDecodeError {
    fn from(e: VopDecodeError) -> Self {
        StreamDecodeError::VopDecode(e)
    }
}

impl From<FrameDecodeError> for StreamDecodeError {
    fn from(e: FrameDecodeError) -> Self {
        StreamDecodeError::Frame(e)
    }
}

/// The stateful top-level decoder for one MPEG-4 Visual elementary
/// stream (one video object layer).
///
/// Feed whole start-code-delimited byte buffers to
/// [`Mpeg4VideoDecoder::decode`]; each call returns the frames that
/// became displayable, in display order. Call
/// [`Mpeg4VideoDecoder::flush`] after the last buffer to release the
/// final held anchor (§6.1.3.8 one-slot reorder delay).
#[derive(Debug, Default)]
pub struct Mpeg4VideoDecoder {
    /// The [`crate::compat`] behaviour selection (default: literal
    /// spec).
    options: DecodeOptions,
    /// `profile_and_level_indication` from the VOS header (0 = unseen).
    profile_level: u8,
    /// The active VOL configuration.
    vol: Option<VolHeader>,
    /// §7.6.1 reference chain + §6.1.3.8 reorder buffer.
    sequence: SequenceDecoder,
    /// The most recent anchor's per-macroblock motion (raster order) —
    /// the §7.6.9.5.1 / §7.7.2.2 co-located source for B-VOP direct
    /// modes (field-predicted anchors keep their field pairs). `None`
    /// after an intra-only anchor.
    anchor_motion: Option<Vec<AnchorMbMotion>>,
    /// §6.3.5: seconds accumulated at the sync point of the most
    /// recently decoded anchor.
    sync_sec: u64,
    /// The sync value one anchor earlier — the base a B-VOP's
    /// `modulo_time_base` counts from (previous anchor in display
    /// order).
    b_base_sec: u64,
    /// Absolute time (ticks) of the past (forward) anchor.
    prev_anchor_ticks: Option<i64>,
    /// Absolute time (ticks) of the most recent (backward) anchor.
    last_anchor_ticks: Option<i64>,
    /// §6.2.5.2 short-header mode, entered when the first unit of a
    /// VOL-less stream is a `video_plane_with_short_header()`: the
    /// running 30000/1001 Hz tick clock and the previous
    /// `temporal_reference` (modulo-256 arithmetic, §6.3.5.2).
    short_header: Option<ShortHeaderClock>,
    /// §7.8.2 sprite memory of a basic static-sprite VOL: the
    /// reconstructed initial I-VOP (never displayed).
    sprite: Option<crate::static_sprite::SpritePlanes>,
    /// §7.14 NEWPRED reference memory: the anchors decoded since the
    /// last I-VOP, by `vop_id`, newest last (at most
    /// [`NEWPRED_MEMORY_VOPS`]).
    newpred_memory: alloc::collections::VecDeque<(u16, DecodedFrame)>,
    /// `video_object_id` of the most recent `video_object_start_code`
    /// (0 when the stream carried none).
    video_object_id: u8,
    /// The layer the fields above describe: `(video_object_id,
    /// video_object_layer_id)` of the most recent
    /// `video_object_layer_start_code`. `None` before the first VOL.
    layer: Option<(u8, u8)>,
    /// The decoding state of the other layers met so far (at most
    /// [`MAX_PARKED_LAYERS`], oldest first).
    parked: Vec<((u8, u8), LayerState)>,
    /// VOPs of scalability enhancement layers stepped over.
    enhancement_vops_skipped: u64,
    /// What the opt-in error concealment did so far.
    concealment: ConcealmentStats,
    /// The caller's worker budget (0 and 1 both mean serial).
    threads: usize,
    /// The build number of the most recent user-data unit carrying the
    /// encoder signature ([`encoder_build_of`]). Once set it is never
    /// cleared.
    encoder_build: Option<u32>,
}

/// What the opt-in error concealment
/// ([`DecodeOptions::error_concealment`]) did to a stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConcealmentStats {
    /// Damaged VOPs replaced by a copy of their forward reference.
    pub concealed_vops: u64,
    /// Damaged VOPs that produced no picture: their header could not
    /// be read, or there was no reference to copy.
    pub dropped_vops: u64,
}

/// The decoding state that belongs to one video object layer: its
/// configuration, reference chain, time bases and memories.
#[derive(Debug, Default)]
struct LayerState {
    vol: Option<VolHeader>,
    sequence: SequenceDecoder,
    anchor_motion: Option<Vec<AnchorMbMotion>>,
    sync_sec: u64,
    b_base_sec: u64,
    prev_anchor_ticks: Option<i64>,
    last_anchor_ticks: Option<i64>,
    sprite: Option<crate::static_sprite::SpritePlanes>,
    newpred_memory: alloc::collections::VecDeque<(u16, DecodedFrame)>,
}

/// Number of layers, besides the one being decoded, whose decoding
/// state (reference pictures included) is kept while the stream moves
/// between layers. A stream that visits more layers than this loses
/// the state of the least recently visited one: its next VOPs need a
/// fresh I-VOP.
pub const MAX_PARKED_LAYERS: usize = 4;

/// Number of decoded anchors the §7.14 NEWPRED reference memory keeps
/// (the specification leaves the size of the "additional reference
/// VOP memory" to the decoder; a selection older than this, or older
/// than the last I-VOP, is reported as
/// [`StreamDecodeError::MissingNewpredReference`]).
pub const NEWPRED_MEMORY_VOPS: usize = 16;

/// The short-header picture clock (see
/// [`Mpeg4VideoDecoder::decode_with_pts`]).
#[derive(Debug, Clone, Copy, Default)]
struct ShortHeaderClock {
    /// Ticks of the most recent picture (30000/1001 Hz units, starting
    /// at the first picture's `temporal_reference`).
    ticks: i64,
    /// `temporal_reference` of the most recent picture.
    last_tr: Option<u8>,
}

impl Mpeg4VideoDecoder {
    /// A fresh decoder with no configuration and an empty chain,
    /// decoding with the literal-spec behaviour
    /// ([`DecodeOptions::spec`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// A fresh decoder with an explicit [`crate::compat`] behaviour
    /// selection — pass [`DecodeOptions::ecosystem`] to match the
    /// black-box-observed ecosystem behaviour on the two documented
    /// spec divergences bit-for-bit.
    pub fn with_options(options: DecodeOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// The [`crate::compat`] behaviour selection this decoder was
    /// built with.
    pub fn options(&self) -> DecodeOptions {
        self.options
    }

    /// The encoder build number found in the stream's user data, if
    /// any: a user-data unit (`00 00 01 B2`) whose payload begins with
    /// the bytes `XviD` immediately followed by decimal digits has been
    /// decoded, and this is its digit run as a number (the most recent
    /// one when several units matched). Units are examined wherever
    /// they appear in the data handed to [`Mpeg4VideoDecoder::decode`],
    /// configuration data included, and in every mode — this accessor
    /// reports the evidence even when the options do not act on it.
    ///
    /// Under [`InverseTransformSelection::FromStream`] (what the
    /// ecosystem-compat mode selects) a detected build switches the
    /// decoder to the integer row–column inverse transform for every
    /// texture block decoded afterwards; the value itself does not
    /// influence the transform. It is never cleared.
    pub fn detected_encoder_build(&self) -> Option<u32> {
        self.encoder_build
    }

    /// The inverse transform the next VOP's texture blocks will be
    /// reconstructed with: [`InverseTransformSelection::Exact`] or
    /// [`InverseTransformSelection::VariantRc`] — the options'
    /// selection with `FromStream` resolved against
    /// [`Mpeg4VideoDecoder::detected_encoder_build`]. (Short-header
    /// pictures always use the exact transform.)
    pub fn active_inverse_transform(&self) -> InverseTransformSelection {
        match self.options.inverse_transform_selection() {
            InverseTransformSelection::VariantRc => InverseTransformSelection::VariantRc,
            InverseTransformSelection::FromStream if self.encoder_build.is_some() => {
                InverseTransformSelection::VariantRc
            }
            _ => InverseTransformSelection::Exact,
        }
    }

    /// The options one VOP's macroblock walk runs with: the decoder's
    /// own, with the inverse-transform selection resolved to the
    /// transform currently in effect.
    fn vop_options(&self) -> DecodeOptions {
        self.options
            .with_inverse_transform(self.active_inverse_transform())
    }

    /// Carry stream evidence over from a previous decoder instance of
    /// the same stream (a seek rebuilds the decoder; the selection
    /// lasts for the stream).
    fn inherit_stream_evidence(&mut self, previous: &Self) {
        self.encoder_build = previous.encoder_build;
    }

    /// Return each VOP's frame from the call that decodes it, in coding
    /// order, rather than in §6.1.3.8 display order (for a container
    /// whose presentation times order the frames). Each frame carries
    /// the container pts of the call that decoded it and its §6.3.5
    /// tick time; [`Mpeg4VideoDecoder::flush`] then returns nothing.
    /// Default `false` (display order). Select it before the first
    /// VOP: an anchor already held for display when it is switched on
    /// is released only by the next flush.
    pub fn set_coded_order_output(&mut self, coded_order: bool) {
        self.sequence.set_coded_order(coded_order);
    }

    /// The active VOL header, once one has been decoded.
    pub fn vol(&self) -> Option<&VolHeader> {
        self.vol.as_ref()
    }

    /// The `profile_and_level_indication` from the VOS header (0 when
    /// the stream carried none so far).
    pub fn profile_level(&self) -> u8 {
        self.profile_level
    }

    /// Decode every start-code-delimited unit in `data`, returning the
    /// frames that became displayable, in display order.
    ///
    /// `data` must start at (or before) a `00 00 01` start-code prefix;
    /// bytes ahead of the first start code are skipped. Units are
    /// processed in stream order; configuration headers update the
    /// decoder state, VOPs decode to frames.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<DecodedFrame>, StreamDecodeError> {
        self.decode_with_pts(data, None)
    }

    /// [`Mpeg4VideoDecoder::decode`] with a container presentation
    /// timestamp: every frame produced by a VOP in `data` gets
    /// `container_pts` as its [`DecodedFrame::pts`] (a container
    /// packet's pts is a display-order stamp for the VOP it carries,
    /// so it survives the §6.1.3.8 reorder attached to the right
    /// frame). Frames *released* by this call but produced by an
    /// earlier packet keep that packet's stamp. Every frame also
    /// carries the §6.3.5 composed tick time
    /// ([`DecodedFrame::pts_ticks`], units of
    /// `1 / vop_time_increment_resolution`).
    pub fn decode_with_pts(
        &mut self,
        data: &[u8],
        container_pts: Option<i64>,
    ) -> Result<Vec<DecodedFrame>, StreamDecodeError> {
        let threads = self.threads;
        crate::frame_decode::with_assembly_threads(threads, || {
            self.decode_units(data, container_pts)
        })
    }

    /// Let the decoder use up to `threads` workers of its own (default
    /// 1: everything runs on the calling thread). The budget goes to
    /// the motion-compensated reconstruction of P- and B-VOPs, split
    /// over bands of macroblock rows on scoped threads for the
    /// duration of a call; the decoded pictures are the same at every
    /// budget.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    /// The worker budget in effect ([`Mpeg4VideoDecoder::set_threads`]).
    pub fn threads(&self) -> usize {
        self.threads.max(1)
    }

    fn decode_units(
        &mut self,
        data: &[u8],
        container_pts: Option<i64>,
    ) -> Result<Vec<DecodedFrame>, StreamDecodeError> {
        let mut out = Vec::new();
        // §6.2.1 / §6.2.5.2: a stream whose first unit is a
        // `short_video_start_marker` (no VOL ever seen) is a
        // short-header stream; every subsequent picture follows the
        // abbreviated syntax.
        if self.vol.is_none() && self.short_header.is_none() {
            let first_sc = scan_start_codes(data).first().copied();
            let first_sh = crate::short_header::scan_short_header_pictures(data)
                .first()
                .copied();
            if let Some(sh) = first_sh
                && first_sc.is_none_or(|sc| sh < sc)
            {
                self.short_header = Some(ShortHeaderClock::default());
            }
        }
        if self.short_header.is_some() {
            let starts = crate::short_header::scan_short_header_pictures(data);
            for (idx, &start) in starts.iter().enumerate() {
                let end = starts.get(idx + 1).copied().unwrap_or(data.len());
                self.decode_short_header_unit(&data[start..end], container_pts, &mut out)?;
            }
            return Ok(out);
        }
        let starts = scan_start_codes(data);
        for (idx, &start) in starts.iter().enumerate() {
            let end = starts.get(idx + 1).copied().unwrap_or(data.len());
            let unit = &data[start..end];
            self.decode_unit(unit, container_pts, &mut out)?;
        }
        Ok(out)
    }

    /// Release the final held anchor at end-of-stream (§6.1.3.8) —
    /// of the current layer first, then of every other layer the
    /// stream visited.
    pub fn flush(&mut self) -> Vec<DecodedFrame> {
        let current = self.layer.unwrap_or((0, 0));
        let mut out = self.sequence.flush();
        for frame in out.iter_mut() {
            frame.set_layer(current);
        }
        for (id, state) in self.parked.iter_mut() {
            for mut frame in state.sequence.flush() {
                frame.set_layer(*id);
                out.push(frame);
            }
        }
        out
    }

    /// The layer the next VOP belongs to: `(video_object_id,
    /// video_object_layer_id)` of the most recent
    /// `video_object_layer_start_code`; `None` before the first one.
    pub fn current_layer(&self) -> Option<(u8, u8)> {
        self.layer
    }

    /// Number of VOPs stepped over because their layer is a
    /// scalability enhancement layer (`scalability == 1`): the base
    /// layer of such a stream decodes, the enhancement does not.
    pub fn enhancement_vops_skipped(&self) -> u64 {
        self.enhancement_vops_skipped
    }

    /// Make `id` the current layer: park the state of the layer being
    /// left and bring back (or start) the state of the one entered.
    fn enter_layer(&mut self, id: (u8, u8)) {
        if self.layer == Some(id) {
            return;
        }
        let Some(leaving) = self.layer.replace(id) else {
            // The first layer of the stream: nothing to park.
            return;
        };
        let coded_order = self.sequence.coded_order();
        let entering = match self.parked.iter().position(|(held, _)| *held == id) {
            Some(index) => self.parked.remove(index).1,
            None => {
                let mut fresh = LayerState::default();
                fresh.sequence.set_coded_order(coded_order);
                fresh
            }
        };
        let left = LayerState {
            vol: core::mem::replace(&mut self.vol, entering.vol),
            sequence: core::mem::replace(&mut self.sequence, entering.sequence),
            anchor_motion: core::mem::replace(&mut self.anchor_motion, entering.anchor_motion),
            sync_sec: core::mem::replace(&mut self.sync_sec, entering.sync_sec),
            b_base_sec: core::mem::replace(&mut self.b_base_sec, entering.b_base_sec),
            prev_anchor_ticks: core::mem::replace(
                &mut self.prev_anchor_ticks,
                entering.prev_anchor_ticks,
            ),
            last_anchor_ticks: core::mem::replace(
                &mut self.last_anchor_ticks,
                entering.last_anchor_ticks,
            ),
            sprite: core::mem::replace(&mut self.sprite, entering.sprite),
            newpred_memory: core::mem::replace(&mut self.newpred_memory, entering.newpred_memory),
        };
        if self.parked.len() == MAX_PARKED_LAYERS {
            self.parked.remove(0);
        }
        self.parked.push((leaving, left));
    }

    /// Decode one `video_plane_with_short_header()` picture
    /// (§6.2.5.2): I pictures enter the chain as intra anchors, P
    /// pictures predict from the previous picture with the Table 6-28
    /// fixed tools (half-sample, `vop_rounding_type == 0`). The frame's
    /// tick time counts `temporal_reference` at 30000/1001 Hz from the
    /// first picture.
    fn decode_short_header_unit(
        &mut self,
        unit: &[u8],
        container_pts: Option<i64>,
        out: &mut Vec<DecodedFrame>,
    ) -> Result<(), StreamDecodeError> {
        let mut br = BitReader::new(unit);
        let pic = crate::short_header::parse_short_header_picture(&mut br)?;
        let entries = crate::short_header::decode_short_header_macroblocks(&mut br, &pic)?;
        let (mb_width, mb_height) = pic.source_format.mb_dimensions();
        match pic.coding_type {
            VopCodingType::I => {
                let mbs = crate::short_header::intra_macroblocks(&entries)
                    .expect("an I picture decodes to intra macroblocks only");
                out.extend(self.sequence.push_i_vop(mb_width, mb_height, &mbs)?);
            }
            _ => {
                if self.sequence.store().p_vop_reference().is_none() {
                    return Err(StreamDecodeError::MissingAnchor);
                }
                out.extend(self.sequence.push_p_vop(
                    mb_width,
                    mb_height,
                    &entries,
                    0,
                    BVopSampleMode::HalfPel,
                    8,
                )?);
            }
        }
        self.anchor_motion = None;
        // §6.3.5.2 temporal_reference: modulo-256 increments at
        // 30000/1001 Hz.
        let clock = self
            .short_header
            .get_or_insert_with(ShortHeaderClock::default);
        let ticks = match clock.last_tr {
            None => i64::from(pic.temporal_reference),
            Some(prev) => clock.ticks + i64::from(pic.temporal_reference.wrapping_sub(prev)),
        };
        clock.ticks = ticks;
        clock.last_tr = Some(pic.temporal_reference);
        if let Some(pending) = produced_anchor(&mut self.sequence, out) {
            pending.set_pts(container_pts);
            pending.set_pts_ticks(Some(ticks));
        }
        Ok(())
    }

    /// Dispatch one start-code-delimited unit.
    fn decode_unit(
        &mut self,
        unit: &[u8],
        container_pts: Option<i64>,
        out: &mut Vec<DecodedFrame>,
    ) -> Result<(), StreamDecodeError> {
        let code = u32::from_be_bytes([unit[0], unit[1], unit[2], unit[3]]);
        match code {
            VISUAL_OBJECT_SEQUENCE_START_CODE => {
                self.profile_level = parse_visual_object_sequence_header(unit)?;
            }
            VISUAL_OBJECT_SEQUENCE_END_CODE => {}
            USER_DATA_START_CODE => {
                // Inverse-transform stream evidence: sticky once seen.
                if let Some(build) = encoder_build_of(&unit[4..]) {
                    self.encoder_build = Some(build);
                }
            }
            VISUAL_OBJECT_START_CODE => {
                let _ = parse_visual_object_header(unit)?;
            }
            VIDEO_OBJECT_START_CODE_MIN..=VIDEO_OBJECT_START_CODE_MAX => {
                // A bare video_object_start_code carries only its id:
                // the object the following layers belong to.
                self.video_object_id = (code - VIDEO_OBJECT_START_CODE_MIN) as u8;
            }
            VIDEO_OBJECT_LAYER_START_CODE_MIN..=VIDEO_OBJECT_LAYER_START_CODE_MAX => {
                // §6.2.1: the VOPs that follow belong to this layer.
                // Each layer has its own reference chain and clock.
                let layer_id = (code - VIDEO_OBJECT_LAYER_START_CODE_MIN) as u8;
                self.enter_layer((self.video_object_id, layer_id));
                let vol = parse_video_object_layer(unit, self.profile_level)?;
                if self.vol != Some(vol) {
                    // A different layer configuration: its sprite (if
                    // any) arrives with its own initial I-VOP.
                    self.sprite = None;
                }
                self.vol = Some(vol);
            }
            GROUP_OF_VOP_START_CODE => {
                let gov = parse_group_of_vop_header(unit)?;
                // §6.3.4: the time_code marks a new synchronisation
                // point for the following VOPs.
                let secs = u64::from(gov.time_code.hours) * 3600
                    + u64::from(gov.time_code.minutes) * 60
                    + u64::from(gov.time_code.seconds);
                self.sync_sec = secs;
                self.b_base_sec = secs;
            }
            VOP_START_CODE => {
                if self.vol.is_some_and(|vol| vol.scalability) {
                    // A scalability enhancement layer: its VOPs refine
                    // another layer's pictures (ref_select_code,
                    // §7.9). The layers it builds on decode without
                    // it; its own VOPs are stepped over.
                    self.enhancement_vops_skipped += 1;
                    return Ok(());
                }
                let first = out.len();
                match self.decode_vop_unit(unit, container_pts, out, false) {
                    Ok(()) => {}
                    Err(error) if self.options.error_concealment && is_stream_damage(&error) => {
                        self.conceal_vop(unit, container_pts, out);
                    }
                    Err(error) => return Err(error),
                }
                let layer = self.layer.unwrap_or((0, 0));
                for frame in &mut out[first..] {
                    frame.set_layer(layer);
                }
            }
            _ => {
                // Unknown / reserved start code: skip. (Stuffing and
                // extension units do not affect the layers we decode.)
            }
        }
        Ok(())
    }

    /// [`DecodeOptions::error_concealment`]: stand in for a VOP that
    /// failed to decode. With a readable header and a reference, the
    /// VOP becomes the §6.3.5 `vop_coded == 0` copy of its forward
    /// reference (an anchor still enters the chain and moves the
    /// clock); otherwise it is dropped.
    fn conceal_vop(
        &mut self,
        unit: &[u8],
        container_pts: Option<i64>,
        out: &mut Vec<DecodedFrame>,
    ) {
        let first = out.len();
        self.sequence.set_reference_override(None);
        if self
            .decode_vop_unit(unit, container_pts, out, true)
            .is_err()
        {
            out.truncate(first);
            self.concealment.dropped_vops += 1;
            return;
        }
        self.concealment.concealed_vops += 1;
    }

    /// What the opt-in error concealment did so far (all zero while
    /// [`DecodeOptions::error_concealment`] is off).
    pub fn concealment(&self) -> ConcealmentStats {
        self.concealment
    }

    /// Decode one `video_object_plane` unit end-to-end.
    /// `as_uncoded` reconstructs it as the §6.3.5 `vop_coded == 0`
    /// copy of its forward reference whatever its body says (the
    /// concealment of a damaged VOP).
    fn decode_vop_unit(
        &mut self,
        unit: &[u8],
        container_pts: Option<i64>,
        out: &mut Vec<DecodedFrame>,
        as_uncoded: bool,
    ) -> Result<(), StreamDecodeError> {
        let vol = self.vol.ok_or(StreamDecodeError::MissingVol)?;
        if !(4..=12).contains(&vol.bits_per_pixel) {
            // §6.3.3: `bits_per_pixel` takes values between 4 and 12.
            return Err(StreamDecodeError::Vol(VolParseError::UnsupportedBranch(
                "bits_per_pixel outside 4..=12",
            )));
        }
        let (mb_width, mb_height) = vop_mb_dimensions(&vol);
        let mb_count = mb_width * mb_height;

        let mut br = BitReader::new(unit);
        br.skip_bits(32)
            .map_err(|_| StreamDecodeError::Vop(VopParseError::Truncated))?;
        let vop = parse_vop_header_body(
            &mut br,
            vol.time_increment_resolution,
            VopContext::from_vol(&vol),
        )?;

        let res = i64::from(vol.time_increment_resolution.max(1));
        let is_anchor = !matches!(vop.coding_type, VopCodingType::B);
        // §6.3.3 `quarter_sample`: selects the §7.6.2.1 vs §7.6.2.2
        // luminance sub-pel grid for every inter path of this VOL.
        let sample_mode = sample_mode_of(&vol);

        // §6.3.5 composed display time of *this* VOP, in ticks of
        // 1 / vop_time_increment_resolution: an anchor counts its
        // modulo_time_base from the previous anchor's sync point, a
        // B-VOP from the past anchor in display order.
        let base_sec = if is_anchor {
            self.sync_sec
        } else {
            self.b_base_sec
        };
        let vop_ticks = (base_sec + u64::from(vop.modulo_time_base)) as i64 * res
            + i64::from(vop.time_increment);

        if matches!(vol.sprite_enable, SpriteEnable::Static) {
            if as_uncoded {
                // A sprite VOP is not a copy of a previous picture.
                return Err(StreamDecodeError::MissingAnchor);
            }
            return self.decode_static_sprite_vop(
                &vol,
                &vop,
                &mut br,
                res,
                (container_pts, vop_ticks),
                out,
            );
        }

        if !vop.coded || as_uncoded {
            return self.decode_uncoded_vop(
                &vop,
                (mb_count, as_uncoded),
                mb_width,
                mb_height,
                res,
                (container_pts, vop_ticks),
                out,
            );
        }

        // §7.14 NEWPRED: select the reference this VOP names.
        self.sequence.set_reference_override(None);
        if let Some(newpred) = vol.newpred {
            if !newpred.segment_is_vop {
                // Per-packet reference selection restricts motion
                // compensation to each packet's own area of its own
                // reference picture.
                return Err(StreamDecodeError::Vop(VopParseError::UnsupportedBranch(
                    "newpred_segment_type == Video Packet (per-packet reference selection, \
                     subclause 7.14.1)",
                )));
            }
            if let Some(id) = vop.vop_id_for_prediction {
                match vop.coding_type {
                    // An I-VOP predicts from nothing.
                    VopCodingType::I => {}
                    VopCodingType::P | VopCodingType::S => {
                        let reference = self
                            .newpred_memory
                            .iter()
                            .rev()
                            .find(|(held, _)| *held == id)
                            .map(|(_, frame)| frame.clone())
                            .ok_or(StreamDecodeError::MissingNewpredReference { vop_id: id })?;
                        self.sequence.set_reference_override(Some(reference));
                    }
                    VopCodingType::B => {
                        // §7.14.1 replaces "the reference VOP"; a
                        // B-VOP has two.
                        return Err(StreamDecodeError::Vop(VopParseError::UnsupportedBranch(
                            "vop_id_for_prediction on a B-VOP",
                        )));
                    }
                }
            }
        }

        match vop.coding_type {
            VopCodingType::I => {
                // §6.2.5.3: a data_partitioned VOL rearranges the I-/P-
                // VOP macroblock layer into marker-separated partitions.
                let mbs = if vol.data_partitioned {
                    crate::vop_decode::decode_i_vop_macroblocks_dp(
                        &mut br,
                        &vol,
                        &vop,
                        self.vop_options(),
                    )?
                } else {
                    decode_i_vop_macroblocks(&mut br, &vol, &vop, self.vop_options())?
                };
                out.extend(self.sequence.push_i_vop_depth(
                    mb_width,
                    mb_height,
                    &mbs,
                    u32::from(vol.bits_per_pixel),
                )?);
                self.anchor_motion = None;
            }
            VopCodingType::P => {
                if self.sequence.store().p_vop_reference().is_none() {
                    return Err(StreamDecodeError::MissingAnchor);
                }
                let entries = if vol.data_partitioned {
                    crate::vop_decode::decode_p_vop_macroblocks_dp(
                        &mut br,
                        &vol,
                        &vop,
                        self.vop_options(),
                    )?
                } else {
                    decode_p_vop_macroblocks(&mut br, &vol, &vop, self.vop_options())?
                };
                self.anchor_motion = Some(motion_of_p_entries(&entries));
                out.extend(if vol.obmc_disable {
                    self.sequence.push_p_vop(
                        mb_width,
                        mb_height,
                        &entries,
                        vop.rounding_type,
                        sample_mode,
                        u32::from(vol.bits_per_pixel),
                    )?
                } else {
                    // §7.6.6: overlapped motion compensation for the
                    // luminance plane (half-sample mode only — the
                    // walk gates the qpel+OBMC combination).
                    self.sequence.push_p_vop_obmc(
                        mb_width,
                        mb_height,
                        &entries,
                        vop.rounding_type,
                        u32::from(vol.bits_per_pixel),
                    )?
                });
            }
            VopCodingType::S => {
                if self.sequence.store().p_vop_reference().is_none() {
                    return Err(StreamDecodeError::MissingAnchor);
                }
                let (entries, geometry) = if vol.data_partitioned {
                    crate::vop_decode::decode_s_gmc_vop_macroblocks_dp(
                        &mut br,
                        &vol,
                        &vop,
                        self.vop_options(),
                    )?
                } else {
                    decode_s_gmc_vop_macroblocks(&mut br, &vol, &vop, self.vop_options())?
                };
                self.anchor_motion = Some(motion_of_s_entries(&entries));
                out.extend(self.sequence.push_s_gmc_vop(
                    mb_width,
                    mb_height,
                    &entries,
                    &geometry,
                    vop.rounding_type,
                    sample_mode,
                    u32::from(vol.bits_per_pixel),
                )?);
            }
            VopCodingType::B => {
                let (trb, trd) = self.b_vop_temporal_refs(&vop, res)?;
                if vol.interlaced {
                    let entries = decode_b_vop_interlaced_macroblocks(
                        &mut br,
                        &vol,
                        &vop,
                        trb,
                        trd,
                        self.anchor_motion.as_deref(),
                        self.vop_options(),
                    )?;
                    let field_mode = if vol.quarter_sample {
                        crate::bvop_field_motion::FieldSampleMode::QuarterSample {
                            bits_per_pixel: u32::from(vol.bits_per_pixel),
                        }
                    } else {
                        crate::bvop_field_motion::FieldSampleMode::HalfSample
                    };
                    out.extend(self.sequence.push_b_vop_interlaced(
                        mb_width,
                        mb_height,
                        &entries,
                        vop.rounding_type,
                        sample_mode,
                        field_mode,
                        u32::from(vol.bits_per_pixel),
                    )?);
                } else {
                    let progressive: Vec<PvopMbMotion> = self
                        .anchor_motion
                        .as_deref()
                        .map(|m| m.iter().map(|a| a.progressive()).collect())
                        .unwrap_or_default();
                    let entries = decode_b_vop_macroblocks(
                        &mut br,
                        &vol,
                        &vop,
                        trb,
                        trd,
                        self.anchor_motion.as_deref().map(|_| &progressive[..]),
                        self.vop_options(),
                    )?;
                    out.extend(self.sequence.push_b_vop(
                        mb_width,
                        mb_height,
                        &entries,
                        vop.rounding_type,
                        sample_mode,
                        u32::from(vol.bits_per_pixel),
                    )?);
                }
            }
        }

        // Stamp the frame this VOP produced: a B-VOP was appended to
        // `out` (displayed immediately); an anchor is the held
        // §6.1.3.8 pending frame.
        if is_anchor {
            if let Some(pending) = produced_anchor(&mut self.sequence, out) {
                pending.set_pts(container_pts);
                pending.set_pts_ticks(Some(vop_ticks));
            }
            self.advance_anchor_time(&vop, res);
            // §7.14 / §E.1.6.4: a correctly decoded anchor joins the
            // NEWPRED reference memory; nothing before the last I-VOP
            // may be referred to.
            if let Some(id) = vop.vop_id {
                if matches!(vop.coding_type, VopCodingType::I) {
                    self.newpred_memory.clear();
                }
                if let Some(frame) = self.sequence.store().backward() {
                    if self.newpred_memory.len() == NEWPRED_MEMORY_VOPS {
                        self.newpred_memory.pop_front();
                    }
                    self.newpred_memory.push_back((id, frame.clone()));
                }
            }
        } else if let Some(frame) = out.last_mut() {
            frame.set_pts(container_pts);
            frame.set_pts_ticks(Some(vop_ticks));
        }
        Ok(())
    }

    /// One VOP of a basic static-sprite VOL (§7.8, `sprite_enable ==
    /// "static"`, `low_latency_sprite_enable == 0`).
    ///
    /// §7.8.1: the initial I-VOP is the sprite — reconstructed at
    /// `sprite_width × sprite_height` (§7.8.2 gives the sprite arrays
    /// those dimensions, and §6.2.5 sends no VOP size for it), stored
    /// in the sprite memory and not displayed. Every later VOP is an
    /// S-VOP carrying only `sprite_trajectory()` (+ the brightness
    /// factor): it is reconstructed by warping the sprite memory
    /// (§7.8.4 reference points, §7.8.5 warp — affine for up to three
    /// points, perspective for four — and the §7.8.6 static sample
    /// reconstruction).
    fn decode_static_sprite_vop(
        &mut self,
        vol: &VolHeader,
        vop: &VopHeader,
        br: &mut BitReader<'_>,
        res: i64,
        (container_pts, vop_ticks): (Option<i64>, i64),
        out: &mut Vec<DecodedFrame>,
    ) -> Result<(), StreamDecodeError> {
        let unsupported = |what| StreamDecodeError::Vop(VopParseError::UnsupportedBranch(what));
        if vol.low_latency_sprite_enable.unwrap_or(false) {
            return Err(unsupported("low_latency_sprite_enable"));
        }
        if vol.bits_per_pixel != 8 {
            // The §7.8.2 sprite memory is an 8-bit store.
            return Err(unsupported("static sprite with bits_per_pixel != 8"));
        }
        let geometry = vol
            .sprite_geometry
            .ok_or_else(|| unsupported("static sprite without geometry"))?;
        match vop.coding_type {
            VopCodingType::I => {
                if !vop.coded {
                    return Err(unsupported("static sprite I-VOP with vop_coded == 0"));
                }
                // The sprite I-VOP is coded on the sprite's own
                // macroblock grid.
                let sprite_vol = VolHeader {
                    width: geometry.width,
                    height: geometry.height,
                    ..*vol
                };
                let (mb_width, mb_height) = vop_mb_dimensions(&sprite_vol);
                let mbs = if vol.data_partitioned {
                    crate::vop_decode::decode_i_vop_macroblocks_dp(
                        br,
                        &sprite_vol,
                        vop,
                        self.vop_options(),
                    )?
                } else {
                    decode_i_vop_macroblocks(br, &sprite_vol, vop, self.vop_options())?
                };
                let mut frame = DecodedFrame::new(mb_width * 16, mb_height * 16, VopCodingType::I)
                    .map_err(FrameDecodeError::from)?;
                for (idx, mb) in mbs.iter().enumerate() {
                    frame
                        .blit_macroblock(idx % mb_width, idx / mb_width, mb)
                        .map_err(FrameDecodeError::from)?;
                }
                // Crop the macroblock-aligned reconstruction to the
                // sprite arrays (§7.8.2: sprite_width × sprite_height
                // luminance, `// 2` chrominance).
                self.sprite = Some(
                    crate::static_sprite::SpritePlanes::from_aligned(
                        frame.luma_samples(),
                        frame.cb_samples(),
                        frame.cr_samples(),
                        mb_width * 16,
                        usize::from(geometry.width),
                        usize::from(geometry.height),
                        i64::from(geometry.left),
                        i64::from(geometry.top),
                    )
                    .ok_or_else(|| unsupported("static sprite geometry"))?,
                );
                self.anchor_motion = None;
                self.advance_anchor_time(vop, res);
                Ok(())
            }
            VopCodingType::S => {
                let sprite = self
                    .sprite
                    .as_ref()
                    .ok_or(StreamDecodeError::MissingAnchor)?;
                if vol.width == 0 || vol.height == 0 {
                    return Err(unsupported("static sprite VOP of zero size"));
                }
                let (mb_width, mb_height) = vop_mb_dimensions(vol);
                let (fw, fh) = (mb_width * 16, mb_height * 16);
                let accuracy = vol
                    .sprite_warping_accuracy
                    .ok_or_else(|| unsupported("static sprite without warping accuracy"))?;
                let bpp = u32::from(vol.bits_per_pixel);
                // `vop_coded == 0` carries no trajectory: the VOP shows
                // the sprite through the identity warp.
                let block = vop.static_sprite.unwrap_or(crate::vop::StaticSpriteVop {
                    warping_points: 0,
                    trajectory: [[0; 2]; 4],
                    brightness_change: None,
                });
                let (luma, cb, cr) = crate::static_sprite::warp_static_sprite_vop(
                    sprite,
                    u32::from(vol.width),
                    u32::from(vol.height),
                    fw,
                    fh,
                    accuracy,
                    bpp,
                    block.warping_points,
                    &block.trajectory,
                    block.brightness_change,
                )
                .ok_or_else(|| unsupported("static sprite warp"))?;
                let frame = DecodedFrame::from_planes(fw, fh, VopCodingType::S, luma, cb, cr)
                    .map_err(FrameDecodeError::from)?;
                out.extend(self.sequence.push_reconstructed_anchor(frame));
                self.anchor_motion = None;
                if let Some(pending) = produced_anchor(&mut self.sequence, out) {
                    pending.set_pts(container_pts);
                    pending.set_pts_ticks(Some(vop_ticks));
                }
                self.advance_anchor_time(vop, res);
                Ok(())
            }
            // §7.8.1: a static-sprite VOL holds one I-VOP and S-VOPs.
            _ => Err(unsupported("P/B-VOP in a static sprite VOL")),
        }
    }

    /// §6.3.5 `vop_coded == 0`: the reconstructed VOP is a copy of the
    /// forward reference (per §7.6.7). An uncoded anchor still enters
    /// the reference chain and advances the time base; an uncoded
    /// B-VOP displays the copy immediately.
    #[allow(clippy::too_many_arguments)]
    fn decode_uncoded_vop(
        &mut self,
        vop: &VopHeader,
        (mb_count, concealed): (usize, bool),
        mb_width: usize,
        mb_height: usize,
        res: i64,
        (container_pts, vop_ticks): (Option<i64>, i64),
        out: &mut Vec<DecodedFrame>,
    ) -> Result<(), StreamDecodeError> {
        if self.sequence.store().p_vop_reference().is_none() {
            return Err(StreamDecodeError::MissingAnchor);
        }
        let vol = self.vol.as_ref().expect("vol checked by caller");
        let bpp = u32::from(vol.bits_per_pixel);
        match vop.coding_type {
            VopCodingType::B => {
                // Copy of the forward reference, displayed immediately:
                // a forward-only zero-MV, zero-residual B-VOP.
                let entries: Vec<_> = (0..mb_count).map(|_| forward_copy_b_mb()).collect();
                out.extend(self.sequence.push_b_vop(
                    mb_width,
                    mb_height,
                    &entries,
                    0,
                    BVopSampleMode::HalfPel,
                    bpp,
                )?);
                if let Some(frame) = out.last_mut() {
                    frame.set_pts(container_pts);
                    frame.set_pts_ticks(Some(vop_ticks));
                    if concealed {
                        frame.set_concealed_macroblocks(mb_count as u32);
                    }
                }
            }
            _ => {
                // Anchor: an all-skipped P assembly copies the forward
                // reference and installs the copy as the new anchor.
                let entries: Vec<_> = (0..mb_count)
                    .map(|_| PVopMbContent::Inter {
                        motion: PvopMbMotion::Skipped,
                        residual: InterMacroblock::zero(),
                    })
                    .collect();
                self.anchor_motion =
                    Some(vec![AnchorMbMotion::Frame(PvopMbMotion::Skipped); mb_count]);
                // All-skipped MBs are integer zero-MV copies, so the
                // sub-pel mode is immaterial; pass the VOL's anyway.
                let sample_mode = sample_mode_of(vol);
                out.extend(self.sequence.push_p_vop(
                    mb_width,
                    mb_height,
                    &entries,
                    0,
                    sample_mode,
                    bpp,
                )?);
                if let Some(pending) = produced_anchor(&mut self.sequence, out) {
                    pending.set_pts(container_pts);
                    pending.set_pts_ticks(Some(vop_ticks));
                    if concealed {
                        pending.set_concealed_macroblocks(mb_count as u32);
                    }
                }
                self.advance_anchor_time(vop, res);
            }
        }
        Ok(())
    }

    /// Advance the §6.3.5 anchor time base with a just-decoded anchor
    /// VOP's `modulo_time_base` + `vop_time_increment`.
    fn advance_anchor_time(&mut self, vop: &VopHeader, res: i64) {
        // The B-VOP base becomes the sync point *this* anchor counted
        // from (the previous anchor's sync).
        self.b_base_sec = self.sync_sec;
        self.sync_sec += u64::from(vop.modulo_time_base);
        let ticks = self.sync_sec as i64 * res + i64::from(vop.time_increment);
        self.prev_anchor_ticks = self.last_anchor_ticks;
        self.last_anchor_ticks = Some(ticks);
    }

    /// Compute the §7.6.7 `TRB` / `TRD` for a B-VOP from the composed
    /// VOP times.
    fn b_vop_temporal_refs(
        &self,
        vop: &VopHeader,
        res: i64,
    ) -> Result<(i32, i32), StreamDecodeError> {
        let (Some(prev), Some(last)) = (self.prev_anchor_ticks, self.last_anchor_ticks) else {
            return Err(StreamDecodeError::MissingAnchor);
        };
        // §6.3.5: a B-VOP's modulo_time_base counts from the previous
        // anchor in *display* order — the past anchor's sync point.
        let b_ticks = (self.b_base_sec + u64::from(vop.modulo_time_base)) as i64 * res
            + i64::from(vop.time_increment);
        let trd = last - prev;
        let trb = b_ticks - prev;
        if trd <= 0 || trb <= 0 || trb >= trd {
            return Err(StreamDecodeError::BadTemporalReference { trb, trd });
        }
        Ok((trb as i32, trd as i32))
    }
}

/// The §6.3.3 `quarter_sample` → sub-pel-grid selection for one VOL.
fn sample_mode_of(vol: &VolHeader) -> BVopSampleMode {
    if vol.quarter_sample {
        BVopSampleMode::QuarterPel {
            bits_per_pixel: u32::from(vol.bits_per_pixel),
        }
    } else {
        BVopSampleMode::HalfPel
    }
}

/// Extract the per-macroblock motion of a decoded P-VOP (co-located
/// source for the next B-VOPs).
fn motion_of_p_entries(entries: &[PVopMbContent]) -> Vec<AnchorMbMotion> {
    entries
        .iter()
        .map(|e| match e {
            PVopMbContent::Inter { motion, .. } => AnchorMbMotion::Frame(*motion),
            // A field-predicted anchor macroblock keeps its field MV
            // pair + reference selections — the §7.7.2.2 interlaced
            // direct mode consumes them; progressive consumers collapse
            // via AnchorMbMotion::progressive().
            PVopMbContent::FieldInter {
                mvs,
                top_field_ref,
                bottom_field_ref,
                ..
            } => AnchorMbMotion::Field {
                mvs: *mvs,
                top_ref: *top_field_ref,
                bottom_ref: *bottom_field_ref,
            },
            PVopMbContent::Intra(_) => AnchorMbMotion::Frame(PvopMbMotion::Intra),
        })
        .collect()
}

/// Extract the per-macroblock motion of a decoded S(GMC)-VOP.
///
/// * A **skipped** GMC macroblock applies the §7.6.9.6 substitution:
///   "If the co-located macroblock in the most recently decoded
///   S(GMC)-VOP is skipped, this co-located macroblock is treated as a
///   non-skipped macroblock with the averaged motion vector defined in
///   subclause 7.8.7.3 for the current B-macroblock" — surfaced as a
///   1-MV macroblock carrying the AMV, so a direct-mode B macroblock
///   scales the AMV instead of taking the skipped-co-located forward
///   zero-MV path.
/// * A **coded** GMC macroblock (`mcsel == 1`) carries the same AMV:
///   §7.6.9.5.1 "The averaged motion vector defined in subclause 7.8.7.3
///   is used as the MV of the co-located macroblock when this
///   co-located macroblock is included in an S(GMC)-VOP and mcsel ==
///   '1'", restated by §7.8.7.3 for the frame-based direct mode.
/// * An intra macroblock carries no vector — the §7.6.9.5.1 zero-vector
///   fallback (represented as `Intra` for the co-located adapter).
fn motion_of_s_entries(entries: &[SGmcMbContent]) -> Vec<AnchorMbMotion> {
    entries
        .iter()
        .map(|e| match e {
            SGmcMbContent::Local { motion, .. } => AnchorMbMotion::Frame(*motion),
            SGmcMbContent::FieldLocal {
                mvs,
                top_field_ref,
                bottom_field_ref,
                ..
            } => AnchorMbMotion::Field {
                mvs: *mvs,
                top_ref: *top_field_ref,
                bottom_ref: *bottom_field_ref,
            },
            SGmcMbContent::Gmc { amv, .. } => AnchorMbMotion::Frame(PvopMbMotion::OneMv(*amv)),
            SGmcMbContent::Intra(_) => AnchorMbMotion::Frame(PvopMbMotion::Intra),
        })
        .collect()
}

/// The frame the anchor VOP just pushed produced: the §6.1.3.8 held
/// anchor in display order, or the frame appended to `out` in coded
/// order ([`Mpeg4VideoDecoder::set_coded_order_output`]).
/// Whether a VOP decode error points at damaged stream data (which
/// [`DecodeOptions::error_concealment`] conceals) rather than at a
/// tool this decoder declines or a stream that never had the anchors
/// the VOP needs (which stay errors).
fn is_stream_damage(error: &StreamDecodeError) -> bool {
    match error {
        StreamDecodeError::Vop(VopParseError::UnsupportedBranch(_))
        | StreamDecodeError::VopDecode(VopDecodeError::Unsupported(_))
        | StreamDecodeError::Vol(_)
        | StreamDecodeError::MissingVol
        | StreamDecodeError::MissingAnchor
        | StreamDecodeError::MissingNewpredReference { .. }
        | StreamDecodeError::ShortHeader(_) => false,
        StreamDecodeError::Vop(_)
        | StreamDecodeError::VopDecode(_)
        | StreamDecodeError::Frame(_)
        | StreamDecodeError::BadTemporalReference { .. } => true,
    }
}

fn produced_anchor<'a>(
    sequence: &'a mut SequenceDecoder,
    out: &'a mut [DecodedFrame],
) -> Option<&'a mut DecodedFrame> {
    if sequence.coded_order() {
        out.last_mut()
    } else {
        sequence.pending_anchor_mut()
    }
}

/// A forward-only zero-MV zero-residual B-VOP macroblock — the §6.3.5
/// `vop_coded == 0` copy of the forward reference.
fn forward_copy_b_mb() -> crate::bvop_mv::BVopMbTexturedDecode {
    use crate::bvop::BVopMbType;
    use crate::bvop_mv::{BVopMbDecode, BVopMbTexturedDecode};
    use crate::bvop_prediction::{BVopMvPair, BVopPredictionMode};
    use crate::motion::MotionVector;
    let zero = MotionVector { x: 0, y: 0 };
    BVopMbTexturedDecode {
        motion: BVopMbDecode {
            mb_type: BVopMbType::Forward,
            prediction_mode: BVopPredictionMode::ForwardOnly,
            cbpb: None,
            dbquant_delta: None,
            mvs: [BVopMvPair {
                forward: zero,
                backward: zero,
            }; 4],
            forward_chroma_mv: zero,
            backward_chroma_mv: zero,
        },
        residual: InterMacroblock::zero(),
        quantiser_scale: 1,
    }
}

fn scan_start_codes(data: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            out.push(i);
            i += 4;
        } else if data[i + 2] > 1 {
            i += 3;
        } else if data[i + 1] != 0 {
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}
