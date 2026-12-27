use alloc::{boxed::Box, collections::VecDeque, format, string::String, vec::Vec};

use rust_h264::decoder::ChromaFormat as H264ChromaFormat;
use rust_h264::nal::{parse_avcc, parse_avcc_config, NalUnitType};
use rust_h264::threading::ThreadedDecoder;

use crate::media::VideoCodec;
pub use crate::presentation::ColorMatrix;

/// Chroma sampling of a [`VideoFrame`]'s U and V planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaFormat {
    /// 4:2:0: chroma planes are half width and half height.
    Yuv420,
    /// 4:2:2: chroma planes are half width and full height.
    Yuv422,
    /// 4:4:4: chroma planes are full width and full height.
    Yuv444,
    /// 4:4:0: chroma planes are full width and half height.
    Yuv440,
}

/// One decoded frame in display order, ready for the renderer.
///
/// The Y plane is `width * height` samples; the U and V planes are
/// each `chroma_width() * chroma_height()` samples, row-major with no
/// inter-row padding. Samples are one byte each at 8 bits, or two
/// bytes little-endian above 8 bits (FFmpeg's `yuv420p10le` layout).
#[derive(Clone, Debug)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    /// Presentation timestamp in microseconds, from the packet that
    /// carried this frame.
    pub pts_us: i64,
    /// Bits per sample, luma and chroma.
    pub bit_depth: u8,
    pub chroma_format: ChromaFormat,
    /// Matrix the samples were encoded with, from the bitstream
    /// (H.264 SPS VUI / VP9 colour config) where signalled.
    pub color_matrix: ColorMatrix,
    /// True for full-range samples, false for studio (limited) range.
    pub full_range: bool,
}

impl VideoFrame {
    pub fn chroma_width(&self) -> u32 {
        match self.chroma_format {
            ChromaFormat::Yuv444 | ChromaFormat::Yuv440 => self.width,
            // Packed planes carry ceil(width / 2) samples, which
            // matters at odd widths (VP8/VP9).
            _ => self.width.div_ceil(2),
        }
    }

    pub fn chroma_height(&self) -> u32 {
        match self.chroma_format {
            ChromaFormat::Yuv420 | ChromaFormat::Yuv440 => self.height.div_ceil(2),
            _ => self.height,
        }
    }

    /// Bytes per sample in the planes: 1 at 8 bits, 2 above.
    #[allow(dead_code)] // used by the host check
    pub fn bytes_per_sample(&self) -> usize {
        if self.bit_depth > 8 { 2 } else { 1 }
    }
}

/// One video codec decoder behind a uniform packet interface.
///
/// Container packets go in one at a time with
/// [`VideoDecoder::send_packet`]; decoded frames come out in display
/// order with [`VideoDecoder::receive_frame`]. Decoders with frame
/// reordering (B-frames) hold frames back until their display order
/// is known, so one packet may produce zero frames and a later one
/// several. [`VideoDecoder::flush`] at end of stream releases
/// whatever is still held in the reorder buffer.
///
/// [`VideoDecoder::seek_reset`] discards all decoder state so
/// decoding can restart at a keyframe. The caller is responsible
/// for quiescing any decode jobs on other cores before calling it,
/// exactly as the playback loop already does around decoder
/// recreation.
pub trait VideoDecoder {
    /// Decode one container packet, queueing any frames that become
    /// available for display.
    fn send_packet(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String>;

    /// Take the next frame in display order, if one is ready.
    fn receive_frame(&mut self) -> Option<VideoFrame>;

    /// End of stream: queue every frame still held for reordering.
    fn flush(&mut self);

    /// Drop all state and reinitialise from the codec configuration,
    /// ready to decode from a keyframe.
    fn seek_reset(&mut self) -> Result<(), String>;

    /// Whether these packet bytes start a keyframe decoding can
    /// restart from. Playback seeking uses the container index
    /// keyframe flags; this stays for decoder-level checks.
    #[allow(dead_code)]
    fn is_keyframe(&self, data: &[u8]) -> bool;
}

/// Build the decoder for a stream's video codec. `threads` is the
/// frame-threading parallelism the decoder may use; 1 means
/// single-core.
pub fn make_decoder(
    codec: &VideoCodec,
    threads: usize,
) -> Result<Box<dyn VideoDecoder>, String> {
    Ok(match codec {
        VideoCodec::H264 { avcc } => Box::new(H264Decoder::new(avcc.clone(), threads)?),
        VideoCodec::Vp9 => Box::new(Vp9Decoder::new(threads)),
        VideoCodec::Vp8 => Box::new(Vp8Decoder::new()),
        VideoCodec::Av1 { config_obus } => Box::new(Av1Decoder::new(config_obus.clone(), threads)?),
        VideoCodec::Mpeg2 { config } => Box::new(Mpeg2Decoder::new(config.clone())?),
        VideoCodec::Mpeg4 { config } => Box::new(Mpeg4Decoder::new(config.clone())?),
    })
}

/// H.264 through the vendored `rust_h264` frame-threaded decoder.
/// Packets are AVCC length-prefixed NAL units; SPS/PPS come from the
/// `avcC` configuration record and are fed on init and on every
/// seek reset.
struct H264Decoder {
    avcc: Vec<u8>,
    length_size: usize,
    threads: usize,
    inner: ThreadedDecoder,
    ready: VecDeque<VideoFrame>,
    // Hardware presentation state. The exact-match proof
    // (21/21 I/P/B frames byte-exact vs CPU, 2026-12-29) retired
    // the CPU-twin gate that froze playback: every packet went
    // through GPU readback plus a full CPU decode plus a 3 MiB
    // compare before anything could display. Hardware frames now
    // go straight into a PTS reorder buffer; the CPU decoder
    // only runs when hardware cannot take the stream.
    hw_mode: HwMode,
    /// Decoded hardware frames held for display order, PTS-sorted.
    reorder: Vec<VideoFrame>,
    /// Frames to hold before releasing the earliest PTS: SPS VUI
    /// max_num_reorder_frames when signalled, else a fixed depth.
    reorder_depth: usize,
    hw_frames: u64,
    color_matrix: ColorMatrix,
    full_range: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HwMode {
    /// Try hardware on the next packet (stream start / seek).
    TryHw,
    /// Hardware is decoding; CPU decoder idle.
    Hw,
    /// Hardware cannot take this stream; CPU decodes everything.
    Cpu,
    /// Hardware failed mid-stream; drop packets until an IDR,
    /// then restart on CPU (its reference state is stale).
    ResyncCpu,
}

impl H264Decoder {
    fn new(avcc: Vec<u8>, threads: usize) -> Result<Self, String> {
        let config = parse_avcc_config(&avcc)
            .map_err(|error| format!("invalid avcC configuration: {error}"))?;
        let length_size = config.length_size;
        let inner = Self::start(&config, threads)?;
        // Colour interpretation from the SPS VUI. Unspecified matrix
        // keeps the historical BT.601 limited-range rendering.
        let (color_matrix, full_range) = config
            .sps_nals
            .first()
            .and_then(|nal| rust_h264::nal::parse_sps_info(nal).ok())
            .map(|info| {
                let matrix = match info.matrix {
                    0 => ColorMatrix::Rgb,
                    1 => ColorMatrix::Bt709,
                    5 | 6 => ColorMatrix::Bt601,
                    7 => ColorMatrix::Smpte240,
                    9 | 10 => ColorMatrix::Bt2020,
                    _ => ColorMatrix::Bt601,
                };
                (matrix, info.full_range)
            })
            .unwrap_or((ColorMatrix::Bt601, false));
        Ok(Self {
            avcc,
            length_size,
            threads,
            inner,
            ready: VecDeque::new(),
            // Playback stays on the CPU decoder, which is proven at
            // steady native 60 FPS for 1080p (2026-12-29). The GPU
            // proof is separate: stage-5 hash-matches a VCN-decoded
            // frame, but reading a 1080p frame back through the
            // BAR0 aperture measured ~500 ms/frame (uncacheable
            // mapping), which collapsed playback to ~2 FPS. Do not
            // re-enable hardware presentation until a fast frame
            // path (GTT or display-plane flip) is proven at speed.
            hw_mode: HwMode::Cpu,
            reorder: Vec::new(),
            reorder_depth: 4,
            hw_frames: 0,
            color_matrix,
            full_range,
        })
    }

    fn start(
        config: &rust_h264::nal::AvccConfig<'_>,
        threads: usize,
    ) -> Result<ThreadedDecoder, String> {
        let mut decoder = ThreadedDecoder::with_max_depth(threads, 16);
        for nal in config.sps_nals.iter().chain(config.pps_nals.iter()) {
            decoder
                .decode_nal_with_meta(nal, 0)
                .map_err(|error| format!("H.264 parameter-set decode failed: {error:?}"))?;
        }
        Ok(decoder)
    }

    fn queue(&mut self, frames: Vec<(rust_h264::decoder::Frame, i64)>) {
        for (frame, pts_us) in frames {
            self.ready.push_back(VideoFrame {
                width: frame.width,
                height: frame.height,
                y: frame.y,
                u: frame.u,
                v: frame.v,
                pts_us,
                bit_depth: frame.bit_depth,
                chroma_format: match frame.chroma_format {
                    H264ChromaFormat::Yuv420 => ChromaFormat::Yuv420,
                    H264ChromaFormat::Yuv422 => ChromaFormat::Yuv422,
                },
                color_matrix: self.color_matrix,
                full_range: self.full_range,
            });
        }
    }

    fn send_cpu(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String> {
        for nal in parse_avcc(data, self.length_size) {
            let frames = self
                .inner
                .decode_nal_with_meta(&nal, pts_us)
                .map_err(|error| format!("rust_h264 decode failed: {error:?}"))?;
            self.queue(frames);
        }
        Ok(())
    }

    /// Release reorder-buffer frames in PTS order: all of them on
    /// flush, otherwise keep `reorder_depth` held back so a later
    /// B-frame with an earlier PTS still lands in order.
    fn release_reorder(&mut self, all: bool) {
        while !self.reorder.is_empty() && (all || self.reorder.len() > self.reorder_depth) {
            self.ready.push_back(self.reorder.remove(0));
        }
    }
}

impl VideoDecoder for H264Decoder {
    fn send_packet(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String> {
        match self.hw_mode {
            HwMode::Cpu => return self.send_cpu(pts_us, data),
            HwMode::ResyncCpu => {
                if !self.is_keyframe(data) {
                    return Ok(());
                }
                // Fresh CPU reference state from this IDR.
                let config = parse_avcc_config(&self.avcc)
                    .map_err(|error| format!("invalid avcC configuration: {error}"))?;
                self.inner = Self::start(&config, self.threads)?;
                self.hw_mode = HwMode::Cpu;
                crate::vcn_probe::hw_log(
                    "hw_h264 presentation mode=cpu reason=resync-idr\n".into(),
                );
                return self.send_cpu(pts_us, data);
            }
            HwMode::TryHw | HwMode::Hw => {}
        }
        if !crate::vcn_probe::hw_ready() {
            self.hw_mode = HwMode::Cpu;
            return self.send_cpu(pts_us, data);
        }
        match crate::vcn_probe::hw_decode_packet(&self.avcc, data) {
            Some(cand) => {
                if self.hw_mode == HwMode::TryHw {
                    self.hw_mode = HwMode::Hw;
                    if let Some(depth) = cand.max_reorder {
                        self.reorder_depth = (depth as usize).min(16);
                    }
                    crate::vcn_probe::hw_log(format!(
                        "hw_h264 presentation mode=hw-direct reorder_depth={} cpu_twin=false\n",
                        self.reorder_depth
                    ));
                }
                self.hw_frames += 1;
                if self.hw_frames % 120 == 0 {
                    crate::vcn_probe::hw_log(format!(
                        "hw_h264 presentation hw_frames={} reorder={}\n",
                        self.hw_frames,
                        self.reorder.len()
                    ));
                }
                let frame = VideoFrame {
                    width: cand.width,
                    height: cand.height,
                    y: cand.y,
                    u: cand.u,
                    v: cand.v,
                    pts_us,
                    bit_depth: 8,
                    chroma_format: ChromaFormat::Yuv420,
                    color_matrix: self.color_matrix,
                    full_range: self.full_range,
                };
                let at = self.reorder.partition_point(|f| f.pts_us < pts_us);
                self.reorder.insert(at, frame);
                self.release_reorder(false);
                Ok(())
            }
            None if self.hw_mode == HwMode::TryHw => {
                // Unsupported stream: CPU takes it from packet one,
                // no reference state has been skipped.
                self.hw_mode = HwMode::Cpu;
                crate::vcn_probe::hw_log(
                    "hw_h264 presentation mode=cpu reason=hw-unsupported\n".into(),
                );
                self.send_cpu(pts_us, data)
            }
            None => {
                // Mid-stream hardware failure: display what is
                // already decoded, then resync on CPU at the next
                // IDR instead of feeding a stale CPU decoder.
                self.release_reorder(true);
                self.hw_mode = HwMode::ResyncCpu;
                crate::vcn_probe::hw_log(format!(
                    "hw_h264 presentation mode=resync-cpu hw_frames={}\n",
                    self.hw_frames
                ));
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Option<VideoFrame> {
        self.ready.pop_front()
    }

    fn flush(&mut self) {
        self.release_reorder(true);
        if self.hw_mode == HwMode::Cpu {
            let frames = self.inner.flush_with_meta();
            self.queue(frames);
        }
    }

    fn seek_reset(&mut self) -> Result<(), String> {
        let config = parse_avcc_config(&self.avcc)
            .map_err(|error| format!("invalid avcC configuration: {error}"))?;
        // Build the fresh decoder before dropping the old one, the
        // same order the playback loop used when it recreated the
        // decoder by assignment.
        let inner = Self::start(&config, self.threads)?;
        self.inner = inner;
        self.ready.clear();
        self.reorder.clear();
        // CPU presentation only; see the note in `new`. Seeks must
        // not re-arm the slow BAR0 hardware path either.
        self.hw_mode = HwMode::Cpu;
        self.hw_frames = 0;
        Ok(())
    }

    fn is_keyframe(&self, data: &[u8]) -> bool {
        parse_avcc(data, self.length_size)
            .iter()
            .any(|nal| nal.nal_unit_type == NalUnitType::SliceIdr)
    }
}

/// VP9 through the vendored `vp9-mt` decoder. Tile columns decode on
/// the host executor cores (MP Services AP pool, registered in main);
/// without an executor it runs single-core. Packets are whole VP9
/// frames or superframes as stored in MKV/WebM/MP4. VP9 has no frame
/// reordering: shown frames come out in packet order, hidden alt-ref
/// frames are consumed inside the decoder.
struct Vp9Decoder {
    threads: usize,
    inner: vp9_mt::Vp9Decoder,
    ready: VecDeque<VideoFrame>,
}

impl Vp9Decoder {
    fn new(threads: usize) -> Self {
        Self {
            threads,
            inner: vp9_mt::Vp9Decoder::with_threads(threads.max(1)),
            ready: VecDeque::new(),
        }
    }

    fn drain(&mut self) {
        loop {
            match self.inner.next_picture() {
                Ok(picture) => self.ready.push_back(convert_picture(&picture)),
                Err(_) => break,
            }
        }
    }
}

/// Copy a decoded VP9 picture into tightly packed planes at its
/// native bit depth: one byte per sample at 8 bits, two bytes
/// little-endian at 10/12 bits. Colour space and range come from
/// the keyframe colour config; unknown space falls back to BT.709
/// for HD and BT.601 below, the usual container-less guess.
fn convert_picture(picture: &vp9_mt::Picture) -> VideoFrame {
    let bit_depth = picture.bit_depth() as u8;
    let plane = |index: usize| {
        let (samples, stride) = picture.plane(index);
        let (width, height) = picture.plane_size(index);
        let bytes = if bit_depth > 8 { 2 } else { 1 };
        let mut out = Vec::with_capacity(width * height * bytes);
        for row in 0..height {
            let row = &samples[row * stride..row * stride + width];
            if bit_depth > 8 {
                for sample in row {
                    out.extend_from_slice(&sample.to_le_bytes());
                }
            } else {
                out.extend(row.iter().map(|sample| *sample as u8));
            }
        }
        out
    };
    let color_matrix = match picture.color_space() {
        1 | 3 => ColorMatrix::Bt601,
        2 => ColorMatrix::Bt709,
        4 => ColorMatrix::Smpte240,
        5 => ColorMatrix::Bt2020,
        7 => ColorMatrix::Rgb,
        _ if picture.width() >= 1280 || picture.height() >= 720 => ColorMatrix::Bt709,
        _ => ColorMatrix::Bt601,
    };
    VideoFrame {
        width: picture.width(),
        height: picture.height(),
        y: plane(0),
        u: plane(1),
        v: plane(2),
        pts_us: picture.pts.unwrap_or(0),
        bit_depth,
        chroma_format: match picture.subsampling() {
            (1, 1) => ChromaFormat::Yuv420,
            (1, 0) => ChromaFormat::Yuv422,
            (0, 1) => ChromaFormat::Yuv440,
            _ => ChromaFormat::Yuv444,
        },
        color_matrix,
        full_range: picture.full_range(),
    }
}

impl VideoDecoder for Vp9Decoder {
    fn send_packet(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String> {
        self.inner
            .push(data, Some(pts_us))
            .map_err(|error| format!("VP9 decode failed: {error}"))?;
        self.drain();
        Ok(())
    }

    fn receive_frame(&mut self) -> Option<VideoFrame> {
        self.ready.pop_front()
    }

    fn flush(&mut self) {
        self.drain();
    }

    fn seek_reset(&mut self) -> Result<(), String> {
        // vp9-mt flush() only marks end-of-stream; a fresh decoder is
        // the clean seek restart, built before the old one drops.
        let inner = vp9_mt::Vp9Decoder::with_threads(self.threads.max(1));
        self.inner = inner;
        self.ready.clear();
        Ok(())
    }

    fn is_keyframe(&self, data: &[u8]) -> bool {
        // Uncompressed header: frame marker (2 bits), profile (2 bits),
        // show_existing_frame (1 bit), frame_type (1 bit, 0 = key).
        // Profile 3 carries one extra reserved bit before show_existing.
        let Some(&first) = data.first() else {
            return false;
        };
        if first & 0x03 != 0x02 {
            return false;
        }
        let profile = ((first >> 2) & 1) | (((first >> 3) & 1) << 1);
        let mut bit = 4;
        if profile == 3 {
            bit += 1;
        }
        let show_existing = (first >> bit) & 1;
        let frame_type = (first >> (bit + 1)) & 1;
        show_existing == 0 && frame_type == 0
    }
}

/// VP8 through the vendored `oximedia-vp8` decoder. Packets are
/// whole VP8 frames as stored in MKV/WebM/MP4. VP8 has no frame
/// reordering and no tile parallelism, so decoding is single-core;
/// hidden alternate-reference frames are consumed inside the
/// decoder and never queued for display.
struct Vp8Decoder {
    inner: oximedia_vp8::Vp8Decoder,
    ready: VecDeque<VideoFrame>,
}

impl Vp8Decoder {
    fn new() -> Self {
        Self {
            inner: oximedia_vp8::Vp8Decoder::new(),
            ready: VecDeque::new(),
        }
    }
}

impl VideoDecoder for Vp8Decoder {
    fn send_packet(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String> {
        let frame = self
            .inner
            .decode_frame(data)
            .map_err(|error| format!("VP8 decode failed: {error}"))?;
        if frame.show_frame {
            self.ready.push_back(VideoFrame {
                width: frame.width,
                height: frame.height,
                y: frame.y,
                u: frame.u,
                v: frame.v,
                pts_us: pts_us,
                bit_depth: 8,
                chroma_format: ChromaFormat::Yuv420,
                // VP8 carries no colour metadata in the bitstream.
                color_matrix: ColorMatrix::Bt601,
                full_range: false,
            });
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Option<VideoFrame> {
        self.ready.pop_front()
    }

    fn flush(&mut self) {}

    fn seek_reset(&mut self) -> Result<(), String> {
        self.inner.reset();
        self.ready.clear();
        Ok(())
    }

    fn is_keyframe(&self, data: &[u8]) -> bool {
        // Frame tag bit 0: 0 = key frame, 1 = inter frame
        // (RFC 6386 section 9.1).
        data.first().is_some_and(|tag| tag & 1 == 0)
    }
}

/// AV1 through the vendored `rav1d` decoder (dav1d Rust port),
/// scalar kernels, tile/sbrow threading on dedicated MP AP slots
/// with their own large stacks (firmware AP stacks are far too
/// small for rav1d's worker call depth, which hung prefill with a
/// blank screen). `max_frame_delay = 1` keeps decode synchronous.
/// Packets are whole temporal
/// units as stored in MKV/WebM/MP4; the sequence header from the
/// container configuration is fed on init and on every seek reset.
struct Av1Decoder {
    config_obus: Vec<u8>,
    inner: rav1d::safe_api::Decoder,
    ready: VecDeque<VideoFrame>,
}

impl Av1Decoder {
    fn new(config_obus: Vec<u8>, threads: usize) -> Result<Self, String> {
        let mut decoder = Self {
            config_obus,
            inner: rav1d::safe_api::Decoder::with_threads(threads)?,
            ready: VecDeque::new(),
        };
        decoder.feed_config()?;
        Ok(decoder)
    }

    fn feed_config(&mut self) -> Result<(), String> {
        if !self.config_obus.is_empty() {
            let config = self.config_obus.clone();
            self.inner.send(&config, 0)?;
            self.drain();
            self.ready.clear();
        }
        Ok(())
    }

    fn drain(&mut self) {
        while let Some(picture) = self.inner.receive() {
            self.ready.push_back(convert_av1_picture(picture));
        }
    }
}

fn convert_av1_picture(picture: rav1d::safe_api::Picture) -> VideoFrame {
    let color_matrix = match picture.matrix {
        0 => ColorMatrix::Rgb,
        1 => ColorMatrix::Bt709,
        5 | 6 => ColorMatrix::Bt601,
        7 => ColorMatrix::Smpte240,
        9 | 10 => ColorMatrix::Bt2020,
        _ if picture.width >= 1280 || picture.height >= 720 => ColorMatrix::Bt709,
        _ => ColorMatrix::Bt601,
    };
    let (chroma_format, u, v) = match picture.layout {
        2 => (ChromaFormat::Yuv422, picture.u, picture.v),
        3 => (ChromaFormat::Yuv444, picture.u, picture.v),
        0 => {
            // Monochrome: neutral chroma so the renderer sees a
            // plain 4:2:0 frame.
            let samples = picture.width.div_ceil(2) as usize
                * picture.height.div_ceil(2) as usize;
            let neutral = if picture.bit_depth > 8 {
                let value = 1u16 << (picture.bit_depth - 1);
                value.to_le_bytes().repeat(samples)
            } else {
                alloc::vec![128u8; samples]
            };
            (ChromaFormat::Yuv420, neutral.clone(), neutral)
        }
        _ => (ChromaFormat::Yuv420, picture.u, picture.v),
    };
    VideoFrame {
        width: picture.width,
        height: picture.height,
        y: picture.y,
        u,
        v,
        pts_us: picture.pts,
        bit_depth: picture.bit_depth,
        chroma_format,
        color_matrix,
        full_range: picture.full_range,
    }
}

impl VideoDecoder for Av1Decoder {
    fn send_packet(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String> {
        self.inner.send(data, pts_us)?;
        self.drain();
        Ok(())
    }

    fn receive_frame(&mut self) -> Option<VideoFrame> {
        self.ready.pop_front()
    }

    fn flush(&mut self) {
        self.drain();
    }

    fn seek_reset(&mut self) -> Result<(), String> {
        // Flush in place: tile workers stay alive across seeks, so
        // no respawn and no transient double worker set. Decode is
        // synchronous (max_frame_delay = 1), so no frame is in
        // flight at a seek point.
        self.inner.flush();
        self.ready.clear();
        self.feed_config()
    }

    fn is_keyframe(&self, data: &[u8]) -> bool {
        av1_packet_is_keyframe(data)
    }
}

/// Walk the OBUs in a temporal unit looking for a frame header (or
/// frame) OBU whose frame_type is KEY_FRAME. A sequence header OBU
/// also marks a restart point.
fn av1_packet_is_keyframe(data: &[u8]) -> bool {
    let mut offset = 0usize;
    while offset < data.len() {
        let header = data[offset];
        offset += 1;
        if header & 0x80 != 0 {
            return false; // forbidden bit set: not an OBU stream
        }
        let obu_type = (header >> 3) & 0x0f;
        let extension = header & 0x04 != 0;
        let has_size = header & 0x02 != 0;
        if extension {
            offset += 1;
        }
        let size = if has_size {
            let mut value = 0usize;
            let mut shift = 0;
            loop {
                let Some(&byte) = data.get(offset) else {
                    return false;
                };
                offset += 1;
                value |= usize::from(byte & 0x7f) << shift;
                if byte & 0x80 == 0 {
                    break;
                }
                shift += 7;
                if shift >= 56 {
                    return false;
                }
            }
            value
        } else {
            data.len() - offset
        };
        let payload = data.get(offset..offset.saturating_add(size).min(data.len()));
        match obu_type {
            // Sequence header: decoding can restart here.
            1 => return true,
            // Frame header or frame OBU: show_existing_frame (1 bit),
            // then frame_type (2 bits, 0 = KEY_FRAME) when the frame
            // is not shown from a reference. Reduced still picture
            // headers have neither field and are always keyframes;
            // those packets also carry a sequence header, handled
            // above.
            3 | 6 => {
                if let Some(&first) = payload.and_then(|p| p.first()) {
                    let show_existing = first & 0x80 != 0;
                    let frame_type = (first >> 5) & 0x03;
                    return !show_existing && frame_type == 0;
                }
                return false;
            }
            _ => {}
        }
        offset = offset.saturating_add(size);
    }
    false
}

/// MPEG-1/MPEG-2 through the vendored `oxideav-mpeg12video`
/// decoder, single-core (its slice-band threads are serialised for
/// UEFI). Packets are pictures in coded order; the decoder reorders
/// B-frames for display. Container PTS values are display stamps, so
/// they are kept sorted and handed out in display order.
struct Mpeg2Decoder {
    config: Vec<u8>,
    inner: oxideav_mpeg12video::video_sequence::SequenceDecoder,
    ready: VecDeque<VideoFrame>,
    pending_pts: Vec<i64>,
}

impl Mpeg2Decoder {
    fn new(config: Vec<u8>) -> Result<Self, String> {
        let mut decoder = Self {
            config,
            inner: oxideav_mpeg12video::video_sequence::SequenceDecoder::new(),
            ready: VecDeque::new(),
            pending_pts: Vec::new(),
        };
        decoder.feed_config();
        Ok(decoder)
    }

    fn feed_config(&mut self) {
        if !self.config.is_empty() {
            let config = self.config.clone();
            self.inner.push(&config);
        }
    }

    fn drain(&mut self) -> Result<(), String> {
        loop {
            match self.inner.next_frame() {
                Ok(Some(frame)) => {
                    let pts_us = if self.pending_pts.is_empty() {
                        0
                    } else {
                        self.pending_pts.remove(0)
                    };
                    self.ready.push_back(convert_mpeg2_frame(frame, pts_us));
                }
                Ok(None) => return Ok(()),
                Err(error) => return Err(format!("MPEG-2 decode failed: {error}")),
            }
        }
    }
}

fn convert_mpeg2_frame(
    frame: oxideav_mpeg12video::video_sequence::DecodedFrame,
    pts_us: i64,
) -> VideoFrame {
    let buffer = frame.frame;
    let (width, height) = (buffer.width, buffer.height);
    let (cw, ch) = match buffer.chroma_format {
        oxideav_mpeg12video::sequence_extension::ChromaFormat::Yuv422 => (width.div_ceil(2), height),
        oxideav_mpeg12video::sequence_extension::ChromaFormat::Yuv444 => (width, height),
        _ => (width.div_ceil(2), height.div_ceil(2)),
    };
    VideoFrame {
        width: width as u32,
        height: height as u32,
        y: buffer.y.packed_rect(width, height),
        u: buffer.cb.packed_rect(cw, ch),
        v: buffer.cr.packed_rect(cw, ch),
        pts_us,
        bit_depth: 8,
        chroma_format: match buffer.chroma_format {
            oxideav_mpeg12video::sequence_extension::ChromaFormat::Yuv422 => ChromaFormat::Yuv422,
            oxideav_mpeg12video::sequence_extension::ChromaFormat::Yuv444 => ChromaFormat::Yuv444,
            _ => ChromaFormat::Yuv420,
        },
        // Sequence display extension colour is not surfaced by the
        // decoder; MPEG-2 content is overwhelmingly BT.601 limited.
        color_matrix: ColorMatrix::Bt601,
        full_range: false,
    }
}

impl VideoDecoder for Mpeg2Decoder {
    fn send_packet(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String> {
        // Keep display stamps sorted: coded order differs from
        // display order around B-frames.
        let at = self.pending_pts.partition_point(|&pts| pts < pts_us);
        self.pending_pts.insert(at, pts_us);
        self.inner.push(data);
        self.inner.end_access_unit();
        self.drain()
    }

    fn receive_frame(&mut self) -> Option<VideoFrame> {
        self.ready.pop_front()
    }

    fn flush(&mut self) {
        self.inner.finish();
        let _ = self.drain();
    }

    fn seek_reset(&mut self) -> Result<(), String> {
        let inner = oxideav_mpeg12video::video_sequence::SequenceDecoder::new();
        self.inner = inner;
        self.ready.clear();
        self.pending_pts.clear();
        self.feed_config();
        Ok(())
    }

    fn is_keyframe(&self, data: &[u8]) -> bool {
        // Picture start code 00 00 01 00, then temporal_reference
        // (10 bits) and picture_coding_type (3 bits, 1 = I).
        data.windows(6).any(|window| {
            window[..4] == [0, 0, 1, 0] && (window[5] >> 3) & 0x07 == 1
        })
    }
}

/// MPEG-4 Part 2 through the vendored `oxideav-mpeg4video` decoder,
/// single-core. Packets are VOPs in coded order; the decoder
/// reorders B-VOPs and keeps each packet's PTS attached to its frame.
struct Mpeg4Decoder {
    config: Vec<u8>,
    inner: oxideav_mpeg4video::Mpeg4VideoDecoder,
    ready: VecDeque<VideoFrame>,
}

impl Mpeg4Decoder {
    fn new(config: Vec<u8>) -> Result<Self, String> {
        let mut decoder = Self {
            config,
            inner: oxideav_mpeg4video::Mpeg4VideoDecoder::with_options(
                oxideav_mpeg4video::DecodeOptions::spec().with_inverse_transform(
                    oxideav_mpeg4video::InverseTransformSelection::VariantRc,
                ),
            ),
            ready: VecDeque::new(),
        };
        decoder.feed_config()?;
        Ok(decoder)
    }

    fn feed_config(&mut self) -> Result<(), String> {
        if !self.config.is_empty() {
            let config = self.config.clone();
            let frames = self
                .inner
                .decode(&config)
                .map_err(|error| format!("MPEG-4 config decode failed: {error:?}"))?;
            self.queue(frames);
            self.ready.clear();
        }
        Ok(())
    }

    fn queue(&mut self, frames: Vec<oxideav_mpeg4video::framestore::DecodedFrame>) {
        // Visible size from the VOL header; decoded planes are padded
        // to whole macroblocks.
        let (visible_w, visible_h) = self
            .inner
            .vol()
            .map(|vol| (usize::from(vol.width), usize::from(vol.height)))
            .unwrap_or((0, 0));
        for frame in frames {
            let (width, height) = (frame.width(), frame.height());
            let (crop_w, crop_h) = if visible_w > 0 && visible_w <= width {
                (visible_w, visible_h.min(height))
            } else {
                (width, height)
            };
            let crop = |plane: &[u8], stride: usize, w: usize, h: usize| {
                let mut out = Vec::with_capacity(w * h);
                for row in 0..h {
                    let start = row * stride;
                    out.extend_from_slice(&plane[start..start + w]);
                }
                out
            };
            self.ready.push_back(VideoFrame {
                width: crop_w as u32,
                height: crop_h as u32,
                y: crop(frame.luma_samples(), width, crop_w, crop_h),
                u: crop(frame.cb_samples(), width / 2, crop_w.div_ceil(2), crop_h.div_ceil(2)),
                v: crop(frame.cr_samples(), width / 2, crop_w.div_ceil(2), crop_h.div_ceil(2)),
                pts_us: frame.pts().unwrap_or(0),
                bit_depth: 8,
                chroma_format: ChromaFormat::Yuv420,
                color_matrix: ColorMatrix::Bt601,
                full_range: false,
            });
        }
    }
}

impl VideoDecoder for Mpeg4Decoder {
    fn send_packet(&mut self, pts_us: i64, data: &[u8]) -> Result<(), String> {
        let frames = self
            .inner
            .decode_with_pts(data, Some(pts_us))
            .map_err(|error| format!("MPEG-4 decode failed: {error:?}"))?;
        self.queue(frames);
        Ok(())
    }

    fn receive_frame(&mut self) -> Option<VideoFrame> {
        self.ready.pop_front()
    }

    fn flush(&mut self) {
        let frames = self.inner.flush();
        self.queue(frames);
    }

    fn seek_reset(&mut self) -> Result<(), String> {
        let inner = oxideav_mpeg4video::Mpeg4VideoDecoder::with_options(
            oxideav_mpeg4video::DecodeOptions::spec().with_inverse_transform(
                oxideav_mpeg4video::InverseTransformSelection::VariantRc,
            ),
        );
        self.inner = inner;
        self.ready.clear();
        self.feed_config()
    }

    fn is_keyframe(&self, data: &[u8]) -> bool {
        // VOP start code 00 00 01 B6, then vop_coding_type (2 bits,
        // 0 = I-VOP) at the top of the next byte.
        data.windows(5).any(|window| {
            window[..4] == [0, 0, 1, 0xb6] && window[4] >> 6 == 0
        })
    }
}
