use alloc::{boxed::Box, collections::VecDeque, format, string::String, vec::Vec};

use rust_h264::decoder::ChromaFormat as H264ChromaFormat;
use rust_h264::nal::{parse_avcc, parse_avcc_config, NalUnitType};
use rust_h264::threading::ThreadedDecoder;

use crate::media::{Packet, VideoCodec};

/// Chroma sampling of a [`VideoFrame`]'s U and V planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaFormat {
    /// 4:2:0: chroma planes are half width and half height.
    Yuv420,
    /// 4:2:2: chroma planes are half width and full height.
    Yuv422,
    /// 4:4:4: chroma planes are full width and full height.
    Yuv444,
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
}

impl VideoFrame {
    pub fn chroma_width(&self) -> u32 {
        match self.chroma_format {
            ChromaFormat::Yuv444 => self.width,
            // Packed planes carry ceil(width / 2) samples, which
            // matters at odd widths (VP8/VP9).
            _ => self.width.div_ceil(2),
        }
    }

    pub fn chroma_height(&self) -> u32 {
        match self.chroma_format {
            ChromaFormat::Yuv420 => self.height.div_ceil(2),
            _ => self.height,
        }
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
    fn send_packet(&mut self, packet: &Packet) -> Result<(), String>;

    /// Take the next frame in display order, if one is ready.
    fn receive_frame(&mut self) -> Option<VideoFrame>;

    /// End of stream: queue every frame still held for reordering.
    fn flush(&mut self);

    /// Drop all state and reinitialise from the codec configuration,
    /// ready to decode from a keyframe.
    fn seek_reset(&mut self) -> Result<(), String>;

    /// Whether this packet starts a keyframe decoding can restart
    /// from.
    fn is_keyframe(&self, packet: &Packet) -> bool;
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
}

impl H264Decoder {
    fn new(avcc: Vec<u8>, threads: usize) -> Result<Self, String> {
        let config = parse_avcc_config(&avcc)
            .map_err(|error| format!("invalid avcC configuration: {error}"))?;
        let length_size = config.length_size;
        let inner = Self::start(&config, threads)?;
        Ok(Self {
            avcc,
            length_size,
            threads,
            inner,
            ready: VecDeque::new(),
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
            });
        }
    }
}

impl VideoDecoder for H264Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<(), String> {
        for nal in parse_avcc(&packet.data, self.length_size) {
            let frames = self
                .inner
                .decode_nal_with_meta(&nal, packet.pts_us)
                .map_err(|error| format!("rust_h264 decode failed: {error:?}"))?;
            self.queue(frames);
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Option<VideoFrame> {
        self.ready.pop_front()
    }

    fn flush(&mut self) {
        let frames = self.inner.flush_with_meta();
        self.queue(frames);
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
        Ok(())
    }

    fn is_keyframe(&self, packet: &Packet) -> bool {
        parse_avcc(&packet.data, self.length_size)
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

/// Copy a decoded VP9 picture into tightly packed 8-bit planes.
/// 10/12-bit samples are shifted down to 8 bits until the renderer
/// grows a native high-bit-depth path.
fn convert_picture(picture: &vp9_mt::Picture) -> VideoFrame {
    let shift = picture.bit_depth().saturating_sub(8);
    let plane = |index: usize| {
        let (samples, stride) = picture.plane(index);
        let (width, height) = picture.plane_size(index);
        let mut out = Vec::with_capacity(width * height);
        for row in 0..height {
            out.extend(
                samples[row * stride..row * stride + width]
                    .iter()
                    .map(|sample| (sample >> shift).min(255) as u8),
            );
        }
        out
    };
    VideoFrame {
        width: picture.width(),
        height: picture.height(),
        y: plane(0),
        u: plane(1),
        v: plane(2),
        pts_us: picture.pts.unwrap_or(0),
        bit_depth: 8,
        chroma_format: match picture.subsampling() {
            (1, 1) => ChromaFormat::Yuv420,
            (1, 0) => ChromaFormat::Yuv422,
            _ => ChromaFormat::Yuv444,
        },
    }
}

impl VideoDecoder for Vp9Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<(), String> {
        self.inner
            .push(&packet.data, Some(packet.pts_us))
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

    fn is_keyframe(&self, packet: &Packet) -> bool {
        // Uncompressed header: frame marker (2 bits), profile (2 bits),
        // show_existing_frame (1 bit), frame_type (1 bit, 0 = key).
        // Profile 3 carries one extra reserved bit before show_existing.
        let Some(&first) = packet.data.first() else {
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
    fn send_packet(&mut self, packet: &Packet) -> Result<(), String> {
        let frame = self
            .inner
            .decode_frame(&packet.data)
            .map_err(|error| format!("VP8 decode failed: {error}"))?;
        if frame.show_frame {
            self.ready.push_back(VideoFrame {
                width: frame.width,
                height: frame.height,
                y: frame.y,
                u: frame.u,
                v: frame.v,
                pts_us: packet.pts_us,
                bit_depth: 8,
                chroma_format: ChromaFormat::Yuv420,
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

    fn is_keyframe(&self, packet: &Packet) -> bool {
        // Frame tag bit 0: 0 = key frame, 1 = inter frame
        // (RFC 6386 section 9.1).
        packet.data.first().is_some_and(|tag| tag & 1 == 0)
    }
}
