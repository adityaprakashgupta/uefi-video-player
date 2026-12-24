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
            _ => self.width / 2,
        }
    }

    pub fn chroma_height(&self) -> u32 {
        match self.chroma_format {
            ChromaFormat::Yuv420 => self.height / 2,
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
