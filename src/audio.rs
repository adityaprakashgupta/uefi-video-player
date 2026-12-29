use alloc::{boxed::Box, format, string::String, sync::Arc, vec, vec::Vec};
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};
use core::mem::MaybeUninit;

use nanoaudio_core::codec::Decoder;
use nanoaudio_core::Configuration;
use nanoaudio_flac::FlacDecoder;
use nanoaudio_mp3::Mp3Decoder;
use nanoaudio_opus::OpusDecoder;
use symphonia_codec_aac::AacDecoder;
use symphonia_codec_alac::AlacDecoder;
use symphonia_codec_vorbis::VorbisDecoder;
use symphonia_core::audio::{AudioBufferRef, Signal};
use symphonia_core::codecs::{
    CodecParameters, CodecType, Decoder as SymphoniaDecoder, DecoderOptions, CODEC_TYPE_AAC,
    CODEC_TYPE_ALAC, CODEC_TYPE_VORBIS,
};
use symphonia_core::formats::Packet as SymphoniaPacket;

use crate::media::{AudioCodec, Media, Packet, PacketKind, PacketSource};

pub const OUTPUT_SAMPLE_RATE: u32 = 48_000;
pub const OUTPUT_CHANNELS: usize = 2;

/// One audio codec decoder behind a uniform packet interface.
///
/// Packets go in one at a time; interleaved signed-16-bit PCM frames
/// at the stream's native sample rate and channel count are appended
/// to the caller's buffer. Downmixing to stereo and resampling to
/// 48 kHz happen once, centrally, in the producer's converter, so
/// individual decoders never deal with the output format. (Two
/// adapters are exceptions and report two channels: AC-3, whose
/// decoder returns A/52 LoRo stereo directly, and AAC, whose
/// adapter downmixes the canonical speaker order itself because
/// the central converter's even/odd averaging would fold the LFE
/// channel into one side and dilute the centre.)
trait AudioDecoder {
    /// Native sample rate of the decoded PCM. Stream-based
    /// decoders only learn it once they have decoded a packet.
    fn sample_rate(&self) -> u32;

    /// Native channel count of the decoded PCM, like
    /// [`AudioDecoder::sample_rate`].
    fn channels(&self) -> usize;

    /// Decode one container packet, appending PCM frames to `output`.
    /// A packet that fails to decode is not an error here: decoders
    /// pad it with silence so the audio stays in sync with the video,
    /// and only report failure from `finish` if nothing decoded.
    fn decode_packet(&mut self, pts_us: i64, duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String>;

    /// Flush any buffered input and report whether decoding produced
    /// anything at all.
    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        Ok(())
    }
}

/// Bounded PCM window shared between the BSP producer (packet
/// decode) and the audio DMA refill (which may run on an AP).
/// Holds a sliding window of 48 kHz stereo frames addressed by
/// absolute timeline frame: a few seconds ahead of the DAC plus
/// enough history behind it for pause rewind and volume rewrites.
/// Capacity is fixed, so PCM memory never grows with duration.
pub struct PcmRing {
    inner: UnsafeCell<PcmRingInner>,
    lock: AtomicBool,
}

struct PcmRingInner {
    buf: Vec<i16>,
    capacity_frames: usize,
    /// Timeline frame of the oldest frame in the window.
    base_frame: u64,
    /// Frames currently in the window, from `base_frame`.
    len_frames: usize,
    /// Ring index of `base_frame`.
    head: usize,
}

// SAFETY: every access goes through the spin lock below.
unsafe impl Sync for PcmRing {}

impl PcmRing {
    /// 16 seconds of stereo 48 kHz PCM (about 3 MiB).
    pub const CAPACITY_FRAMES: usize = 48_000 * 16;

    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: UnsafeCell::new(PcmRingInner {
                buf: vec![0; Self::CAPACITY_FRAMES * OUTPUT_CHANNELS],
                capacity_frames: Self::CAPACITY_FRAMES,
                base_frame: 0,
                len_frames: 0,
                head: 0,
            }),
            lock: AtomicBool::new(false),
        })
    }

    fn with<R>(&self, f: impl FnOnce(&mut PcmRingInner) -> R) -> R {
        while self.lock.swap(true, Ordering::Acquire) {
            core::hint::spin_loop();
        }
        // SAFETY: the spin lock gives exclusive access.
        let result = f(unsafe { &mut *self.inner.get() });
        self.lock.store(false, Ordering::Release);
        result
    }

    /// Drop the window and restart the timeline at `base_frame`
    /// (seek). Frames before it read back as silence.
    pub fn clear(&self, base_frame: u64) {
        self.with(|inner| {
            inner.base_frame = base_frame;
            inner.len_frames = 0;
            inner.head = 0;
        });
    }

    pub fn base_frame(&self) -> u64 { self.with(|inner| inner.base_frame) }
    /// Timeline frame one past the newest frame in the window.
    pub fn end_frame(&self) -> u64 {
        self.with(|inner| inner.base_frame + inner.len_frames as u64)
    }

    /// Append stereo frames at the window end, evicting the oldest
    /// frames when the window is full.
    pub fn push(&self, samples: &[i16]) {
        self.with(|inner| {
            let frames = samples.len() / OUTPUT_CHANNELS;
            for frame in 0..frames {
                if inner.len_frames == inner.capacity_frames {
                    inner.head = (inner.head + 1) % inner.capacity_frames;
                    inner.base_frame += 1;
                    inner.len_frames -= 1;
                }
                let at = (inner.head + inner.len_frames) % inner.capacity_frames;
                inner.buf[at * 2] = samples[frame * 2];
                inner.buf[at * 2 + 1] = samples[frame * 2 + 1];
                inner.len_frames += 1;
            }
        });
    }

    pub fn push_silence(&self, frames: usize) {
        self.with(|inner| {
            for _ in 0..frames {
                if inner.len_frames == inner.capacity_frames {
                    inner.head = (inner.head + 1) % inner.capacity_frames;
                    inner.base_frame += 1;
                    inner.len_frames -= 1;
                }
                let at = (inner.head + inner.len_frames) % inner.capacity_frames;
                inner.buf[at * 2] = 0;
                inner.buf[at * 2 + 1] = 0;
                inner.len_frames += 1;
            }
        });
    }

    /// Copy `out.len() / 2` stereo frames starting at absolute
    /// timeline frame `start_frame` into `out`, scaling by
    /// `volume` percent. Frames outside the window are silence.
    pub fn copy_scaled(&self, start_frame: u64, volume: i32, out: &mut [i16]) {
        self.with(|inner| {
            let frames = out.len() / OUTPUT_CHANNELS;
            for frame in 0..frames {
                let at_frame = start_frame + frame as u64;
                let (left, right) = if at_frame >= inner.base_frame
                    && at_frame < inner.base_frame + inner.len_frames as u64
                {
                    let at = (inner.head + (at_frame - inner.base_frame) as usize)
                        % inner.capacity_frames;
                    (inner.buf[at * 2], inner.buf[at * 2 + 1])
                } else {
                    (0, 0)
                };
                out[frame * 2] = scale_sample(left, volume);
                out[frame * 2 + 1] = scale_sample(right, volume);
            }
        });
    }
}

/// Scale one sample by `volume` percent (0..=200, VLC-style).
/// At or below 100% this is the exact integer scaling the player
/// always used. Above 100% a soft knee keeps boosted audio from
/// hard-clipping: linear up to 0.75 of full scale after the gain,
/// then an 8:1 slope, so even a full-scale sample at 200% lands
/// inside i16 instead of wrapping.
fn scale_sample(sample: i16, volume: i32) -> i16 {
    let gained = i32::from(sample) * volume.clamp(0, 200) / 100;
    if volume <= 100 {
        return gained as i16;
    }
    const KNEE: i32 = 24_576;
    let magnitude = gained.abs();
    let limited = if magnitude <= KNEE {
        magnitude
    } else {
        KNEE + (magnitude - KNEE) / 8
    };
    (if gained < 0 { -limited } else { limited }).clamp(-32_768, 32_767) as i16
}

/// Streaming audio producer: decodes audio packets on demand from
/// the file into the shared [`PcmRing`], a few seconds ahead of
/// the DAC. Only one packet, one native chunk and the fixed ring
/// are ever in RAM, whatever the movie length.
pub struct AudioProducer {
    codec: AudioCodec,
    /// Indices of the audio packets in the media index (4 bytes
    /// each; the metadata itself is not duplicated).
    packets: Vec<u32>,
    /// How much of `media.packets` has been scanned for audio
    /// indices. The lazy MKV indexer grows the packet index
    /// during playback; `sync` picks the new packets up.
    scanned: usize,
    next: usize,
    decoder: Box<dyn AudioDecoder>,
    converter: Option<Stereo48k>,
    ring: Arc<PcmRing>,
    packet_buf: Vec<u8>,
    native: Vec<i16>,
    converted: Vec<i16>,
    /// Output frames to discard (seek into a packet, codec delay).
    discard_frames: u64,
    /// Silence frames to emit before the next packet (first PTS
    /// offset or a gap after seek).
    silence_frames: u64,
    eof: bool,
    decoded_any: bool,
}

impl AudioProducer {
    /// Build a producer for the media's audio track, or None when
    /// there is no audio track. Decoder setup errors (unsupported
    /// codec) return Err so the caller can play video-only, as
    /// before.
    pub fn new(media: &Media, ring: Arc<PcmRing>, index_done: bool) -> Result<Option<Self>, String> {
        let Some(codec) = &media.audio_codec else {
            return Ok(None);
        };
        let packets: Vec<u32> = media
            .packets
            .iter()
            .enumerate()
            .filter(|(_, packet)| packet.kind == PacketKind::Audio)
            .map(|(index, _)| index as u32)
            .collect();
        if packets.is_empty() && media.audio_codec.is_none() {
            return Ok(None);
        }
        let decoder = make_decoder(codec)?;
        let mut producer = Self {
            codec: codec.clone(),
            packets,
            scanned: media.packets.len(),
            next: 0,
            decoder,
            converter: None,
            ring,
            packet_buf: Vec::new(),
            native: Vec::new(),
            converted: Vec::new(),
            discard_frames: 0,
            silence_frames: 0,
            eof: false,
            decoded_any: false,
        };
        producer.restart_at(media, 0, index_done);
        Ok(Some(producer))
    }

    pub fn decoded_any(&self) -> bool { self.decoded_any }
    pub fn is_eof(&self) -> bool { self.eof }

    /// Reset decoder/converter/ring so the timeline restarts at
    /// `target_us`: the covering packet is decoded from its start
    /// and its pre-target frames are discarded.
    /// Timeline frame one past the newest PCM in the ring, for
    /// the stats overlay's audio-buffer readout.
    pub fn ring_end_frame(&self) -> u64 {
        self.ring.end_frame()
    }

    pub fn seek(&mut self, media: &Media, target_us: u64, index_done: bool) -> Result<(), String> {
        self.decoder = make_decoder(&self.codec)?;
        self.converter = None;
        self.eof = false;
        self.decoded_any = false;
        self.restart_at(media, target_us, index_done);
        Ok(())
    }

    fn restart_at(&mut self, media: &Media, target_us: u64, index_done: bool) {
        let target_frame = target_us.saturating_mul(48_000) / 1_000_000;
        self.ring.clear(target_frame);
        self.discard_frames = 0;
        self.silence_frames = 0;
        // First packet whose end is after the target.
        self.next = self
            .packets
            .iter()
            .position(|&index| {
                let packet = &media.packets[index as usize];
                packet.pts_us + i64::from(packet.duration_us) > target_us as i64
            })
            .unwrap_or(self.packets.len());
        if let Some(packet) = self
            .packets
            .get(self.next)
            .map(|&index| &media.packets[index as usize])
        {
            if packet.pts_us > target_us as i64 {
                self.silence_frames =
                    ((packet.pts_us - target_us as i64) as u64).saturating_mul(48_000) / 1_000_000;
            } else if packet.pts_us >= 0 {
                self.discard_frames =
                    (target_us - packet.pts_us as u64).saturating_mul(48_000) / 1_000_000;
            }
        }
        if index_done && self.next >= self.packets.len() {
            self.eof = true;
        }
    }

    /// Decode packets until the ring reaches `target_end_frame`
    /// (absolute timeline) or the track ends. Called from the
    /// playback loop with a few seconds of lookahead; each call
    /// decodes only the packets needed to top the ring up.
    /// Pick up audio packets the lazy indexer has added since
    /// the last scan. After a cue seek replaced the indexed
    /// segment the index shrinks; the caller then resets with
    /// `reset_index` before seeking audio.
    pub fn sync(&mut self, media: &Media) {
        if media.packets.len() < self.scanned {
            self.reset_index(media);
            return;
        }
        for (index, packet) in media.packets.iter().enumerate().skip(self.scanned) {
            if packet.kind == PacketKind::Audio {
                self.packets.push(index as u32);
            }
        }
        self.scanned = media.packets.len();
    }

    /// Forget every scanned packet index (the indexed segment
    /// was replaced by a cue seek) and rescan from scratch.
    pub fn reset_index(&mut self, media: &Media) {
        self.packets.clear();
        self.scanned = 0;
        self.next = 0;
        self.sync(media);
    }

    /// `max_packets` bounds one call's decode burst: the playback
    /// loop passes a small cap so a stall catch-up cannot eat the
    /// next frame deadline (the ring lookahead absorbs deferral);
    /// prefill/seek pass `usize::MAX`.
    pub fn fill_until(
        &mut self,
        media: &Media,
        source: &mut dyn PacketSource,
        target_end_frame: u64,
        index_done: bool,
        max_packets: usize,
    ) -> Result<(), String> {
        self.sync(media);
        let mut decoded = 0usize;
        while !self.eof && self.ring.end_frame() < target_end_frame && decoded < max_packets {
            if self.silence_frames > 0 {
                let frames = self.silence_frames.min(48_000) as usize;
                self.ring.push_silence(frames);
                self.silence_frames -= frames as u64;
                continue;
            }
            let Some(packet) = self
                .packets
                .get(self.next)
                .map(|&index| media.packets[index as usize])
            else {
                // Indexed packets ran out. Only flush the
                // decoder when the index is complete; with the
                // lazy indexer still walking, more packets are
                // coming and finishing here would silence the
                // rest of the movie.
                if index_done {
                    self.finish()?;
                }
                break;
            };
            self.next += 1;
            decoded += 1;
            source.load_packet(&packet, &mut self.packet_buf)?;
            self.native.clear();
            self.decoder.decode_packet(
                packet.pts_us,
                packet.duration_us,
                &self.packet_buf,
                &mut self.native,
            )?;
            self.emit_native(false);
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), String> {
        if self.eof {
            return Ok(());
        }
        self.native.clear();
        let result = self.decoder.finish(&mut self.native);
        self.emit_native(true);
        self.eof = true;
        result
    }

    /// Convert the native chunk in `self.native` to 48 kHz stereo
    /// and push it into the ring, honouring seek discard.
    fn emit_native(&mut self, flush: bool) {
        let rate = self.decoder.sample_rate();
        let channels = self.decoder.channels().max(1);
        let stale = self
            .converter
            .as_ref()
            .is_some_and(|c| c.sample_rate != rate || c.channels != channels);
        if stale && !self.decoded_any {
            self.converter = None;
        }
        let converter = self
            .converter
            .get_or_insert_with(|| Stereo48k::new(rate, channels));
        self.converted.clear();
        converter.convert(&self.native, flush, &mut self.converted);
        if self.converted.is_empty() {
            return;
        }
        self.decoded_any = true;
        let frames = (self.converted.len() / OUTPUT_CHANNELS) as u64;
        if self.discard_frames >= frames {
            self.discard_frames -= frames;
            return;
        }
        let skip = self.discard_frames as usize * OUTPUT_CHANNELS;
        self.discard_frames = 0;
        self.ring.push(&self.converted[skip..]);
    }
}

/// Stateful downmix + linear resample to 48 kHz stereo, chunk by
/// chunk. Produces the same samples as converting the whole track
/// at once: interpolation state (previous input frame and the
/// input/output frame counters) carries across chunks.
struct Stereo48k {
    sample_rate: u32,
    channels: usize,
    /// Last input frame seen (native channels), for interpolation.
    prev: Vec<i16>,
    input_frames: u64,
    output_frames: u64,
}

impl Stereo48k {
    fn new(sample_rate: u32, channels: usize) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            prev: Vec::new(),
            input_frames: 0,
            output_frames: 0,
        }
    }

    fn convert(&mut self, samples: &[i16], flush: bool, output: &mut Vec<i16>) {
        let channels = self.channels;
        let chunk_frames = samples.len() / channels;
        if chunk_frames == 0 && !flush {
            return;
        }
        // Frame accessor over prev ++ chunk, by absolute input index.
        let base = self.input_frames; // index of chunk frame 0
        let total = base + chunk_frames as u64;
        // Without flush, only emit outputs whose interpolation pair
        // is fully inside the input seen so far.
        let emit_until = if flush {
            total.saturating_mul(u64::from(OUTPUT_SAMPLE_RATE)) / u64::from(self.sample_rate)
        } else if total == 0 {
            0
        } else {
            ((total - 1).saturating_mul(u64::from(OUTPUT_SAMPLE_RATE))
                / u64::from(self.sample_rate))
                .saturating_add(1)
                .min(
                    total.saturating_mul(u64::from(OUTPUT_SAMPLE_RATE))
                        / u64::from(self.sample_rate),
                )
        };
        let frame_at = |index: u64, channel: usize| -> i64 {
            if index < base {
                // Only the previous frame (index base - 1) is kept;
                // older indices are never requested because output
                // positions advance monotonically.
                i64::from(self.prev.get(channel).copied().unwrap_or(0))
            } else {
                let at = (index - base) as usize;
                i64::from(samples.get(at * channels + channel).copied().unwrap_or(0))
            }
        };
        while self.output_frames < emit_until {
            let source_position =
                self.output_frames * u64::from(self.sample_rate);
            let source_frame = source_position / u64::from(OUTPUT_SAMPLE_RATE);
            let next_frame = (source_frame + 1).min(total.saturating_sub(1));
            let fraction = (source_position % u64::from(OUTPUT_SAMPLE_RATE)) as i64;
            let denominator = i64::from(OUTPUT_SAMPLE_RATE);
            let (mut left, mut left_count) = (0i64, 0i64);
            let (mut right, mut right_count) = (0i64, 0i64);
            for channel in 0..channels {
                let first = frame_at(source_frame, channel);
                let second = frame_at(next_frame, channel);
                let interpolated = first + (second - first) * fraction / denominator;
                if channels == 1 || channel % 2 == 0 {
                    left += interpolated;
                    left_count += 1;
                }
                if channels == 1 || channel % 2 == 1 {
                    right += interpolated;
                    right_count += 1;
                }
            }
            output.push((left / left_count.max(1)).clamp(-32_768, 32_767) as i16);
            output.push((right / right_count.max(1)).clamp(-32_768, 32_767) as i16);
            self.output_frames += 1;
        }
        if chunk_frames > 0 {
            self.prev.clear();
            self.prev
                .extend_from_slice(&samples[(chunk_frames - 1) * channels..chunk_frames * channels]);
            self.input_frames = total;
        }
    }
}

fn make_decoder(codec: &AudioCodec) -> Result<Box<dyn AudioDecoder>, String> {
    Ok(match codec {
        AudioCodec::Aac { extra_data } => {
            // The vendored oxideav-aac decoder is primary: it covers
            // HE-AAC (SBR/PS) and multichannel, which the Symphonia
            // AAC decoder (LC, at most two channels) renders as
            // silence. Symphonia stays as the setup fallback for
            // configurations oxideav-aac rejects.
            match AacAdapter::new(extra_data) {
                Ok(adapter) => Box::new(adapter),
                Err(_) => Box::new(SymphoniaAdapter::<AacDecoder>::new(
                    extra_data,
                    CODEC_TYPE_AAC,
                    "AAC",
                    1024,
                )?),
            }
        }
        AudioCodec::Vorbis { extra_data } => Box::new(SymphoniaAdapter::<VorbisDecoder>::new(
            extra_data,
            CODEC_TYPE_VORBIS,
            "Vorbis",
            0,
        )?),
        AudioCodec::Alac { extra_data } => {
            // The magic cookie starts with the frame length; a failed
            // packet becomes that many frames of silence to keep sync.
            let frame_length = extra_data
                .get(..4)
                .map(|bytes| u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
                .unwrap_or(4096);
            Box::new(SymphoniaAdapter::<AlacDecoder>::new(
                extra_data,
                CODEC_TYPE_ALAC,
                "ALAC",
                frame_length,
            )?)
        }
        AudioCodec::Ac3 => Box::new(Ac3Adapter::new()),
        AudioCodec::Dts => Box::new(DtsAdapter::new()),
        AudioCodec::AmrNb => Box::new(AmrAdapter::new(false)),
        AudioCodec::AmrWb => Box::new(AmrAdapter::new(true)),
        AudioCodec::TrueHd => Box::new(TrueHdAdapter::default()),
        AudioCodec::Wma { version, sample_rate, channels, bit_rate, extra_data } => {
            Box::new(WmaAdapter::new(*version, *sample_rate, *channels, *bit_rate, extra_data.clone())?)
        }
        AudioCodec::Mp3 => Box::new(NanoaudioAdapter::new(NanoaudioKind::Mp3)),
        AudioCodec::Opus {
            channels,
            pre_skip,
            input_sample_rate,
            output_gain,
        } => Box::new(NanoaudioAdapter::new(NanoaudioKind::Opus {
            channels: *channels,
            pre_skip: *pre_skip,
            input_sample_rate: *input_sample_rate,
            output_gain: *output_gain,
        })),
        AudioCodec::Flac { header } => Box::new(NanoaudioAdapter::new(NanoaudioKind::Flac {
            header: header.clone(),
        })),
        AudioCodec::Pcm {
            sample_rate,
            channels,
            bits_per_sample,
            big_endian,
            floating_point,
        } => Box::new(PcmAdapter {
            sample_rate: *sample_rate,
            channels: usize::from((*channels).max(1)),
            bits_per_sample: *bits_per_sample,
            big_endian: *big_endian,
            floating_point: *floating_point,
        }),
        AudioCodec::Unsupported(message) => return Err(message.clone()),
    })
}

/// Adapter for the vendored oxideav-aac decoder (AAC Main/LC/SSR/
/// LTP, HE-AAC v1/v2, ER AAC, up to 7.1). It returns interleaved
/// i16 in canonical speaker order (5.1 is `L, R, C, LFE, Ls, Rs`);
/// this adapter downmixes to stereo with centre/surround at
/// -3 dB and the LFE dropped. The row-sum normalisation that
/// keeps a correlated mix from clipping also pulls multichannel
/// programme material about 7.6 dB down (a 5.1 movie measured
/// -31.4 dB mean / -7.4 dB peak after it), so a +6 dB makeup
/// gain with a soft limiter restores VLC-like loudness without
/// hard clipping. It reports two channels, so the
/// caller only resamples. A packet that fails to decode becomes
/// one frame of silence (2048 frames for HE-AAC, 1024 for LC) so
/// the audio stays in sync with the video.
struct AacAdapter {
    decoder: oxideav_aac::AacDecoder,
    sample_rate: u32,
    decoded_packets: usize,
    last_error: String,
}

impl AacAdapter {
    fn new(extra_data: &[u8]) -> Result<Self, String> {
        let decoder = oxideav_aac::AacDecoder::new(extra_data)?;
        Ok(Self {
            sample_rate: decoder.sample_rate(),
            decoder,
            decoded_packets: 0,
            last_error: String::new(),
        })
    }
}

impl AudioDecoder for AacAdapter {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        OUTPUT_CHANNELS
    }

    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        match self.decoder.decode_packet(data) {
            Ok((decoded, rate, channels)) => {
                self.decoded_packets += 1;
                self.sample_rate = rate;
                downmix_aac_to_stereo(&decoded, channels, output);
            }
            Err(error) => {
                self.last_error = error;
                output.resize(
                    output.len() + self.decoder.frame_len() * OUTPUT_CHANNELS,
                    0,
                );
            }
        }
        Ok(())
    }

    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        if self.decoded_packets == 0 {
            return Err(format!("AAC decode failed: {}", self.last_error));
        }
        Ok(())
    }
}

/// Downmix canonical-order AAC channels to stereo. Centre and
/// surround channels fold in at 0.707 (-3 dB), the rear centre at
/// 0.5, the LFE is dropped. Layouts by channel count follow the
/// decoder's canonical order: 3 is `L, R, C`, 4 adds `Bc`, 5 is
/// `L, R, C, Ls, Rs`, 6 (5.1) inserts `LFE` before the surrounds,
/// 7 (6.1) adds `Bc`, 8 (7.1) is `L, R, C, LFE, Lc, Rc, Ls, Rs`.
fn downmix_aac_to_stereo(native: &[i16], channels: usize, output: &mut Vec<i16>) {
    if channels == 0 {
        return;
    }
    // Fixed-point coefficients over 256: 181 is 0.707, 128 is 0.5.
    // Each layout is normalised by its coefficient row sum (as
    // ffmpeg and the AC-3 LoRo downmix do), so a full-scale
    // correlated mix cannot clip.
    const SIDE: i32 = 181;
    const REAR: i32 = 128;
    for frame in native.chunks_exact(channels) {
        let at = |index: usize| i32::from(frame.get(index).copied().unwrap_or(0));
        let (left, right, norm) = match channels {
            1 => (at(0) * 256, at(0) * 256, 256),
            2 => (at(0) * 256, at(1) * 256, 256),
            3 => (at(0) * 256 + at(2) * SIDE, at(1) * 256 + at(2) * SIDE, 437),
            4 => (
                at(0) * 256 + at(2) * SIDE + at(3) * REAR,
                at(1) * 256 + at(2) * SIDE + at(3) * REAR,
                565,
            ),
            5 => (
                at(0) * 256 + at(2) * SIDE + at(3) * SIDE,
                at(1) * 256 + at(2) * SIDE + at(4) * SIDE,
                618,
            ),
            6 => (
                at(0) * 256 + at(2) * SIDE + at(4) * SIDE,
                at(1) * 256 + at(2) * SIDE + at(5) * SIDE,
                618,
            ),
            7 => (
                at(0) * 256 + at(2) * SIDE + at(4) * REAR + at(5) * SIDE,
                at(1) * 256 + at(2) * SIDE + at(4) * REAR + at(6) * SIDE,
                746,
            ),
            8 => (
                at(0) * 256 + at(2) * SIDE + at(4) * SIDE + at(6) * SIDE,
                at(1) * 256 + at(2) * SIDE + at(5) * SIDE + at(7) * SIDE,
                799,
            ),
            _ => {
                // Unknown layout: even channels left, odd right.
                let (mut left, mut right) = (0i32, 0i32);
                for (index, sample) in frame.iter().enumerate() {
                    if index % 2 == 0 {
                        left += i32::from(*sample);
                    } else {
                        right += i32::from(*sample);
                    }
                }
                (left * 128, right * 128, 256)
            }
        };
        // Mono/stereo pass through untouched; multichannel mixes
        // get the makeup gain described on `AacAdapter`.
        let finish = |mix: i32| -> i16 {
            let sample = mix / norm;
            if channels <= 2 {
                sample.clamp(-32_768, 32_767) as i16
            } else {
                soft_limit_makeup(sample)
            }
        };
        output.push(finish(left));
        output.push(finish(right));
    }
}

/// +6 dB makeup gain with a soft knee: linear up to 0.75 of
/// full scale after the gain, then an 8:1 slope so even a
/// full-scale correlated mix stays below clipping instead of
/// being hard-clamped.
fn soft_limit_makeup(sample: i32) -> i16 {
    const KNEE: i32 = 24_576;
    let gained = sample * 2;
    let magnitude = gained.abs();
    let limited = if magnitude <= KNEE {
        magnitude
    } else {
        KNEE + (magnitude - KNEE) / 8
    };
    (if gained < 0 { -limited } else { limited }).clamp(-32_768, 32_767) as i16
}

/// Adapter for the vendored Symphonia decoders (AAC fallback,
/// Vorbis, ALAC).
/// Output is interleaved i16 at the stream's own sample rate and
/// channel count; the caller downmixes and resamples. A packet that
/// fails to decode becomes `silence_frames` frames of silence so the
/// audio stays in sync with the video (0 for variable-length codecs
/// such as Vorbis, whose first packet also legitimately produces no
/// output while the decoder primes its overlap-add state).
struct SymphoniaAdapter<D: SymphoniaDecoder> {
    decoder: D,
    name: &'static str,
    silence_frames: usize,
    sample_rate: u32,
    channels: usize,
    decoded_packets: usize,
    packet_index: u64,
    last_error: String,
}

impl<D: SymphoniaDecoder> SymphoniaAdapter<D> {
    fn new(
        extra_data: &[u8],
        codec_type: CodecType,
        name: &'static str,
        silence_frames: usize,
    ) -> Result<Self, String> {
        let mut params = CodecParameters::new();
        params
            .for_codec(codec_type)
            .with_extra_data(Vec::from(extra_data).into_boxed_slice());
        let decoder = D::try_new(&params, &DecoderOptions::default())
            .map_err(|error| format!("{name} decoder setup failed: {error}"))?;
        Ok(Self {
            decoder,
            name,
            silence_frames,
            sample_rate: OUTPUT_SAMPLE_RATE,
            channels: OUTPUT_CHANNELS,
            decoded_packets: 0,
            packet_index: 0,
            last_error: String::new(),
        })
    }
}

impl<D: SymphoniaDecoder> AudioDecoder for SymphoniaAdapter<D> {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        let symphonia_packet =
            SymphoniaPacket::new_from_slice(0, self.packet_index * 1024, 1024, data);
        self.packet_index += 1;
        match self.decoder.decode(&symphonia_packet) {
            Ok(buffer) => {
                self.decoded_packets += 1;
                self.sample_rate = buffer.spec().rate;
                self.channels = buffer.spec().channels.count().max(1);
                append_interleaved(&buffer, output);
            }
            Err(error) => {
                self.last_error = format!("{error}");
                output.resize(output.len() + self.silence_frames * self.channels, 0);
            }
        }
        Ok(())
    }

    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        if self.decoded_packets == 0 {
            return Err(format!("{} decode failed: {}", self.name, self.last_error));
        }
        Ok(())
    }
}

/// Interleave one planar Symphonia buffer into i16 samples at its
/// native channel count. Downmixing is left to the caller.
fn append_interleaved(buffer: &AudioBufferRef<'_>, samples: &mut Vec<i16>) {
    let channels = buffer.spec().channels.count().max(1);
    for frame in 0..buffer.frames() {
        for channel in 0..channels {
            let value = match buffer {
                AudioBufferRef::F32(buf) => buf.chan(channel)[frame],
                AudioBufferRef::S32(buf) => buf.chan(channel)[frame] as f32 / 2_147_483_648.0,
                AudioBufferRef::S16(buf) => f32::from(buf.chan(channel)[frame]) / 32_768.0,
                AudioBufferRef::S24(buf) => buf.chan(channel)[frame].0 as f32 / 8_388_608.0,
                AudioBufferRef::S8(buf) => f32::from(buf.chan(channel)[frame]) / 128.0,
                AudioBufferRef::U8(buf) => (f32::from(buf.chan(channel)[frame]) - 128.0) / 128.0,
                AudioBufferRef::U16(buf) => {
                    (f32::from(buf.chan(channel)[frame]) - 32_768.0) / 32_768.0
                }
                AudioBufferRef::U24(buf) => {
                    (buf.chan(channel)[frame].0 as f32 - 8_388_608.0) / 8_388_608.0
                }
                AudioBufferRef::U32(buf) => {
                    (buf.chan(channel)[frame] as f64 - 2_147_483_648.0) as f32 / 2_147_483_648.0
                }
                AudioBufferRef::F64(buf) => buf.chan(channel)[frame] as f32,
            };
            samples.push(float_to_i16(value));
        }
    }
}

/// Adapter for the vendored AC-3 decoder. It downmixes multichannel
/// sources with the A/52 §7.8 LoRo equations and returns stereo, so
/// this adapter reports two channels; the caller only resamples. A
/// packet that fails to decode becomes 1536 frames of silence (one
/// syncframe) so the audio stays in sync with the video.
struct Ac3Adapter {
    decoder: oxideav_ac3::Ac3Decoder,
    sample_rate: u32,
    decoded_packets: usize,
    last_error: String,
}

impl Ac3Adapter {
    fn new() -> Self {
        Self {
            decoder: oxideav_ac3::Ac3Decoder::new(),
            sample_rate: OUTPUT_SAMPLE_RATE,
            decoded_packets: 0,
            last_error: String::new(),
        }
    }
}

impl AudioDecoder for Ac3Adapter {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        OUTPUT_CHANNELS
    }

    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        match self.decoder.decode_packet(data) {
            Ok((decoded, rate)) => {
                self.decoded_packets += 1;
                self.sample_rate = rate;
                output.extend_from_slice(&decoded);
            }
            Err(error) => {
                self.last_error = error;
                output.resize(
                    output.len() + oxideav_ac3::SAMPLES_PER_FRAME * OUTPUT_CHANNELS,
                    0,
                );
            }
        }
        Ok(())
    }

    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        if self.decoded_packets == 0 {
            return Err(format!("AC-3 decode failed: {}", self.last_error));
        }
        Ok(())
    }
}

/// Adapter for the vendored DTS Core decoder. It returns interleaved
/// i16 at the stream's native rate and channel count (LFE trailing);
/// the caller downmixes and resamples. A failed packet becomes 512
/// frames of silence per channel to keep sync.
struct DtsAdapter {
    decoder: oxideav_dts::DtsDecoder,
    sample_rate: u32,
    channels: usize,
    decoded_packets: usize,
    last_error: String,
}

impl DtsAdapter {
    fn new() -> Self {
        Self {
            decoder: oxideav_dts::DtsDecoder::new(),
            sample_rate: OUTPUT_SAMPLE_RATE,
            channels: OUTPUT_CHANNELS,
            decoded_packets: 0,
            last_error: String::new(),
        }
    }
}

impl AudioDecoder for DtsAdapter {
    fn sample_rate(&self) -> u32 { self.sample_rate }
    fn channels(&self) -> usize { self.channels }
    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        match self.decoder.decode_packet(data) {
            Ok((decoded, rate, channels)) => {
                self.decoded_packets += 1;
                self.sample_rate = rate;
                self.channels = channels.max(1);
                output.extend_from_slice(&decoded);
            }
            Err(error) => {
                self.last_error = error;
                output.resize(output.len() + 512 * self.channels, 0);
            }
        }
        Ok(())
    }
    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        if self.decoded_packets == 0 {
            return Err(format!("DTS decode failed: {}", self.last_error));
        }
        Ok(())
    }
}

/// Adapter for the vendored AMR-NB/AMR-WB speech decoders.
/// Container packets carry RFC 4867 storage frames; each packet is
/// decoded as it arrives behind the storage magic, with the
/// decoder state carried across packets. Output is mono i16 at
/// 8 kHz (NB) or 16 kHz (WB); the caller duplicates and resamples.
struct AmrAdapter {
    wideband: bool,
    nb: Option<amr_nb::Decoder>,
    wb: Option<amr_wb::Decoder>,
    decoded: bool,
}

impl AmrAdapter {
    fn new(wideband: bool) -> Self {
        Self {
            wideband,
            nb: if wideband { None } else { Some(amr_nb::Decoder::new()) },
            wb: if wideband { Some(amr_wb::Decoder::new()) } else { None },
            decoded: false,
        }
    }
}

impl AudioDecoder for AmrAdapter {
    fn sample_rate(&self) -> u32 { if self.wideband { 16_000 } else { 8_000 } }
    fn channels(&self) -> usize { 1 }
    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        let mut stream = Vec::from(if self.wideband { &b"#!AMR-WB\n"[..] } else { &b"#!AMR\n"[..] });
        stream.extend_from_slice(data);
        if let Some(decoder) = &mut self.wb {
            let frames = amr_wb::rfc4867::read_storage(&stream)
                .map_err(|e| format!("AMR-WB packet parse failed: {e}"))?;
            for frame in frames {
                let mut samples = [0i16; amr_wb::L_FRAME];
                match frame {
                    Ok(f) => {
                        decoder.decode(f.frame_type, f.mode, &f.bits, &mut samples);
                        self.decoded = true;
                    }
                    Err(_) => decoder.decode(
                        amr_wb::RxFrameType::NoData,
                        amr_wb::Mode::MD66,
                        &[0; amr_wb::MAX_SERIAL_SIZE],
                        &mut samples,
                    ),
                }
                output.extend_from_slice(&samples);
            }
        } else if let Some(decoder) = &mut self.nb {
            let frames = amr_nb::rfc4867::read_storage(&stream)
                .map_err(|e| format!("AMR-NB packet parse failed: {e}"))?;
            for frame in frames {
                let mut samples = [0i16; amr_nb::L_FRAME];
                match frame {
                    Ok(f) => {
                        decoder.decode(f.frame_type, f.mode, &f.bits, &mut samples);
                        self.decoded = true;
                    }
                    Err(_) => decoder.decode(
                        amr_nb::RxFrameType::NoData,
                        amr_nb::Mode::MR475,
                        &[0; amr_nb::MAX_SERIAL_SIZE],
                        &mut samples,
                    ),
                }
                output.extend_from_slice(&samples);
            }
        }
        Ok(())
    }
    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        if !self.decoded {
            return Err(String::from("AMR decode failed: no frames decoded"));
        }
        Ok(())
    }
}

/// Adapter for the vendored WMA v1/v2 decoder. Output frames are
/// interleaved f32 at the native rate and channel count; the caller
/// downmixes and resamples. The bit reservoir holds each packet
/// until its successor arrives, so `finish` flushes the tail.
struct WmaAdapter {
    decoder: oxideav_wma::WmaDecoder,
    sample_rate: u32,
    channels: usize,
    decoded_frames: usize,
}

impl WmaAdapter {
    fn new(version: u8, sample_rate: u32, channels: u8, bit_rate: u32, extra_data: Vec<u8>) -> Result<Self, String> {
        let version = if version == 1 { oxideav_wma::Version::V1 } else { oxideav_wma::Version::V2 };
        Ok(Self {
            decoder: oxideav_wma::WmaDecoder::new(version, sample_rate, channels, bit_rate, extra_data)
                .map_err(|e| format!("WMA decoder setup failed: {e}"))?,
            sample_rate,
            channels: usize::from(channels.max(1)),
            decoded_frames: 0,
        })
    }
    fn drain(&mut self, output: &mut Vec<i16>) {
        while let Some(frame) = self.decoder.receive_frame() {
            self.decoded_frames += 1;
            output.extend(frame.iter().map(|s| float_to_i16(*s)));
        }
    }
}

impl AudioDecoder for WmaAdapter {
    fn sample_rate(&self) -> u32 { self.sample_rate }
    fn channels(&self) -> usize { self.channels }
    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        self.decoder.send_packet(data)
            .map_err(|e| format!("WMA decode failed: {e}"))?;
        self.drain(output);
        Ok(())
    }
    fn finish(&mut self, output: &mut Vec<i16>) -> Result<(), String> {
        self.decoder.flush();
        self.drain(output);
        if self.decoded_frames == 0 {
            return Err(String::from("WMA decode failed: no frames decoded"));
        }
        Ok(())
    }
}

/// Adapter for the vendored TrueHD decoder. Packets are pushed
/// through the extractor/parser/decoder as they arrive; the widest
/// presentation that decodes wins, and the central converter
/// downmixes it to stereo. PCM is 24-bit in i32 rows. Only the
/// extractor's partial-frame tail is buffered between packets.
struct TrueHdAdapter {
    extractor: truehd::process::extract::Extractor,
    parser: truehd::process::parse::Parser,
    decoder: truehd::process::decode::Decoder,
    sample_rate: u32,
    channels: usize,
    decoded: bool,
}

impl Default for TrueHdAdapter {
    fn default() -> Self {
        Self {
            extractor: truehd::process::extract::Extractor::default(),
            parser: truehd::process::parse::Parser::default(),
            decoder: truehd::process::decode::Decoder::default(),
            sample_rate: 48_000,
            channels: 2,
            decoded: false,
        }
    }
}

impl AudioDecoder for TrueHdAdapter {
    fn sample_rate(&self) -> u32 { self.sample_rate }
    fn channels(&self) -> usize { self.channels }
    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        self.extractor.push_bytes(data);
        while let Some(Ok(frame)) = self.extractor.next() {
            let Ok(access_unit) = self.parser.parse(&frame) else { continue };
            // Widest presentation first: 16ch, 8ch, 6ch, then 2ch.
            let mut decoded = None;
            for presentation in (0..4).rev() {
                if let Ok(d) = self.decoder.decode_presentation(&access_unit, presentation) {
                    if d.channel_count > 0 && d.sample_length > 0 {
                        decoded = Some(d);
                        break;
                    }
                }
            }
            let Some(d) = decoded else { continue };
            self.sample_rate = d.sampling_frequency;
            self.channels = d.channel_count;
            self.decoded = true;
            for row in d.pcm_data.iter().take(d.sample_length) {
                for ch in 0..self.channels.min(16) {
                    output.push((row[ch] >> 8).clamp(-32_768, 32_767) as i16);
                }
            }
        }
        Ok(())
    }
    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        if !self.decoded {
            return Err(String::from("TrueHD decode failed: no frames decoded"));
        }
        Ok(())
    }
}

enum NanoaudioKind {
    Mp3,
    Opus {
        channels: u8,
        pre_skip: u16,
        input_sample_rate: u32,
        output_gain: i16,
    },
    Flac {
        header: Vec<u8>,
    },
}

/// One live nanoaudio stream decoder. The Opus and FLAC decoders
/// are large structs that must live in a boxed slot; the slot is
/// kept beside the raw pointer so the decoder survives across
/// packets and is dropped exactly once.
enum NanoStream {
    Mp3(Box<Mp3Decoder<i16>>),
    Opus(Box<MaybeUninit<OpusDecoder<i16>>>),
    Flac(Box<MaybeUninit<FlacDecoder<i16, 8192, 2>>>),
}

impl NanoStream {
    fn decode(&mut self, input: &[u8], output: &mut Vec<i16>) -> Result<(usize, Option<Configuration>), String> {
        match self {
            NanoStream::Mp3(decoder) => nano_decode(&mut **decoder, input, output),
            NanoStream::Opus(slot) => {
                // SAFETY: the slot was initialised in NanoaudioAdapter::new.
                nano_decode(unsafe { &mut *slot.as_mut_ptr() }, input, output)
            }
            NanoStream::Flac(slot) => {
                // SAFETY: the slot was initialised in NanoaudioAdapter::new.
                nano_decode(unsafe { &mut *slot.as_mut_ptr() }, input, output)
            }
        }
    }
    fn finish(&mut self) {
        match self {
            NanoStream::Mp3(decoder) => decoder.finish(),
            NanoStream::Opus(slot) => {
                // SAFETY: the slot was initialised in NanoaudioAdapter::new.
                unsafe { &mut *slot.as_mut_ptr() }.finish()
            }
            NanoStream::Flac(slot) => {
                // SAFETY: the slot was initialised in NanoaudioAdapter::new.
                unsafe { &mut *slot.as_mut_ptr() }.finish()
            }
        }
    }
}

impl Drop for NanoStream {
    fn drop(&mut self) {
        match self {
            NanoStream::Mp3(_) => {}
            NanoStream::Opus(slot) => {
                // SAFETY: initialised once in new, dropped once here.
                unsafe { core::ptr::drop_in_place(slot.as_mut_ptr()) };
            }
            NanoStream::Flac(slot) => {
                // SAFETY: initialised once in new, dropped once here.
                unsafe { core::ptr::drop_in_place(slot.as_mut_ptr()) };
            }
        }
    }
}

/// Feed one chunk to a nanoaudio decoder, appending PCM to
/// `output`. Returns bytes consumed and the stream configuration
/// once known. Stops when the decoder stalls on a partial frame;
/// the caller keeps the unconsumed tail for the next packet.
fn nano_decode<D>(
    decoder: &mut D,
    input: &[u8],
    output: &mut Vec<i16>,
) -> Result<(usize, Option<Configuration>), String>
where
    D: Decoder<Sample = i16>,
{
    let mut buffer = vec![0i16; 16_384];
    let mut consumed = 0usize;
    loop {
        let progress = decoder
            .decode(&input[consumed..], &mut buffer)
            .map_err(|error| format!("nanoaudio decode failed: {error:?}"))?;
        consumed += progress.consumed;
        output.extend_from_slice(&buffer[..progress.produced]);
        if progress.is_stalled() {
            break;
        }
    }
    Ok((consumed, decoder.configuration()))
}

/// Adapter for the nanoaudio decoders (MP3, Opus, FLAC). These are
/// stream decoders, fed packet by packet: MP3 and FLAC packets
/// concatenate into the elementary stream (FLAC behind its native
/// header, fed first), and each Opus packet is wrapped in its own
/// Ogg page. Only the decoder's unconsumed tail (a partial frame)
/// is buffered between packets.
struct NanoaudioAdapter {
    kind: NanoaudioKind,
    stream: Option<NanoStream>,
    /// Unconsumed input tail plus the next packet, reused.
    pending: Vec<u8>,
    started: bool,
    /// Ogg page sequence / granule for Opus wrapping.
    sequence: u32,
    granule: u64,
    sample_rate: u32,
    channels: usize,
    decoded_any: bool,
}

impl NanoaudioAdapter {
    fn new(kind: NanoaudioKind) -> Self {
        Self {
            kind,
            stream: None,
            pending: Vec::new(),
            started: false,
            sequence: 0,
            granule: 0,
            sample_rate: OUTPUT_SAMPLE_RATE,
            channels: OUTPUT_CHANNELS,
            decoded_any: false,
        }
    }

    fn start_stream(&mut self) {
        if self.stream.is_some() {
            return;
        }
        self.stream = Some(match &self.kind {
            NanoaudioKind::Mp3 => NanoStream::Mp3(Box::new(Mp3Decoder::<i16>::new())),
            NanoaudioKind::Opus { .. } => {
                let mut slot = Box::new(MaybeUninit::<OpusDecoder<i16>>::uninit());
                OpusDecoder::init(&mut slot);
                NanoStream::Opus(slot)
            }
            NanoaudioKind::Flac { .. } => {
                let mut slot = Box::new(MaybeUninit::<FlacDecoder<i16, 8192, 2>>::uninit());
                // SAFETY: FlacDecoder::new is const and fully initializes the value.
                unsafe { slot.as_mut_ptr().write(FlacDecoder::new()) };
                NanoStream::Flac(slot)
            }
        });
    }

    /// Queue the stream prologue (OpusHead/OpusTags pages or the
    /// FLAC native header) ahead of the first packet.
    fn queue_prologue(&mut self) {
        match &self.kind {
            NanoaudioKind::Mp3 => {}
            NanoaudioKind::Opus {
                channels,
                pre_skip,
                input_sample_rate,
                output_gain,
            } => {
                const SERIAL: u32 = 0x5545_4649; // "UEFI"
                let mut head = Vec::from(&b"OpusHead"[..]);
                head.push(1); // version
                head.push((*channels).max(1));
                head.extend_from_slice(&pre_skip.to_le_bytes());
                head.extend_from_slice(&input_sample_rate.to_le_bytes());
                head.extend_from_slice(&output_gain.to_le_bytes());
                head.push(0); // channel mapping family 0
                write_ogg_page(&mut self.pending, &[&head], 0, SERIAL, self.sequence, 0x02);
                self.sequence += 1;
                let mut tags = Vec::from(&b"OpusTags"[..]);
                let vendor = b"uefi-video-player";
                tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
                tags.extend_from_slice(vendor);
                tags.extend_from_slice(&0u32.to_le_bytes());
                write_ogg_page(&mut self.pending, &[&tags], 0, SERIAL, self.sequence, 0);
                self.sequence += 1;
                self.granule = u64::from(*pre_skip);
            }
            NanoaudioKind::Flac { header } => {
                if !header.starts_with(b"fLaC") {
                    self.pending.extend_from_slice(b"fLaC");
                }
                self.pending.extend_from_slice(header);
            }
        }
    }

    fn feed(&mut self, output: &mut Vec<i16>, finish: bool) -> Result<(), String> {
        self.start_stream();
        let stream = self.stream.as_mut().expect("stream started");
        if finish {
            stream.finish();
        }
        let before = output.len();
        let (consumed, configuration) = stream.decode(&self.pending, output)?;
        self.pending.drain(..consumed);
        if output.len() > before {
            self.decoded_any = true;
        }
        if let Some(configuration) = configuration {
            self.sample_rate = configuration.sample_rate;
            self.channels = usize::from(configuration.channels.max(1));
        }
        Ok(())
    }
}

impl AudioDecoder for NanoaudioAdapter {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn decode_packet(&mut self, _pts_us: i64, duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        if !self.started {
            self.queue_prologue();
            self.started = true;
        }
        match &self.kind {
            NanoaudioKind::Opus { .. } => {
                const SERIAL: u32 = 0x5545_4649; // "UEFI"
                self.granule += opus_packet_frames(data)
                    .unwrap_or_else(|| u64::from(duration_us).saturating_mul(48) / 1_000);
                write_ogg_page(
                    &mut self.pending,
                    &[data],
                    self.granule,
                    SERIAL,
                    self.sequence,
                    0,
                );
                self.sequence += 1;
            }
            _ => self.pending.extend_from_slice(data),
        }
        self.feed(output, false)
    }

    fn finish(&mut self, output: &mut Vec<i16>) -> Result<(), String> {
        if !self.started {
            self.queue_prologue();
            self.started = true;
        }
        // Flush: finish() lets the decoder emit its tail from the
        // buffered partial frame.
        self.feed(output, true)?;
        if !self.decoded_any {
            return Err(String::from("nanoaudio decode failed: no frames decoded"));
        }
        Ok(())
    }
}

/// Adapter for uncompressed PCM packets, converted to i16 at the
/// stream's native sample rate and channel count.
struct PcmAdapter {
    sample_rate: u32,
    channels: usize,
    bits_per_sample: u8,
    big_endian: bool,
    floating_point: bool,
}

impl AudioDecoder for PcmAdapter {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn decode_packet(&mut self, _pts_us: i64, _duration_us: u32, data: &[u8], output: &mut Vec<i16>) -> Result<(), String> {
        decode_pcm_packet(
            data,
            self.bits_per_sample,
            self.big_endian,
            self.floating_point,
            output,
        );
        Ok(())
    }
}

fn float_to_i16(value: f32) -> i16 {
    (value.clamp(-1.0, 1.0) * 32_767.0) as i16
}

fn decode_pcm_packet(
    data: &[u8],
    bits_per_sample: u8,
    big_endian: bool,
    floating_point: bool,
    output: &mut Vec<i16>,
) {
    match (bits_per_sample, floating_point) {
        (8, false) => output.extend(data.iter().map(|sample| (i16::from(*sample) - 128) << 8)),
        (16, false) => {
            for pair in data.chunks_exact(2) {
                output.push(if big_endian {
                    i16::from_be_bytes([pair[0], pair[1]])
                } else {
                    i16::from_le_bytes([pair[0], pair[1]])
                });
            }
        }
        (24, false) => {
            for triple in data.chunks_exact(3) {
                let value = if big_endian {
                    i32::from_be_bytes([triple[0], triple[1], triple[2], 0]) >> 8
                } else {
                    i32::from_le_bytes([0, triple[0], triple[1], triple[2]]) >> 8
                };
                output.push((value >> 8) as i16);
            }
        }
        (32, false) => {
            for quad in data.chunks_exact(4) {
                let value = if big_endian {
                    i32::from_be_bytes([quad[0], quad[1], quad[2], quad[3]])
                } else {
                    i32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]])
                };
                output.push((value >> 16) as i16);
            }
        }
        (32, true) => {
            for quad in data.chunks_exact(4) {
                let value = if big_endian {
                    f32::from_be_bytes([quad[0], quad[1], quad[2], quad[3]])
                } else {
                    f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]])
                };
                output.push((value.clamp(-1.0, 1.0) * 32_767.0) as i16);
            }
        }
        _ => {}
    }
}

fn opus_packet_frames(packet: &[u8]) -> Option<u64> {
    let toc = *packet.first()?;
    let configuration = toc >> 3;
    let frame = match configuration {
        0..=11 => [480, 960, 1_920, 2_880][usize::from(configuration & 3)],
        12..=15 => [480, 960][usize::from(configuration & 1)],
        _ => [120, 240, 480, 960][usize::from(configuration & 3)],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => u64::from(*packet.get(1)? & 0x3f),
    };
    let frames = frame * count;
    (frames != 0 && frames <= 5_760).then_some(frames)
}

fn write_ogg_page(
    output: &mut Vec<u8>,
    packets: &[&[u8]],
    granule: u64,
    serial: u32,
    sequence: u32,
    header_type: u8,
) {
    let start = output.len();
    output.extend_from_slice(b"OggS");
    output.push(0);
    output.push(header_type);
    output.extend_from_slice(&granule.to_le_bytes());
    output.extend_from_slice(&serial.to_le_bytes());
    output.extend_from_slice(&sequence.to_le_bytes());
    output.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder

    let mut segments = Vec::new();
    for packet in packets {
        let mut remaining = packet.len();
        loop {
            let segment = remaining.min(255);
            segments.push(segment as u8);
            remaining -= segment;
            if segment < 255 {
                break;
            }
        }
    }
    output.push(segments.len() as u8);
    output.extend_from_slice(&segments);
    for packet in packets {
        output.extend_from_slice(packet);
    }

    let crc = ogg_crc(&output[start..]);
    output[start + 22..start + 26].copy_from_slice(&crc.to_le_bytes());
}

fn ogg_crc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for byte in data {
        crc ^= u32::from(*byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

#[cfg(test)]
mod volume_tests {
    use super::scale_sample;

    #[test]
    fn at_or_below_100_percent_is_exact_legacy_scaling() {
        for volume in [0, 10, 50, 90, 100] {
            for sample in [-32_768i16, -20_000, -1, 0, 1, 12_345, 32_767] {
                assert_eq!(scale_sample(sample, volume), (i32::from(sample) * volume / 100) as i16);
            }
        }
    }

    #[test]
    fn boost_to_200_percent_limits_instead_of_wrapping() {
        // Quiet samples get the full boost.
        assert_eq!(scale_sample(1_000, 200), 2_000);
        assert_eq!(scale_sample(-1_000, 200), -2_000);
        // Full-scale samples soft-limit inside i16, never wrap.
        let loud = scale_sample(32_767, 200);
        assert!(loud > 24_576, "loud={loud}");
        let loud_neg = scale_sample(-32_768, 200);
        assert!(loud_neg < -24_576 && loud_neg >= -32_768, "loud_neg={loud_neg}");
        // Monotonic across the knee.
        let mut previous = i16::MIN;
        for sample in (-32_768..=32_767).step_by(997) {
            let scaled = scale_sample(sample as i16, 200);
            assert!(scaled >= previous);
            previous = scaled;
        }
    }
}
