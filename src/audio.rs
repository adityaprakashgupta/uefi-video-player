use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use core::mem::MaybeUninit;

use nanoaudio_core::codec::Decoder;
use nanoaudio_core::{Configuration, Format};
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

use crate::media::{AudioCodec, Media, Packet, PacketKind};

pub const OUTPUT_SAMPLE_RATE: u32 = 48_000;
pub const OUTPUT_CHANNELS: usize = 2;

/// One audio codec decoder behind a uniform packet interface.
///
/// Packets go in one at a time; interleaved signed-16-bit PCM frames
/// at the stream's native sample rate and channel count are appended
/// to the caller's buffer. Downmixing to stereo and resampling to
/// 48 kHz happen once, centrally, in [`convert_to_stereo_48k`] after
/// [`AudioDecoder::finish`], so individual decoders never deal with
/// the output format. (The vendored AC-3 decoder is the one
/// exception: it returns A/52 LoRo stereo directly, so its adapter
/// reports two channels.)
trait AudioDecoder {
    /// Native sample rate of the decoded PCM. Valid after `finish`;
    /// stream-based decoders only learn it once they have decoded.
    fn sample_rate(&self) -> u32;

    /// Native channel count of the decoded PCM. Valid after
    /// `finish`, like [`AudioDecoder::sample_rate`].
    fn channels(&self) -> usize;

    /// Decode one container packet, appending PCM frames to `output`.
    /// A packet that fails to decode is not an error here: decoders
    /// pad it with silence so the audio stays in sync with the video,
    /// and only report failure from `finish` if nothing decoded.
    fn decode_packet(&mut self, packet: &Packet, output: &mut Vec<i16>) -> Result<(), String>;

    /// Flush any buffered input and report whether decoding produced
    /// anything at all.
    fn finish(&mut self, _output: &mut Vec<i16>) -> Result<(), String> {
        Ok(())
    }
}

/// Decode the selected audio track and convert it to the 48 kHz, stereo,
/// signed-16-bit PCM format used by the audio drivers.
pub fn decode_audio(media: &Media) -> Result<Vec<i16>, String> {
    let Some(codec) = &media.audio_codec else {
        return Ok(Vec::new());
    };
    let packets: Vec<_> = media
        .packets
        .iter()
        .filter(|packet| packet.kind == PacketKind::Audio)
        .collect();
    if packets.is_empty() {
        return Ok(Vec::new());
    }

    let mut decoder = make_decoder(codec)?;
    // Reserve the whole track up front from the container duration:
    // growing by doubling reallocates through ever-larger contiguous
    // blocks and copies, and on a second picker play the fragmented
    // firmware memory could not supply the next doubling, panicking
    // mid audio-decode with the picker still on screen.
    let estimated_frames =
        (media.duration_us as u128 * u128::from(OUTPUT_SAMPLE_RATE) / 1_000_000) as usize;
    let mut samples = Vec::with_capacity(estimated_frames * OUTPUT_CHANNELS);
    for packet in &packets {
        decoder.decode_packet(packet, &mut samples)?;
    }
    decoder.finish(&mut samples)?;

    let mut output = convert_to_stereo_48k(samples, decoder.sample_rate(), decoder.channels());
    let first_pts_us = packets.first().map(|packet| packet.pts_us).unwrap_or(0);
    if first_pts_us > 0 {
        let silence_frames =
            (first_pts_us as u64 * u64::from(OUTPUT_SAMPLE_RATE) / 1_000_000) as usize;
        let mut shifted = vec![0i16; silence_frames * OUTPUT_CHANNELS];
        shifted.extend_from_slice(&output);
        output = shifted;
    }
    Ok(output)
}

fn make_decoder(codec: &AudioCodec) -> Result<Box<dyn AudioDecoder>, String> {
    Ok(match codec {
        AudioCodec::Aac { extra_data } => Box::new(SymphoniaAdapter::<AacDecoder>::new(
            extra_data,
            CODEC_TYPE_AAC,
            "AAC",
            1024,
        )?),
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

/// Adapter for the vendored Symphonia decoders (AAC, Vorbis, ALAC).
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

    fn decode_packet(&mut self, packet: &Packet, output: &mut Vec<i16>) -> Result<(), String> {
        let symphonia_packet =
            SymphoniaPacket::new_from_slice(0, self.packet_index * 1024, 1024, &packet.data);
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

    fn decode_packet(&mut self, packet: &Packet, output: &mut Vec<i16>) -> Result<(), String> {
        match self.decoder.decode_packet(&packet.data) {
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
    fn decode_packet(&mut self, packet: &Packet, output: &mut Vec<i16>) -> Result<(), String> {
        match self.decoder.decode_packet(&packet.data) {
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

/// Adapter for the vendored AMR-NB/AMR-WB speech decoders. Container
/// packets carry RFC 4867 storage frames, so packets are buffered
/// and decoded in one pass from `finish` behind the storage magic.
/// Output is mono i16 at 8 kHz (NB) or 16 kHz (WB); the caller
/// duplicates and resamples.
struct AmrAdapter {
    wideband: bool,
    packets: Vec<Packet>,
    decoded: bool,
}

impl AmrAdapter {
    fn new(wideband: bool) -> Self {
        Self { wideband, packets: Vec::new(), decoded: false }
    }
}

impl AudioDecoder for AmrAdapter {
    fn sample_rate(&self) -> u32 { if self.wideband { 16_000 } else { 8_000 } }
    fn channels(&self) -> usize { 1 }
    fn decode_packet(&mut self, packet: &Packet, _output: &mut Vec<i16>) -> Result<(), String> {
        self.packets.push(packet.clone());
        Ok(())
    }
    fn finish(&mut self, output: &mut Vec<i16>) -> Result<(), String> {
        let mut stream = Vec::from(if self.wideband { &b"#!AMR-WB\n"[..] } else { &b"#!AMR\n"[..] });
        for packet in &self.packets {
            stream.extend_from_slice(&packet.data);
        }
        if self.wideband {
            let mut decoder = amr_wb::Decoder::new();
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
        } else {
            let mut decoder = amr_nb::Decoder::new();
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
    fn decode_packet(&mut self, packet: &Packet, output: &mut Vec<i16>) -> Result<(), String> {
        self.decoder.send_packet(&packet.data)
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

/// Adapter for the vendored TrueHD decoder. Packets are buffered
/// and run through the extractor, parser and decoder in `finish`;
/// the widest presentation that decodes wins, and the central
/// converter downmixes it to stereo. PCM is 24-bit in i32 rows.
#[derive(Default)]
struct TrueHdAdapter {
    data: Vec<u8>,
}

impl AudioDecoder for TrueHdAdapter {
    fn sample_rate(&self) -> u32 { 48_000 }
    fn channels(&self) -> usize { 2 }
    fn decode_packet(&mut self, packet: &Packet, _output: &mut Vec<i16>) -> Result<(), String> {
        self.data.extend_from_slice(&packet.data);
        Ok(())
    }
    fn finish(&mut self, output: &mut Vec<i16>) -> Result<(), String> {
        use truehd::process::{decode::Decoder, extract::Extractor, parse::Parser};
        let mut extractor = Extractor::default();
        extractor.push_bytes(&self.data);
        let mut parser = Parser::default();
        let mut decoder = Decoder::default();
        let mut native: Vec<i16> = Vec::new();
        let mut rate = 48_000u32;
        let mut channels = 2usize;
        while let Some(Ok(frame)) = extractor.next() {
            let Ok(access_unit) = parser.parse(&frame) else { continue };
            // Widest presentation first: 16ch, 8ch, 6ch, then 2ch.
            let mut decoded = None;
            for presentation in (0..4).rev() {
                if let Ok(d) = decoder.decode_presentation(&access_unit, presentation) {
                    if d.channel_count > 0 && d.sample_length > 0 {
                        decoded = Some(d);
                        break;
                    }
                }
            }
            let Some(d) = decoded else { continue };
            rate = d.sampling_frequency;
            channels = d.channel_count;
            for row in d.pcm_data.iter().take(d.sample_length) {
                for ch in 0..channels.min(16) {
                    native.push((row[ch] >> 8).clamp(-32_768, 32_767) as i16);
                }
            }
        }
        if native.is_empty() {
            return Err(String::from("TrueHD decode failed: no frames decoded"));
        }
        output.extend(convert_to_stereo_48k(native, rate, channels));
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

/// Adapter for the nanoaudio decoders (MP3, Opus, FLAC). These are
/// stream decoders rather than packet decoders, so packets are
/// buffered and decoded in one pass from `finish`: MP3 and FLAC
/// packets concatenate into the elementary stream (FLAC behind its
/// native header), and Opus packets are wrapped in an Ogg stream
/// first. Sample rate and channel count are known after `finish`.
struct NanoaudioAdapter {
    kind: NanoaudioKind,
    packets: Vec<Packet>,
    sample_rate: u32,
    channels: usize,
}

impl NanoaudioAdapter {
    fn new(kind: NanoaudioKind) -> Self {
        Self {
            kind,
            packets: Vec::new(),
            sample_rate: OUTPUT_SAMPLE_RATE,
            channels: OUTPUT_CHANNELS,
        }
    }
}

impl AudioDecoder for NanoaudioAdapter {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn decode_packet(&mut self, packet: &Packet, _output: &mut Vec<i16>) -> Result<(), String> {
        self.packets.push(packet.clone());
        Ok(())
    }

    fn finish(&mut self, output: &mut Vec<i16>) -> Result<(), String> {
        let (samples, configuration) = match &self.kind {
            NanoaudioKind::Mp3 => {
                let mut input = Vec::new();
                for packet in &self.packets {
                    input.extend_from_slice(&packet.data);
                }
                let mut decoder = Box::new(Mp3Decoder::<i16>::new());
                decode_with_nanoaudio(&mut *decoder, &input)?
            }
            NanoaudioKind::Opus {
                channels,
                pre_skip,
                input_sample_rate,
                output_gain,
            } => {
                let packets: Vec<&Packet> = self.packets.iter().collect();
                let input = wrap_opus_packets_in_ogg(
                    &packets,
                    *channels,
                    *pre_skip,
                    *input_sample_rate,
                    *output_gain,
                );
                let mut slot = Box::new(MaybeUninit::<OpusDecoder<i16>>::uninit());
                let decoder = OpusDecoder::init(&mut slot);
                let result = decode_with_nanoaudio(decoder, &input);
                // SAFETY: OpusDecoder::init initialized the boxed slot above.
                unsafe { core::ptr::drop_in_place(slot.as_mut_ptr()) };
                result?
            }
            NanoaudioKind::Flac { header } => {
                let mut input = header.clone();
                if !input.starts_with(b"fLaC") {
                    let mut native = Vec::from(&b"fLaC"[..]);
                    native.extend_from_slice(&input);
                    input = native;
                }
                for packet in &self.packets {
                    input.extend_from_slice(&packet.data);
                }
                let mut slot = Box::new(MaybeUninit::<FlacDecoder<i16, 8192, 2>>::uninit());
                // SAFETY: FlacDecoder::new is const and fully initializes the value.
                let decoder = unsafe {
                    slot.as_mut_ptr().write(FlacDecoder::new());
                    &mut *slot.as_mut_ptr()
                };
                let result = decode_with_nanoaudio(decoder, &input);
                // SAFETY: the decoder in the boxed slot was initialized above.
                unsafe { core::ptr::drop_in_place(slot.as_mut_ptr()) };
                result?
            }
        };
        self.sample_rate = configuration.sample_rate;
        self.channels = usize::from(configuration.channels.max(1));
        output.extend_from_slice(&samples);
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

    fn decode_packet(&mut self, packet: &Packet, output: &mut Vec<i16>) -> Result<(), String> {
        decode_pcm_packet(
            &packet.data,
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

fn decode_with_nanoaudio<D>(
    decoder: &mut D,
    input: &[u8],
) -> Result<(Vec<i16>, Configuration), String>
where
    D: Decoder<Sample = i16>,
{
    let mut output = Vec::new();
    let mut buffer = vec![0i16; 16_384];
    let mut remaining = input;
    let mut finished = false;

    loop {
        let progress = decoder
            .decode(remaining, &mut buffer)
            .map_err(|error| format!("nanoaudio decode failed: {error:?}"))?;
        remaining = &remaining[progress.consumed..];
        output.extend_from_slice(&buffer[..progress.produced]);

        if progress.is_stalled() {
            if finished {
                break;
            }
            decoder.finish();
            finished = true;
        }
    }

    let configuration = decoder
        .configuration()
        .unwrap_or_else(|| Configuration::new(OUTPUT_SAMPLE_RATE, 2, Format::I16));
    Ok((output, configuration))
}

/// The one place output format conversion happens: downmix
/// interleaved i16 at any channel count to stereo (mono duplicated,
/// extra channels averaged into their side) and linearly resample
/// to 48 kHz.
fn convert_to_stereo_48k(samples: Vec<i16>, sample_rate: u32, channels: usize) -> Vec<i16> {
    let channels = channels.max(1);
    // Already in output format: hand the buffer back instead of
    // allocating a second whole-track PCM buffer beside the first.
    if sample_rate == OUTPUT_SAMPLE_RATE && channels == OUTPUT_CHANNELS {
        return samples;
    }
    let samples = &samples[..];
    let input_frames = samples.len() / channels;
    if input_frames == 0 {
        return Vec::new();
    }
    let input_rate = sample_rate.max(1);
    let output_frames =
        ((input_frames as u64 * u64::from(OUTPUT_SAMPLE_RATE)) / u64::from(input_rate)) as usize;
    let mut output = Vec::with_capacity(output_frames * OUTPUT_CHANNELS);

    for output_frame in 0..output_frames {
        let source_position = output_frame as u64 * u64::from(input_rate);
        let source_frame = (source_position / u64::from(OUTPUT_SAMPLE_RATE)) as usize;
        let next_frame = (source_frame + 1).min(input_frames - 1);
        let fraction = (source_position % u64::from(OUTPUT_SAMPLE_RATE)) as i64;
        let denominator = i64::from(OUTPUT_SAMPLE_RATE);

        // Interpolate every input channel, then average the even
        // channels into the left output and the odd ones into the
        // right; mono feeds both sides.
        let (mut left, mut left_count) = (0i64, 0i64);
        let (mut right, mut right_count) = (0i64, 0i64);
        for channel in 0..channels {
            let first = i64::from(samples[source_frame * channels + channel]);
            let second = i64::from(samples[next_frame * channels + channel]);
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
    }
    output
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

/// nanoaudio's Opus decoder consumes an Ogg Opus stream, while MP4 and MKV
/// store raw Opus packets. Wrap those packets in minimal Ogg pages at
/// runtime so the same nanoaudio decoder can be used for both containers.
fn wrap_opus_packets_in_ogg(
    packets: &[&crate::media::Packet],
    channels: u8,
    pre_skip: u16,
    input_sample_rate: u32,
    output_gain: i16,
) -> Vec<u8> {
    const SERIAL: u32 = 0x5545_4649; // "UEFI"
    let mut output = Vec::new();
    let mut sequence = 0u32;

    let mut head = Vec::from(&b"OpusHead"[..]);
    head.push(1); // version
    head.push(channels.max(1));
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&input_sample_rate.to_le_bytes());
    head.extend_from_slice(&output_gain.to_le_bytes());
    head.push(0); // channel mapping family 0
    write_ogg_page(&mut output, &[&head], 0, SERIAL, sequence, 0x02);
    sequence += 1;

    let mut tags = Vec::from(&b"OpusTags"[..]);
    let vendor = b"uefi-video-player";
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor);
    tags.extend_from_slice(&0u32.to_le_bytes());
    write_ogg_page(&mut output, &[&tags], 0, SERIAL, sequence, 0);
    sequence += 1;

    let mut granule = u64::from(pre_skip);
    let packet_count = packets.len();
    for (index, packet) in packets.iter().enumerate() {
        granule += opus_packet_frames(&packet.data)
            .unwrap_or_else(|| packet.duration_us.saturating_mul(48) / 1_000);
        let header_type = if index + 1 == packet_count { 0x04 } else { 0 };
        write_ogg_page(
            &mut output,
            &[&packet.data],
            granule,
            SERIAL,
            sequence,
            header_type,
        );
        sequence += 1;
    }
    output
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
