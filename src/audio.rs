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

use crate::media::{AudioCodec, Media, PacketKind};

pub const OUTPUT_SAMPLE_RATE: u32 = 48_000;
pub const OUTPUT_CHANNELS: usize = 2;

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

    let (samples, configuration) = match codec {
        AudioCodec::Aac { extra_data } => {
            decode_symphonia::<AacDecoder>(&packets, extra_data, CODEC_TYPE_AAC, "AAC", 1024)?
        }
        AudioCodec::Vorbis { extra_data } => decode_symphonia::<VorbisDecoder>(
            &packets,
            extra_data,
            CODEC_TYPE_VORBIS,
            "Vorbis",
            0,
        )?,
        AudioCodec::Alac { extra_data } => {
            // The magic cookie starts with the frame length; a failed
            // packet becomes that many frames of silence to keep sync.
            let frame_length = extra_data
                .get(..4)
                .map(|bytes| u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
                .unwrap_or(4096);
            decode_symphonia::<AlacDecoder>(
                &packets,
                extra_data,
                CODEC_TYPE_ALAC,
                "ALAC",
                frame_length,
            )?
        }
        AudioCodec::Ac3 => decode_ac3(&packets)?,
        AudioCodec::Mp3 => {
            let mut input = Vec::new();
            for packet in &packets {
                input.extend_from_slice(&packet.data);
            }
            let mut decoder = Box::new(Mp3Decoder::<i16>::new());
            decode_with_nanoaudio(&mut *decoder, &input)?
        }
        AudioCodec::Opus {
            channels,
            pre_skip,
            input_sample_rate,
            output_gain,
        } => {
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
        AudioCodec::Flac { header } => {
            let mut input = header.clone();
            if !input.starts_with(b"fLaC") {
                let mut native = Vec::from(&b"fLaC"[..]);
                native.extend_from_slice(&input);
                input = native;
            }
            for packet in &packets {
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
        AudioCodec::Pcm {
            sample_rate,
            channels,
            bits_per_sample,
            big_endian,
            floating_point,
        } => {
            let mut samples = Vec::new();
            for packet in &packets {
                decode_pcm_packet(
                    &packet.data,
                    *bits_per_sample,
                    *big_endian,
                    *floating_point,
                    &mut samples,
                );
            }
            (
                samples,
                Configuration::new(
                    *sample_rate,
                    *channels,
                    Format::I16,
                ),
            )
        }
        AudioCodec::Unsupported(message) => return Err(message.clone()),
    };

    let mut output = convert_to_stereo_48k(&samples, configuration);
    let first_pts_us = packets.first().map(|packet| packet.pts_us).unwrap_or(0);
    if first_pts_us > 0 {
        let silence_frames = (first_pts_us as u64 * u64::from(OUTPUT_SAMPLE_RATE) / 1_000_000) as usize;
        let mut shifted = vec![0i16; silence_frames * OUTPUT_CHANNELS];
        shifted.extend_from_slice(&output);
        output = shifted;
    }
    Ok(output)
}

/// Decode packets with a vendored Symphonia decoder. Output is
/// interleaved stereo i16 at the stream's own sample rate; the caller
/// resamples to 48 kHz. A packet that fails to decode becomes
/// `silence_frames` frames of silence so the audio stays in sync with
/// the video (0 for variable-length codecs such as Vorbis, whose first
/// packet also legitimately produces no output while the decoder primes
/// its overlap-add state).
fn decode_symphonia<D: SymphoniaDecoder>(
    packets: &[&crate::media::Packet],
    extra_data: &[u8],
    codec_type: CodecType,
    name: &str,
    silence_frames: usize,
) -> Result<(Vec<i16>, Configuration), String> {
    let mut params = CodecParameters::new();
    params
        .for_codec(codec_type)
        .with_extra_data(Vec::from(extra_data).into_boxed_slice());
    let mut decoder = D::try_new(&params, &DecoderOptions::default())
        .map_err(|error| format!("{name} decoder setup failed: {error}"))?;

    let mut samples = Vec::new();
    let mut sample_rate = OUTPUT_SAMPLE_RATE;
    let mut decoded_packets = 0usize;
    let mut last_error = String::new();

    for (index, packet) in packets.iter().enumerate() {
        let symphonia_packet =
            SymphoniaPacket::new_from_slice(0, index as u64 * 1024, 1024, &packet.data);
        match decoder.decode(&symphonia_packet) {
            Ok(buffer) => {
                decoded_packets += 1;
                sample_rate = buffer.spec().rate;
                append_downmixed(&buffer, &mut samples);
            }
            Err(error) => {
                last_error = format!("{error}");
                samples.resize(samples.len() + silence_frames * OUTPUT_CHANNELS, 0);
            }
        }
    }

    if decoded_packets == 0 {
        return Err(format!("{name} decode failed: {last_error}"));
    }
    Ok((
        samples,
        Configuration::new(sample_rate, OUTPUT_CHANNELS as u8, Format::I16),
    ))
}

/// Downmix one planar Symphonia buffer to interleaved stereo i16: mono
/// is duplicated, extra channels are averaged into their side.
fn append_downmixed(buffer: &AudioBufferRef<'_>, samples: &mut Vec<i16>) {
    let channels = buffer.spec().channels.count().max(1);
    for frame in 0..buffer.frames() {
        let (mut left, mut left_count) = (0.0f32, 0usize);
        let (mut right, mut right_count) = (0.0f32, 0usize);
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
            if channels == 1 || channel % 2 == 0 {
                left += value;
                left_count += 1;
            }
            if channels == 1 || channel % 2 == 1 {
                right += value;
                right_count += 1;
            }
        }
        samples.push(float_to_i16(left / left_count.max(1) as f32));
        samples.push(float_to_i16(right / right_count.max(1) as f32));
    }
}

/// Decode AC-3 syncframes to interleaved stereo i16 at the stream's
/// sample rate; the caller resamples to 48 kHz. The vendored decoder
/// downmixes multichannel sources with the A/52 §7.8 LoRo equations.
/// A packet that fails to decode becomes 1536 frames of silence (one
/// syncframe) so the audio stays in sync with the video.
fn decode_ac3(
    packets: &[&crate::media::Packet],
) -> Result<(Vec<i16>, Configuration), String> {
    let mut decoder = oxideav_ac3::Ac3Decoder::new();
    let mut samples = Vec::new();
    let mut sample_rate = OUTPUT_SAMPLE_RATE;
    let mut decoded_packets = 0usize;
    let mut last_error = String::new();

    for packet in packets {
        match decoder.decode_packet(&packet.data) {
            Ok((decoded, rate)) => {
                decoded_packets += 1;
                sample_rate = rate;
                samples.extend_from_slice(&decoded);
            }
            Err(error) => {
                last_error = error;
                samples.resize(
                    samples.len() + oxideav_ac3::SAMPLES_PER_FRAME * OUTPUT_CHANNELS,
                    0,
                );
            }
        }
    }

    if decoded_packets == 0 {
        return Err(format!("AC-3 decode failed: {last_error}"));
    }
    Ok((
        samples,
        Configuration::new(sample_rate, OUTPUT_CHANNELS as u8, Format::I16),
    ))
}

fn float_to_i16(value: f32) -> i16 {
    (value.clamp(-1.0, 1.0) * 32_767.0) as i16
}

fn decode_with_nanoaudio<D>(decoder: &mut D, input: &[u8]) -> Result<(Vec<i16>, Configuration), String>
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

fn convert_to_stereo_48k(samples: &[i16], configuration: Configuration) -> Vec<i16> {
    let channels = usize::from(configuration.channels.max(1));
    let input_frames = samples.len() / channels;
    if input_frames == 0 {
        return Vec::new();
    }
    let input_rate = configuration.sample_rate.max(1);
    let output_frames = ((input_frames as u64 * u64::from(OUTPUT_SAMPLE_RATE))
        / u64::from(input_rate)) as usize;
    let mut output = Vec::with_capacity(output_frames * OUTPUT_CHANNELS);

    for output_frame in 0..output_frames {
        let source_position = output_frame as u64 * u64::from(input_rate);
        let source_frame = (source_position / u64::from(OUTPUT_SAMPLE_RATE)) as usize;
        let next_frame = (source_frame + 1).min(input_frames - 1);
        let fraction = (source_position % u64::from(OUTPUT_SAMPLE_RATE)) as i64;
        let denominator = i64::from(OUTPUT_SAMPLE_RATE);

        for output_channel in 0..OUTPUT_CHANNELS {
            let input_channel = output_channel.min(channels - 1);
            let first = i64::from(samples[source_frame * channels + input_channel]);
            let second = i64::from(samples[next_frame * channels + input_channel]);
            let interpolated = first + (second - first) * fraction / denominator;
            output.push(interpolated.clamp(-32_768, 32_767) as i16);
        }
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
