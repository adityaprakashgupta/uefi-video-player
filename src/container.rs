use alloc::{format, string::String, vec::Vec};

use broadcast_matroska::Limits;
use broadcast_matroska::reader::{Mode, Reader, Source, Step};
use shiguredo_mp4::boxes::SampleEntry;
use shiguredo_mp4::demux::{Input, Mp4FileDemuxer};

use crate::media::{AudioCodec, Media, Packet, PacketKind, VideoCodec};

pub fn demux(data: &[u8], filename: &str) -> Result<Media, String> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".avi") || data.starts_with(b"RIFF") {
        demux_avi(data)
    } else if lower.ends_with(".mkv") || lower.ends_with(".webm") || data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        demux_mkv(data)
    } else {
        demux_mp4(data)
    }
}

fn demux_mp4(data: &[u8]) -> Result<Media, String> {
    let mut demuxer = Mp4FileDemuxer::new();
    demuxer.handle_input(Input {
        position: 0,
        data,
    });
    while let Some(required) = demuxer.required_input() {
        let start = required.position as usize;
        if start >= data.len() {
            break;
        }
        let end = required
            .size
            .map(|size| start.saturating_add(size).min(data.len()))
            .unwrap_or(data.len());
        demuxer.handle_input(Input {
            position: required.position,
            data: &data[start..end],
        });
    }

    #[derive(Clone)]
    struct RawPacket {
        track_id: u32,
        pts_us: i64,
        duration_us: u64,
        data: Vec<u8>,
    }

    let mut entries: Vec<(u32, SampleEntry)> = Vec::new();
    let mut raw_packets = Vec::new();

    loop {
        let sample = demuxer
            .next_sample()
            .map_err(|error| format!("MP4 demux failed: {error}"))?;
        let Some(sample) = sample else { break };
        if let Some(entry) = sample.sample_entry {
            if !entries.iter().any(|(id, _)| *id == sample.track.track_id) {
                entries.push((sample.track.track_id, entry.clone()));
            }
        }
        let start = sample.data_offset as usize;
        let end = start.saturating_add(sample.data_size);
        let Some(sample_data) = data.get(start..end) else {
            return Err(format!("MP4 sample lies outside the file"));
        };
        let timescale = i64::from(sample.track.timescale.get());
        let pts_ticks = (sample.timestamp as i64)
            .saturating_add(sample.composition_time_offset.unwrap_or(0));
        // Avoid i128 division: the UEFI target's LLVM backend cannot split it.
        let pts_us = (pts_ticks / timescale) * 1_000_000
            + (pts_ticks % timescale) * 1_000_000 / timescale;
        let duration_ticks = i64::from(sample.duration);
        let duration_us = ((duration_ticks / timescale) * 1_000_000
            + (duration_ticks % timescale) * 1_000_000 / timescale) as u64;
        raw_packets.push(RawPacket {
            track_id: sample.track.track_id,
            pts_us,
            duration_us,
            data: sample_data.to_vec(),
        });
    }

    let mut video_track = None;
    let mut audio_track = None;
    let mut video_codec = None;
    let mut audio_codec = None;
    let mut description = String::from("MP4:");

    for (track_id, entry) in &entries {
        match entry {
            SampleEntry::Avc1(avc1) if video_track.is_none() => {
                video_track = Some(*track_id);
                video_codec = Some(VideoCodec::H264 {
                    avcc: reconstruct_avcc(&avc1.avcc_box),
                });
                description.push_str(" H.264");
            }
            SampleEntry::Vp09(_) if video_track.is_none() => {
                video_track = Some(*track_id);
                video_codec = Some(VideoCodec::Vp9);
                description.push_str(" VP9");
            }
            SampleEntry::Vp08(_) if video_track.is_none() => {
                video_track = Some(*track_id);
                video_codec = Some(VideoCodec::Vp8);
                description.push_str(" VP8");
            }
            SampleEntry::Av01(av01) if video_track.is_none() => {
                video_track = Some(*track_id);
                video_codec = Some(VideoCodec::Av1 {
                    config_obus: av01.av1c_box.config_obus.clone(),
                });
                description.push_str(" AV1");
            }
            SampleEntry::Opus(opus) if audio_track.is_none() => {
                audio_track = Some(*track_id);
                audio_codec = Some(AudioCodec::Opus {
                    channels: opus.dops_box.output_channel_count,
                    pre_skip: opus.dops_box.pre_skip,
                    input_sample_rate: opus.dops_box.input_sample_rate,
                    output_gain: opus.dops_box.output_gain,
                });
                description.push_str(" + Opus");
            }
            SampleEntry::Flac(flac) if audio_track.is_none() => {
                audio_track = Some(*track_id);
                let mut header = Vec::from(&b"fLaC"[..]);
                let blocks = &flac.dfla_box.metadata_blocks;
                for (index, block) in blocks.iter().enumerate() {
                    let last = index + 1 == blocks.len();
                    header.push((if last { 0x80 } else { 0 }) | block.block_type.get());
                    let len = block.block_data.len();
                    header.push((len >> 16) as u8);
                    header.push((len >> 8) as u8);
                    header.push(len as u8);
                    header.extend_from_slice(&block.block_data);
                }
                audio_codec = Some(AudioCodec::Flac { header });
                description.push_str(" + FLAC");
            }
            SampleEntry::Mp4a(mp4a) if audio_track.is_none() => {
                audio_track = Some(*track_id);
                let object_type = mp4a.esds_box.es.dec_config_descr.object_type_indication;
                if object_type == 0x6b || object_type == 0x69 {
                    audio_codec = Some(AudioCodec::Mp3);
                    description.push_str(" + MP3");
                } else if object_type == 0x40 {
                    // MPEG-4 Audio (AAC). The decoder-specific info in
                    // the esds descriptor is the AudioSpecificConfig.
                    match &mp4a.esds_box.es.dec_config_descr.dec_specific_info {
                        Some(info) if info.payload.len() >= 2 => {
                            audio_codec = Some(AudioCodec::Aac {
                                extra_data: info.payload.clone(),
                            });
                            description.push_str(" + AAC");
                        }
                        _ => {
                            audio_codec = Some(AudioCodec::Unsupported(String::from(
                                "MP4 AAC track has no AudioSpecificConfig",
                            )));
                            description.push_str(" + unsupported AAC audio");
                        }
                    }
                } else {
                    audio_codec = Some(AudioCodec::Unsupported(format!(
                        "MP4 audio object type 0x{object_type:02x} is not supported"
                    )));
                    description.push_str(" + unsupported audio");
                }
            }
            SampleEntry::Unknown(unknown)
                if video_track.is_none() && unknown.box_type.as_bytes() == b"mp4v" =>
            {
                video_track = Some(*track_id);
                video_codec = Some(VideoCodec::Mpeg4 {
                    config: esds_decoder_specific_info(&unknown.payload).unwrap_or_default(),
                });
                description.push_str(" MPEG-4");
            }
            SampleEntry::Unknown(unknown)
                if audio_track.is_none() && unknown.box_type.as_bytes() == b"ac-3" =>
            {
                audio_track = Some(*track_id);
                audio_codec = Some(AudioCodec::Ac3);
                description.push_str(" + AC-3");
            }
            SampleEntry::Unknown(unknown)
                if audio_track.is_none()
                    && matches!(
                        unknown.box_type.as_bytes(),
                        b"dtsc" | b"dtse" | b"dtsh" | b"dtsl" | b"dts-" | b"dts+"
                    ) =>
            {
                audio_track = Some(*track_id);
                audio_codec = Some(AudioCodec::Dts);
                description.push_str(" + DTS");
            }
            SampleEntry::Unknown(unknown)
                if audio_track.is_none() && unknown.box_type.as_bytes() == b"samr" =>
            {
                audio_track = Some(*track_id);
                audio_codec = Some(AudioCodec::AmrNb);
                description.push_str(" + AMR-NB");
            }
            SampleEntry::Unknown(unknown)
                if audio_track.is_none() && unknown.box_type.as_bytes() == b"sawb" =>
            {
                audio_track = Some(*track_id);
                audio_codec = Some(AudioCodec::AmrWb);
                description.push_str(" + AMR-WB");
            }
            SampleEntry::Unknown(unknown)
                if audio_track.is_none() && unknown.box_type.as_bytes() == b"ec-3" =>
            {
                audio_track = Some(*track_id);
                audio_codec = Some(AudioCodec::Unsupported(String::from(
                    "E-AC-3 audio is not supported, only base AC-3",
                )));
                description.push_str(" + unsupported E-AC-3 audio");
            }
            SampleEntry::Unknown(unknown)
                if audio_track.is_none() && unknown.box_type.as_bytes() == b"alac" =>
            {
                audio_track = Some(*track_id);
                match alac_magic_cookie(&unknown.payload) {
                    Some(cookie) => {
                        audio_codec = Some(AudioCodec::Alac { extra_data: cookie });
                        description.push_str(" + ALAC");
                    }
                    None => {
                        audio_codec = Some(AudioCodec::Unsupported(String::from(
                            "MP4 ALAC track has no magic cookie",
                        )));
                        description.push_str(" + unsupported ALAC audio");
                    }
                }
            }
            _ => {}
        }
    }

    let (Some(video_track), Some(video_codec)) = (video_track, video_codec) else {
        return Err(String::from(
            "MP4 has no supported video track (H.264 avc1, VP9 vp09, VP8 vp08, AV1 av01 or MPEG-4 mp4v)",
        ));
    };

    let packets = raw_packets
        .into_iter()
        .filter_map(|packet| {
            let kind = if packet.track_id == video_track {
                PacketKind::Video
            } else if Some(packet.track_id) == audio_track {
                PacketKind::Audio
            } else {
                return None;
            };
            Some(Packet {
                kind,
                pts_us: packet.pts_us,
                duration_us: packet.duration_us,
                data: packet.data,
            })
        })
        .collect();

    let mut media = Media {
        video_codec,
        audio_codec,
        packets,
        duration_us: 0,
        description,
    };
    media.finish();
    Ok(media)
}

fn reconstruct_avcc(avcc: &shiguredo_mp4::boxes::AvccBox) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1);
    out.push(avcc.avc_profile_indication);
    out.push(avcc.profile_compatibility);
    out.push(avcc.avc_level_indication);
    out.push(0xfc | avcc.length_size_minus_one.get());
    out.push(0xe0 | (avcc.sps_list.len() as u8 & 0x1f));
    for sps in &avcc.sps_list {
        out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        out.extend_from_slice(sps);
    }
    out.push(avcc.pps_list.len() as u8);
    for pps in &avcc.pps_list {
        out.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        out.extend_from_slice(pps);
    }
    out
}

fn demux_mkv(data: &[u8]) -> Result<Media, String> {
    let limits = Limits::for_file_pipeline(broadcast_core::Profile::Device);
    let mut reader = Reader::new(
        Source::Seekable {
            len: data.len() as u64,
        },
        Mode::Permissive,
        limits,
    );

    #[derive(Clone)]
    struct Track {
        number: u64,
        codec_id: String,
        codec_private: Vec<u8>,
        default_duration_ns: Option<u64>,
        channels: Option<u64>,
        sampling_frequency: Option<f64>,
    }
    #[derive(Clone)]
    struct RawPacket {
        track: u64,
        pts_us: i64,
        duration_us: u64,
        data: Vec<u8>,
    }

    let mut tracks: Vec<Track> = Vec::new();
    let mut raw_packets = Vec::new();

    loop {
        match reader
            .step()
            .map_err(|error| format!("MKV demux failed: {error}"))?
        {
            Step::Need(range) => {
                let start = range.offset() as usize;
                let end = start.saturating_add(range.len() as usize).min(data.len());
                let bytes = if start < data.len() {
                    &data[start..end]
                } else {
                    &[]
                };
                reader
                    .supply(range.offset(), bytes)
                    .map_err(|error| format!("MKV reader supply failed: {error}"))?;
            }
            Step::Tracks { tracks: found, .. } => {
                tracks = found
                    .iter()
                    .map(|track| Track {
                        number: track.track_number(),
                        codec_id: String::from(track.codec_id()),
                        codec_private: track.codec_private().to_vec(),
                        default_duration_ns: track.default_duration_ns(),
                        channels: track.channels(),
                        sampling_frequency: track.sampling_frequency(),
                    })
                    .collect();
            }
            Step::Block(block) => {
                let start = block.frame.offset() as usize;
                let end = start.saturating_add(block.frame.len() as usize);
                let Some(frame) = data.get(start..end) else {
                    return Err(String::from("MKV frame lies outside the file"));
                };
                let default_duration_us = tracks
                    .iter()
                    .find(|track| track.number == block.track)
                    .and_then(|track| track.default_duration_ns)
                    .map(|ns| ns / 1_000)
                    .unwrap_or(0);
                raw_packets.push(RawPacket {
                    track: block.track,
                    pts_us: block.timestamp_ns.clamp(i64::MIN as i128, i64::MAX as i128) as i64 / 1_000,
                    duration_us: block
                        .duration
                        .map(|duration| duration.saturating_mul(1_000))
                        .unwrap_or(default_duration_us),
                    data: frame.to_vec(),
                });
            }
            Step::Done => break,
            _ => {}
        }
    }

    let video = tracks
        .iter()
        .find(|track| {
            track.codec_id == "V_MPEG4/ISO/AVC"
                || track.codec_id == "V_VP9"
                || track.codec_id == "V_VP8"
                || track.codec_id == "V_AV1"
                || track.codec_id == "V_MPEG2"
                || track.codec_id == "V_MPEG1"
                || track.codec_id.starts_with("V_MPEG4/ISO/")
        })
        .ok_or_else(|| {
            String::from(
                "MKV has no supported video track (H.264, VP9, VP8, AV1, MPEG-2 or MPEG-4 Part 2)",
            )
        })?;
    let video_track = video.number;
    let (video_codec, video_name) = if video.codec_id == "V_VP9" {
        (VideoCodec::Vp9, "VP9")
    } else if video.codec_id == "V_VP8" {
        (VideoCodec::Vp8, "VP8")
    } else if video.codec_id == "V_AV1" {
        // CodecPrivate is an AV1CodecConfigurationRecord: a 4-byte
        // header followed by the configuration OBUs.
        let private = &video.codec_private;
        let config_obus = if private.len() > 4 && private[0] & 0x80 != 0 {
            private[4..].to_vec()
        } else {
            private.clone()
        };
        (VideoCodec::Av1 { config_obus }, "AV1")
    } else if video.codec_id == "V_MPEG2" || video.codec_id == "V_MPEG1" {
        (
            VideoCodec::Mpeg2 {
                config: video.codec_private.clone(),
            },
            "MPEG-2",
        )
    } else if video.codec_id.starts_with("V_MPEG4/ISO/") && video.codec_id != "V_MPEG4/ISO/AVC" {
        (
            VideoCodec::Mpeg4 {
                config: video.codec_private.clone(),
            },
            "MPEG-4",
        )
    } else {
        let avcc = video.codec_private.clone();
        if avcc.is_empty() {
            return Err(String::from("MKV H.264 track has no avcC CodecPrivate"));
        }
        (VideoCodec::H264 { avcc }, "H.264")
    };

    let mut audio_track = None;
    let mut audio_codec = None;
    let mut description = format!("MKV: {video_name}");
    for track in &tracks {
        if track.number == video_track || audio_track.is_some() {
            continue;
        }
        let codec = match track.codec_id.as_str() {
            "A_MPEG/L3" => Some(AudioCodec::Mp3),
            // A_AAC, A_AAC/MPEG2/LC, A_AAC/MPEG4/LC/SBR and friends.
            // CodecPrivate holds the AudioSpecificConfig.
            codec if codec == "A_AAC" || codec.starts_with("A_AAC/") => {
                if track.codec_private.len() >= 2 {
                    Some(AudioCodec::Aac {
                        extra_data: track.codec_private.clone(),
                    })
                } else {
                    Some(AudioCodec::Unsupported(String::from(
                        "MKV AAC track has no AudioSpecificConfig",
                    )))
                }
            }
            "A_AC3" => Some(AudioCodec::Ac3),
            "A_DTS" => Some(AudioCodec::Dts),
            "A_TRUEHD" => Some(AudioCodec::TrueHd),
            "A_MS/ACM" => wma_from_waveformatex(&track.codec_private),
            "A_EAC3" => Some(AudioCodec::Unsupported(String::from(
                "E-AC-3 audio is not supported, only base AC-3",
            ))),
            "A_VORBIS" => match vorbis_extra_data(&track.codec_private) {
                Some(extra_data) => Some(AudioCodec::Vorbis { extra_data }),
                None => Some(AudioCodec::Unsupported(String::from(
                    "MKV Vorbis track has malformed CodecPrivate headers",
                ))),
            },
            "A_ALAC" => {
                // Matroska stores the ALAC magic cookie directly in
                // CodecPrivate; some muxers wrap it in an alac box.
                let cookie = if track.codec_private.len() == 24 || track.codec_private.len() == 48
                {
                    Some(track.codec_private.clone())
                } else {
                    alac_magic_cookie(&track.codec_private)
                };
                match cookie {
                    Some(extra_data) => Some(AudioCodec::Alac { extra_data }),
                    None => Some(AudioCodec::Unsupported(String::from(
                        "MKV ALAC track has no magic cookie",
                    ))),
                }
            }
            "A_OPUS" => {
                let private = &track.codec_private;
                if private.len() >= 19 && &private[..8] == b"OpusHead" {
                    Some(AudioCodec::Opus {
                        channels: private[9],
                        pre_skip: u16::from_le_bytes([private[10], private[11]]),
                        input_sample_rate: u32::from_le_bytes([
                            private[12], private[13], private[14], private[15],
                        ]),
                        output_gain: i16::from_le_bytes([private[16], private[17]]),
                    })
                } else {
                    Some(AudioCodec::Opus {
                        channels: track.channels.unwrap_or(2) as u8,
                        pre_skip: 312,
                        input_sample_rate: track.sampling_frequency.unwrap_or(48_000.0) as u32,
                        output_gain: 0,
                    })
                }
            }
            "A_FLAC" => Some(AudioCodec::Flac {
                header: track.codec_private.clone(),
            }),
            "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
                // Matroska stores PCM bit depth in the Audio element. The
                // broadcast-matroska TrackInfo currently exposes rate and
                // channels but not bit depth, so assume the common 16-bit
                // layout unless CodecPrivate says otherwise.
                Some(AudioCodec::Pcm {
                    sample_rate: track.sampling_frequency.unwrap_or(48_000.0) as u32,
                    channels: track.channels.unwrap_or(2) as u8,
                    bits_per_sample: 16,
                    big_endian: track.codec_id == "A_PCM/INT/BIG",
                    floating_point: track.codec_id == "A_PCM/FLOAT/IEEE",
                })
            }
            codec if codec.starts_with("A_") => Some(AudioCodec::Unsupported(format!(
                "MKV audio codec {codec} is not supported"
            ))),
            _ => None,
        };
        if let Some(codec) = codec {
            audio_track = Some(track.number);
            description.push_str(" + ");
            description.push_str(&track.codec_id);
            audio_codec = Some(codec);
        }
    }

    let packets = raw_packets
        .into_iter()
        .filter_map(|packet| {
            let kind = if packet.track == video_track {
                PacketKind::Video
            } else if Some(packet.track) == audio_track {
                PacketKind::Audio
            } else {
                return None;
            };
            Some(Packet {
                kind,
                pts_us: packet.pts_us,
                duration_us: packet.duration_us,
                data: packet.data,
            })
        })
        .collect();

    let mut media = Media {
        video_codec,
        audio_codec,
        packets,
        duration_us: 0,
        description,
    };
    media.finish();
    Ok(media)
}

/// Parse a WAVEFORMATEX block (Matroska `A_MS/ACM` CodecPrivate)
/// into a WMA codec, when the format tag is WMA v1/v2.
fn wma_from_waveformatex(private: &[u8]) -> Option<AudioCodec> {
    if private.len() < 18 {
        return Some(AudioCodec::Unsupported(String::from(
            "MKV A_MS/ACM track has no WAVEFORMATEX CodecPrivate",
        )));
    }
    let tag = u16::from_le_bytes([private[0], private[1]]);
    let version = match tag {
        0x0160 => 1,
        0x0161 => 2,
        _ => {
            return Some(AudioCodec::Unsupported(format!(
                "MKV A_MS/ACM format tag 0x{tag:04x} is not supported"
            )))
        }
    };
    let channels = u16::from_le_bytes([private[2], private[3]]) as u8;
    let sample_rate = u32::from_le_bytes([private[4], private[5], private[6], private[7]]);
    let avg_bytes = u32::from_le_bytes([private[8], private[9], private[10], private[11]]);
    let extra_size = usize::from(u16::from_le_bytes([private[16], private[17]]));
    let extra_data = private[18..18 + extra_size.min(private.len() - 18)].to_vec();
    Some(AudioCodec::Wma {
        version,
        sample_rate,
        channels,
        bit_rate: avg_bytes.saturating_mul(8),
        extra_data,
    })
}

/// Extract the ALAC magic cookie from an MP4 `alac` sample entry payload.
/// The payload is the audio sample entry fields followed by a nested
/// `alac` box whose content is a version/flags word and the 24-byte
/// cookie, optionally followed by a 24-byte channel layout (`chan`) box
/// making a 48-byte cookie.
fn alac_magic_cookie(payload: &[u8]) -> Option<Vec<u8>> {
    let mut offset = 0usize;
    while offset + 8 <= payload.len() {
        if &payload[offset + 4..offset + 8] == b"alac" {
            let size = u32::from_be_bytes([
                payload[offset],
                payload[offset + 1],
                payload[offset + 2],
                payload[offset + 3],
            ]) as usize;
            // Box header (8) plus version/flags (4) precede the cookie.
            let start = offset + 12;
            let end = offset.saturating_add(size).min(payload.len());
            if end > start && (end - start == 24 || end - start == 48) {
                return Some(payload[start..end].to_vec());
            }
        }
        offset += 1;
    }
    None
}

/// Matroska stores the three Vorbis headers in CodecPrivate using Xiph
/// lacing: a header-count byte, lace sizes for all but the last header,
/// then the identification, comment and setup headers concatenated.
/// The decoder wants only the identification and setup headers.
fn vorbis_extra_data(private: &[u8]) -> Option<Vec<u8>> {
    let count = usize::from(*private.first()?) + 1;
    if count != 3 {
        return None;
    }
    let mut offset = 1usize;
    let mut sizes = Vec::new();
    for _ in 0..count - 1 {
        let mut size = 0usize;
        loop {
            let byte = *private.get(offset)?;
            offset += 1;
            size += usize::from(byte);
            if byte < 255 {
                break;
            }
        }
        sizes.push(size);
    }
    let ident_end = offset.checked_add(sizes[0])?;
    let comment_end = ident_end.checked_add(sizes[1])?;
    if comment_end > private.len() {
        return None;
    }
    let mut extra = private[offset..ident_end].to_vec();
    extra.extend_from_slice(&private[comment_end..]);
    Some(extra)
}

/// Find the DecoderSpecificInfo (descriptor tag 0x05) inside an MP4
/// sample entry payload holding an `esds` box, e.g. the MPEG-4 VOL
/// header of an `mp4v` entry.
fn esds_decoder_specific_info(payload: &[u8]) -> Option<Vec<u8>> {
    let esds = payload.windows(4).position(|window| window == b"esds")?;
    let mut offset = esds + 4 + 4; // box type plus version/flags
    // Walk descriptors: tag, then a 1-4 byte 0x80-continued length.
    while offset + 2 <= payload.len() {
        let tag = payload[offset];
        offset += 1;
        let mut length = 0usize;
        loop {
            let byte = *payload.get(offset)?;
            offset += 1;
            length = (length << 7) | usize::from(byte & 0x7f);
            if byte & 0x80 == 0 {
                break;
            }
        }
        if tag == 0x05 {
            return payload.get(offset..offset + length).map(|info| info.to_vec());
        }
        if tag == 0x03 {
            offset += 3; // ES_ID plus flags
        } else if tag == 0x04 {
            offset += 13; // decoder config descriptor fixed fields
        } else {
            offset += length;
        }
    }
    None
}

/// AVI (RIFF) demuxer: one video stream (MPEG-4 Part 2 FourCCs or
/// MPEG-1/2) and one audio stream (MP3, AC-3, AAC or PCM) from the
/// `movi` list. OpenDML `AVIX` segments are read as further RIFF
/// chunks after the first.
fn demux_avi(data: &[u8]) -> Result<Media, String> {
    fn u32le(data: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ])
    }
    fn u16le(data: &[u8], offset: usize) -> u16 {
        u16::from_le_bytes([data[offset], data[offset + 1]])
    }

    #[derive(Default)]
    struct Stream {
        kind: [u8; 4],
        handler: [u8; 4],
        scale: u32,
        rate: u32,
        strf: Vec<u8>,
    }

    let mut streams: Vec<Stream> = Vec::new();
    let mut packets: Vec<Packet> = Vec::new();
    let mut video_stream = None;
    let mut audio_stream = None;
    let mut video_codec = None;
    let mut audio_codec = None;
    let mut description = String::from("AVI:");
    // Frame counters per stream for PTS synthesis.
    let mut counters: Vec<u64> = Vec::new();

    // Walk RIFF chunks, descending into LISTs. Iterative with an
    // explicit stack of (offset, end) ranges.
    let mut stack: Vec<(usize, usize)> = alloc::vec![(0, data.len())];
    while let Some((mut offset, mut end)) = stack.pop() {
        while offset + 8 <= end.min(data.len()) {
            let id = &data[offset..offset + 4];
            let size = u32le(data, offset + 4) as usize;
            let body = offset + 8;
            let chunk_end = body.saturating_add(size).min(data.len());
            match id {
                b"RIFF" | b"LIST" if body + 4 <= chunk_end => {
                    let list_type = &data[body..body + 4];
                    if list_type == b"strl" {
                        streams.push(Stream::default());
                        counters.push(0);
                    }
                    stack.push((offset + 8 + size + (size & 1), end));
                    end = chunk_end;
                    offset = body + 4;
                    continue;
                }
                b"strh" if body + 32 <= chunk_end => {
                    if let Some(stream) = streams.last_mut() {
                        stream.kind.copy_from_slice(&data[body..body + 4]);
                        stream.handler.copy_from_slice(&data[body + 4..body + 8]);
                        stream.scale = u32le(data, body + 20);
                        stream.rate = u32le(data, body + 24);
                    }
                }
                b"strf" => {
                    if let Some(stream) = streams.last_mut() {
                        stream.strf = data[body..chunk_end].to_vec();
                    }
                }
                _ => {
                    // Media chunk: two stream digits plus a type tag,
                    // e.g. 00dc (compressed video), 01wb (audio).
                    let is_media = id[0].is_ascii_digit()
                        && id[1].is_ascii_digit()
                        && matches!(&id[2..4], b"dc" | b"db" | b"wb");
                    if is_media {
                        let index = usize::from(id[0] - b'0') * 10 + usize::from(id[1] - b'0');
                        if let Some(stream) = streams.get(index) {
                            let count = counters[index];
                            counters[index] += 1;
                            let (kind, pts_us, duration_us) = if stream.kind == *b"vids" {
                                let fps_num = u64::from(stream.rate.max(1));
                                let fps_den = u64::from(stream.scale.max(1));
                                let frame_us = fps_den * 1_000_000 / fps_num;
                                (
                                    PacketKind::Video,
                                    (count * frame_us) as i64,
                                    frame_us,
                                )
                            } else {
                                // Audio PTS from the stream header
                                // scale/rate units (samples or blocks
                                // per second, muxer-dependent but the
                                // ratio is the chunk duration).
                                let chunk_us = u64::from(stream.scale.max(1)) * 1_000_000
                                    / u64::from(stream.rate.max(1));
                                (
                                    PacketKind::Audio,
                                    (count * chunk_us) as i64,
                                    chunk_us,
                                )
                            };
                            packets.push(Packet {
                                kind,
                                pts_us,
                                duration_us,
                                data: data[body..chunk_end].to_vec(),
                            });
                        }
                    }
                }
            }
            offset += 8 + size + (size & 1);
        }
    }

    for (index, stream) in streams.iter().enumerate() {
        if stream.kind == *b"vids" && video_stream.is_none() {
            let fourcc = if stream.strf.len() >= 20 {
                &stream.strf[16..20]
            } else {
                &stream.handler[..]
            };
            let upper = [
                fourcc[0].to_ascii_uppercase(),
                fourcc[1].to_ascii_uppercase(),
                fourcc[2].to_ascii_uppercase(),
                fourcc[3].to_ascii_uppercase(),
            ];
            // Codec-private data follows the 40-byte BITMAPINFOHEADER.
            let config = if stream.strf.len() > 40 {
                stream.strf[40..].to_vec()
            } else {
                Vec::new()
            };
            match &upper {
                b"XVID" | b"DIVX" | b"DX50" | b"FMP4" | b"MP4V" | b"M4S2" | b"DIV4"
                | b"DIV5" | b"DIV6" => {
                    video_stream = Some(index);
                    video_codec = Some(VideoCodec::Mpeg4 { config });
                    description.push_str(" MPEG-4");
                }
                b"MPG2" | b"MPG1" | b"MPEG" | b"MP2V" | b"HDV2" => {
                    video_stream = Some(index);
                    video_codec = Some(VideoCodec::Mpeg2 { config });
                    description.push_str(" MPEG-2");
                }
                _ => {}
            }
        } else if stream.kind == *b"auds" && audio_stream.is_none() && stream.strf.len() >= 18 {
            let format_tag = u16le(&stream.strf, 0);
            let channels = u16le(&stream.strf, 2) as u8;
            let sample_rate = u32le(&stream.strf, 4);
            let bits = u16le(&stream.strf, 14) as u8;
            let extra = if stream.strf.len() > 18 {
                let extra_size = usize::from(u16le(&stream.strf, 16));
                stream.strf[18..18 + extra_size.min(stream.strf.len() - 18)].to_vec()
            } else {
                Vec::new()
            };
            let (codec, name) = match format_tag {
                0x0055 | 0x0050 => (AudioCodec::Mp3, "MP3"),
                0x2000 => (AudioCodec::Ac3, "AC-3"),
                0x2001 => (AudioCodec::Dts, "DTS"),
                0x7361 => (AudioCodec::AmrNb, "AMR-NB"),
                0x7362 => (AudioCodec::AmrWb, "AMR-WB"),
                0x0160 | 0x0161 => (
                    AudioCodec::Wma {
                        version: if format_tag == 0x0160 { 1 } else { 2 },
                        sample_rate,
                        channels,
                        bit_rate: u32le(&stream.strf, 8).saturating_mul(8),
                        extra_data: extra,
                    },
                    "WMA",
                ),
                0x00ff | 0x706d if extra.len() >= 2 => {
                    (AudioCodec::Aac { extra_data: extra }, "AAC")
                }
                0x0001 => (
                    AudioCodec::Pcm {
                        sample_rate,
                        channels,
                        bits_per_sample: bits,
                        big_endian: false,
                        floating_point: false,
                    },
                    "PCM",
                ),
                _ => (
                    AudioCodec::Unsupported(format!(
                        "AVI audio format tag 0x{format_tag:04x} is not supported"
                    )),
                    "unsupported audio",
                ),
            };
            audio_stream = Some(index);
            audio_codec = Some(codec);
            description.push_str(" + ");
            description.push_str(name);
        }
    }

    let (Some(_), Some(video_codec)) = (video_stream, video_codec) else {
        return Err(String::from(
            "AVI has no supported video stream (MPEG-4 Part 2 or MPEG-2 FourCC)",
        ));
    };
    if audio_stream.is_none() {
        packets.retain(|packet| packet.kind == PacketKind::Video);
    }

    let mut media = Media {
        video_codec,
        audio_codec,
        packets,
        duration_us: 0,
        description,
    };
    media.finish();
    Ok(media)
}
