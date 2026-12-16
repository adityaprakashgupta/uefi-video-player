use alloc::{format, string::String, vec::Vec};

use broadcast_matroska::Limits;
use broadcast_matroska::reader::{Mode, Reader, Source, Step};
use shiguredo_mp4::boxes::SampleEntry;
use shiguredo_mp4::demux::{Input, Mp4FileDemuxer};

use crate::media::{AudioCodec, Media, Packet, PacketKind, VideoCodec};

pub fn demux(data: &[u8], filename: &str) -> Result<Media, String> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".mkv") || lower.ends_with(".webm") || data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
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
                if audio_track.is_none() && unknown.box_type.as_bytes() == b"ac-3" =>
            {
                audio_track = Some(*track_id);
                audio_codec = Some(AudioCodec::Ac3);
                description.push_str(" + AC-3");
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
            "MP4 has no supported video track (H.264 avc1, VP9 vp09, VP8 vp08 or AV1 av01)",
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
        })
        .ok_or_else(|| {
            String::from(
                "MKV has no supported video track (H.264 V_MPEG4/ISO/AVC, V_VP9, V_VP8 or V_AV1)",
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
