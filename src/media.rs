use alloc::{string::String, vec::Vec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    Video,
    Audio,
}

#[derive(Clone, Debug)]
pub struct Packet {
    pub kind: PacketKind,
    pub pts_us: i64,
    pub duration_us: u64,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub enum AudioCodec {
    Mp3,
    Aac {
        /// AudioSpecificConfig from the MP4 `esds` descriptor or the
        /// Matroska CodecPrivate element.
        extra_data: Vec<u8>,
    },
    Vorbis {
        /// Identification and setup headers concatenated, as the
        /// Symphonia Vorbis decoder expects them in extra data.
        extra_data: Vec<u8>,
    },
    Alac {
        /// ALAC magic cookie (24 or 48 bytes).
        extra_data: Vec<u8>,
    },
    /// Dolby Digital (base AC-3). Packets are whole syncframes and
    /// carry all stream parameters, so no extra data is needed.
    Ac3,
    /// DTS Core. Packets are whole frames and carry all stream
    /// parameters, so no extra data is needed. DTS-HD extensions
    /// are not decoded.
    Dts,
    /// AMR-NB speech, 8 kHz mono. Packets carry RFC 4867 storage
    /// frames (header octet plus frame data).
    AmrNb,
    /// AMR-WB speech, 16 kHz mono, same packet form as AMR-NB.
    AmrWb,
    /// Windows Media Audio v1/v2. Configuration comes from the
    /// WAVEFORMATEX fields and extradata in the container.
    /// Dolby TrueHD (MLP) channel presentations.
    TrueHd,
    Wma {
        version: u8,
        sample_rate: u32,
        channels: u8,
        bit_rate: u32,
        extra_data: Vec<u8>,
    },
    Opus {
        channels: u8,
        pre_skip: u16,
        input_sample_rate: u32,
        output_gain: i16,
    },
    Flac {
        /// Native FLAC stream header: `fLaC` plus metadata blocks.
        header: Vec<u8>,
    },
    Pcm {
        sample_rate: u32,
        channels: u8,
        bits_per_sample: u8,
        big_endian: bool,
        floating_point: bool,
    },
    Unsupported(String),
}

#[derive(Clone, Debug)]
pub enum VideoCodec {
    H264 {
        /// AVCDecoderConfigurationRecord (`avcC`) payload.
        avcc: Vec<u8>,
    },
    /// VP9. The bitstream carries its own configuration in keyframe
    /// headers, so no codec-private data is needed.
    Vp9,
    /// VP8. Like VP9, the bitstream carries its own configuration
    /// in keyframe headers, so no codec-private data is needed.
    Vp8,
    /// AV1. `config_obus` holds the sequence header OBU(s) from the
    /// MP4 `av1C` box or Matroska CodecPrivate, fed on init and on
    /// every seek reset because keyframe packets may not repeat it.
    Av1 { config_obus: Vec<u8> },
    /// MPEG-1/MPEG-2 video. `config` holds the sequence header
    /// start-code units from the container, fed on init and seek.
    Mpeg2 { config: Vec<u8> },
    /// MPEG-4 Part 2 (SP/ASP, Xvid/DivX). `config` holds the
    /// visual-object-sequence / VOL header start-code units.
    Mpeg4 { config: Vec<u8> },
}

#[derive(Clone, Debug)]
pub struct Media {
    pub video_codec: VideoCodec,
    pub audio_codec: Option<AudioCodec>,
    pub packets: Vec<Packet>,
    pub duration_us: u64,
    pub description: String,
}

impl Media {
    pub fn finish(&mut self) {
        // Keep container/decode order. Sorting video packets by PTS would
        // break H.264 B-frame decoding; the video decoder reorders decoded
        // frames for display using the PTS metadata attached to each packet.
        self.duration_us = self
            .packets
            .iter()
            .map(|packet| {
                packet
                    .pts_us
                    .max(0) as u64
                    + packet.duration_us
            })
            .max()
            .unwrap_or(0);
    }
}
