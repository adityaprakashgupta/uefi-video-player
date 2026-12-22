use alloc::{format, string::String, vec::Vec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    Video,
    Audio,
}

/// One indexed packet. Only this metadata stays in RAM for the
/// whole file (32 bytes per packet); the packet bytes stay on disk
/// and are read on demand into a reused buffer, so a multi-hour
/// movie costs the same playback memory as a short clip.
#[derive(Clone, Copy, Debug)]
pub struct Packet {
    pub kind: PacketKind,
    pub keyframe: bool,
    pub pts_us: i64,
    pub duration_us: u32,
    /// Absolute byte offset of the packet payload in the file.
    pub offset: u64,
    pub len: u32,
}

/// Random-access byte source for the media file: a UEFI
/// `RegularFile` during playback, a slice in host checks. Reads
/// are by absolute offset, so video and audio packet loads can
/// interleave on one handle without position bookkeeping.
pub trait PacketSource {
    fn len(&self) -> u64;
    /// Read up to `buf.len()` bytes at `offset`; returns the count.
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, String>;
    /// Read exactly `buf.len()` bytes at `offset`, or fail.
    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        let mut done = 0usize;
        while done < buf.len() {
            let read = self.read_at(offset + done as u64, &mut buf[done..])?;
            if read == 0 {
                return Err(format!("unexpected end of file at {}", offset + done as u64));
            }
            done += read;
        }
        Ok(())
    }
    /// Read `len` bytes at `offset` into a reused buffer. The
    /// buffer only ever grows to the largest single packet (or
    /// container header) requested, never to the file size.
    /// `read_at` implementations must only write to the buffer,
    /// never read it: the spare capacity handed over is
    /// uninitialised, and zeroing it first would cost a full
    /// extra pass over every packet payload during indexing and
    /// playback.
    fn read_range_into(&mut self, offset: u64, len: usize, buf: &mut Vec<u8>) -> Result<(), String> {
        buf.clear();
        buf.reserve(len);
        // SAFETY: reserve guarantees at least `len` spare slots.
        // read_exact_at either fills every byte (Ok) or returns
        // Err, in which case the length stays 0 and no
        // uninitialised byte is ever exposed.
        let spare = &mut buf.spare_capacity_mut()[..len];
        let slice = unsafe { &mut *(spare as *mut [core::mem::MaybeUninit<u8>] as *mut [u8]) };
        self.read_exact_at(offset, slice)?;
        // SAFETY: every byte in the first `len` slots was written
        // by the successful read above.
        unsafe { buf.set_len(len) };
        Ok(())
    }
    /// Load one indexed packet's bytes into a reused buffer.
    fn load_packet(&mut self, packet: &Packet, buf: &mut Vec<u8>) -> Result<(), String> {
        self.read_range_into(packet.offset, packet.len as usize, buf)
    }
}

/// In-memory source for host checks and tests.
pub struct SliceSource<'a> {
    pub data: &'a [u8],
}

impl PacketSource for SliceSource<'_> {
    fn len(&self) -> u64 { self.data.len() as u64 }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        if start >= self.data.len() { return Ok(0); }
        let count = buf.len().min(self.data.len() - start);
        buf[..count].copy_from_slice(&self.data[start..start + count]);
        Ok(count)
    }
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
    /// Underlying source reads / bytes the container index cost,
    /// for the playback log. Zero when the demuxer does not count
    /// (MP4/AVI); MKV counts its header-window cache misses.
    pub index_reads: u64,
    pub index_read_bytes: u64,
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
                    + u64::from(packet.duration_us)
            })
            .max()
            .unwrap_or(0);
    }
}

impl Media {
    /// Video packets in decode order (references into the index).
    pub fn video_packet_count(&self) -> usize {
        self.packets.iter().filter(|p| p.kind == PacketKind::Video).count()
    }
    pub fn audio_packet_count(&self) -> usize {
        self.packets.iter().filter(|p| p.kind == PacketKind::Audio).count()
    }
}
