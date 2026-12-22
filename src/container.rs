use alloc::{format, string::String, vec::Vec};

use broadcast_matroska::Limits;
use broadcast_matroska::reader::{Mode, Reader, Source, Step};
use shiguredo_mp4::boxes::SampleEntry;
use shiguredo_mp4::demux::{Input, Mp4FileDemuxer};

use crate::media::{AudioCodec, Media, Packet, PacketKind, PacketSource, VideoCodec};

/// Index a media file without loading it: walk the container
/// structure through random-access reads and return codec info
/// plus one metadata entry per packet (offset/length/PTS/keyframe).
/// Packet payloads stay on disk and are read on demand during
/// playback, so file size no longer bounds memory.
pub fn demux(source: &mut dyn PacketSource, filename: &str) -> Result<Media, String> {
    let (mut media, indexer) = demux_lazy(source, filename)?;
    if let Some(mut indexer) = indexer {
        indexer.extend_all(&mut media, source)?;
    }
    Ok(media)
}

/// Like [`demux`], but a Matroska file is only indexed far enough
/// to start playback (tracks, the Cues the SeekHead points at, and
/// the first seconds of packets). The returned [`MkvIndexer`]
/// keeps walking the file in small budgets while playback runs,
/// and jumps straight to a far seek target through the Cues, the
/// way VLC starts a multi-hour movie instantly instead of
/// scanning every Block header first (466k packets and ~300k
/// small reads on the 163-minute test movie, ~10 s before the
/// first frame). MP4 (moov sample tables) and AVI return no
/// indexer and are indexed in full, as before.
pub fn demux_lazy(
    source: &mut dyn PacketSource,
    filename: &str,
) -> Result<(Media, Option<MkvIndexer>), String> {
    let lower = filename.to_ascii_lowercase();
    let mut magic = [0u8; 12];
    let read = source.read_at(0, &mut magic)?;
    let magic = &magic[..read];
    if lower.ends_with(".avi") || magic.starts_with(b"RIFF") {
        Ok((demux_avi(source)?, None))
    } else if lower.ends_with(".mkv") || lower.ends_with(".webm") || magic.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        let (media, indexer) = MkvIndexer::open(source)?;
        Ok((media, Some(indexer)))
    } else {
        Ok((demux_mp4(source)?, None))
    }
}

fn demux_mp4(source: &mut dyn PacketSource) -> Result<Media, String> {
    // The demuxer only ever asks for the ftyp and moov boxes; the
    // moov sample tables are the packet index, so feeding exactly
    // the requested ranges keeps mdat payloads on disk. A moov for
    // a multi-hour file is tens of megabytes at most; cap it so a
    // corrupt box size cannot request the whole movie.
    const MAX_MOOV_BYTES: u64 = 256 * 1024 * 1024;
    let mut demuxer = Mp4FileDemuxer::new();
    let mut buffer: Vec<u8> = Vec::new();
    while let Some(required) = demuxer.required_input() {
        if required.position >= source.len() {
            break;
        }
        let available = source.len() - required.position;
        let size = required.size.map(|size| size as u64).unwrap_or(available);
        if size > MAX_MOOV_BYTES {
            return Err(format!("MP4 metadata box is {size} bytes, refusing to load it"));
        }
        let size = size.min(available) as usize;
        source.read_range_into(required.position, size, &mut buffer)?;
        demuxer.handle_input(Input {
            position: required.position,
            data: &buffer,
        });
    }
    drop(buffer);

    #[derive(Clone)]
    struct RawPacket {
        track_id: u32,
        pts_us: i64,
        duration_us: u64,
        offset: u64,
        len: u32,
        keyframe: bool,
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
        if sample.data_offset.saturating_add(sample.data_size as u64) > source.len() {
            return Err(String::from("MP4 sample lies outside the file"));
        }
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
            offset: sample.data_offset,
            len: u32::try_from(sample.data_size)
                .map_err(|_| String::from("MP4 sample is larger than 4 GiB"))?,
            keyframe: sample.keyframe,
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
                keyframe: packet.keyframe,
                pts_us: packet.pts_us,
                duration_us: packet.duration_us.min(u64::from(u32::MAX)) as u32,
                offset: packet.offset,
                len: packet.len,
            })
        })
        .collect();

    let mut media = Media {
        video_codec,
        audio_codec,
        packets,
        duration_us: 0,
        description,
        index_reads: 0,
        index_read_bytes: 0,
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

/// Header-window cache over the packet source for MKV indexing.
///
/// The Matroska reader asks for two ranges per Block: the element
/// header (at most 12 bytes) and a Block "prefix" of
/// `min(payload, 64 KiB)`. Supplying that prefix in full reads
/// essentially the whole movie payload off disk during indexing
/// (a 163-minute file: ~466k packets, ~932k small UEFI reads and
/// the whole payload copied and discarded, 6-7 s before the
/// first frame), even though the reader only parses the Block
/// header and lace table at the front of the prefix and computes
/// frame ranges from the declared payload length.
///
/// This cache serves the reader's small demands from one 512-byte
/// window (one disk sector): the element header, the Block header
/// and lace table behind it, and the next element header whenever
/// the payload between them is small. The demux loop supplies
/// only the exact Block header + lace bytes for a Block prefix
/// (see `block_header_len`), so indexing touches headers only,
/// never payload, at roughly one source read per packet. Large
/// demands (Tracks/Cues bodies) bypass the window and read
/// directly, exactly as before. The file is immutable while
/// indexing, so the window never goes stale; a demand outside it
/// simply refills it at the new offset, which keeps the reader's
/// Cues side-read and any seek working unchanged.
struct HeaderWindow {
    window: Vec<u8>,
    start: u64,
    valid: usize,
    reads: u64,
    bytes: u64,
}

const NEED_WINDOW_BYTES: usize = 512;
/// The reader's Block prefix cap (`max_block_header_bytes` in the
/// file-pipeline limits): a Block demand is exactly
/// `min(payload_len, BLOCK_PREFIX_CAP)`.
const BLOCK_PREFIX_CAP: u64 = 64 * 1024;

impl HeaderWindow {
    fn new() -> HeaderWindow {
        HeaderWindow {
            window: Vec::new(),
            start: 0,
            valid: 0,
            reads: 0,
            bytes: 0,
        }
    }

    /// Refill the window at `offset`, reading up to a full window
    /// or to end of file, whichever comes first.
    fn refill(&mut self, source: &mut dyn PacketSource, offset: u64) -> Result<(), String> {
        if self.window.len() < NEED_WINDOW_BYTES {
            self.window.resize(NEED_WINDOW_BYTES, 0);
        }
        self.start = offset;
        self.valid = 0;
        while self.valid < NEED_WINDOW_BYTES && offset + self.valid as u64 <= source.len() {
            if offset + self.valid as u64 == source.len() {
                break;
            }
            let read =
                source.read_at(offset + self.valid as u64, &mut self.window[self.valid..])?;
            if read == 0 {
                break;
            }
            self.reads += 1;
            self.bytes += read as u64;
            self.valid += read;
        }
        Ok(())
    }

    /// Bytes the window holds from `offset`, refilling only when
    /// `offset` lies outside it. The slice is short only at end
    /// of file or when the window ends first; callers that need
    /// an exact length use `fill`.
    fn peek(&mut self, source: &mut dyn PacketSource, offset: u64) -> Result<&[u8], String> {
        if offset < self.start || offset >= self.start + self.valid as u64 {
            self.refill(source, offset)?;
        }
        let from = (offset - self.start) as usize;
        Ok(&self.window[from..self.valid])
    }

    /// Fill `out` with exactly `len` bytes at `offset`, from the
    /// window when it fits and directly from the source when it
    /// does not.
    fn fill(&mut self, source: &mut dyn PacketSource, offset: u64, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        if len > NEED_WINDOW_BYTES {
            self.reads += 1;
            self.bytes += len as u64;
            return source.read_range_into(offset, len, out);
        }
        if offset < self.start || offset + len as u64 > self.start + self.valid as u64 {
            // Not covered. Refill at the demand itself so the
            // bytes behind it (Block header, next element header)
            // land in the same window. At end of file the refill
            // stays short and the demand is truncated, mirroring
            // the caller's available-bytes clamp.
            if offset + len as u64 <= source.len() {
                self.refill(source, offset)?;
            } else if offset < self.start || offset >= self.start + self.valid as u64 {
                self.refill(source, offset)?;
            }
        }
        let from = (offset - self.start) as usize;
        let take = len.min(self.valid.saturating_sub(from));
        out.clear();
        out.extend_from_slice(&self.window[from..from + take]);
        Ok(())
    }
}

/// Parse an EBML element header at the front of `bytes`: element
/// id, payload length (`None` for the unknown size), and header
/// length in bytes. `None` when the header does not fit or is
/// malformed; the caller then supplies the demand in full and
/// lets the reader report the fault exactly as before.
fn parse_element_header(bytes: &[u8]) -> Option<(u32, Option<u64>, usize)> {
    let first = *bytes.first()?;
    if first == 0 {
        return None;
    }
    let id_width = first.leading_zeros() as usize + 1;
    if id_width > 4 || id_width >= bytes.len() {
        return None;
    }
    let mut id = 0u32;
    for &byte in &bytes[..id_width] {
        id = (id << 8) | u32::from(byte);
    }
    let size_first = bytes[id_width];
    if size_first == 0 {
        return None;
    }
    let size_width = size_first.leading_zeros() as usize + 1;
    if size_width > 8 || id_width + size_width > bytes.len() {
        return None;
    }
    let mut value = u64::from(size_first & (0xffu8 >> size_width));
    for &byte in &bytes[id_width + 1..id_width + size_width] {
        value = (value << 8) | u64::from(byte);
    }
    let unknown = value == (1u64 << (7 * size_width)) - 1;
    Some((
        id,
        if unknown { None } else { Some(value) },
        id_width + size_width,
    ))
}

/// Exact length of a Block header plus its lace table at the
/// front of a Block payload (RFC 9559 section 12): track-number
/// VINT, int16 timestamp, flags, and for laced Blocks the lace
/// count and frame-size table. This is all the reader parses
/// from a Block prefix supply; frame ranges come from the
/// declared payload length, so supplying exactly these bytes
/// indexes the Block identically to supplying the whole prefix.
/// `None` when the table runs past `bytes` or is malformed: the
/// caller supplies the full prefix and the reader handles it
/// (including its errors) exactly as before.
fn block_header_len(bytes: &[u8]) -> Option<usize> {
    let first = *bytes.first()?;
    if first == 0 {
        return None;
    }
    let track_width = first.leading_zeros() as usize + 1;
    if track_width > 8 {
        return None;
    }
    let flags_at = track_width + 2;
    let flags = *bytes.get(flags_at)?;
    let mut pos = flags_at + 1;
    let lacing = (flags >> 1) & 0x3;
    if lacing == 0 {
        return Some(pos);
    }
    let frames = usize::from(*bytes.get(pos)?) + 1;
    pos += 1;
    match lacing {
        // Xiph: a 255-continuation size for every frame but last.
        1 => {
            for _ in 0..frames - 1 {
                loop {
                    let byte = *bytes.get(pos)?;
                    pos += 1;
                    if byte != 255 {
                        break;
                    }
                }
            }
        }
        // Fixed-size: no size table.
        2 => {}
        // EBML: first size VINT, then a signed VINT delta for
        // every frame between the first and the last.
        _ => {
            for _ in 0..frames - 1 {
                let byte = *bytes.get(pos)?;
                if byte == 0 {
                    return None;
                }
                pos += byte.leading_zeros() as usize + 1;
                if pos > bytes.len() {
                    return None;
                }
            }
        }
    }
    (pos <= bytes.len()).then_some(pos)
}

#[derive(Clone)]
struct MkvTrack {
    number: u64,
    codec_id: String,
    codec_private: Vec<u8>,
    default_duration_ns: Option<u64>,
    channels: Option<u64>,
    sampling_frequency: Option<f64>,
}

#[derive(Clone)]
struct MkvRawPacket {
    track: u64,
    pts_us: i64,
    duration_us: u64,
    offset: u64,
    len: u32,
    keyframe: bool,
}

/// What the reader's next demand is expected to be, tracked from
/// the element headers supplied so far. Only a demand that exactly
/// matches a pending Block payload (offset and prefix length) is
/// short-supplied; anything unexpected is supplied in full, so a
/// tracking miss costs speed, never correctness.
#[derive(Clone, Copy)]
enum Expect {
    Header,
    Body,
    BlockPayload { offset: u64, payload_len: u64 },
}

/// Resumable Matroska indexer. `open` walks only until the tracks
/// are known, the Cues (side-read through the SeekHead, when the
/// file has one) are loaded, and the first seconds of packets are
/// indexed, so playback and the start beep begin immediately even
/// on a multi-hour movie. `extend` then keeps walking in small
/// budgets from the playback loop (the AP cores cannot call Boot
/// Services to read the file, so the BSP interleaves indexing
/// between frames while decode runs on the workers), and
/// `seek_segment` jumps the walk through the Cues to a far seek
/// target instead of scanning everything in between.
///
/// The packet index always holds one contiguous segment of the
/// file: the prefix from the start, or the segment a cue seek
/// landed in. A seek outside the segment replaces it, exactly
/// like VLC discarding its read position; the background walk
/// then re-extends from there.
pub struct MkvIndexer {
    reader: Reader,
    expect: Expect,
    window: HeaderWindow,
    /// Reused supply buffer. Block prefixes are short-supplied
    /// with their header and lace table only (see HeaderWindow),
    /// so this stays header-sized except for master element
    /// bodies (Info/Tracks/Cues).
    supply: Vec<u8>,
    tracks: Vec<MkvTrack>,
    selected: bool,
    video_track: Option<u64>,
    audio_track: Option<u64>,
    /// Blocks seen before the Tracks element named the codecs.
    pending: Vec<MkvRawPacket>,
    done: bool,
    cues: usize,
    info_duration_us: u64,
    first_pts_us: Option<i64>,
    max_pts_us: i64,
    segment_start_pts_us: i64,
}

/// Seconds of packets indexed before playback starts. Enough for
/// the audio prefill and the first frames many times over, at
/// roughly a thousand header reads on a movie instead of 300k.
const INITIAL_INDEX_US: i64 = 20_000_000;
/// Cap on one supplied element body. Turns a corrupt element
/// size into an error instead of a whole-file load.
const MAX_SUPPLY_BYTES: u64 = 64 * 1024 * 1024;

impl MkvIndexer {
    fn open(source: &mut dyn PacketSource) -> Result<(Media, MkvIndexer), String> {
        let limits = Limits::for_file_pipeline(broadcast_core::Profile::Device);
        let mut indexer = MkvIndexer {
            reader: Reader::new(
                Source::Seekable { len: source.len() },
                Mode::Permissive,
                limits,
            ),
            expect: Expect::Header,
            window: HeaderWindow::new(),
            supply: Vec::new(),
            tracks: Vec::new(),
            selected: false,
            video_track: None,
            audio_track: None,
            pending: Vec::new(),
            done: false,
            cues: 0,
            info_duration_us: 0,
            first_pts_us: None,
            max_pts_us: i64::MIN,
            segment_start_pts_us: 0,
        };
        // Placeholder codec until the Tracks element is read;
        // select_tracks replaces it before open returns.
        let mut media = Media {
            video_codec: VideoCodec::Vp9,
            audio_codec: None,
            packets: Vec::new(),
            duration_us: 0,
            description: String::from("MKV"),
            index_reads: 0,
            index_read_bytes: 0,
        };
        loop {
            if indexer.done {
                break;
            }
            if indexer.selected
                && (media.packets.len() >= 30_000
                    || indexer.max_pts_us - indexer.first_pts_us.unwrap_or(0)
                        >= INITIAL_INDEX_US)
            {
                break;
            }
            indexer.step(&mut media, source)?;
        }
        if !indexer.selected {
            // Walk ended (or errored out above) without tracks:
            // run selection so the error names the real problem.
            indexer.select_tracks(&mut media)?;
        }
        indexer.sync_media(&mut media);
        Ok((media, indexer))
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn cues(&self) -> usize {
        self.cues
    }

    /// Latest packet PTS indexed in the current segment.
    pub fn indexed_end_pts_us(&self) -> i64 {
        self.max_pts_us
    }

    /// PTS the current segment starts at (0 for the prefix).
    pub fn segment_start_pts_us(&self) -> i64 {
        self.segment_start_pts_us
    }

    fn sync_media(&self, media: &mut Media) {
        media.index_reads = self.window.reads;
        media.index_read_bytes = self.window.bytes;
        let indexed_end = self.max_pts_us.max(0) as u64;
        media.duration_us = media.duration_us.max(self.info_duration_us).max(indexed_end);
    }

    /// Walk at most `max_blocks` more Blocks. Returns true when
    /// the whole file has been indexed.
    pub fn extend(
        &mut self,
        media: &mut Media,
        source: &mut dyn PacketSource,
        max_blocks: usize,
    ) -> Result<bool, String> {
        let mut blocks = 0usize;
        // Needs and metadata steps outnumber Blocks; cap total
        // steps too so a pathological file cannot spin here.
        let mut steps = 0usize;
        while !self.done && blocks < max_blocks && steps < max_blocks * 4 + 1024 {
            if self.step(media, source)? {
                blocks += 1;
            }
            steps += 1;
        }
        self.sync_media(media);
        Ok(self.done)
    }

    /// Walk until packets cover `target_us` (or the file ends).
    pub fn extend_until_pts(
        &mut self,
        media: &mut Media,
        source: &mut dyn PacketSource,
        target_us: i64,
    ) -> Result<bool, String> {
        while !self.done && self.max_pts_us < target_us {
            let before = media.packets.len();
            self.extend(media, source, 512)?;
            if media.packets.len() == before && !self.done {
                // No selected packets in a whole chunk (subtitle
                // stretch, say): keep going, the step cap in
                // extend already bounds each call, but avoid an
                // unbounded loop on a file that yields nothing.
                if self.max_pts_us >= target_us {
                    break;
                }
            }
        }
        Ok(self.done)
    }

    pub fn extend_all(
        &mut self,
        media: &mut Media,
        source: &mut dyn PacketSource,
    ) -> Result<(), String> {
        while !self.done {
            self.extend(media, source, 8192)?;
        }
        media.finish();
        self.sync_media(media);
        Ok(())
    }

    /// Jump the walk to the last cue point (or indexed Cluster)
    /// at or before `target_us`, replacing the indexed segment
    /// with the one starting there, then index a few seconds
    /// past the target so decode and audio can restart at once.
    /// Returns false when the file has no usable index for the
    /// target; the caller then extends sequentially instead.
    pub fn seek_segment(
        &mut self,
        media: &mut Media,
        source: &mut dyn PacketSource,
        target_us: u64,
    ) -> Result<bool, String> {
        let Some(video_track) = self.video_track else {
            return Ok(false);
        };
        let scale_ns = self.reader.timestamp_scale_ns().max(1);
        let ticks = i64::try_from(target_us.saturating_mul(1_000) / scale_ns)
            .unwrap_or(i64::MAX);
        let Ok(outcome) = self.reader.seek_to(video_track, ticks) else {
            return Ok(false);
        };
        media.packets.clear();
        self.pending.clear();
        self.done = false;
        self.expect = Expect::Header;
        self.first_pts_us = None;
        self.max_pts_us = i64::MIN;
        self.segment_start_pts_us = outcome
            .timestamp
            .saturating_mul(i64::try_from(scale_ns).unwrap_or(1_000_000))
            / 1_000;
        self.extend_until_pts(
            media,
            source,
            i64::try_from(target_us).unwrap_or(i64::MAX).saturating_add(15_000_000),
        )?;
        Ok(true)
    }

    fn push_packet(&mut self, media: &mut Media, packet: MkvRawPacket) {
        if !self.selected {
            self.pending.push(packet);
            return;
        }
        let kind = if Some(packet.track) == self.video_track {
            PacketKind::Video
        } else if Some(packet.track) == self.audio_track {
            PacketKind::Audio
        } else {
            return;
        };
        self.first_pts_us.get_or_insert(packet.pts_us);
        self.max_pts_us = self.max_pts_us.max(packet.pts_us);
        media.packets.push(Packet {
            kind,
            keyframe: packet.keyframe,
            pts_us: packet.pts_us,
            duration_us: packet.duration_us.min(u64::from(u32::MAX)) as u32,
            offset: packet.offset,
            len: packet.len,
        });
    }

    /// One reader step. Returns true when it produced a Block.
    fn step(
        &mut self,
        media: &mut Media,
        source: &mut dyn PacketSource,
    ) -> Result<bool, String> {
        match self
            .reader
            .step()
            .map_err(|error| format!("MKV demux failed: {error}"))?
        {
            Step::Need(range) => {
                if range.len() > MAX_SUPPLY_BYTES {
                    return Err(format!(
                        "MKV element at {} is {} bytes, refusing to load it",
                        range.offset(),
                        range.len()
                    ));
                }
                let available = source.len().saturating_sub(range.offset());
                let size = range.len().min(available) as usize;
                // A Block prefix demand that matches the pending
                // Block exactly is supplied with just its header
                // and lace table; the reader computes the frame
                // ranges from the declared payload length and
                // never looks at the payload bytes. Every other
                // demand (element headers, Info/Tracks/Cues
                // bodies, resync scans) is supplied in full.
                let mut supply_len = size;
                let mut next_expect = Expect::Header;
                match self.expect {
                    Expect::BlockPayload {
                        offset,
                        payload_len,
                    } if offset == range.offset()
                        && range.len() == payload_len.min(BLOCK_PREFIX_CAP) =>
                    {
                        if let Some(header_len) =
                            block_header_len(self.window.peek(source, offset)?)
                                .filter(|&header_len| header_len <= size)
                        {
                            supply_len = header_len;
                        }
                    }
                    Expect::Body => {}
                    _ => {
                        // Element header demand (at most 12 bytes;
                        // a longer demand here is a resync scan,
                        // supplied in full without tracking).
                        // Parse the header from the window peek so
                        // the next demand can be classified; the
                        // fill below then serves it from the same
                        // window without another source read.
                        if range.len() <= 12 {
                            let header =
                                parse_element_header(self.window.peek(source, range.offset())?);
                            if let Some((id, payload_len, used)) = header {
                                next_expect = match id {
                                    // Block / SimpleBlock.
                                    0xA1 | 0xA3 => match payload_len {
                                        Some(payload_len) => Expect::BlockPayload {
                                            offset: range.offset() + used as u64,
                                            payload_len,
                                        },
                                        None => Expect::Header,
                                    },
                                    // Elements whose body the reader
                                    // buffers whole: EBML header,
                                    // SeekHead, Info, Tracks, Cues,
                                    // cluster Timestamp, BlockDuration
                                    // and DiscardPadding.
                                    0x1A45_DFA3 | 0x114D_9B74 | 0x1549_A966 | 0x1654_AE6B
                                    | 0x1C53_BB6B | 0xE7 | 0x9B | 0x75A2 => Expect::Body,
                                    _ => Expect::Header,
                                };
                            }
                        }
                    }
                }
                self.expect = next_expect;
                self.window.fill(source, range.offset(), supply_len, &mut self.supply)?;
                self.reader
                    .supply(range.offset(), &self.supply)
                    .map_err(|error| format!("MKV reader supply failed: {error}"))?;
                Ok(false)
            }
            Step::Info { info, .. } => {
                if let Some(duration_ticks) = info.duration {
                    let scale_ns = info.timestamp_scale_ns.max(1) as f64;
                    self.info_duration_us = (duration_ticks * scale_ns / 1_000.0) as u64;
                }
                Ok(false)
            }
            Step::Tracks { tracks: found, .. } => {
                if !self.selected {
                    self.tracks = found
                        .iter()
                        .map(|track| MkvTrack {
                            number: track.track_number(),
                            codec_id: String::from(track.codec_id()),
                            codec_private: track.codec_private().to_vec(),
                            default_duration_ns: track.default_duration_ns(),
                            channels: track.channels(),
                            sampling_frequency: track.sampling_frequency(),
                        })
                        .collect();
                    self.select_tracks(media)?;
                }
                Ok(false)
            }
            Step::Cues(cues) => {
                self.cues = cues.len();
                Ok(false)
            }
            Step::Block(block) => {
                if block.frame.offset().saturating_add(block.frame.len()) > source.len() {
                    return Err(String::from("MKV frame lies outside the file"));
                }
                let default_duration_us = self
                    .tracks
                    .iter()
                    .find(|track| track.number == block.track)
                    .and_then(|track| track.default_duration_ns)
                    .map(|ns| ns / 1_000)
                    .unwrap_or(0);
                let base_pts_us =
                    block.timestamp_ns.clamp(i64::MIN as i128, i64::MAX as i128) as i64 / 1_000;
                self.push_packet(
                    media,
                    MkvRawPacket {
                        track: block.track,
                        // Laced frames share the block timestamp; their
                        // cadence is the track default duration.
                        pts_us: base_pts_us
                            + i64::try_from(block.lace_index).unwrap_or(0)
                                * i64::try_from(default_duration_us).unwrap_or(0),
                        duration_us: block
                            .duration
                            .map(|duration| duration.saturating_mul(1_000))
                            .unwrap_or(default_duration_us),
                        offset: block.frame.offset(),
                        len: u32::try_from(block.frame.len())
                            .map_err(|_| String::from("MKV frame is larger than 4 GiB"))?,
                        keyframe: block.keyframe,
                    },
                );
                Ok(true)
            }
            Step::Done => {
                self.done = true;
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    /// Choose the video/audio tracks and codecs from the Tracks
    /// element, then drain any Blocks that arrived before it.
    fn select_tracks(&mut self, media: &mut Media) -> Result<(), String> {
        let tracks = &self.tracks;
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
        for track in tracks {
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

        self.video_track = Some(video_track);
        self.audio_track = audio_track;
        self.selected = true;
        media.video_codec = video_codec;
        media.audio_codec = audio_codec;
        media.description = description;
        let pending = core::mem::take(&mut self.pending);
        for packet in pending {
            self.push_packet(media, packet);
        }
        Ok(())
    }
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
fn demux_avi(source: &mut dyn PacketSource) -> Result<Media, String> {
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
    struct RawPacket {
        stream: usize,
        kind: PacketKind,
        pts_us: i64,
        duration_us: u64,
        offset: u64,
        len: u32,
        keyframe: bool,
    }

    let file_len = source.len();
    let mut streams: Vec<Stream> = Vec::new();
    let mut raw_packets: Vec<RawPacket> = Vec::new();
    let mut video_stream = None;
    let mut audio_stream = None;
    let mut video_codec = None;
    let mut audio_codec = None;
    let mut description = String::from("AVI:");
    // Frame counters per stream for PTS synthesis.
    let mut counters: Vec<u64> = Vec::new();
    let mut header = [0u8; 8];
    let mut body_buf: Vec<u8> = Vec::new();

    // Walk RIFF chunks by offset arithmetic, reading only chunk
    // headers and the small strh/strf bodies. Media chunk bodies
    // are indexed, never read, so OpenDML segments of a multi-hour
    // AVI cost no payload memory. Iterative with an explicit stack
    // of (offset, end) ranges.
    let mut stack: Vec<(u64, u64)> = alloc::vec![(0, file_len)];
    while let Some((mut offset, mut end)) = stack.pop() {
        while offset + 8 <= end.min(file_len) {
            source.read_exact_at(offset, &mut header)?;
            let id = [header[0], header[1], header[2], header[3]];
            let size = u64::from(u32le(&header, 4));
            let body = offset + 8;
            let chunk_end = body.saturating_add(size).min(file_len);
            let next = offset + 8 + size + (size & 1);
            match &id {
                b"RIFF" | b"LIST" if body + 4 <= chunk_end => {
                    let mut list_type = [0u8; 4];
                    source.read_exact_at(body, &mut list_type)?;
                    if &list_type == b"strl" {
                        streams.push(Stream::default());
                        counters.push(0);
                    }
                    stack.push((next, end));
                    end = chunk_end;
                    offset = body + 4;
                    continue;
                }
                b"strh" if body + 32 <= chunk_end => {
                    source.read_range_into(body, 32, &mut body_buf)?;
                    if let Some(stream) = streams.last_mut() {
                        stream.kind.copy_from_slice(&body_buf[0..4]);
                        stream.handler.copy_from_slice(&body_buf[4..8]);
                        stream.scale = u32le(&body_buf, 20);
                        stream.rate = u32le(&body_buf, 24);
                    }
                }
                b"strf" => {
                    // BITMAPINFOHEADER/WAVEFORMATEX plus codec
                    // private; a few hundred bytes in practice.
                    let size = (chunk_end - body).min(64 * 1024) as usize;
                    source.read_range_into(body, size, &mut body_buf)?;
                    if let Some(stream) = streams.last_mut() {
                        stream.strf = body_buf.clone();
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
                            // AVI chunk ids do not mark keyframes.
                            // The first bytes of a video chunk carry
                            // the picture start code (MPEG-4 VOP /
                            // MPEG-2 picture), so classify from a
                            // bounded head read instead of loading
                            // the packet. `db` chunks are
                            // uncompressed and always restartable.
                            let keyframe = if kind == PacketKind::Video {
                                if &id[2..4] == b"db" {
                                    true
                                } else {
                                    let head = (chunk_end - body).min(1024) as usize;
                                    source.read_range_into(body, head, &mut body_buf)?;
                                    avi_head_is_keyframe(&body_buf)
                                }
                            } else {
                                false
                            };
                            raw_packets.push(RawPacket {
                                stream: index,
                                kind,
                                pts_us,
                                duration_us,
                                offset: body,
                                len: u32::try_from(chunk_end - body)
                                    .map_err(|_| String::from("AVI chunk is larger than 4 GiB"))?,
                                keyframe,
                            });
                        }
                    }
                }
            }
            offset = next;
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

    let (Some(video_stream), Some(video_codec)) = (video_stream, video_codec) else {
        return Err(String::from(
            "AVI has no supported video stream (MPEG-4 Part 2 or MPEG-2 FourCC)",
        ));
    };
    let packets = raw_packets
        .into_iter()
        .filter(|packet| {
            packet.stream == video_stream || Some(packet.stream) == audio_stream
        })
        .map(|packet| Packet {
            kind: packet.kind,
            keyframe: packet.keyframe,
            pts_us: packet.pts_us,
            duration_us: packet.duration_us.min(u64::from(u32::MAX)) as u32,
            offset: packet.offset,
            len: packet.len,
        })
        .collect();

    let mut media = Media {
        video_codec,
        audio_codec,
        packets,
        duration_us: 0,
        description,
        index_reads: 0,
        index_read_bytes: 0,
    };
    media.finish();
    Ok(media)
}

/// Whether an AVI video chunk head starts a keyframe: MPEG-4
/// I-VOP (start code 00 00 01 B6, coding type 0) or MPEG-1/2
/// I-picture (00 00 01 00, coding type 1). The start code sits at
/// or near the chunk start, behind at most a sequence/VOL header.
fn avi_head_is_keyframe(head: &[u8]) -> bool {
    head.windows(5)
        .any(|window| window[..4] == [0, 0, 1, 0xb6] && window[4] >> 6 == 0)
        || head
            .windows(6)
            .any(|window| window[..4] == [0, 0, 1, 0] && (window[5] >> 3) & 0x07 == 1)
}
