extern crate alloc;
#[path = "../../../src/media.rs"]
mod media;
#[path = "../../../src/container.rs"]
mod container;
#[path = "../../../src/audio.rs"]
mod audio;
#[path = "../../../src/presentation.rs"]
mod presentation;
#[path = "../../../src/video.rs"]
mod video;

use std::os::unix::fs::FileExt;

use media::PacketSource;
use video::VideoDecoder;

/// Host file source: random-access reads, the file itself is never
/// loaded into RAM (mirrors the UEFI RegularFile source).
struct FileSource {
    file: std::fs::File,
    len: u64,
}

impl PacketSource for FileSource {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
        if offset >= self.len {
            return Ok(0);
        }
        self.file
            .read_at(buf, offset)
            .map_err(|error| format!("read at {offset} failed: {error}"))
    }
}

fn std_spawner(job: Box<dyn FnOnce() + Send>) -> bool {
    std::thread::spawn(job);
    true
}

fn rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix("VmRSS:")?
                    .trim()
                    .strip_suffix(" kB")?
                    .trim()
                    .parse()
                    .ok()
            })
        })
        .unwrap_or(0)
}

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
}

fn main() {
    rav1d::shim::thread::set_spawner(std_spawner);
    let path = std::env::args().nth(1).expect("usage: host-check VIDEO.MP4");
    let file = std::fs::File::open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    let mut source = FileSource { file, len };
    let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy();
    if std::env::var("LAZY_CHECK").is_ok() {
        // Lazy MKV index: initial segment must be small, the
        // background walk must reproduce the full index exactly,
        // and a cue seek must land on a keyframe at/before the
        // target with packets covering past it.
        let packet_hash = |media: &media::Media| {
            let mut hash: u64 = 0xcbf29ce484222325;
            for packet in &media.packets {
                fnv(&mut hash, &[packet.kind as u8, packet.keyframe as u8]);
                fnv(&mut hash, &packet.pts_us.to_le_bytes());
                fnv(&mut hash, &packet.offset.to_le_bytes());
                fnv(&mut hash, &packet.len.to_le_bytes());
            }
            hash
        };
        let (mut media, indexer) = container::demux_lazy(&mut source, &name).unwrap();
        let mut indexer = indexer.expect("MKV must return a lazy indexer");
        println!(
            "lazy initial packets={} reads={} read_bytes={} cues={} duration_us={} done={}",
            media.packets.len(),
            media.index_reads,
            media.index_read_bytes,
            indexer.cues(),
            media.duration_us,
            indexer.is_done()
        );
        assert!(!indexer.is_done(), "long file must not index fully at open");
        assert!(media.duration_us > 500_000_000, "duration must come from Info");
        while !indexer.is_done() {
            indexer.extend(&mut media, &mut source, 64).unwrap();
        }
        let lazy_hash = packet_hash(&media);
        println!(
            "lazy complete packets={} reads={} hash={:016x}",
            media.packets.len(),
            media.index_reads,
            lazy_hash
        );
        // Cue seek far into the file, then back near the start.
        for target_us in [500_000_000u64, 30_000_000] {
            assert!(
                indexer.seek_segment(&mut media, &mut source, target_us).unwrap(),
                "cue seek to {target_us} must succeed"
            );
            let key_pts = media
                .packets
                .iter()
                .filter(|p| p.kind == media::PacketKind::Video && p.keyframe)
                .map(|p| p.pts_us)
                .filter(|&pts| pts <= target_us as i64)
                .max()
                .expect("segment must contain a keyframe at/before target");
            assert!(
                indexer.indexed_end_pts_us() >= target_us as i64 + 10_000_000,
                "segment must cover past the target"
            );
            println!(
                "lazy seek target_us={} segment_start_us={} key_pts_us={} packets={} indexed_end_us={}",
                target_us,
                indexer.segment_start_pts_us(),
                key_pts,
                media.packets.len(),
                indexer.indexed_end_pts_us()
            );
        }
        let file = std::fs::File::open(&path).unwrap();
        let mut source = FileSource { file, len };
        let full = container::demux(&mut source, &name).unwrap();
        println!(
            "full packets={} reads={} hash={:016x}",
            full.packets.len(),
            full.index_reads,
            packet_hash(&full)
        );
        assert_eq!(lazy_hash, packet_hash(&full), "lazy walk must match full index");
        println!("lazy check OK");
        return;
    }
    let media = container::demux(&mut source, &name).unwrap();
    println!(
        "{} file_bytes={} packets={} video_packets={} audio_packets={} index_bytes={} duration_us={} rss_kib={}",
        media.description,
        len,
        media.packets.len(),
        media.video_packet_count(),
        media.audio_packet_count(),
        media.packets.len() * std::mem::size_of::<media::Packet>(),
        media.duration_us,
        rss_kib()
    );

    // Streaming audio: producer fills the bounded ring, this loop
    // consumes it like the DMA refill does, hashing every frame.
    // Peak PCM in RAM is the ring, whatever the duration.
    let ring = audio::PcmRing::new();
    match audio::AudioProducer::new(&media, ring.clone(), true) {
        Ok(Some(mut producer)) => {
            let seek_us: u64 = std::env::var("AUDIO_SEEK_US")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            if seek_us > 0 {
                producer.seek(&media, seek_us, true).unwrap();
            }
            let mut hash: u64 = 0xcbf29ce484222325;
            let mut frames: u64 = 0;
            let mut peak = 0u16;
            let mut consumed = ring.base_frame();
            let mut chunk = vec![0i16; 4096 * 2];
            loop {
                producer
                    .fill_until(&media, &mut source, consumed + 48_000 * 4, true)
                    .unwrap();
                let end = ring.end_frame();
                if end <= consumed {
                    if producer.is_eof() {
                        break;
                    }
                    // Decoder priming produced nothing yet; ask for more.
                    producer
                        .fill_until(&media, &mut source, end + 48_000 * 4, true)
                        .unwrap();
                    if ring.end_frame() <= consumed {
                        break;
                    }
                    continue;
                }
                while consumed < end {
                    let take = ((end - consumed) as usize).min(4096);
                    ring.copy_scaled(consumed, 100, &mut chunk[..take * 2]);
                    for sample in &chunk[..take * 2] {
                        peak = peak.max(sample.unsigned_abs());
                        fnv(&mut hash, &sample.to_le_bytes());
                    }
                    frames += take as u64;
                    consumed += take as u64;
                }
                if producer.is_eof() && consumed >= ring.end_frame() {
                    break;
                }
            }
            println!(
                "audio_frames={} seconds={:.2} peak={} hash={:016x} rss_kib={}",
                frames,
                frames as f64 / 48_000.0,
                peak,
                hash,
                rss_kib()
            );
        }
        Ok(None) => println!("audio_frames=0 (no audio track)"),
        Err(error) => println!("audio unavailable: {error}"),
    }

    // Streaming video: packets read one at a time into a reused
    // buffer. SEEK_US restarts at the indexed keyframe at or
    // before the target, exactly like playback seek.
    let threads: usize = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let seek_us: i64 = std::env::var("SEEK_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let video_packets: Vec<media::Packet> = media
        .packets
        .iter()
        .filter(|p| p.kind == media::PacketKind::Video)
        .copied()
        .collect();
    let start = if seek_us > 0 {
        video_packets
            .iter()
            .rposition(|p| p.keyframe && p.pts_us <= seek_us)
            .unwrap_or(0)
    } else {
        0
    };
    if seek_us > 0 {
        println!(
            "seek target_us={} keyframe_index={} keyframe_pts_us={}",
            seek_us, start, video_packets[start].pts_us
        );
    }
    let mut decoder = video::make_decoder(&media.video_codec, threads).unwrap();
    let decode_start = std::time::Instant::now();
    let mut frames = 0;
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut dims = (0, 0);
    let mut first: Option<video::VideoFrame> = None;
    let mut packet_buf: Vec<u8> = Vec::new();
    let mut max_packet_buf = 0usize;
    for packet in &video_packets[start..] {
        source.load_packet(packet, &mut packet_buf).unwrap();
        max_packet_buf = max_packet_buf.max(packet_buf.len());
        decoder.send_packet(packet.pts_us, &packet_buf).unwrap();
        while let Some(frame) = decoder.receive_frame() {
            frames += 1;
            dims = (frame.width, frame.height);
            fnv(&mut hash, &frame.y);
            fnv(&mut hash, &frame.u);
            fnv(&mut hash, &frame.v);
            if first.is_none() {
                first = Some(frame);
            }
        }
    }
    decoder.flush();
    while let Some(frame) = decoder.receive_frame() {
        frames += 1;
        dims = (frame.width, frame.height);
        fnv(&mut hash, &frame.y);
        fnv(&mut hash, &frame.u);
        fnv(&mut hash, &frame.v);
        if first.is_none() {
            first = Some(frame);
        }
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "frames={} dims={}x{} hash={:016x} decode_ms={:.1} ms_per_frame={:.2} threads={} max_packet_buf={} rss_kib={}",
        frames, dims.0, dims.1, hash, decode_ms,
        decode_ms / frames.max(1) as f64, threads, max_packet_buf, rss_kib()
    );
    if let Some(frame) = first {
        // Convert the centre pixel through the renderer's converter.
        let bps = frame.bytes_per_sample();
        let sample = |plane: &[u8], index: usize| -> i32 {
            if bps == 2 {
                i32::from(u16::from_le_bytes([plane[index * 2], plane[index * 2 + 1]]))
            } else {
                i32::from(plane[index])
            }
        };
        let (cx, cy) = (frame.width as usize / 2, frame.height as usize / 2);
        let (ccx, ccy) = (
            (cx * frame.chroma_width() as usize / frame.width as usize)
                .min(frame.chroma_width() as usize - 1),
            (cy * frame.chroma_height() as usize / frame.height as usize)
                .min(frame.chroma_height() as usize - 1),
        );
        let converter = presentation::ColorConverter::new(
            frame.bit_depth,
            frame.color_matrix,
            frame.full_range,
        );
        let (r, g, b) = converter.convert(
            sample(&frame.y, cy * frame.width as usize + cx),
            sample(&frame.u, ccy * frame.chroma_width() as usize + ccx),
            sample(&frame.v, ccy * frame.chroma_width() as usize + ccx),
        );
        println!(
            "bit_depth={} matrix={:?} full_range={} centre_rgb=({},{},{})",
            frame.bit_depth, frame.color_matrix, frame.full_range, r, g, b
        );
    }
}
