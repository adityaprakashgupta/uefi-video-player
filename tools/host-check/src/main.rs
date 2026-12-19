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

use video::VideoDecoder;

fn std_spawner(job: Box<dyn FnOnce() + Send>) -> bool {
    std::thread::spawn(job);
    true
}

fn main() {
    rav1d::shim::thread::set_spawner(std_spawner);
    let path = std::env::args().nth(1).expect("usage: host-check VIDEO.MP4");
    let data = std::fs::read(&path).unwrap();
    let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy();
    let media = container::demux(&data, &name).unwrap();
    println!("{} packets={} duration_us={}", media.description, media.packets.len(), media.duration_us);
    let pcm = audio::decode_audio(&media).unwrap();
    let peak = pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    println!("pcm_samples={} seconds={:.2} peak={}", pcm.len(), pcm.len() as f64 / 96000.0, peak);
    let threads: usize = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut decoder = video::make_decoder(&media.video_codec, threads).unwrap();
    let decode_start = std::time::Instant::now();
    let mut frames = 0;
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut mix = |hash: &mut u64, frame: &video::VideoFrame| {
        for plane in [&frame.y, &frame.u, &frame.v] {
            for &b in plane.iter() { *hash ^= u64::from(b); *hash = hash.wrapping_mul(0x100000001b3); }
        }
    };
    let mut dims = (0, 0);
    let mut first: Option<video::VideoFrame> = None;
    for packet in media.packets.iter().filter(|p| p.kind == media::PacketKind::Video) {
        decoder.send_packet(packet).unwrap();
        while let Some(frame) = decoder.receive_frame() {
            frames += 1;
            dims = (frame.width, frame.height);
            mix(&mut hash, &frame);
            if first.is_none() {
                first = Some(frame);
            }
        }
    }
    decoder.flush();
    while let Some(frame) = decoder.receive_frame() {
        frames += 1;
        dims = (frame.width, frame.height);
        mix(&mut hash, &frame);
        if first.is_none() {
            first = Some(frame);
        }
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    println!("frames={} dims={}x{} hash={:016x} decode_ms={:.1} ms_per_frame={:.2} threads={}", frames, dims.0, dims.1, hash, decode_ms, decode_ms / frames.max(1) as f64, threads);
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
