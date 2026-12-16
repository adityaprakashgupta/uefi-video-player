extern crate alloc;
#[path = "../../../src/media.rs"]
mod media;
#[path = "../../../src/container.rs"]
mod container;
#[path = "../../../src/audio.rs"]
mod audio;
#[path = "../../../src/video.rs"]
mod video;

use video::VideoDecoder;

fn main() {
    let path = std::env::args().nth(1).expect("usage: host-check VIDEO.MP4");
    let data = std::fs::read(&path).unwrap();
    let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy();
    let media = container::demux(&data, &name).unwrap();
    println!("{} packets={} duration_us={}", media.description, media.packets.len(), media.duration_us);
    let pcm = audio::decode_audio(&media).unwrap();
    let peak = pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    println!("pcm_samples={} seconds={:.2} peak={}", pcm.len(), pcm.len() as f64 / 96000.0, peak);
    let mut decoder = video::make_decoder(&media.video_codec, 1).unwrap();
    let mut frames = 0;
    let mut dims = (0, 0);
    for packet in media.packets.iter().filter(|p| p.kind == media::PacketKind::Video) {
        decoder.send_packet(packet).unwrap();
        while let Some(frame) = decoder.receive_frame() {
            frames += 1;
            dims = (frame.width, frame.height);
        }
    }
    decoder.flush();
    while let Some(frame) = decoder.receive_frame() {
        frames += 1;
        dims = (frame.width, frame.height);
    }
    println!("frames={} dims={}x{}", frames, dims.0, dims.1);
}
