extern crate alloc;
#[path = "../../../src/media.rs"]
mod media;
#[path = "../../../src/container.rs"]
mod container;
#[path = "../../../src/audio.rs"]
mod audio;

use rust_h264::decoder::OrderedDecoder;
use rust_h264::nal::{parse_avcc, parse_avcc_config};

fn main() {
    let path = std::env::args().nth(1).expect("usage: host-check VIDEO.MP4");
    let data = std::fs::read(&path).unwrap();
    let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy();
    let media = container::demux(&data, &name).unwrap();
    println!("{} packets={} duration_us={}", media.description, media.packets.len(), media.duration_us);
    let pcm = audio::decode_audio(&media).unwrap();
    let peak = pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    println!("pcm_samples={} seconds={:.2} peak={}", pcm.len(), pcm.len() as f64 / 96000.0, peak);
    let avcc = parse_avcc_config(&media.avcc).unwrap();
    let mut decoder = OrderedDecoder::<i64>::with_max_depth(16);
    for nal in avcc.sps_nals.iter().chain(avcc.pps_nals.iter()) {
        decoder.decode_nal_with_meta(nal, 0).unwrap();
    }
    let mut frames = 0;
    let mut dims = (0, 0);
    for packet in media.packets.iter().filter(|p| p.kind == media::PacketKind::Video) {
        for nal in parse_avcc(&packet.data, avcc.length_size) {
            for (frame, _pts) in decoder.decode_nal_with_meta(&nal, packet.pts_us).unwrap() {
                frames += 1;
                dims = (frame.width, frame.height);
            }
        }
    }
    for (frame, _pts) in decoder.flush_with_meta() {
        frames += 1;
        dims = (frame.width, frame.height);
    }
    println!("frames={} dims={}x{}", frames, dims.0, dims.1);
}
