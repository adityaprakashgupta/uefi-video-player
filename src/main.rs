#![no_main]
#![no_std]

extern crate alloc;

mod ac97;
mod arena;
mod audio;
mod container;
mod hda;
mod media;
mod mp;
mod presentation;

use alloc::{collections::VecDeque, format, string::String, vec, vec::Vec};
use core::arch::asm;
use core::time::Duration;

use rust_h264::decoder::{ChromaFormat, Frame};
use rust_h264::threading::ThreadedDecoder;
use rust_h264::nal::{parse_avcc, parse_avcc_config};
use uefi::boot::{self, SearchType};
use uefi::prelude::*;
use uefi::proto::console::gop::{BltOp, BltPixel, BltRegion, GraphicsOutput, PixelFormat};
use uefi::proto::console::text::{Input, Key, ScanCode};
use uefi::proto::media::file::{File, FileAttribute, FileInfo, FileMode, FileType};
use uefi::proto::media::fs::SimpleFileSystem;
use uefi::{cstr16, CStr16};

use ac97::Ac97;
use hda::Hda;
use media::{Media, PacketKind};

const MAX_VIDEO_BYTES: u64 = 512 * 1024 * 1024;
const VIDEO_PATHS: &[&CStr16] = &[
    cstr16!("VIDEO.MP4"),
    cstr16!("VIDEO.MKV"),
    cstr16!("VIDEO.WEBM"),
    cstr16!("video.mp4"),
    cstr16!("video.mkv"),
    cstr16!("video.webm"),
    cstr16!("EFI\\BOOT\\VIDEO.MP4"),
    cstr16!("EFI\\BOOT\\VIDEO.MKV"),
    cstr16!("EFI\\BOOT\\VIDEO.WEBM"),
];

#[entry]
fn main() -> Status {
    let simd_mode = enable_sse_avx();
    if uefi::helpers::init().is_err() {
        return Status::ABORTED;
    }
    uefi::println!("UEFI Video Player - BUILD v32 SIMD SSSE3+MP frame-threaded decode ({simd_mode})");
    uefi::println!("[v32] entry ok, SSE enable ok");
    uefi::println!("Looking for VIDEO.MP4 or VIDEO.MKV on a FAT filesystem...");
    match run() {
        Ok(()) => Status::SUCCESS,
        Err(message) => {
            uefi::println!("Error: {message}");
            uefi::println!(
                "Put VIDEO.MP4 or VIDEO.MKV beside BOOTX64.EFI or in the filesystem root."
            );
            boot::stall(Duration::from_secs(10));
            Status::ABORTED
        }
    }
}

/// The audio/H.264 crates are built with SSE/AVX enabled. Enable SSE, then
/// OSXSAVE + XCR0 YMM state when CPUID says AVX is present. Returns the
/// SIMD level name for diagnostics. Safe to call on every AP as well.
pub(crate) fn enable_sse_avx() -> &'static str {
    // SAFETY: ring-0 UEFI application; CR0/CR4/XCR0 sequence is standard.
    unsafe {
        asm!(
            "mov rax, cr0",
            "and rax, ~0x4",
            "or rax, 0x2",
            "mov cr0, rax",
            "mov rax, cr4",
            "or rax, 0x600",
            "mov cr4, rax",
            out("rax") _,
            options(nostack)
        );
        let leaf1 = core::arch::x86_64::__cpuid(1);
        let ssse3 = leaf1.ecx & (1 << 9) != 0;
        if ssse3 {
            return "SSSE3";
        }
        "SSE2"
    }
}

enum AudioDevice {
    Hda(Hda),
    Ac97(Ac97),
}

impl AudioDevice {
    fn start(&mut self) {
        match self {
            Self::Hda(device) => device.start(),
            Self::Ac97(device) => device.start(),
        }
    }
    fn pump(&mut self) {
        match self {
            Self::Hda(device) => device.pump(),
            Self::Ac97(device) => device.pump(),
        }
    }
    fn stop(&mut self) {
        match self {
            Self::Hda(device) => device.stop(),
            Self::Ac97(device) => device.stop(),
        }
    }
    fn register_ap_pump(&mut self) -> bool {
        match self {
            Self::Hda(device) => device.register_ap_pump(),
            Self::Ac97(_) => false,
        }
    }
}

fn run() -> Result<(), String> {
    let (filename, data, source) = load_runtime_video()?;
    let file_bytes = data.len();
    uefi::println!("Loaded {filename}: {file_bytes} bytes");
    marker(source, "[v32] demux start");
    let media = container::demux(&data, &filename)?;
    marker(source, "[v32] demux done");
    drop(data);
    uefi::println!(
        "{} | {} packets | {:.1} seconds",
        media.description,
        media.packets.len(),
        media.duration_us as f64 / 1_000_000.0
    );
    marker(source, "[v32] audio decode start");
    let mut pcm = match audio::decode_audio(&media) {
        Ok(pcm) => {
            if pcm.is_empty() {
                uefi::println!("No audio track decoded.");
            } else {
                uefi::println!(
                    "nanoaudio decoded {:.1} seconds of 48 kHz stereo PCM.",
                    pcm.len() as f64 / 96_000.0
                );
            }
            pcm
        }
        Err(message) => {
            uefi::println!("Audio disabled: {message}");
            Vec::new()
        }
    };
    marker(source, "[v32] audio decode done");
    let mut report = format!(
        "\n--- BUILD v32 ---\n{filename} bytes={file_bytes} duration_us={}\n{} samples={}\n",
        media.duration_us,
        media.description,
        pcm.len()
    );
    marker(source, "[v32] HDA init start");
    let mut audio_device = if !pcm.is_empty() {
        match Hda::new(&mut pcm) {
            Ok(device) => {
                uefi::println!("HD Audio output ready: {}", device.description);
                report.push_str(&device.description);
                Some(AudioDevice::Hda(device))
            }
            Err(diagnostics) => {
                if !diagnostics.is_empty() {
                    uefi::println!("HD Audio setup failed:\n{diagnostics}");
                    report.push_str(&format!("HD Audio setup failed:\n{diagnostics}"));
                }
                Ac97::new(pcm).map(AudioDevice::Ac97)
            }
        }
    } else {
        None
    };
    match &audio_device {
        Some(AudioDevice::Hda(_)) => {}
        Some(AudioDevice::Ac97(_)) => {
            report.push_str("\nAC97 selected");
            uefi::println!("ICH AC97 audio device found.");
        }
        None => {
            report.push_str("\nVideo only");
            uefi::println!("Continuing with video only.");
        }
    }
    marker(source, "[v32] HDA init done");
    report.push('\n');
    let logging = append_audio_log(source, &report).is_some();
    if logging {
        uefi::println!("Playback diagnostics saved to HDA32.LOG");
    }
    marker(source, "[v32] playback start (arena prewarm + MP inside)");
    uefi::println!("Starting playback in 8 seconds. Esc stops playback.");
    boot::stall(Duration::from_secs(8));
    let result = play_video(&media, audio_device.as_mut(), logging.then_some(source));
    if logging {
        if let Err(error) = &result {
            let _ = append_audio_log(source, &format!("playback error: {error}\n"));
        }
        if let Some(AudioDevice::Hda(device)) = &audio_device {
            let _ = append_audio_log(source, &device.playback_status());
        }
    }
    result
}

fn marker(source: Handle, text: &str) {
    uefi::println!("{text}");
    let _ = append_audio_log(source, &format!("{text}\n"));
}

// The supplied USB log file opts in. Never create files or scan other volumes
// for a log, and leave unrelated files with the same name untouched.
fn append_audio_log(source: Handle, message: &str) -> Option<()> {
    const HEADER: &[u8] = b"UEFI-VIDEO-HDA32";
    let mut fs = boot::open_protocol_exclusive::<SimpleFileSystem>(source).ok()?;
    let mut root = fs.open_volume().ok()?;
    let handle = root
        .open(
            cstr16!("HDA32.LOG"),
            FileMode::ReadWrite,
            FileAttribute::empty(),
        )
        .ok()?;
    let FileType::Regular(mut log) = handle.into_type().ok()? else {
        return None;
    };
    let mut header = [0; HEADER.len()];
    if log.read(&mut header).ok()? != HEADER.len()
        || header != HEADER
        || log.get_boxed_info::<FileInfo>().ok()?.file_size() + message.len() as u64 > 128 * 1024
    {
        return None;
    }
    log.set_position(u64::MAX).ok()?;
    log.write(message.as_bytes()).ok()?;
    log.flush().ok()
}

fn load_runtime_video() -> Result<(String, Vec<u8>, Handle), String> {
    let handles = boot::locate_handle_buffer(SearchType::from_proto::<SimpleFileSystem>())
        .map_err(|error| format!("no FAT filesystem found: {error:?}"))?;
    for handle in handles.iter() {
        let Ok(mut filesystem) = boot::open_protocol_exclusive::<SimpleFileSystem>(*handle) else {
            continue;
        };
        let Ok(mut root) = filesystem.open_volume() else {
            continue;
        };
        for path in VIDEO_PATHS {
            let Ok(file_handle) = root.open(path, FileMode::Read, FileAttribute::empty()) else {
                continue;
            };
            let Ok(FileType::Regular(mut file)) = file_handle.into_type() else {
                continue;
            };
            let Ok(info) = file.get_boxed_info::<FileInfo>() else {
                continue;
            };
            let size = info.file_size();
            if size == 0 || size > MAX_VIDEO_BYTES {
                return Err(format!(
                    "{} is {size} bytes; supported runtime file size is 1..={MAX_VIDEO_BYTES} bytes",
                    path
                ));
            }
            let mut data = vec![0u8; size as usize];
            let mut offset = 0usize;
            while offset < data.len() {
                let read = file
                    .read(&mut data[offset..])
                    .map_err(|error| format!("failed reading {path}: {error:?}"))?;
                if read == 0 {
                    break;
                }
                offset += read;
            }
            data.truncate(offset);
            if !data.is_empty() {
                return Ok((format!("{path}"), data, *handle));
            }
        }
    }
    Err(String::from("VIDEO.MP4 / VIDEO.MKV was not found"))
}

struct Renderer {
    gop: uefi::boot::ScopedProtocol<GraphicsOutput>,
    screen_width: usize,
    screen_height: usize,
    target_width: usize,
    target_height: usize,
    offset_x: usize,
    offset_y: usize,
    source_width: usize,
    source_height: usize,
    columns: Vec<usize>,
    pixels: Vec<BltPixel>,
    fb_base: *mut u8,
    fb_stride: usize,
    fb_bgr: Option<bool>,
    workers: mp::Workers,
    ticks_per_second: u64,
    convert_us: u64,
    blit_us: u64,
}

impl Renderer {
    fn new(ticks_per_second: u64) -> Result<Self, String> {
        let handle = boot::get_handle_for_protocol::<GraphicsOutput>()
            .map_err(|error| format!("Graphics Output Protocol not found: {error:?}"))?;
        let mut gop = boot::open_protocol_exclusive::<GraphicsOutput>(handle)
            .map_err(|error| format!("could not open Graphics Output Protocol: {error:?}"))?;
        let mode_info = gop.current_mode_info();
        let (screen_width, screen_height) = mode_info.resolution();
        // A/B switch: direct framebuffer measured ~31ms/frame in v29
        // (no write-combining), far slower than convert+Blt ~12ms/frame.
        // Keep the code for A/B but default to the Blt path.
        const DIRECT_FRAMEBUFFER: bool = false;
        let (fb_base, fb_stride, fb_bgr) = match mode_info.pixel_format() {
            _ if !DIRECT_FRAMEBUFFER => (core::ptr::null_mut(), screen_width, None),
            PixelFormat::Bgr => (gop.frame_buffer().as_mut_ptr(), mode_info.stride(), Some(true)),
            PixelFormat::Rgb => (gop.frame_buffer().as_mut_ptr(), mode_info.stride(), Some(false)),
            _ => (core::ptr::null_mut(), screen_width, None),
        };
        uefi::println!("[v32] framebuffer direct={} stride={fb_stride} screen={screen_width}x{screen_height}", fb_bgr.is_some());
        let black = vec![BltPixel::new(0, 0, 0); screen_width * screen_height];
        gop.blt(BltOp::BufferToVideo {
            buffer: &black,
            src: BltRegion::Full,
            dest: (0, 0),
            dims: (screen_width, screen_height),
        })
        .map_err(|error| format!("could not clear display: {error:?}"))?;
        uefi::println!("[v32] arena prewarm start");
        arena::prewarm(4);
        uefi::println!("[v32] arena ready, starting MP workers...");
        let workers = mp::Workers::start();
        uefi::println!("[v32] MP cores={} workers={} status={}", workers.total_cores, workers.count, workers.status);
        if workers.count > 0 {
            rust_h264::threading::set_executor(mp::submit);
        }
        Ok(Self {
            gop,
            screen_width,
            screen_height,
            target_width: 0,
            target_height: 0,
            offset_x: 0,
            offset_y: 0,
            source_width: 0,
            source_height: 0,
            columns: Vec::new(),
            pixels: Vec::new(),
            fb_base,
            fb_stride,
            fb_bgr,
            workers,
            ticks_per_second,
            convert_us: 0,
            blit_us: 0,
        })
    }

    fn render(&mut self, frame: &Frame) -> Result<(), String> {
        if frame.bit_depth != 8 {
            return Err(format!(
                "only 8-bit H.264 is rendered by this player, got {}-bit",
                frame.bit_depth
            ));
        }
        let source_width = frame.width as usize;
        let source_height = frame.height as usize;
        if source_width == 0 || source_height == 0 {
            return Ok(());
        }
        if source_width != self.source_width || source_height != self.source_height {
            self.source_width = source_width;
            self.source_height = source_height;
            if self.screen_width * source_height <= self.screen_height * source_width {
                self.target_width = self.screen_width;
                self.target_height = (self.screen_width * source_height / source_width).max(1);
            } else {
                self.target_height = self.screen_height;
                self.target_width = (self.screen_height * source_width / source_height).max(1);
            }
            self.offset_x = (self.screen_width - self.target_width) / 2;
            self.offset_y = (self.screen_height - self.target_height) / 2;
            self.columns = (0..self.target_width)
                .map(|x| x * source_width / self.target_width)
                .collect();
            self.pixels = vec![BltPixel::new(0, 0, 0); self.target_width * self.target_height];
        }
        let chroma_width = frame.chroma_width() as usize;
        let chroma_height = frame.chroma_height() as usize;
        let t0 = rdtsc();
        // A/B switch: parallel conversion measured slower in v28, keep
        // conversion on the BSP and leave APs to decode jobs.
        const RENDER_PARALLEL: bool = false;
        let (dest, dest_stride, bgr) = match self.fb_bgr {
            Some(bgr) => (
                // SAFETY: fb_base/stride from GOP mode info; offset and
                // target dims are within the screen by construction.
                unsafe {
                    self.fb_base
                        .add((self.offset_y * self.fb_stride + self.offset_x) * 4)
                        .cast::<u32>()
                },
                self.fb_stride,
                bgr,
            ),
            None => (self.pixels.as_mut_ptr().cast::<u32>(), self.target_width, true),
        };
        let job = mp::Job {
            y: frame.y.as_ptr(),
            u: frame.u.as_ptr(),
            v: frame.v.as_ptr(),
            columns: self.columns.as_ptr(),
            pixels: dest,
            dest_stride,
            bgr,
            source_w: source_width,
            source_h: source_height,
            chroma_w: chroma_width,
            chroma_h: chroma_height,
            target_w: self.target_width,
            target_h: self.target_height,
            yuv422: matches!(frame.chroma_format, ChromaFormat::Yuv422),
        };
        if RENDER_PARALLEL {
            self.workers.run(&job);
        } else {
            self.workers.run_local(&job);
        }
        let t1 = rdtsc();
        self.convert_us += t1.saturating_sub(t0).saturating_mul(1_000_000) / self.ticks_per_second;
        if self.fb_bgr.is_some() {
            // Conversion already wrote the framebuffer; no Blt copy.
            return Ok(());
        }
        let result = self
            .gop
            .blt(BltOp::BufferToVideo {
                buffer: &self.pixels,
                src: BltRegion::Full,
                dest: (self.offset_x, self.offset_y),
                dims: (self.target_width, self.target_height),
            })
            .map_err(|error| format!("GOP blit failed: {error:?}"));
        let t2 = rdtsc();
        self.blit_us += t2.saturating_sub(t1).saturating_mul(1_000_000) / self.ticks_per_second;
        result
    }
}

struct Clock {
    ticks_per_second: u64,
    start_ticks: u64,
}

impl Clock {
    fn calibrate() -> Self {
        let first = rdtsc();
        boot::stall(Duration::from_millis(100));
        let second = rdtsc();
        let ticks_per_second = second.saturating_sub(first).saturating_mul(10).max(1);
        Self {
            ticks_per_second,
            start_ticks: rdtsc(),
        }
    }
    fn start_now(&mut self) {
        self.start_ticks = rdtsc();
    }
    fn elapsed_us(&self) -> u64 {
        rdtsc()
            .saturating_sub(self.start_ticks)
            .saturating_mul(1_000_000)
            / self.ticks_per_second
    }
}

fn rdtsc() -> u64 {
    let low: u32;
    let high: u32;
    // SAFETY: RDTSC is available on x86_64 UEFI systems.
    unsafe {
        asm!(
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nomem, nostack)
        );
    }
    (u64::from(high) << 32) | u64::from(low)
}

fn play_video(
    media: &Media,
    mut audio_device: Option<&mut AudioDevice>,
    mut log: Option<Handle>,
) -> Result<(), String> {
    let avcc = parse_avcc_config(&media.avcc)
        .map_err(|error| format!("invalid avcC configuration: {error}"))?;
    let mut clock = Clock::calibrate();
    let mut renderer = Renderer::new(clock.ticks_per_second)?;
    if let Some(source) = log {
        let _ = append_audio_log(source, &format!("MP cores={} workers={} status={}\n", renderer.workers.total_cores, renderer.workers.count, renderer.workers.status));
    }
    let decode_threads = if renderer.workers.count > 0 {
        renderer.workers.total_cores.min(8)
    } else {
        1
    };
    uefi::println!("[v32] frame-threaded decode threads={decode_threads}");
    let mut decoder = ThreadedDecoder::with_max_depth(decode_threads, 16);
    for nal in avcc.sps_nals.iter().chain(avcc.pps_nals.iter()) {
        decoder
            .decode_nal_with_meta(nal, 0)
            .map_err(|error| format!("H.264 parameter-set decode failed: {error:?}"))?;
    }
    let video_packets: Vec<_> = media
        .packets
        .iter()
        .filter(|packet| packet.kind == PacketKind::Video)
        .collect();
    if video_packets.is_empty() {
        return Err(String::from("container has no video packets"));
    }
    let mut decode_us: u64 = 0;
    let mut keyboard = boot::get_handle_for_protocol::<Input>()
        .ok()
        .and_then(|handle| boot::open_protocol_exclusive::<Input>(handle).ok());
    let mut packet_index = 0usize;
    let mut frame_queue: VecDeque<(Frame, i64)> = VecDeque::new();
    let mut decoder_flushed = false;
    while frame_queue.len() < 16 && packet_index < video_packets.len() {
        decode_next_packet(
            &mut decoder,
            video_packets[packet_index],
            avcc.length_size,
            &mut frame_queue,
        )?;
        packet_index += 1;
    }
    if frame_queue.is_empty() {
        for frame in decoder.flush_with_meta() {
            frame_queue.push_back(frame);
        }
        decoder_flushed = true;
    }
    if frame_queue.is_empty() {
        return Err(String::from("rust_h264 produced no frames"));
    }
    let first_pts_us = frame_queue.front().map(|(_, pts)| *pts).unwrap_or(0);
    let audio_ap = match audio_device.as_deref_mut() {
        Some(device) => device.register_ap_pump(),
        None => false,
    };
    uefi::println!("[v32] audio dedicated AP pump={audio_ap}");
    if let Some(source) = log {
        let _ = append_audio_log(source, &format!("audio_ap_pump={audio_ap}\n"));
    }
    if let Some(device) = audio_device.as_deref_mut() {
        device.start();
    }
    clock.start_now();
    let mut rendered = 0u64;
    let mut skipped = 0u64;
    let mut last_blit = None;
    let mut next_log_us = 0;
    let mut max_late_us = 0;
    let mut cancelled = false;
    while !frame_queue.is_empty() || packet_index < video_packets.len() || !decoder_flushed {
        while frame_queue.len() < 16 && packet_index < video_packets.len() {
            let decode_t0 = rdtsc();
            decode_next_packet(
                &mut decoder,
                video_packets[packet_index],
                avcc.length_size,
                &mut frame_queue,
            )?;
            decode_us += rdtsc().saturating_sub(decode_t0).saturating_mul(1_000_000)
                / clock.ticks_per_second;
            packet_index += 1;
            if let Some(device) = audio_device.as_deref_mut() {
                device.pump();
            }
        }
        if frame_queue.is_empty() && packet_index >= video_packets.len() && !decoder_flushed {
            for frame in decoder.flush_with_meta() {
                frame_queue.push_back(frame);
            }
            decoder_flushed = true;
            continue;
        }
        let Some((mut frame, mut pts_us)) = frame_queue.pop_front() else {
            continue;
        };
        let mut target_us = pts_us.saturating_sub(first_pts_us).max(0) as u64;
        if wait_until(
            target_us,
            &clock,
            &mut audio_device,
            keyboard.as_deref_mut(),
        ) {
            cancelled = true;
            break;
        }
        // PTS catch-up: if rendering fell behind, drop stale queued frames
        // without convert/blit and display the frame whose PTS is closest
        // to (but not after) now. One frame per display slot keeps video
        // at real-time speed in sync with audio even at 60fps source.
        loop {
            let now = clock.elapsed_us();
            let Some((_, next_pts)) = frame_queue.front() else { break };
            let next_target = next_pts.saturating_sub(first_pts_us).max(0) as u64;
            if next_target <= now {
                skipped += 1;
                let (f, p) = frame_queue.pop_front().unwrap();
                frame = f;
                pts_us = p;
                target_us = next_target;
            } else {
                break;
            }
        }
        let now = clock.elapsed_us();
        max_late_us = max_late_us.max(now.saturating_sub(target_us));
        if presentation::should_skip(now, target_us, last_blit, !frame_queue.is_empty()) {
            skipped += 1;
            continue;
        }
        renderer.render(&frame)?;
        last_blit = Some(now);
        rendered += 1;
        if let Some(device) = audio_device.as_deref_mut() {
            device.pump();
        }
        // Record the first blit, progress past 1s, then infrequent checkpoints.
        // Logging is opt-in, and a write failure must never interrupt playback.
        if let Some(source) = log {
            if now >= next_log_us {
                let line = format!(
                    "video {}x{} elapsed_ms={} pts_ms={} rendered={rendered} skipped={skipped} max_late_ms={} cores={} workers={} decode_ms={} convert_ms={} blit_ms={}\n",
                    frame.width, frame.height, now / 1000, target_us / 1000, max_late_us / 1000,
                    renderer.workers.total_cores, renderer.workers.count,
                    decode_us / 1000, renderer.convert_us / 1000, renderer.blit_us / 1000
                );
                if append_audio_log(source, &line).is_none() {
                    log = None;
                }
                next_log_us = now + 1_000_000;
            }
        }
    }
    let end_us = media.duration_us.saturating_sub(first_pts_us.max(0) as u64);
    if !cancelled {
        cancelled = wait_until(end_us, &clock, &mut audio_device, keyboard.as_deref_mut());
    }
    mp::clear_audio_pump();
    boot::stall(Duration::from_millis(10));
    if let Some(device) = audio_device.as_deref_mut() {
        device.stop();
    }
    if let Some(source) = log {
        let outcome = if cancelled { "cancelled" } else { "finished" };
        let _ = append_audio_log(
            source,
            &format!(
                "{outcome} elapsed_ms={} rendered={rendered} skipped={skipped} max_late_ms={} cores={} workers={} decode_ms={} convert_ms={} blit_ms={}\n",
                clock.elapsed_us() / 1000,
                max_late_us / 1000,
                renderer.workers.total_cores, renderer.workers.count,
                decode_us / 1000, renderer.convert_us / 1000, renderer.blit_us / 1000
            ),
        );
    }
    renderer.workers.stop();
    uefi::println!("Playback finished: {rendered} frames rendered, {skipped} skipped.");
    boot::stall(Duration::from_secs(3));
    Ok(())
}

fn decode_next_packet(
    decoder: &mut ThreadedDecoder,
    packet: &media::Packet,
    length_size: usize,
    frame_queue: &mut VecDeque<(Frame, i64)>,
) -> Result<(), String> {
    for nal in parse_avcc(&packet.data, length_size) {
        let frames = decoder
            .decode_nal_with_meta(&nal, packet.pts_us)
            .map_err(|error| format!("rust_h264 decode failed: {error:?}"))?;
        for frame in frames {
            frame_queue.push_back(frame);
        }
    }
    Ok(())
}

fn wait_until(
    target_us: u64,
    clock: &Clock,
    audio_device: &mut Option<&mut AudioDevice>,
    keyboard: Option<&mut Input>,
) -> bool {
    let mut keyboard = keyboard;
    loop {
        if let Some(device) = audio_device.as_deref_mut() {
            device.pump();
        }
        if let Some(input) = keyboard.as_deref_mut() {
            if matches!(input.read_key(), Ok(Some(Key::Special(ScanCode::ESCAPE)))) {
                return true;
            }
        }
        let elapsed = clock.elapsed_us();
        if elapsed >= target_us {
            return false;
        }
        let remaining_us = target_us - elapsed;
        boot::stall(Duration::from_micros(remaining_us.min(2_000)));
    }
}
