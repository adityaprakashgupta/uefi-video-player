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
mod video;

use alloc::{collections::VecDeque, format, string::{String, ToString}, vec, vec::Vec};
use core::arch::asm;
use core::time::Duration;

use uefi::boot::{self, OpenProtocolAttributes, OpenProtocolParams, SearchType};
use uefi::prelude::*;
use uefi::proto::console::gop::{BltOp, BltPixel, BltRegion, GraphicsOutput, PixelFormat};
use uefi::proto::console::text::{Key, ScanCode};
use uefi::proto::media::file::{File, FileAttribute, FileInfo, FileMode, FileType};
use uefi::proto::media::fs::SimpleFileSystem;
use uefi::{cstr16, CStr16, CString16};

use ac97::Ac97;
use hda::Hda;
use media::{Media, PacketKind};
use video::{ChromaFormat, VideoFrame};

const MAX_VIDEO_BYTES: u64 = 512 * 1024 * 1024;

#[entry]
fn main() -> Status {
    let simd_mode = enable_sse_avx();
    if uefi::helpers::init().is_err() {
        return Status::ABORTED;
    }
    uefi::println!("UEFI Video Player - BUILD v37 SIMD SSSE3+MP frame-threaded decode ({simd_mode})");
    uefi::println!("[v37] entry ok, SSE enable ok");
    uefi::println!("Scanning FAT filesystems for video files (root and TEST folder)...");
    match run() {
        Ok(()) => Status::SUCCESS,
        Err(message) => {
            uefi::println!("Error: {message}");
            uefi::println!(
                "Put MP4/MKV/WEBM/AVI files in the filesystem root or a TEST folder."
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
    fn set_paused(&mut self, pause: bool) {
        match self {
            Self::Hda(device) => device.set_paused(pause),
            Self::Ac97(device) => device.set_paused(pause),
        }
    }
    fn seek_to_us(&mut self, target_us: u64) {
        match self {
            Self::Hda(device) => device.seek_to_us(target_us),
            Self::Ac97(device) => device.seek_to_us(target_us),
        }
    }
    fn set_volume(&mut self, percent: u32) {
        match self {
            Self::Hda(device) => device.set_volume(percent),
            Self::Ac97(device) => device.set_volume(percent),
        }
    }
    fn status_line(&self) -> String {
        match self {
            Self::Hda(device) => device.status_line(),
            Self::Ac97(_) => String::from("ac97"),
        }
    }
    fn register_ap_pump(&mut self) -> bool {
        match self {
            Self::Hda(device) => device.register_ap_pump(),
            Self::Ac97(_) => false,
        }
    }
}

struct VideoFile {
    display: String,
    path: String,
    size: u64,
    source: Handle,
}

fn run() -> Result<(), String> {
    let files = scan_video_files();
    if files.is_empty() {
        return Err(String::from(
            "no MP4/MKV/WEBM/AVI file found in filesystem root or TEST folder",
        ));
    }
    if files.len() == 1 {
        // Single file: original behaviour, play it directly.
        return play_file(&files[0], 8);
    }
    let mut selected = 0usize;
    loop {
        match pick_file(&files, &mut selected) {
            Some(index) => {
                let file = &files[index];
                let _ = append_audio_log(
                    file.source,
                    &format!("\n=== PLAY {} ({} bytes) ===\n", file.display, file.size),
                );
                if let Err(message) = play_file(file, 1) {
                    uefi::println!("Error playing {}: {message}", file.display);
                    let _ = append_audio_log(
                        file.source,
                        &format!("play error {}: {message}\n", file.display),
                    );
                    boot::stall(Duration::from_secs(3));
                }
            }
            None => {
                mp::shutdown();
                return Ok(());
            }
        }
    }
}

/// Arrow-key file picker. Returns the chosen index, or None on Esc.
/// `selected` keeps the cursor position between plays.
fn read_key() -> Option<Key> {
    // Shared stdin access only. Opening Input BY_EXCLUSIVE disconnects the
    // firmware console driver; after a couple of open/close cycles the
    // picker could no longer get the keyboard and exited to firmware.
    uefi::system::with_stdin(|stdin| stdin.read_key().ok().flatten())
}

fn pick_file(files: &[VideoFile], selected: &mut usize) -> Option<usize> {
    // Drain keys queued during playback (including the Esc that stopped
    // it) so they cannot immediately exit the picker.
    while read_key().is_some() {}
    const PAGE: usize = 18;
    let draw = |selected: usize| {
        uefi::system::with_stdout(|stdout| {
            let _ = stdout.clear();
        });
        uefi::println!("UEFI Video Player - select a file");
        uefi::println!("Up/Down: move | Enter: play | Esc: exit");
        uefi::println!();
        let start = selected.saturating_sub(PAGE - 1).min(files.len().saturating_sub(PAGE));
        for (index, file) in files.iter().enumerate().skip(start).take(PAGE) {
            let cursor = if index == selected { ">" } else { " " };
            uefi::println!(
                "{cursor} {:<40} {:>8.1} MB",
                file.display,
                file.size as f64 / 1_000_000.0
            );
        }
        uefi::println!();
        uefi::println!("{} file(s)", files.len());
    };
    draw(*selected);
    loop {
        match read_key() {
            Some(Key::Special(ScanCode::ESCAPE)) => return None,
            Some(Key::Special(ScanCode::UP)) => {
                *selected = selected.checked_sub(1).unwrap_or(files.len() - 1);
                draw(*selected);
            }
            Some(Key::Special(ScanCode::DOWN)) => {
                *selected = (*selected + 1) % files.len();
                draw(*selected);
            }
            Some(Key::Printable(ch)) => match char::from(ch) {
                '\r' | '\n' => return Some(*selected),
                _ => {}
            },
            _ => boot::stall(Duration::from_millis(20)),
        }
    }
}

fn play_file(file: &VideoFile, start_delay_secs: u64) -> Result<(), String> {
    let (filename, data, source) = load_video_file(file)?;
    let file_bytes = data.len();
    uefi::println!("Loaded {filename}: {file_bytes} bytes");
    marker(source, "[v37] demux start");
    let media = container::demux(&data, &filename)?;
    marker(source, "[v37] demux done");
    drop(data);
    uefi::println!(
        "{} | {} packets | {:.1} seconds",
        media.description,
        media.packets.len(),
        media.duration_us as f64 / 1_000_000.0
    );
    marker(source, "[v37] audio decode start");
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
    marker(source, "[v37] audio decode done");
    let mut report = format!(
        "\n--- BUILD v37 ---\n{filename} bytes={file_bytes} duration_us={}\n{} samples={}\n",
        media.duration_us,
        media.description,
        pcm.len()
    );
    marker(source, "[v37] HDA init start");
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
    marker(source, "[v37] HDA init done");
    report.push('\n');
    let logging = append_audio_log(source, &report).is_some();
    if logging {
        uefi::println!("Playback diagnostics saved to HDA37.LOG");
    }
    marker(source, "[v37] playback start (arena prewarm + MP inside)");
    uefi::println!("Starting playback in {start_delay_secs} seconds.");
    uefi::println!("Controls: Space/P play-pause | Left/Right seek -/+10s | Up/Down volume | M mute | Esc stop");
    boot::stall(Duration::from_secs(start_delay_secs));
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
    const HEADER: &[u8] = b"UEFI-VIDEO-HDA37";
    let mut fs = boot::open_protocol_exclusive::<SimpleFileSystem>(source).ok()?;
    let mut root = fs.open_volume().ok()?;
    let handle = root
        .open(
            cstr16!("HDA37.LOG"),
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

fn is_video_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [".mp4", ".mkv", ".webm", ".avi"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

/// Scan every FAT filesystem root and its TEST folder for video files.
fn scan_video_files() -> Vec<VideoFile> {
    let mut files: Vec<VideoFile> = Vec::new();
    let Ok(handles) = boot::locate_handle_buffer(SearchType::from_proto::<SimpleFileSystem>())
    else {
        return files;
    };
    for handle in handles.iter() {
        let Ok(mut filesystem) = boot::open_protocol_exclusive::<SimpleFileSystem>(*handle)
        else {
            continue;
        };
        let Ok(mut root) = filesystem.open_volume() else {
            continue;
        };
        // Root entries.
        let mut dirs: Vec<(String, uefi::proto::media::file::Directory)> = Vec::new();
        // Collect root listing first, then TEST listing, because opening
        // TEST needs the root handle again.
        let mut root_entries: Vec<(String, u64, bool)> = Vec::new();
        loop {
            match root.read_entry_boxed() {
                Ok(Some(info)) => {
                    root_entries.push((
                        info.file_name().to_string(),
                        info.file_size(),
                        info.is_directory(),
                    ));
                }
                _ => break,
            }
        }
        for (name, size, is_dir) in &root_entries {
            if !is_dir && is_video_name(name) && *size > 0 && *size <= MAX_VIDEO_BYTES {
                files.push(VideoFile {
                    display: name.clone(),
                    path: name.clone(),
                    size: *size,
                    source: *handle,
                });
            }
        }
        if root_entries
            .iter()
            .any(|(name, _, is_dir)| *is_dir && name.eq_ignore_ascii_case("TEST"))
        {
            if let Ok(test_handle) =
                root.open(cstr16!("TEST"), FileMode::Read, FileAttribute::empty())
            {
                if let Ok(FileType::Dir(test_dir)) = test_handle.into_type() {
dirs.push((String::from("TEST"), test_dir));
                }
            }
        }
        for (prefix, mut dir) in dirs {
            loop {
                match dir.read_entry_boxed() {
                    Ok(Some(info)) => {
                        let name = info.file_name().to_string();
                        let size = info.file_size();
                        if !info.is_directory()
                            && is_video_name(&name)
                            && size > 0
                            && size <= MAX_VIDEO_BYTES
                        {
                            files.push(VideoFile {
                                display: format!("{prefix}\\{name}"),
                                path: format!("{prefix}\\{name}"),
                                size,
                                source: *handle,
                            });
                        }
                    }
                    _ => break,
                }
            }
        }
    }
    files.sort_by(|a, b| a.display.to_ascii_lowercase().cmp(&b.display.to_ascii_lowercase()));
    files.dedup_by(|a, b| a.source == b.source && a.path.eq_ignore_ascii_case(&b.path));
    files
}

fn load_video_file(file: &VideoFile) -> Result<(String, Vec<u8>, Handle), String> {
    let mut filesystem = boot::open_protocol_exclusive::<SimpleFileSystem>(file.source)
        .map_err(|error| format!("could not open filesystem: {error:?}"))?;
    let mut root = filesystem
        .open_volume()
        .map_err(|error| format!("could not open volume: {error:?}"))?;
    let path = CString16::try_from(file.path.as_str())
        .map_err(|_| format!("invalid path {}", file.path))?;
    let file_handle = root
        .open(&path, FileMode::Read, FileAttribute::empty())
        .map_err(|error| format!("could not open {}: {error:?}", file.display))?;
    let FileType::Regular(mut regular) = file_handle
        .into_type()
        .map_err(|error| format!("could not open {}: {error:?}", file.display))?
    else {
        return Err(format!("{} is not a regular file", file.display));
    };
    let size = regular
        .get_boxed_info::<FileInfo>()
        .map(|info| info.file_size())
        .unwrap_or(file.size);
    if size == 0 || size > MAX_VIDEO_BYTES {
        return Err(format!(
            "{} is {size} bytes; supported runtime file size is 1..={MAX_VIDEO_BYTES} bytes",
            file.display
        ));
    }
    let mut data = vec![0u8; size as usize];
    let mut offset = 0usize;
    while offset < data.len() {
        let read = regular
            .read(&mut data[offset..])
            .map_err(|error| format!("failed reading {}: {error:?}", file.display))?;
        if read == 0 {
            break;
        }
        offset += read;
    }
    data.truncate(offset);
    if data.is_empty() {
        return Err(format!("{} read as empty", file.display));
    }
    Ok((file.display.clone(), data, file.source))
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
        // GetProtocol, not BY_EXCLUSIVE: exclusive opens disconnect the
        // firmware console drivers, which breaks returning to the picker
        // after playback (keyboard/stdout gone, app exits to firmware).
        // SAFETY: handle came from get_handle_for_protocol for this protocol.
        let mut gop = unsafe {
            boot::open_protocol::<GraphicsOutput>(
                OpenProtocolParams {
                    handle,
                    agent: boot::image_handle(),
                    controller: None,
                },
                OpenProtocolAttributes::GetProtocol,
            )
        }
        .map_err(|error| format!("could not open Graphics Output Protocol: {error:?}"))?;
        // Firmware often boots GOP in a 4:3/5:4 default mode (e.g.
        // 1024x768) even on a 16:9 panel, which letterboxes every 16:9
        // video with big black bars. Enumerate modes, log them, and set
        // the largest 16:9 mode up to 1920x1080 (native panel class);
        // fall back to the largest mode overall. Letterboxing then only
        // happens when the source ratio really differs from the screen.
        let mut mode_list = String::new();
        let mut best: Option<(uefi::proto::console::gop::Mode, usize, usize)> = None;
        for mode in gop.modes() {
            let (w, h) = mode.info().resolution();
            if !mode_list.is_empty() { mode_list.push(' '); }
            mode_list.push_str(&format!("{w}x{h}"));
            let is_16_9 = w * 9 == h * 16;
            let score = if is_16_9 && w <= 1920 { w } else if is_16_9 { 1 } else { 0 };
            let better = match &best {
                None => score > 0,
                Some((_, bw, _)) => score > *bw && score > 0,
            };
            if better { best = Some((mode, score, h)); }
        }
        uefi::println!("[gop] modes: {mode_list}");
        if let Some((mode, _, _)) = best {
            let (w, h) = mode.info().resolution();
            if gop.current_mode_info().resolution() != (w, h) {
                match gop.set_mode(&mode) {
                    Ok(()) => uefi::println!("[gop] set mode {w}x{h}"),
                    Err(error) => uefi::println!("[gop] set mode {w}x{h} failed: {error:?}"),
                }
            }
        }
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
        uefi::println!("[v37] framebuffer direct={} stride={fb_stride} screen={screen_width}x{screen_height}", fb_bgr.is_some());
        let black = vec![BltPixel::new(0, 0, 0); screen_width * screen_height];
        gop.blt(BltOp::BufferToVideo {
            buffer: &black,
            src: BltRegion::Full,
            dest: (0, 0),
            dims: (screen_width, screen_height),
        })
        .map_err(|error| format!("could not clear display: {error:?}"))?;
        uefi::println!("[v37] arena prewarm start");
        arena::prewarm(4);
        uefi::println!("[v37] arena ready, starting MP workers...");
        let workers = mp::Workers::start();
        uefi::println!("[v37] MP cores={} workers={} status={}", workers.total_cores, workers.count, workers.status);
        if workers.count > 0 {
            rust_h264::threading::set_executor(mp::submit);
            vp9_mt::set_executor(mp::submit);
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

    /// Clear the whole display. Diagnostic printlns after the initial
    /// clear left console text under the video; call this once playback
    /// is ready so the first frame starts from a clean screen.
    fn clear(&mut self) {
        // Reuse the pixel buffer instead of allocating a fresh
        // full-screen Vec on every picker play.
        if self.pixels.len() != self.screen_width * self.screen_height {
            self.pixels = vec![BltPixel::new(0, 0, 0); self.screen_width * self.screen_height];
        } else {
            self.pixels.fill(BltPixel::new(0, 0, 0));
        }
        let _ = self.gop.blt(BltOp::BufferToVideo {
            buffer: &self.pixels,
            src: BltRegion::Full,
            dest: (0, 0),
            dims: (self.screen_width, self.screen_height),
        });
    }

    fn render(&mut self, frame: &VideoFrame, overlay: Option<&str>) -> Result<(), String> {
        if !matches!(frame.bit_depth, 8 | 10 | 12) {
            return Err(format!(
                "only 8/10/12-bit video is rendered by this player, got {}-bit",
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
            // Full-screen buffer with the aspect-fitted frame letterboxed
            // inside it. Blitting only the fitted rectangle at an offset
            // left console text visible in the bars and depended on the
            // firmware honouring the Blt destination offset; a full-screen
            // Blt at (0,0) always covers the display with correct aspect.
            self.pixels = vec![BltPixel::new(0, 0, 0); self.screen_width * self.screen_height];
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
            None => (
                // SAFETY: offset + target dims are within the screen by
                // construction of the aspect fit above.
                unsafe {
                    self.pixels
                        .as_mut_ptr()
                        .add(self.offset_y * self.screen_width + self.offset_x)
                        .cast::<u32>()
                },
                self.screen_width,
                true,
            ),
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
            chroma_sub_x: matches!(
                frame.chroma_format,
                ChromaFormat::Yuv420 | ChromaFormat::Yuv422
            ),
            chroma_sub_y: matches!(
                frame.chroma_format,
                ChromaFormat::Yuv420 | ChromaFormat::Yuv440
            ),
            bit_depth: frame.bit_depth,
            color_matrix: frame.color_matrix,
            full_range: frame.full_range,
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
        if let Some(text) = overlay {
            draw_overlay(
                &mut self.pixels,
                self.screen_width,
                self.offset_y + self.target_height,
                text,
            );
        }
        let result = self
            .gop
            .blt(BltOp::BufferToVideo {
                buffer: &self.pixels,
                src: BltRegion::SubRectangle {
                    coords: (self.offset_x, self.offset_y),
                    px_stride: self.screen_width,
                },
                // Rectangle Blt, not full-screen: full-screen Blt every
                // frame saturated the BSP (convert+blit over the 16.7ms
                // budget at 1080p60, audio ring looped). Bars were
                // cleared once by clear() before playback.
                dest: (self.offset_x, self.offset_y),
                dims: (self.target_width, self.target_height),
            })
            .map_err(|error| format!("GOP blit failed: {error:?}"));
        let t2 = rdtsc();
        self.blit_us += t2.saturating_sub(t1).saturating_mul(1_000_000) / self.ticks_per_second;
        result
    }
}

/// Tiny 3x5 font overlay bar drawn into the pixel buffer.
fn draw_overlay(pixels: &mut [BltPixel], width: usize, height: usize, text: &str) {
    const GLYPHS: &[(char, [u8; 5])] = &[
        (' ', [0, 0, 0, 0, 0]), ('0', [7, 5, 5, 5, 7]), ('1', [2, 6, 2, 2, 7]),
        ('2', [7, 1, 7, 4, 7]), ('3', [7, 1, 3, 1, 7]), ('4', [5, 5, 7, 1, 1]),
        ('5', [7, 4, 7, 1, 7]), ('6', [7, 4, 7, 5, 7]), ('7', [7, 1, 1, 2, 2]),
        ('8', [7, 5, 7, 5, 7]), ('9', [7, 5, 7, 1, 7]), (':', [0, 2, 0, 2, 0]),
        ('/', [1, 1, 2, 4, 4]), ('%', [5, 1, 2, 4, 5]), ('+', [0, 2, 7, 2, 0]),
        ('-', [0, 0, 7, 0, 0]), ('A', [2, 5, 7, 5, 5]), ('D', [6, 5, 5, 5, 6]),
        ('E', [7, 4, 6, 4, 7]), ('K', [5, 5, 6, 5, 5]), ('L', [4, 4, 4, 4, 7]),
        ('M', [5, 7, 7, 5, 5]), ('O', [2, 5, 5, 5, 2]), ('P', [6, 5, 6, 4, 4]),
        ('S', [3, 4, 2, 1, 6]), ('U', [5, 5, 5, 5, 7]), ('V', [5, 5, 5, 5, 2]),
    ];
    let scale = 3usize;
    let bar_h = 5 * scale + 16;
    if height <= bar_h || width < 40 {
        return;
    }
    let y0 = height - bar_h;
    for y in y0..height {
        for x in 0..width {
            pixels[y * width + x] = BltPixel::new(10, 10, 10);
        }
    }
    let mut cx = 16usize;
    for ch in text.chars() {
        let glyph = GLYPHS.iter().find(|(c, _)| *c == ch).map(|(_, g)| *g)
            .unwrap_or([0; 5]);
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..3 {
                if bits & (1 << (2 - col)) != 0 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let x = cx + col * scale + dx;
                            let y = y0 + 8 + row * scale + dy;
                            if x < width && y < height {
                                pixels[y * width + x] = BltPixel::new(255, 255, 255);
                            }
                        }
                    }
                }
            }
        }
        cx += 4 * scale;
        if cx + 4 * scale >= width {
            break;
        }
    }
}

impl Renderer {
    /// Redraw just the overlay bar (used while paused, no new frame).
    fn show_overlay(&mut self, text: &str) {
        if self.target_width == 0 || self.pixels.is_empty() {
            return;
        }
        draw_overlay(
            &mut self.pixels,
            self.screen_width,
            self.offset_y + self.target_height,
            text,
        );
        let _ = self.gop.blt(BltOp::BufferToVideo {
            buffer: &self.pixels,
            src: BltRegion::SubRectangle {
                coords: (self.offset_x, self.offset_y),
                px_stride: self.screen_width,
            },
            dest: (self.offset_x, self.offset_y),
            dims: (self.target_width, self.target_height),
        });
    }
}

struct Clock {
    ticks_per_second: u64,
    start_ticks: u64,
    paused_at: Option<u64>,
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
            paused_at: None,
        }
    }
    fn start_now(&mut self) {
        self.start_ticks = rdtsc();
    }
    fn elapsed_us(&self) -> u64 {
        self.paused_at
            .unwrap_or_else(rdtsc)
            .saturating_sub(self.start_ticks)
            .saturating_mul(1_000_000)
            / self.ticks_per_second
    }
    fn set_paused(&mut self, pause: bool) {
        if pause && self.paused_at.is_none() {
            self.paused_at = Some(rdtsc());
        } else if !pause {
            if let Some(paused_at) = self.paused_at.take() {
                self.start_ticks += rdtsc().saturating_sub(paused_at);
            }
        }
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

#[derive(Clone, Copy, PartialEq)]
enum Control {
    TogglePause,
    Seek(i64),
    Volume(i32),
    Mute,
    Stop,
}

fn poll_control() -> Option<Control> {
    match read_key() {
        Some(Key::Special(ScanCode::ESCAPE)) => Some(Control::Stop),
        Some(Key::Special(ScanCode::RIGHT)) => Some(Control::Seek(10_000_000)),
        Some(Key::Special(ScanCode::LEFT)) => Some(Control::Seek(-10_000_000)),
        Some(Key::Special(ScanCode::UP)) => Some(Control::Volume(10)),
        Some(Key::Special(ScanCode::DOWN)) => Some(Control::Volume(-10)),
        Some(Key::Printable(ch)) => match char::from(ch) {
            ' ' | 'p' | 'P' => Some(Control::TogglePause),
            'm' | 'M' => Some(Control::Mute),
            _ => None,
        },
        _ => None,
    }
}

fn fmt_time(us: u64) -> String {
    let secs = us / 1_000_000;
    format!("{}:{:02}", secs / 60, secs % 60)
}

fn play_video(
    media: &Media,
    mut audio_device: Option<&mut AudioDevice>,
    mut log: Option<Handle>,
) -> Result<(), String> {
    let mut clock = Clock::calibrate();
    let mut renderer = Renderer::new(clock.ticks_per_second)?;
    if let Some(source) = log {
        let _ = append_audio_log(source, &format!("MP cores={} workers={} status={} screen={}x{}\n", renderer.workers.total_cores, renderer.workers.count, renderer.workers.status, renderer.screen_width, renderer.screen_height));
    }
    let decode_threads = if renderer.workers.count > 0 {
        renderer.workers.total_cores.min(8)
    } else {
        1
    };
    uefi::println!("[v37] frame-threaded decode threads={decode_threads}");
    let video_packets: Vec<_> = media
        .packets
        .iter()
        .filter(|packet| packet.kind == PacketKind::Video)
        .collect();
    if video_packets.is_empty() {
        return Err(String::from("container has no video packets"));
    }
    let mut decoder = video::make_decoder(&media.video_codec, decode_threads)?;
    let mut decode_us: u64 = 0;
    let mut packet_index = 0usize;
    let mut frame_queue: VecDeque<VideoFrame> = VecDeque::new();
    let mut decoder_flushed = false;
    uefi::println!("[v37] pre-decode start");
    while frame_queue.len() < 16 && packet_index < video_packets.len() {
        decode_next_packet(&mut *decoder, video_packets[packet_index], &mut frame_queue)?;
        packet_index += 1;
    }
    if frame_queue.is_empty() {
        decoder.flush();
        while let Some(frame) = decoder.receive_frame() {
            frame_queue.push_back(frame);
        }
        decoder_flushed = true;
    }
    if frame_queue.is_empty() {
        return Err(String::from("video decoder produced no frames"));
    }
    uefi::println!("[v37] pre-decode done queue={} packet={}", frame_queue.len(), packet_index);
    let first_pts_us = frame_queue.front().map(|frame| frame.pts_us).unwrap_or(0);
    // media_time_us = clock.elapsed_us() + offset_us
    let mut offset_us: i64 = first_pts_us;
    let audio_ap = match audio_device.as_deref_mut() {
        Some(device) => device.register_ap_pump(),
        None => false,
    };
    uefi::println!("[v37] audio dedicated AP pump={audio_ap}");
    if let Some(source) = log {
        let _ = append_audio_log(source, &format!("audio_ap_pump={audio_ap}\n"));
    }
    if let Some(device) = audio_device.as_deref_mut() {
        device.start();
        boot::stall(Duration::from_millis(50));
        if let Some(source) = log {
            let _ = append_audio_log(source, &format!("audio start verify {}\n", device.status_line()));
        }
    }
    renderer.clear();
    clock.start_now();
    let mut rendered = 0u64;
    let mut skipped = 0u64;
    let mut last_blit = None;
    let mut next_log_us = 0;
    let mut max_late_us = 0;
    let mut cancelled = false;
    let mut paused = false;
    let mut volume: i32 = 100;
    let mut muted = false;
    let mut overlay: Option<(String, u64)> = None; // text, expiry elapsed_us
    let mut last_progress_us = clock.elapsed_us();
    let mut last_progress_count = 0u64;
    let mut last_seek_target: i64 = -1;
    let mut last_seek_elapsed_us: u64 = 0;
    // After a seek, watchdog stays disarmed until the first new frame
    // renders; 5s without one logs a recovery and recreates the decoder.
    let mut seek_pending_since: Option<u64> = None;
    let mut rendered_at_seek = 0u64;

    'playback: while !frame_queue.is_empty() || packet_index < video_packets.len() || !decoder_flushed {
        // Handle at most one control per iteration; keys also polled in wait.
        let pending = PENDING_CONTROL.swap(0, core::sync::atomic::Ordering::Acquire);
        let pending_control = match pending {
            1 => Some(Control::TogglePause),
            2 => Some(Control::Seek(10_000_000)),
            3 => Some(Control::Seek(-10_000_000)),
            4 => Some(Control::Volume(10)),
            5 => Some(Control::Volume(-10)),
            6 => Some(Control::Mute),
            7 => Some(Control::Stop),
            _ => None,
        };
        if let Some(control) = pending_control.or_else(|| poll_control()) {
            match control {
                Control::Stop => {
                    cancelled = true;
                    break 'playback;
                }
                Control::TogglePause => {
                    paused = !paused;
                    clock.set_paused(paused);
                    if !paused {
                        // Long pause: re-sync watchdog and log timers so
                        // resume is not treated as a stall.
                        last_progress_us = clock.elapsed_us();
                        last_progress_count = rendered + skipped;
                        next_log_us = clock.elapsed_us();
                    }
                    if let Some(device) = audio_device.as_deref_mut() {
                        device.set_paused(paused);
                    }
                    let now = clock.elapsed_us();
                    let media_now = (now as i64 + offset_us).max(0) as u64;
                    let text = if paused {
                        format!("PAUSED {} / {}", fmt_time(media_now), fmt_time(media.duration_us))
                    } else {
                        format!("PLAY {} / {}", fmt_time(media_now), fmt_time(media.duration_us))
                    };
                    renderer.show_overlay(&text);
                    overlay = Some((text, now + 2_000_000));
                    if let Some(source) = log {
                        let _ = append_audio_log(source, &format!("control pause={paused} at_ms={}\n", media_now / 1000));
                    }
                }
                Control::Volume(delta) => {
                    volume = (volume + delta).clamp(0, 100);
                    muted = volume == 0;
                    if let Some(device) = audio_device.as_deref_mut() {
                        device.set_volume(volume as u32);
                    }
                    let text = format!("VOL {volume}%");
                    renderer.show_overlay(&text);
                    overlay = Some((text, clock.elapsed_us() + 2_000_000));
                }
                Control::Mute => {
                    muted = !muted;
                    let effective = if muted { 0 } else { volume };
                    if let Some(device) = audio_device.as_deref_mut() {
                        device.set_volume(effective as u32);
                    }
                    let text = if muted { String::from("MUTED") } else { format!("VOL {volume}%") };
                    renderer.show_overlay(&text);
                    overlay = Some((text, clock.elapsed_us() + 2_000_000));
                }
                Control::Seek(first_delta) => {
                    // Coalesce rapid seeks: drain queued keys and apply
                    // only the accumulated final target, so the decoder is
                    // recreated once, not once per keypress.
                    let mut delta = first_delta;
                    loop {
                        match poll_control() {
                            Some(Control::Seek(more)) => delta += more,
                            Some(other) => {
                                let code = match other {
                                    Control::TogglePause => 1,
                                    Control::Seek(_) => 0,
                                    Control::Volume(d) if d > 0 => 4,
                                    Control::Volume(_) => 5,
                                    Control::Mute => 6,
                                    Control::Stop => 7,
                                };
                                if code != 0 {
                                    PENDING_CONTROL.store(code, core::sync::atomic::Ordering::Release);
                                }
                                break;
                            }
                            None => break,
                        }
                    }
                    let media_now = clock.elapsed_us() as i64 + offset_us;
                    // Clamp 2s before end so end-seek plays out and
                    // finishes cleanly instead of freezing on last frame.
                    let max_target = (media.duration_us as i64 - 2_000_000).max(0);
                    let target = (media_now + delta).clamp(0, max_target);
                    // Debounce repeated seeks to same target (end mashing).
                    let seek_now = clock.elapsed_us();
                    if target == last_seek_target
                        && seek_now.saturating_sub(last_seek_elapsed_us) < 3_000_000
                    {
                        continue 'playback;
                    }
                    last_seek_target = target;
                    last_seek_elapsed_us = seek_now;
                    // Last keyframe at or before target; decode restarts
                    // there and PTS catch-up drops frames before target.
                    let mut key_index = 0usize;
                    for (index, packet) in video_packets.iter().enumerate() {
                        if packet.pts_us > target {
                            break;
                        }
                        if decoder.is_keyframe(packet) {
                            key_index = index;
                        }
                    }
                    let cancelled = mp::quiesce_jobs();
                    decoder.seek_reset()?;
                    frame_queue.clear();
                    decoder_flushed = false;
                    packet_index = key_index;
                    let key_pts = video_packets[key_index].pts_us;
                    offset_us = key_pts - clock.elapsed_us() as i64;
                    seek_pending_since = Some(clock.elapsed_us());
                    rendered_at_seek = rendered;
                    last_progress_us = clock.elapsed_us();
                    last_progress_count = rendered + skipped;
                    if let Some(device) = audio_device.as_deref_mut() {
                        device.seek_to_us(key_pts.max(0) as u64);
                    }
                    let text = format!("SEEK {} / {}", fmt_time(target.max(0) as u64), fmt_time(media.duration_us));
                    renderer.show_overlay(&text);
                    overlay = Some((text, clock.elapsed_us() + 2_000_000));
                    if let Some(source) = log {
                        let _ = append_audio_log(source, &format!("control seek target_ms={} key_ms={} cancelled_jobs={cancelled}\n", target / 1000, key_pts / 1000));
                    }
                    continue 'playback;
                }
            }
        }
        if paused {
            last_progress_us = clock.elapsed_us();
            boot::stall(Duration::from_millis(10));
            continue 'playback;
        }
        // Watchdog arms only after playback actually rendered a frame;
        // v34 could fire before first frame and blank the video.
        if let Some(since) = seek_pending_since {
            if rendered > rendered_at_seek {
                seek_pending_since = None;
                last_progress_us = clock.elapsed_us();
                last_progress_count = rendered + skipped;
            } else if clock.elapsed_us().saturating_sub(since) > 5_000_000
                && packet_index < video_packets.len()
            {
                if let Some(source) = log {
                    let _ = append_audio_log(source, &format!(
                        "seek recovery timeout packet={}/{} queue={} rendered={rendered}\n",
                        packet_index, video_packets.len(), frame_queue.len()));
                }
                let mut key_index = packet_index;
                while key_index < video_packets.len()
                    && !decoder.is_keyframe(video_packets[key_index])
                {
                    key_index += 1;
                }
                if key_index >= video_packets.len() {
                    break 'playback;
                }
                let _ = mp::quiesce_jobs();
                decoder.seek_reset()?;
                frame_queue.clear();
                decoder_flushed = false;
                packet_index = key_index;
                let key_pts = video_packets[key_index].pts_us;
                offset_us = key_pts - clock.elapsed_us() as i64;
                if let Some(device) = audio_device.as_deref_mut() {
                    device.seek_to_us(key_pts.max(0) as u64);
                }
                seek_pending_since = Some(clock.elapsed_us());
                rendered_at_seek = rendered;
                continue 'playback;
            }
        }
        if rendered > 0 && seek_pending_since.is_none() {
            let now_wd = clock.elapsed_us();
            let progress = rendered + skipped;
            if progress != last_progress_count {
                last_progress_count = progress;
                last_progress_us = now_wd;
            } else if now_wd.saturating_sub(last_progress_us) > 3_000_000
                && packet_index < video_packets.len()
            {
                if let Some(source) = log {
                    let _ = append_audio_log(source, &format!(
                        "stall watchdog elapsed_ms={} packet={}/{} queue={} rendered={rendered} skipped={skipped}\n",
                        now_wd / 1000, packet_index, video_packets.len(), frame_queue.len()));
                }
                let mut key_index = packet_index;
                while key_index < video_packets.len()
                    && !decoder.is_keyframe(video_packets[key_index])
                {
                    key_index += 1;
                }
                if key_index >= video_packets.len() {
                    break 'playback;
                }
                let _ = mp::quiesce_jobs();
                decoder.seek_reset()?;
                frame_queue.clear();
                decoder_flushed = false;
                packet_index = key_index;
                let key_pts = video_packets[key_index].pts_us;
                offset_us = key_pts - clock.elapsed_us() as i64;
                if let Some(device) = audio_device.as_deref_mut() {
                    device.seek_to_us(key_pts.max(0) as u64);
                }
                seek_pending_since = Some(clock.elapsed_us());
                rendered_at_seek = rendered;
                last_progress_us = clock.elapsed_us();
                last_progress_count = rendered + skipped;
                continue 'playback;
            }
        }
        while frame_queue.len() < 16 && packet_index < video_packets.len() {
            let decode_t0 = rdtsc();
            decode_next_packet(&mut *decoder, video_packets[packet_index], &mut frame_queue)?;
            decode_us += rdtsc().saturating_sub(decode_t0).saturating_mul(1_000_000)
                / clock.ticks_per_second;
            packet_index += 1;
            if let Some(device) = audio_device.as_deref_mut() {
                device.pump();
            }
            // Esc must work even while decode-filling the queue.
            if poll_control_peek() {
                break;
            }
        }
        if PENDING_CONTROL.load(core::sync::atomic::Ordering::Acquire) != 0 {
            continue 'playback;
        }
        if packet_index >= video_packets.len() && !decoder_flushed {
            decoder.flush();
            while let Some(frame) = decoder.receive_frame() {
                frame_queue.push_back(frame);
            }
            decoder_flushed = true;
            if frame_queue.is_empty() {
                break 'playback;
            }
        }
        let Some(mut frame) = frame_queue.pop_front() else {
            continue 'playback;
        };
        let mut pts_us = frame.pts_us;
        let mut target_us = (pts_us - offset_us).max(0) as u64;
        // Wait until frame time, polling controls; a control key returns
        // early and the frame goes back to the queue front.
        loop {
            let now = clock.elapsed_us();
            if now >= target_us {
                break;
            }
            if let Some(device) = audio_device.as_deref_mut() {
                device.pump();
            }
            if poll_control_peek() {
                frame_queue.push_front(frame);
                continue 'playback;
            }
            boot::stall(Duration::from_micros((target_us - now).min(2_000)));
        }
        // PTS catch-up: drop stale queued frames without convert/blit.
        loop {
            let now = clock.elapsed_us();
            let Some(next) = frame_queue.front() else { break };
            let next_target = (next.pts_us - offset_us).max(0) as u64;
            if next_target <= now {
                skipped += 1;
                frame = frame_queue.pop_front().unwrap();
                pts_us = frame.pts_us;
                target_us = next_target;
            } else {
                break;
            }
        }
        let now = clock.elapsed_us();
        max_late_us = max_late_us.max(now.saturating_sub(target_us));
        if presentation::should_skip(now, target_us, last_blit, !frame_queue.is_empty()) {
            skipped += 1;
            continue 'playback;
        }
        let overlay_text = match &overlay {
            Some((text, expiry)) if now < *expiry || paused => Some(text.as_str()),
            _ => None,
        };
        renderer.render(&frame, overlay_text)?;
        last_blit = Some(now);
        rendered += 1;
        if let Some(device) = audio_device.as_deref_mut() {
            device.pump();
        }
        if let Some(source) = log {
            if now >= next_log_us {
                let line = format!(
                    "video {}x{} elapsed_ms={} pts_ms={} rendered={rendered} skipped={skipped} max_late_ms={} cores={} workers={} decode_ms={} convert_ms={} blit_ms={}\n",
                    frame.width, frame.height, now / 1000, pts_us.max(0) / 1000, max_late_us / 1000,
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
    uefi::println!("Playback finished: {rendered} frames rendered, {skipped} skipped. Returning to file picker...");
    boot::stall(Duration::from_secs(1));
    Ok(())
}

/// True when a control key is waiting. The key is consumed into a
/// one-slot buffer so the main loop handles it next iteration.
static PENDING_CONTROL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

fn poll_control_peek() -> bool {
    if let Some(control) = poll_control() {
        let code = match control {
            Control::TogglePause => 1,
            Control::Seek(d) if d > 0 => 2,
            Control::Seek(_) => 3,
            Control::Volume(d) if d > 0 => 4,
            Control::Volume(_) => 5,
            Control::Mute => 6,
            Control::Stop => 7,
        };
        PENDING_CONTROL.store(code, core::sync::atomic::Ordering::Release);
        true
    } else {
        false
    }
}

fn decode_next_packet(
    decoder: &mut dyn video::VideoDecoder,
    packet: &media::Packet,
    frame_queue: &mut VecDeque<VideoFrame>,
) -> Result<(), String> {
    decoder.send_packet(packet)?;
    while let Some(frame) = decoder.receive_frame() {
        frame_queue.push_back(frame);
    }
    Ok(())
}
