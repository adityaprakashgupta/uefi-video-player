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
mod vcn_probe;
mod video;

use alloc::{collections::VecDeque, format, string::{String, ToString}, vec, vec::Vec};
use core::arch::asm;
use core::time::Duration;

use uefi::boot::{self, OpenProtocolAttributes, OpenProtocolParams, SearchType};
use uefi::prelude::*;
use uefi::proto::console::gop::{BltOp, BltPixel, BltRegion, GraphicsOutput, PixelFormat};
use uefi::proto::console::text::{Color, Key, ScanCode};
use uefi::proto::media::file::{File, FileAttribute, FileInfo, FileMode, FileType};
use uefi::proto::media::fs::SimpleFileSystem;
use uefi::{cstr16, CString16};

use ac97::Ac97;
use hda::Hda;
use media::{Media, Packet, PacketKind, PacketSource};
use video::{ChromaFormat, VideoFrame};

/// Seconds of audio decoded ahead of the DAC into the PCM ring.
const AUDIO_LOOKAHEAD_FRAMES: u64 = 48_000 * 4;

#[entry]
fn main() -> Status {
    let _simd_mode = enable_sse_avx();
    if uefi::helpers::init().is_err() {
        return Status::ABORTED;
    }
    // OS-style memory ownership: read the firmware memory map and
    // claim an 8-12 GiB pool upfront (leaving firmware a reserve),
    // before the picker or any file load. Every Rust allocation is
    // then served by our own allocator; AP cores never call Boot
    // Services, and the playback epoch resets between files so
    // fragmentation cannot accumulate across plays.
    arena::init_pool();
    // Firmware arms a 5-minute watchdog before starting a boot option.
    // A picker session plus a long video exceeds it, and expiry resets
    // the machine mid-playback (video freezes, audio loops in the DMA
    // ring, then Windows boots). Disable it for the whole session.
    let _ = boot::set_watchdog_timer(0, 0x10000, None);
    // No GOP mode set anywhere: firmware native mode only, exactly as
    // the pre-picker build. Setting a mode dropped this firmware to a
    // low-resolution letterboxed mode for picker and video alike.
    match run_on_large_stack() {
        Ok(()) => {
            // Hand the 8-12 GiB pool back before returning. Leaving
            // it allocated as LOADER_DATA means the firmware boot
            // manager resumes with almost no conventional memory
            // and Esc from the picker froze instead of returning
            // to the boot menu. No allocation may happen after
            // this: the allocator falls back to the bootstrap
            // region once the pool is released.
            arena::release_pool();
            // Do not return SUCCESS to the boot manager: on this
            // firmware a successful return from a boot-menu entry
            // stops boot processing on a blank screen with just a
            // cursor instead of moving on to the next boot option
            // (Windows). A warm reset re-enters the normal boot
            // order, which boots Windows exactly as it did before
            // the pendrive was picked from the boot menu. This is
            // the original underscore fix; returning an error
            // instead left the same underscore screen up.
            uefi::runtime::reset(uefi::runtime::ResetType::WARM, Status::SUCCESS, None);
        }
        Err(_message) => {
            // No stdout writes anywhere: uefi::println! panics when the
            // console write fails, which is how playback ended in a
            // "Failed to write to stdout" panic. Errors go to the log.
            boot::stall(Duration::from_secs(10));
            arena::release_pool();
            Status::ABORTED
        }
    }
}

extern "C" fn run_entry() -> usize {
    usize::from(run().is_ok())
}

/// Run the whole player on a 32 MiB stack. The UEFI specification
/// only guarantees a 128 KiB BSP stack, while rav1d context
/// construction and frame init use well over that (host-check with
/// a 128 KiB main stack aborts with stack overflow on the 1080p
/// AV1 test file). On the laptop that overflow hit the firmware
/// guard page during AV1 prefill: blank screen, no frame, while
/// every other codec played. The AP tile workers already have
/// their own large stacks; the BSP now does too.
fn run_on_large_stack() -> Result<(), String> {
    const STACK_BYTES: usize = 32 * 1024 * 1024;
    let stack = boot::allocate_pages(
        boot::AllocateType::AnyPages,
        boot::MemoryType::LOADER_DATA,
        STACK_BYTES / 4096,
    )
    .map_err(|_| String::from("could not allocate main stack"))?;
    let top = (stack.as_ptr() as usize + STACK_BYTES) & !0xf;
    let ok: usize;
    // SAFETY: top is inside the live stack allocation; run_entry
    // returns normally and the firmware stack is restored from r10 before anything touches it again. Microsoft
    // x64 ABI: 32-byte shadow space, rax/rcx/rdx/r8-r11 caller-saved.
    unsafe {
        asm!(
            "mov r10, rsp",
            "mov rsp, r8",
            "sub rsp, 32",
            "call r9",
            "mov rsp, r10",
            in("r8") top,
            in("r9") run_entry as usize,
            out("rax") ok,
            lateout("rcx") _,
            lateout("rdx") _,
            lateout("r8") _,
            lateout("r9") _,
            lateout("r10") _,
            lateout("r11") _,
        );
    }
    let _ = unsafe { boot::free_pages(stack, STACK_BYTES / 4096) };
    if ok != 0 {
        Ok(())
    } else {
        Err(String::from("player failed"))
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

/// Panic handler that never touches stdout. The uefi crate handler
/// prints through the console and itself panicked with "Failed to
/// write to stdout" once GOP had taken over the display.
static PANIC_FILE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static PANIC_FILE_LEN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static PANIC_LINE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static HEARTBEAT_SOURCE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static HEARTBEAT_BSP_APIC: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(u32::MAX);

fn condvar_heartbeat() {
    use core::sync::atomic::Ordering;
    // SAFETY: CPUID leaf 1 is available on every x86_64.
    let apic = unsafe { core::arch::x86_64::__cpuid(1).ebx >> 24 };
    if apic != HEARTBEAT_BSP_APIC.load(Ordering::Acquire) {
        return;
    }
    let source = HEARTBEAT_SOURCE.load(Ordering::Acquire);
    if source == 0 {
        return;
    }
    // SAFETY: registered from a live log Handle in play_video.
    let source: Handle = unsafe { core::mem::transmute(source) };
    let panic_file = PANIC_FILE.load(Ordering::Acquire);
    let panic_text = if panic_file == 0 {
        String::from("none")
    } else {
        // SAFETY: panic handler stores a &'static str pointer+len packed below.
        let len = PANIC_FILE_LEN.load(Ordering::Acquire);
        let ptr = panic_file as *const u8;
        let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
        format!("{}:{}", String::from_utf8_lossy(bytes), PANIC_LINE.load(Ordering::Acquire))
    };
    let snap = arena::snapshot();
    let _ = append_audio_log(source, &format!(
        "heartbeat claimed={} cond_waits={} cond_notifies={} arena_reserve_chunks={} panic={}\n",
        mp::rav1d_claimed_count(),
        rav1d::shim::parking_lot::COND_WAITS.load(Ordering::Relaxed),
        rav1d::shim::parking_lot::COND_NOTIFIES.load(Ordering::Relaxed),
        snap.reserve_chunks,
        panic_text,
    ));
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    use core::sync::atomic::Ordering;
    if let Some(location) = info.location() {
        let file = location.file();
        PANIC_FILE_LEN.store(file.len(), Ordering::Release);
        PANIC_FILE.store(file.as_ptr() as usize, Ordering::Release);
        PANIC_LINE.store(location.line(), Ordering::Release);
    }
    loop {
        // SAFETY: halt until interrupt; nothing else is safe here.
        unsafe { asm!("hlt", options(nomem, nostack)) };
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
    fn queued_frame(&self) -> u64 {
        match self {
            Self::Hda(device) => device.queued_frame(),
            Self::Ac97(device) => device.queued_frame(),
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
    // The picker file list lives for the whole session: allocate it
    // in the permanent region, outside the per-play epoch.
    arena::set_permanent_mode(true);
    let files = scan_video_files();
    arena::set_permanent_mode(false);
    if let Some(first) = files.first() {
        let arena = arena::snapshot();
        let _ = append_audio_log(
            first.source,
            &format!(
                "memory pool_mib={} conventional_mib={} firmware_reserve_mib={} permanent_mib={} permanent_used_kib={} epoch_cursor_mib={} live_allocations={} alloc_failures={}\n",
                arena.pool_bytes / (1024 * 1024),
                arena.conventional_bytes / (1024 * 1024),
                arena.firmware_reserve_bytes / (1024 * 1024),
                arena.permanent_bytes / (1024 * 1024),
                arena.permanent_used / 1024,
                arena.epoch_cursor_bytes / (1024 * 1024),
                arena.live_allocations,
                arena.alloc_failures
            ),
        );
    }
    if let Some(first) = files.first() {
        // GPU VCN PoC. This deliberately runs before the picker so
        // one boot records the whole bring-up, but every stage now
        // flushes heartbeat lines as it goes: the stage-4 build
        // appeared to hang with only the memory-pool line in the
        // log because the probe used to buffer its entire log in a
        // String and append it only after returning.
        let _ = append_audio_log(first.source, "vcn-probe heartbeat main before-firmware-read\n");
        let firmware = read_firmware_file(first.source, "GREEN_SARDINE_VCN.BIN");
        let sdma_firmware = read_firmware_file(first.source, "GREEN_SARDINE_SDMA.BIN");
        let _ = append_audio_log(first.source, "vcn-probe heartbeat main firmware-read-done\n");
        vcn_probe::probe_log(firmware.as_deref(), sdma_firmware.as_deref(), &mut |chunk| {
            let _ = append_audio_log(first.source, chunk);
        });
    }
    if files.is_empty() {
        return Err(String::from(
            "no MP4/MKV/WEBM/AVI file found in filesystem root or TEST folder",
        ));
    }
    if files.len() == 1 {
        // Single file: original behaviour, play it directly.
        return play_file(&files[0]);
    }
    let mut selected = 0usize;
    let mut notice: Option<String> = None;
    loop {
        match pick_file(&files, &mut selected, notice.as_deref(), files[0].source) {
            Some(index) => {
                let file = &files[index];
                let _ = append_audio_log(
                    file.source,
                    &format!("\n=== PLAY {} ({} bytes) ===\n", file.display, file.size),
                );
                let result = play_file(file);
                let hw_log = vcn_probe::take_hw_log();
                if !hw_log.is_empty() {
                    let _ = append_audio_log(file.source, &hw_log);
                }
                // Workers, decoder and audio are stopped inside
                // play_file. Wait for any AV1 slot or job to drain,
                // then reset the playback epoch: fragmentation from
                // this codec cannot starve the next file. Live
                // allocations (picker, codec tables, the error
                // string below) are survivor-reserved by the reset.
                mp::clear_audio_pump();
                for _ in 0..500 {
                    if mp::rav1d_claimed_count() == 0 && mp::active_jobs() == 0 {
                        break;
                    }
                    boot::stall(Duration::from_millis(10));
                }
                let arena = if mp::rav1d_claimed_count() == 0 && mp::active_jobs() == 0 {
                    arena::reset_between_plays()
                } else {
                    arena::reset_skipped()
                };
                let _ = append_audio_log(
                    file.source,
                    &format!(
                        "memory reset skipped={} pool_mib={} survivor_segments={} survivor_kib={} alloc_failures={}\n",
                        arena.skipped,
                        arena.reserve_bytes / (1024 * 1024),
                        arena.survivor_segments,
                        arena.survivor_bytes / 1024,
                        arena.alloc_failures
                    ),
                );
                arena::set_permanent_mode(true);
                notice = match result {
                    Ok(()) => None,
                    Err(message) => {
                        let _ = append_audio_log(
                            file.source,
                            &format!("play error {}: {message}\n", file.display),
                        );
                        Some(format!("Error playing {}: {message}", file.display))
                    }
                };
                arena::set_permanent_mode(false);
            }
            None => {
                // Esc: exit to firmware. Every AP must be out of
                // this image's code before it returns, otherwise
                // the firmware unloads/reuses the image while an
                // AP still executes it and the machine freezes
                // instead of showing the boot menu. Workers stop
                // at the end of each play, but stop() only waited
                // a bounded time, so drain again here and log the
                // counts as evidence.
                mp::clear_audio_pump();
                mp::quiesce_jobs();
                for _ in 0..1000 {
                    if mp::rav1d_claimed_count() == 0
                        && mp::active_jobs() == 0
                        && mp::workers_exited() >= mp::workers_started()
                    {
                        break;
                    }
                    boot::stall(Duration::from_millis(10));
                }
                let _ = append_audio_log(
                    files[0].source,
                    &format!(
                        "exit esc workers_started={} workers_exited={} rav1d_claimed={} active_jobs={} warm reset to boot order\n",
                        mp::workers_started(),
                        mp::workers_exited(),
                        mp::rav1d_claimed_count(),
                        mp::active_jobs()
                    ),
                );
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

/// Clear every pixel before the picker draws. The text grid does not
/// cover the whole framebuffer (right margin, bottom strip, and the
/// last column the picker deliberately avoids), so blanking text
/// rows alone leaves the video's last frame visible around the menu.
///
/// Deliberately not BltOp::VideoFill: that was the suspect when the
/// picker froze on return from playback, and it is the one GOP path
/// playback itself never exercises. The direct framebuffer fill
/// makes no firmware call at all; the BltOnly/Bitmask fallback uses
/// BufferToVideo strips, the same Blt operation the renderer already
/// runs every frame. Start/done log lines bracket the clear so a
/// freeze here leaves evidence instead of a guess.
fn clear_screen_gop(log_source: Handle) {
    let Ok(handle) = boot::get_handle_for_protocol::<GraphicsOutput>() else {
        let _ = append_audio_log(log_source, "picker clear skipped: no GOP handle\n");
        return;
    };
    // SAFETY: handle came from get_handle_for_protocol for this protocol.
    let Ok(mut gop) = (unsafe {
        boot::open_protocol::<GraphicsOutput>(
            OpenProtocolParams { handle, agent: boot::image_handle(), controller: None },
            OpenProtocolAttributes::GetProtocol,
        )
    }) else {
        let _ = append_audio_log(log_source, "picker clear skipped: GOP open failed\n");
        return;
    };
    let mode = gop.current_mode_info();
    let (w, h) = mode.resolution();
    let stride = mode.stride();
    let format = mode.pixel_format();
    let _ = append_audio_log(
        log_source,
        &format!("picker clear start {w}x{h} stride={stride} format={format:?}\n"),
    );
    let method = match format {
        PixelFormat::Rgb | PixelFormat::Bgr => {
            // Zero is black in both 32-bit formats (reserved byte 0).
            // Volatile writes: the framebuffer is device memory.
            let base = gop.frame_buffer().as_mut_ptr().cast::<u32>();
            for y in 0..h {
                // SAFETY: y < h and x < w <= stride, so the offset is
                // inside the framebuffer the mode describes.
                let row = unsafe { base.add(y * stride) };
                for x in 0..w {
                    unsafe { core::ptr::write_volatile(row.add(x), 0) };
                }
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            "framebuffer"
        }
        _ => {
            // BltOnly / Bitmask: no direct framebuffer. Black strips
            // through BufferToVideo, reusing one small buffer instead
            // of a full-screen allocation.
            const STRIP_ROWS: usize = 64;
            let strip = vec![BltPixel::new(0, 0, 0); w * STRIP_ROWS];
            let mut y = 0;
            while y < h {
                let rows = STRIP_ROWS.min(h - y);
                let _ = gop.blt(BltOp::BufferToVideo {
                    buffer: &strip[..w * rows],
                    src: BltRegion::Full,
                    dest: (0, y),
                    dims: (w, rows),
                });
                y += rows;
            }
            "blt-strips"
        }
    };
    let _ = append_audio_log(log_source, &format!("picker clear done method={method}\n"));
}

fn pick_file(files: &[VideoFile], selected: &mut usize, notice: Option<&str>, log_source: Handle) -> Option<usize> {
    // Re-assert the watchdog disable on every picker entry and log
    // the result: the entry-point call's status was ignored, and an
    // idle picker froze after two long plays (~270 s of playback,
    // right at the firmware 5-minute watchdog). If this firmware
    // re-arms it or the first disable failed, this catches it.
    let watchdog = boot::set_watchdog_timer(0, 0x10000, None);
    let _ = append_audio_log(
        log_source,
        &format!(
            "picker enter watchdog_off={} workers_started={} workers_exited={} rav1d_claimed={} active_jobs={}\n",
            watchdog.is_ok(),
            mp::workers_started(),
            mp::workers_exited(),
            mp::rav1d_claimed_count(),
            mp::active_jobs()
        ),
    );
    // Drain keys queued during playback (including the Esc that stopped
    // it) so they cannot immediately exit the picker.
    for _ in 0..64 {
        if read_key().is_none() {
            break;
        }
    }
    let _ = append_audio_log(log_source, "picker keys drained\n");
    // Draw exactly inside the console's real text grid. The previous
    // draw padded every line to 160 chars and blanked rows up to 50
    // regardless of the mode: on an 80-column / 25-row console each
    // line wrapped onto the next rows and the blanking scrolled the
    // screen, which is the bounce and overlap seen after the GOP
    // clear was removed. Padding to columns-1 also avoids the last
    // cell, whose write scrolls some firmware consoles.
    let (cols, rows) = uefi::system::with_stdout(|stdout| {
        let _ = stdout.set_color(Color::White, Color::Black);
        let _ = stdout.enable_cursor(false);
        match stdout.current_mode() {
            Ok(Some(mode)) => (mode.columns(), mode.rows()),
            _ => (80, 25),
        }
    });
    let cols = cols.clamp(40, 240);
    let rows = rows.clamp(10, 80);
    const LIST_ROW: usize = 3;
    let page = 18usize.min(rows.saturating_sub(LIST_ROW + 3)).max(1);
    fn draw_line(row: usize, text: &str, cols: usize) {
        use core::fmt::Write as _;
        let width = cols - 1;
        let mut line = String::new();
        for ch in text.chars().take(width) {
            line.push(ch);
        }
        while line.chars().count() < width {
            line.push(' ');
        }
        uefi::system::with_stdout(|stdout| {
            let _ = stdout.set_cursor_position(0, row);
            let _ = write!(stdout, "{line}");
            let _ = stdout.set_cursor_position(0, row);
        });
    }
    let page_start = |selected: usize| {
        selected.saturating_sub(page - 1).min(files.len().saturating_sub(page))
    };
    let line_for = |index: usize, selected: usize| {
        let file = &files[index];
        let cursor = if index == selected { ">" } else { " " };
        if file.size >= 1_000_000_000 {
            format!("{cursor} {:<40} {:>8.2} GB", file.display, file.size as f64 / 1_000_000_000.0)
        } else {
            format!("{cursor} {:<40} {:>8.1} MB", file.display, file.size as f64 / 1_000_000.0)
        }
    };
    let draw_all = |selected: usize| {
        draw_line(0, "UEFI Video Player - select a file", cols);
        draw_line(1, "Up/Down: move | Enter: play | Esc: exit", cols);
        draw_line(2, "", cols);
        let start = page_start(selected);
        for slot in 0..page {
            let index = start + slot;
            if index < files.len() {
                draw_line(LIST_ROW + slot, &line_for(index, selected), cols);
            } else {
                draw_line(LIST_ROW + slot, "", cols);
            }
        }
        draw_line(LIST_ROW + page, &format!("{} file(s)", files.len()), cols);
        draw_line(LIST_ROW + page + 1, notice.unwrap_or(""), cols);
        for row in LIST_ROW + page + 2..rows {
            draw_line(row, "", cols);
        }
    };
    // Full-pixel clear first so no last-frame remnants survive
    // outside the text grid, then draw the menu over it. Only on
    // picker entry: page changes redraw text rows, which already
    // blank every row they touch.
    clear_screen_gop(log_source);
    draw_all(*selected);
    let _ = append_audio_log(
        log_source,
        &format!("picker drawn cols={cols} rows={rows} page={page}\n"),
    );
    // Idle loop: poll keys, and every ~10 s re-disable the watchdog
    // and leave a heartbeat in the log, so an idle freeze shows
    // exactly how long the picker stayed alive and whether the
    // watchdog disable is being accepted.
    let mut idle_polls = 0u32;
    let mut heartbeats = 0u32;
    let result = loop {
        match read_key() {
            Some(Key::Special(ScanCode::ESCAPE)) => break None,
            Some(Key::Special(direction @ (ScanCode::UP | ScanCode::DOWN))) => {
                idle_polls = 0;
                let old = *selected;
                let old_start = page_start(old);
                *selected = if direction == ScanCode::UP {
                    old.checked_sub(1).unwrap_or(files.len() - 1)
                } else {
                    (old + 1) % files.len()
                };
                if page_start(*selected) == old_start {
                    draw_line(LIST_ROW + old - old_start, &line_for(old, *selected), cols);
                    draw_line(LIST_ROW + *selected - old_start, &line_for(*selected, *selected), cols);
                } else {
                    draw_all(*selected);
                }
            }
            Some(Key::Printable(ch)) if matches!(char::from(ch), '\r' | '\n') => {
                break Some(*selected);
            }
            _ => {
                idle_polls += 1;
                if idle_polls >= 500 {
                    idle_polls = 0;
                    heartbeats += 1;
                    let watchdog = boot::set_watchdog_timer(0, 0x10000, None);
                    let _ = append_audio_log(
                        log_source,
                        &format!(
                            "picker idle heartbeat={heartbeats} watchdog_off={}\n",
                            watchdog.is_ok()
                        ),
                    );
                }
                boot::stall(Duration::from_millis(20));
            }
        }
    };
    if result.is_none() {
        // Esc exit: restore the console the firmware boot manager
        // expects. The picker set white-on-black, hid the cursor
        // and cleared the framebuffer directly behind the text
        // console's back; returning without a console clear left
        // the firmware with a stale screen it never repainted,
        // which looked like a freeze on the menu. Clear is only
        // done here, never during the session: on this firmware
        // it drops the GOP mode, which is fine on the way out.
        let _ = append_audio_log(log_source, "picker esc, restoring console\n");
        uefi::system::with_stdout(|stdout| {
            let _ = stdout.set_color(Color::LightGray, Color::Black);
            let _ = stdout.enable_cursor(true);
            let _ = stdout.clear();
        });
        let _ = append_audio_log(log_source, "picker esc console restored\n");
    } else {
        uefi::system::with_stdout(|stdout| {
            let _ = stdout.enable_cursor(true);
        });
    }
    result
}

fn play_file(file: &VideoFile) -> Result<(), String> {
    // Streaming playback: the file stays open on disk, the
    // container is indexed (packet metadata only), and packets are
    // read on demand. File size no longer bounds memory, so there
    // is no size cap; a multi-hour movie plays from the same
    // bounded buffers as a short clip.
    let (filename, mut source, log_source) = open_video_file(file)?;
    let file_bytes = source.len();
    marker(log_source, "[stream] index start");
    let index_start_ticks = rdtsc();
    // Lazy index: an MKV movie is walked only far enough to
    // start (tracks, Cues, first seconds); the rest indexes in
    // the background during playback and far seeks jump through
    // the Cues. Scanning every Block header of a 163-minute
    // movie first cost ~10 s before the beep.
    let (mut media, mut indexer) = container::demux_lazy(&mut source, &filename)?;
    let index_ticks = rdtsc().saturating_sub(index_start_ticks);
    let index_done = indexer.as_ref().is_none_or(|indexer| indexer.is_done());
    marker(
        log_source,
        &format!(
            "[stream] index done ticks={index_ticks} reads={} read_bytes={} packets={} cues={} lazy={}",
            media.index_reads,
            media.index_read_bytes,
            media.packets.len(),
            indexer.as_ref().map_or(0, |indexer| indexer.cues()),
            !index_done
        ),
    );
    let ring = audio::PcmRing::new();
    let mut producer = match audio::AudioProducer::new(&media, ring.clone(), index_done) {
        Ok(producer) => producer,
        Err(error) => {
            marker(log_source, &format!("[stream] audio unavailable: {error}"));
            None
        }
    };
    if let Some(p) = &mut producer {
        // Prefill a few seconds so the DMA ring starts full. If the
        // first packets produce no PCM (decoder priming), keep
        // going until some audio exists or the track ends.
        let mut target = AUDIO_LOOKAHEAD_FRAMES;
        loop {
            if let Err(error) = p.fill_until(&media, &mut source, target, index_done, usize::MAX) {
                marker(log_source, &format!("[stream] audio prefill failed: {error}"));
                producer = None;
                break;
            }
            if p.decoded_any() || p.is_eof() || target > 48_000 * 30 {
                break;
            }
            target += AUDIO_LOOKAHEAD_FRAMES;
        }
        if producer.as_ref().is_some_and(|p| !p.decoded_any()) {
            marker(log_source, "[stream] audio produced no PCM, video only");
            producer = None;
        }
    }
    let mut report = format!(
        "\n--- STREAMING ---\n{filename} bytes={file_bytes} duration_us={}\n{} packets={} video_packets={} audio_packets={} index_bytes={}\n",
        media.duration_us,
        media.description,
        media.packets.len(),
        media.video_packet_count(),
        media.audio_packet_count(),
        media.packets.len() * core::mem::size_of::<Packet>(),
    );
    marker(log_source, "[stream] HDA init start");
    let mut audio_device = if producer.is_some() {
        match Hda::new(ring.clone()) {
            Ok(device) => {
                report.push_str(&device.description);
                Some(AudioDevice::Hda(device))
            }
            Err(diagnostics) => {
                if !diagnostics.is_empty() {
                    report.push_str(&format!("HD Audio setup failed:\n{diagnostics}"));
                }
                Ac97::new(ring.clone()).map(AudioDevice::Ac97)
            }
        }
    } else {
        None
    };
    if audio_device.is_none() {
        producer = None;
    }
    match &audio_device {
        Some(AudioDevice::Hda(_)) => {}
        Some(AudioDevice::Ac97(_)) => {
            report.push_str("\nAC97 selected");
        }
        None => {
            report.push_str("\nVideo only");
        }
    }
    marker(log_source, "[stream] HDA init done");
    report.push('\n');
    let logging = append_audio_log(log_source, &report).is_some();
    marker(log_source, "[stream] playback start");
    let result = play_video(
        &mut media,
        &mut indexer,
        &filename,
        &mut source,
        producer.as_mut(),
        audio_device.as_mut(),
        logging.then_some(log_source),
    );
    if logging {
        if let Err(error) = &result {
            let _ = append_audio_log(log_source, &format!("playback error: {error}\n"));
        }
        if let Some(AudioDevice::Hda(device)) = &audio_device {
            let _ = append_audio_log(log_source, &device.playback_status());
        }
    }
    result
}

fn marker(source: Handle, text: &str) {
    // Log file only; diagnostics on screen flashed between picker and
    // playback and showed under the video.
    let _ = append_audio_log(source, &format!("{text}\n"));
}

// The supplied USB log file opts in. Never create files or scan other volumes
// for a log, and leave unrelated files with the same name untouched.
fn append_audio_log(source: Handle, message: &str) -> Option<()> {
    const HEADER: &[u8] = b"UEFI-VIDEO-HDA37";
    // GetProtocol, not exclusive: the media file stays open on
    // this volume for the whole playback, and an exclusive open
    // would disconnect the filesystem driver under it.
    // SAFETY: source came from locate_handle_buffer for this protocol.
    let mut fs = unsafe {
        boot::open_protocol::<SimpleFileSystem>(
            OpenProtocolParams {
                handle: source,
                agent: boot::image_handle(),
                controller: None,
            },
            OpenProtocolAttributes::GetProtocol,
        )
    }
    .ok()?;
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
    // A fresh-boot stub written before a test restart is also an
    // opt-in: it is a single short line starting with "fresh boot".
    // Without this, a stub that omits the magic header silently
    // discards every log line for the whole boot, which looks
    // exactly like the probe never ran.
    const FRESH_STUB: &[u8] = b"fresh boot";
    let file_size = log.get_boxed_info::<FileInfo>().ok()?.file_size();
    let mut header = [0; HEADER.len()];
    let read = log.read(&mut header).ok()?;
    let opted_in = (read == HEADER.len() && header == HEADER)
        || (file_size <= 64 && read >= FRESH_STUB.len() && &header[..FRESH_STUB.len()] == FRESH_STUB);
    if !opted_in || file_size + message.len() as u64 > 1024 * 1024 {
        return None;
    }
    log.set_position(u64::MAX).ok()?;
    log.write(message.as_bytes()).ok()?;
    log.flush().ok()
}

/// Read a user-supplied GPU firmware file from the boot volume
/// root. Firmware blobs are never committed to the repo; the
/// VCN and SDMA files live on the pendrive next to the videos.
fn read_firmware_file(source: Handle, name: &str) -> Option<Vec<u8>> {
    let mut fs = unsafe {
        boot::open_protocol::<SimpleFileSystem>(
            OpenProtocolParams { handle: source, agent: boot::image_handle(), controller: None },
            OpenProtocolAttributes::GetProtocol,
        )
    }.ok()?;
    let mut root = fs.open_volume().ok()?;
    let handle = match name {
        "GREEN_SARDINE_VCN.BIN" => root.open(cstr16!("GREEN_SARDINE_VCN.BIN"), FileMode::Read, FileAttribute::empty()).ok()?,
        "GREEN_SARDINE_SDMA.BIN" => root.open(cstr16!("GREEN_SARDINE_SDMA.BIN"), FileMode::Read, FileAttribute::empty()).ok()?,
        _ => return None,
    };
    let FileType::Regular(mut file) = handle.into_type().ok()? else { return None };
    let size = file.get_boxed_info::<FileInfo>().ok()?.file_size() as usize;
    if size == 0 || size > 1024 * 1024 { return None; }
    let mut buf = alloc::vec![0u8; size];
    let mut done = 0;
    while done < size {
        let n = file.read(&mut buf[done..]).ok()?;
        if n == 0 { return None; }
        done += n;
    }
    Some(buf)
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
            if !is_dir && is_video_name(name) && *size > 0 {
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

/// The media file kept open on disk for streaming reads. Reads
/// are by absolute offset, so video and audio packet loads
/// interleave on the one handle; only the packet being decoded
/// is in RAM. The handle position is tracked so a read that
/// continues where the previous one ended (container indexing
/// walks headers forward; a short firmware read resumes in
/// `read_exact_at`) skips the `set_position` call: on FAT
/// firmware a seek can walk the cluster chain, and indexing a
/// long movie issues hundreds of thousands of reads.
struct UefiSource {
    file: uefi::proto::media::file::RegularFile,
    len: u64,
    /// Offset the file handle is positioned at, when known.
    position: Option<u64>,
}

impl PacketSource for UefiSource {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
        if buf.is_empty() || offset >= self.len {
            return Ok(0);
        }
        if self.position != Some(offset) {
            self.file
                .set_position(offset)
                .map_err(|error| format!("file seek to {offset} failed: {error:?}"))?;
            self.position = Some(offset);
        }
        let read = self
            .file
            .read(buf)
            .map_err(|error| format!("file read at {offset} failed: {error:?}"))?;
        self.position = Some(offset + read as u64);
        Ok(read)
    }
}

fn open_video_file(file: &VideoFile) -> Result<(String, UefiSource, Handle), String> {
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
    if size == 0 {
        return Err(format!("{} is empty", file.display));
    }
    // No size cap: playback streams packets from disk, so a
    // multi-gigabyte movie is fine. FAT32 itself caps a file at
    // 4 GiB; exFAT/NTFS volumes can hold larger ones.
    Ok((
        file.display.clone(),
        UefiSource { file: regular, len: size, position: None },
        file.source,
    ))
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
    /// Last frame without OSD, snapshotted only while the OSD
    /// is visible so paused redraws/toggles restore cleanly.
    clean_pixels: Vec<BltPixel>,
    /// clean_pixels holds the last frame without OSD.
    clean_valid: bool,
    fb_base: *mut u8,
    fb_stride: usize,
    fb_bgr: Option<bool>,
    workers: mp::Workers,
    ticks_per_second: u64,
    convert_us: u64,
    present_us: u64,
    osd_us: u64,
    copy_us: u64,
    blit_us: u64,
    gop_modes: String,
}

impl Renderer {
    /// How frames reach the screen, for the log and stats:
    /// double-buffered convert+OSD composite in RAM with a
    /// parallel present copy, or the firmware Blt copy when
    /// the GOP mode has no framebuffer.
    fn present_mode(&self) -> &'static str {
        if self.fb_bgr.is_some() {
            "double-buffer-parallel"
        } else {
            "gop-blit"
        }
    }

    /// Snapshot the clean backbuffer regions the OSD can
    /// touch (stats panel at the top, control bar at the
    /// bottom) before compositing. The OSD never draws
    /// outside the top 192 rows (12 stats lines) or the
    /// bottom 96 rows (full bar), so copying the whole
    /// 8 MiB frame every OSD-visible frame was pure waste;
    /// the region copy is ~2.2 MiB at 1080p on the BSP.
    /// Small frames where the regions would overlap keep
    /// the full-frame copy.
    fn snapshot_clean(&mut self) {
        if self.clean_pixels.len() != self.pixels.len() {
            self.clean_pixels = vec![BltPixel::new(0, 0, 0); self.pixels.len()];
        }
        let (top, bottom) = Self::osd_regions(self.target_height);
        let width = self.target_width;
        self.clean_pixels[..top * width].copy_from_slice(&self.pixels[..top * width]);
        let bar_start = (self.target_height - bottom) * width;
        self.clean_pixels[bar_start..].copy_from_slice(&self.pixels[bar_start..]);
        self.clean_valid = true;
    }

    /// Restore the snapshotted OSD regions into the
    /// backbuffer (paused redraw / panel toggle).
    fn restore_clean(&mut self) {
        let (top, bottom) = Self::osd_regions(self.target_height);
        let width = self.target_width;
        self.pixels[..top * width].copy_from_slice(&self.clean_pixels[..top * width]);
        let bar_start = (self.target_height - bottom) * width;
        self.pixels[bar_start..].copy_from_slice(&self.clean_pixels[bar_start..]);
    }

    /// (top rows, bottom rows) the OSD can touch. When the
    /// frame is too short for disjoint regions, the top
    /// region covers the whole frame and the bottom is 0.
    fn osd_regions(height: usize) -> (usize, usize) {
        if height > 192 + 96 {
            (192, 96)
        } else {
            (height, 0)
        }
    }

    /// Copy the composited backbuffer to the framebuffer.
    /// No-op in BltOnly modes (the caller Blits instead).
    fn present_backbuffer(&mut self) {
        let Some(_bgr) = self.fb_bgr else { return };
        if self.target_width == 0 || self.pixels.is_empty() {
            return;
        }
        let t0 = rdtsc();
        // SAFETY: fb_base/stride from GOP mode info; offset and
        // target dims are within the screen by construction,
        // and present_copy returns once every copy chunk is done.
        let dst = unsafe {
            self.fb_base
                .add((self.offset_y * self.fb_stride + self.offset_x) * 4)
                .cast::<u32>()
        };
        if self.workers.count > 0 && self.target_width * self.target_height >= 1280 * 720 {
            self.workers.present_copy(
                self.pixels.as_ptr().cast::<u32>(),
                dst,
                self.target_width,
                self.fb_stride,
                self.target_width,
                self.target_height,
            );
        } else {
            for row in 0..self.target_height {
                // SAFETY: same rectangle contract as above.
                unsafe {
                    let src = core::slice::from_raw_parts(
                        self.pixels.as_ptr().cast::<u32>().add(row * self.target_width),
                        self.target_width,
                    );
                    let d = core::slice::from_raw_parts_mut(
                        dst.add(row * self.fb_stride),
                        self.target_width,
                    );
                    presentation::copy_row_pixels(src, d);
                }
            }
        }
        let t1 = rdtsc();
        let copy_us =
            t1.saturating_sub(t0).saturating_mul(1_000_000) / self.ticks_per_second;
        self.copy_us += copy_us;
        self.present_us += copy_us;
    }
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
        // Firmware native mode, untouched (pre-picker behaviour). Log
        // the mode list once for evidence, never set a mode.
        let mut gop_modes = String::new();
        for mode in gop.modes() {
            let (w, h) = mode.info().resolution();
            gop_modes.push_str(&format!("{w}x{h} "));
        }
        let mode_info = gop.current_mode_info();
        let (screen_width, screen_height) = mode_info.resolution();
        // Double-buffered presentation: convert and composite
        // the OSD in a RAM backbuffer, then copy the complete
        // frame to the framebuffer in parallel bands. The
        // previous direct convert wrote the framebuffer first
        // and drew the OSD over it afterwards, so every frame
        // overwrote the overlay and redrew it single-threaded
        // while scanout was running: the controls/stats
        // flickered on every file. It was also slower at
        // 60fps duty cycle (20-29ms/frame streaming-store
        // convert at 1080p60 in the 2026-12-29 boot log, vs
        // ~5ms for the same convert at 24fps), so presentation
        // now converts into cacheable RAM and presents with
        // regular stores in ~8 contiguous bands. BltOnly/
        // Bitmask modes have no framebuffer and keep the
        // firmware Blt of the same backbuffer.
        const DIRECT_FRAMEBUFFER: bool = true;
        let (fb_base, fb_stride, fb_bgr) = match mode_info.pixel_format() {
            _ if !DIRECT_FRAMEBUFFER => (core::ptr::null_mut(), screen_width, None),
            PixelFormat::Bgr => (gop.frame_buffer().as_mut_ptr(), mode_info.stride(), Some(true)),
            PixelFormat::Rgb => (gop.frame_buffer().as_mut_ptr(), mode_info.stride(), Some(false)),
            _ => (core::ptr::null_mut(), screen_width, None),
        };
        let black = vec![BltPixel::new(0, 0, 0); screen_width * screen_height];
        gop.blt(BltOp::BufferToVideo {
            buffer: &black,
            src: BltRegion::Full,
            dest: (0, 0),
            dims: (screen_width, screen_height),
        })
        .map_err(|error| format!("could not clear display: {error:?}"))?;
        // The memory pool was claimed at entry; workers allocate
        // only from it and never call Boot Services.
        let workers = mp::Workers::start();
        if workers.count > 0 {
            rust_h264::threading::set_executor(mp::submit);
            vp9_mt::set_executor(mp::submit);
            rav1d::shim::thread::set_spawner(mp::submit_rav1d);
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
            clean_pixels: Vec::new(),
            clean_valid: false,
            fb_base,
            fb_stride,
            fb_bgr,
            workers,
            ticks_per_second,
            convert_us: 0,
            present_us: 0,
            osd_us: 0,
            copy_us: 0,
            blit_us: 0,
            gop_modes,
        })
    }

    /// Clear the whole display. Diagnostic printlns after the initial
    /// clear left console text under the video; call this once playback
    /// is ready so the first frame starts from a clean screen.
    fn clear(&mut self) {
        let black = vec![BltPixel::new(0, 0, 0); self.screen_width * self.screen_height];
        let _ = self.gop.blt(BltOp::BufferToVideo {
            buffer: &black,
            src: BltRegion::Full,
            dest: (0, 0),
            dims: (self.screen_width, self.screen_height),
        });
    }

    fn render(&mut self, frame: &VideoFrame, osd: Option<&Osd>) -> Result<(), String> {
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
            self.pixels = vec![BltPixel::new(0, 0, 0); self.target_width * self.target_height];
            self.clean_pixels.clear();
            self.clean_valid = false;
        }
        let chroma_width = frame.chroma_width() as usize;
        let chroma_height = frame.chroma_height() as usize;
        let t0 = rdtsc();
        // Convert into the RAM backbuffer in the framebuffer's
        // channel order (BGR for the firmware Blt path), so the
        // OSD composites over a complete frame in RAM and the
        // present copy is a raw pixel move.
        let dest = self.pixels.as_mut_ptr().cast::<u32>();
        let dest_stride = self.target_width;
        let bgr = self.fb_bgr.unwrap_or(true);
        let job = mp::Job {
            y: frame.y.as_ptr(),
            u: frame.u.as_ptr(),
            v: frame.v.as_ptr(),
            columns: self.columns.as_ptr(),
            pixels: dest,
            dest_stride,
            bgr,
            stream_dest: false,
            chunk_rows: 64,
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
        // Conversion into the RAM backbuffer stays on the
        // BSP. Parallel conversion was measured slower in
        // v28 (9.4ms vs 6ms) and catastrophically slower at
        // 1080p60 duty cycle in the 2026-12-29 double-buffer
        // boot log: 28.0ms/frame with every AP converting,
        // vs 4.0ms/frame BSP-only in the GOP-Blt era log
        // (convert_ms=15607 over 3948 rendered). The APs
        // spin on the generation/done atomics between jobs,
        // so waking all of them per frame thrashes the
        // shared cache line and memory bandwidth instead of
        // helping. The parallel step that does pay is the
        // present copy to the framebuffer (8.5ms/frame in
        // the same log, vs 20.1ms firmware Blt).
        self.workers.run_local(&job);
        let t1 = rdtsc();
        self.convert_us += t1.saturating_sub(t0).saturating_mul(1_000_000) / self.ticks_per_second;
        // Composite the OSD into the backbuffer before anything
        // reaches the screen: the framebuffer only ever sees
        // complete frames, so the overlay cannot flicker.
        // Snapshot the clean frame first (OSD-visible frames
        // only) so a paused toggle restores it exactly.
        if let Some(osd) = osd {
            if osd.visible() {
                // Snapshot + composite count as presentation
                // time so the log/stats PRESENT number stays
                // honest about the OSD cost.
                let t_osd = rdtsc();
                self.snapshot_clean();
                draw_osd(&mut self.pixels, self.target_width, self.target_height, self.target_width, bgr, osd);
                let osd_us = rdtsc()
                    .saturating_sub(t_osd)
                    .saturating_mul(1_000_000)
                    / self.ticks_per_second;
                self.osd_us += osd_us;
                self.present_us += osd_us;
            } else {
                self.clean_valid = false;
            }
        } else {
            self.clean_valid = false;
        }
        if self.fb_bgr.is_some() {
            self.present_backbuffer();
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

/// On-screen display state for one frame: a transient message
/// (pause/seek/volume), the progress bar, the volume bar and the
/// stats-for-nerds panel. All optional; `None` everywhere means
/// the frame is presented untouched, so normal playback pays
/// nothing for the OSD.
#[derive(Clone, Copy, Default)]
struct Osd<'a> {
    text: Option<&'a str>,
    /// (position_us, duration_us)
    progress: Option<(u64, u64)>,
    /// Volume percent 0..=200, drawn as a bar with a 100% tick.
    volume: Option<i32>,
    /// Preformatted multi-line stats panel, top-left.
    stats: Option<&'a str>,
}

impl Osd<'_> {
    fn visible(&self) -> bool {
        self.text.is_some() || self.progress.is_some() || self.volume.is_some() || self.stats.is_some()
    }
}

/// 3x5 bitmap glyph for one character (uppercase; lowercase is
/// folded). Unknown characters render blank.
fn glyph(ch: char) -> [u8; 5] {
    match ch.to_ascii_uppercase() {
        ' ' => [0, 0, 0, 0, 0],
        '0' => [7, 5, 5, 5, 7], '1' => [2, 6, 2, 2, 7],
        '2' => [7, 1, 7, 4, 7], '3' => [7, 1, 3, 1, 7],
        '4' => [5, 5, 7, 1, 1], '5' => [7, 4, 7, 1, 7],
        '6' => [7, 4, 7, 5, 7], '7' => [7, 1, 1, 2, 2],
        '8' => [7, 5, 7, 5, 7], '9' => [7, 5, 7, 1, 7],
        'A' => [2, 5, 7, 5, 5], 'B' => [6, 5, 6, 5, 6],
        'C' => [3, 4, 4, 4, 3], 'D' => [6, 5, 5, 5, 6],
        'E' => [7, 4, 6, 4, 7], 'F' => [7, 4, 6, 4, 4],
        'G' => [3, 4, 5, 5, 3], 'H' => [5, 5, 7, 5, 5],
        'I' => [7, 2, 2, 2, 7], 'J' => [1, 1, 1, 5, 2],
        'K' => [5, 5, 6, 5, 5], 'L' => [4, 4, 4, 4, 7],
        'M' => [5, 7, 7, 5, 5], 'N' => [5, 7, 7, 7, 5],
        'O' => [2, 5, 5, 5, 2], 'P' => [6, 5, 6, 4, 4],
        'Q' => [2, 5, 5, 6, 3], 'R' => [6, 5, 6, 5, 5],
        'S' => [3, 4, 2, 1, 6], 'T' => [7, 2, 2, 2, 2],
        'U' => [5, 5, 5, 5, 7], 'V' => [5, 5, 5, 5, 2],
        'W' => [5, 5, 7, 7, 5], 'X' => [5, 5, 2, 5, 5],
        'Y' => [5, 5, 2, 2, 2], 'Z' => [7, 1, 2, 4, 7],
        ':' => [0, 2, 0, 2, 0], '/' => [1, 1, 2, 4, 4],
        '%' => [5, 1, 2, 4, 5], '+' => [0, 2, 7, 2, 0],
        '-' => [0, 0, 7, 0, 0], '.' => [0, 0, 0, 0, 2],
        ',' => [0, 0, 0, 2, 4], '=' => [0, 7, 0, 7, 0],
        '_' => [0, 0, 0, 0, 7], '(' => [1, 2, 2, 2, 1],
        ')' => [4, 2, 2, 2, 4], '[' => [3, 2, 2, 2, 3],
        ']' => [6, 2, 2, 2, 6], '|' => [2, 2, 2, 2, 2],
        _ => [0; 5],
    }
}

fn fill_rect(pixels: &mut [BltPixel], width: usize, height: usize, stride: usize, x0: usize, y0: usize, x1: usize, y1: usize, color: BltPixel) {
    let x1 = x1.min(width);
    let y1 = y1.min(height);
    for y in y0.min(height)..y1 {
        for x in x0.min(width)..x1 {
            pixels[y * stride + x] = color;
        }
    }
}

/// Draw one line of 3x5 text at (x, y) with the given pixel scale.
fn draw_text(pixels: &mut [BltPixel], width: usize, height: usize, stride: usize, mut x: usize, y: usize, scale: usize, text: &str, color: BltPixel) {
    for ch in text.chars() {
        if x + 4 * scale > width {
            break;
        }
        let bits_rows = glyph(ch);
        for (row, bits) in bits_rows.iter().enumerate() {
            for col in 0..3 {
                if bits & (1 << (2 - col)) != 0 {
                    fill_rect(pixels, width, height, stride, x + col * scale, y + row * scale, x + (col + 1) * scale, y + (row + 1) * scale, color);
                }
            }
        }
        x += 4 * scale;
    }
}

/// Draw the OSD over the converted frame. The destination is
/// either the RAM pixel buffer (stride == width, BGR order for
/// the GOP Blt) or the framebuffer itself (its own stride and
/// channel order), so the OSD needs no extra copy either way.
fn draw_osd(pixels: &mut [BltPixel], width: usize, height: usize, stride: usize, bgr: bool, osd: &Osd) {
    if width < 80 || height < 80 {
        return;
    }
    // BltPixel::new takes (red, green, blue) and stores blue
    // first; an RGB framebuffer wants red first, so swap.
    let color = |red: u8, green: u8, blue: u8| {
        if bgr {
            BltPixel::new(red, green, blue)
        } else {
            BltPixel::new(blue, green, red)
        }
    };
    let dark = color(10, 10, 16);
    let white = color(255, 255, 255);
    let accent = color(255, 140, 0);
    let track = color(70, 70, 80);
    // Stats panel, top-left.
    if let Some(stats) = osd.stats {
        let scale = 2usize;
        let line_h = 7 * scale;
        let lines: Vec<&str> = stats.lines().collect();
        let max_chars = lines.iter().map(|line| line.chars().count()).max().unwrap_or(0);
        let panel_w = (max_chars * 4 * scale + 24).min(width);
        let panel_h = (lines.len() * line_h + 16).min(height);
        fill_rect(pixels, width, height, stride, 0, 0, panel_w, panel_h, dark);
        fill_rect(pixels, width, height, stride, 0, panel_h.saturating_sub(2), panel_w, panel_h, accent);
        for (index, line) in lines.iter().enumerate() {
            draw_text(pixels, width, height, stride, 12, 8 + index * line_h, scale, line, white);
        }
    }
    // Bottom bar: message, progress, volume.
    if osd.text.is_none() && osd.progress.is_none() && osd.volume.is_none() {
        return;
    }
    let mut bar_h = 16usize;
    if osd.text.is_some() {
        bar_h += 23;
    }
    if osd.progress.is_some() {
        bar_h += 26;
    }
    if osd.volume.is_some() {
        bar_h += 20;
    }
    if height <= bar_h {
        return;
    }
    let y0 = height - bar_h;
    fill_rect(pixels, width, height, stride, 0, y0, width, height, dark);
    fill_rect(pixels, width, height, stride, 0, y0, width, y0 + 2, accent);
    let mut y = y0 + 8;
    if let Some(text) = osd.text {
        draw_text(pixels, width, height, stride, 16, y, 3, text, white);
        y += 23;
    }
    if let Some((position_us, duration_us)) = osd.progress {
        // Times flank the track: elapsed left, total right.
        let elapsed = fmt_time(position_us);
        let total = fmt_time(duration_us);
        draw_text(pixels, width, height, stride, 16, y, 2, &elapsed, white);
        let total_w = total.chars().count() * 8;
        draw_text(pixels, width, height, stride, width.saturating_sub(16 + total_w), y, 2, &total, white);
        let track_x0 = 16 + elapsed.chars().count() * 8 + 12;
        let track_x1 = width.saturating_sub(16 + total_w + 12);
        if track_x1 > track_x0 + 20 {
            fill_rect(pixels, width, height, stride, track_x0, y + 2, track_x1, y + 10, track);
            let permille = if duration_us > 0 {
                (position_us.min(duration_us) * 1000 / duration_us) as usize
            } else {
                0
            };
            let fill_x = track_x0 + (track_x1 - track_x0) * permille / 1000;
            fill_rect(pixels, width, height, stride, track_x0, y + 2, fill_x, y + 10, accent);
            fill_rect(pixels, width, height, stride, fill_x.saturating_sub(3), y, (fill_x + 3).min(track_x1), y + 12, white);
        }
        y += 26;
    }
    if let Some(volume) = osd.volume {
        let track_x0 = 16usize;
        let track_x1 = (width / 2).max(track_x0 + 40).min(width - 16);
        fill_rect(pixels, width, height, stride, track_x0, y + 2, track_x1, y + 10, track);
        let fill_x = track_x0 + (track_x1 - track_x0) * volume.clamp(0, 200) as usize / 200;
        fill_rect(pixels, width, height, stride, track_x0, y + 2, fill_x, y + 10, accent);
        // 100% tick at the midpoint: past it is VLC-style boost.
        let tick_x = track_x0 + (track_x1 - track_x0) / 2;
        fill_rect(pixels, width, height, stride, tick_x, y, tick_x + 2, y + 12, white);
    }
}

impl Renderer {
    /// Redraw the OSD over the last frame (paused / control
    /// feedback, no new frame). Restores the clean snapshot
    /// first so toggling a panel off leaves no remnants.
    fn show_osd(&mut self, osd: &Osd) {
        if self.target_width == 0 || self.pixels.is_empty() {
            return;
        }
        // Restore the clean frame in the backbuffer, composite
        // the OSD there, then present the complete frame. The
        // old direct path drew over the frozen framebuffer in
        // place with no clean snapshot, so toggling a panel
        // off while paused left it on screen and every stats
        // refresh visibly redrew over scanout.
        if !self.clean_valid || self.clean_pixels.len() != self.pixels.len() {
            // Backbuffer currently holds a clean frame (no OSD
            // was composited into it); snapshot its OSD
            // regions now.
            self.snapshot_clean();
        }
        self.restore_clean();
        if osd.visible() {
            let bgr = self.fb_bgr.unwrap_or(true);
            draw_osd(&mut self.pixels, self.target_width, self.target_height, self.target_width, bgr, osd);
        }
        if self.fb_bgr.is_some() {
            self.present_backbuffer();
            return;
        }
        let _ = self.gop.blt(BltOp::BufferToVideo {
            buffer: &self.pixels,
            src: BltRegion::Full,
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
    ToggleProgress,
    ToggleStats,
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
            't' | 'T' => Some(Control::ToggleProgress),
            'i' | 'I' => Some(Control::ToggleStats),
            _ => None,
        },
        _ => None,
    }
}


fn video_codec_name(codec: &media::VideoCodec) -> &'static str {
    match codec {
        media::VideoCodec::H264 { .. } => "H.264",
        media::VideoCodec::Vp9 => "VP9",
        media::VideoCodec::Vp8 => "VP8",
        media::VideoCodec::Av1 { .. } => "AV1",
        media::VideoCodec::Mpeg2 { .. } => "MPEG-1/2",
        media::VideoCodec::Mpeg4 { .. } => "MPEG-4",
    }
}

fn audio_codec_name(codec: &Option<media::AudioCodec>) -> &'static str {
    match codec {
        None => "NONE",
        Some(media::AudioCodec::Mp3) => "MP3",
        Some(media::AudioCodec::Aac { .. }) => "AAC/HE-AAC",
        Some(media::AudioCodec::Vorbis { .. }) => "VORBIS",
        Some(media::AudioCodec::Alac { .. }) => "ALAC",
        Some(media::AudioCodec::Ac3) => "AC-3",
        Some(media::AudioCodec::Dts) => "DTS",
        Some(media::AudioCodec::AmrNb) => "AMR-NB",
        Some(media::AudioCodec::AmrWb) => "AMR-WB",
        Some(media::AudioCodec::TrueHd) => "TRUEHD",
        Some(media::AudioCodec::Wma { .. }) => "WMA",
        Some(media::AudioCodec::Opus { .. }) => "OPUS",
        Some(media::AudioCodec::Flac { .. }) => "FLAC",
        Some(media::AudioCodec::Pcm { .. }) => "PCM",
        Some(media::AudioCodec::Unsupported(_)) => "UNSUPPORTED",
    }
}

/// Assemble the OSD for this instant from playback state. The
/// progress bar shows when toggled on (T) or while a transient
/// message is up, VLC-style; stats show when toggled on (I).
fn osd_for<'a>(
    overlay: &'a Option<(String, u64, Option<i32>)>,
    now_us: u64,
    paused: bool,
    show_progress: bool,
    media_now_us: u64,
    duration_us: u64,
    stats: Option<&'a str>,
) -> Osd<'a> {
    let active = overlay.as_ref().filter(|(_, expiry, _)| now_us < *expiry || paused);
    let text = active.map(|(text, _, _)| text.as_str());
    Osd {
        text,
        progress: if show_progress || text.is_some() {
            Some((media_now_us, duration_us))
        } else {
            None
        },
        volume: active.and_then(|(_, _, volume)| *volume),
        stats,
    }
}

fn fmt_time(us: u64) -> String {
    let secs = us / 1_000_000;
    if secs >= 3600 {
        format!("{}:{:02}:{:02}", secs / 3600, (secs / 60) % 60, secs % 60)
    } else {
        format!("{}:{:02}", secs / 60, secs % 60)
    }
}

fn index_is_done(indexer: &Option<container::MkvIndexer>) -> bool {
    indexer.as_ref().is_none_or(|indexer| indexer.is_done())
}

/// Pick up video packets the lazy indexer has added. Indices
/// into `media.packets`, so a growing index never invalidates
/// the playback position; a replaced segment resets the scan.
fn sync_video_indices(media: &Media, indices: &mut Vec<u32>, scanned: &mut usize) {
    if media.packets.len() < *scanned {
        indices.clear();
        *scanned = 0;
    }
    for (index, packet) in media.packets.iter().enumerate().skip(*scanned) {
        if packet.kind == PacketKind::Video {
            indices.push(index as u32);
        }
    }
    *scanned = media.packets.len();
}

fn play_video(
    media: &mut Media,
    indexer: &mut Option<container::MkvIndexer>,
    filename: &str,
    source: &mut dyn PacketSource,
    mut producer: Option<&mut audio::AudioProducer>,
    mut audio_device: Option<&mut AudioDevice>,
    mut log: Option<Handle>,
) -> Result<(), String> {
    let mut clock = Clock::calibrate();
    let mut renderer = Renderer::new(clock.ticks_per_second)?;
    if let Some(source) = log {
        let _ = append_audio_log(source, &format!("MP cores={} workers={} status={} screen={}x{} present={} gop_modes=[{}]\n", renderer.workers.total_cores, renderer.workers.count, renderer.workers.status, renderer.screen_width, renderer.screen_height, renderer.present_mode(), renderer.gop_modes));
    }
    let decode_threads = if renderer.workers.count > 0 {
        renderer.workers.total_cores.min(8)
    } else {
        1
    };
    // Metadata only: packet payloads are read from disk one at a
    // time into a reused buffer as the decoder asks for them.
    // Indices into the (possibly still growing) packet index.
    let mut video_indices: Vec<u32> = Vec::new();
    let mut scanned_packets = 0usize;
    sync_video_indices(media, &mut video_indices, &mut scanned_packets);
    // A lazy segment can start with audio only; walk until the
    // first video packet shows up or the file ends.
    while video_indices.is_empty() && !index_is_done(indexer) {
        if let Some(indexer) = indexer.as_mut() {
            indexer.extend(media, source, 4096)?;
        }
        sync_video_indices(media, &mut video_indices, &mut scanned_packets);
    }
    let mut packet_buf: Vec<u8> = Vec::new();
    let mut producer_failed = false;
    let mut index_done_logged = index_is_done(indexer);
    if video_indices.is_empty() {
        return Err(String::from("container has no video packets"));
    }
    if let Some(source) = log {
        let _ = append_audio_log(source, &format!("decoder create threads={decode_threads}\n"));
    }
    if let Some(source) = log {
        use core::sync::atomic::Ordering;
        // SAFETY: Handle is a pointer-sized opaque value.
        HEARTBEAT_SOURCE.store(unsafe { core::mem::transmute::<Handle, usize>(source) }, Ordering::Release);
        // SAFETY: CPUID leaf 1 is available on every x86_64.
        HEARTBEAT_BSP_APIC.store(unsafe { core::arch::x86_64::__cpuid(1).ebx >> 24 }, Ordering::Release);
        rav1d::shim::parking_lot::set_timeout_hook(condvar_heartbeat);
    }
    let mut decoder = video::make_decoder(&media.video_codec, decode_threads)?;
    if let Some(source) = log {
        let _ = append_audio_log(source, &format!("decoder created, rav1d_workers_claimed={}, prefill start\n", mp::rav1d_claimed_count()));
    }
    let mut decode_us: u64 = 0;
    // Uncounted-work timers: background indexing and audio fill
    // run on the BSP between frames and were invisible in the log
    // while they starved 24 fps MKV playback.
    let mut index_us: u64 = 0;
    let mut audio_us: u64 = 0;
    // DECODE timer split: packet disk load (seek+read) vs decoder
    // send (prepare + frame-thread saturation wait).
    let mut load_us: u64 = 0;
    let mut send_us: u64 = 0;
    let mut packet_index = 0usize;
    let mut frame_queue: VecDeque<VideoFrame> = VecDeque::new();
    let mut decoder_flushed = false;
    // Prefill only a few frames: filling 16 before the clock
    // starts was most of the 5-6 s black-screen start delay when
    // every packet also carried GPU readback. The playback loop
    // tops the queue up two packets at a time between frames.
    while frame_queue.len() < 4 && packet_index < video_indices.len() {
        let packet = media.packets[video_indices[packet_index] as usize];
        let (mut prefill_load_us, mut prefill_send_us) = (0u64, 0u64);
        decode_next_packet(source, &mut *decoder, &packet, &mut packet_buf, &mut frame_queue, &mut prefill_load_us, &mut prefill_send_us, clock.ticks_per_second)?;
        packet_index += 1;
        if let Some(source) = log {
            let _ = append_audio_log(source, &format!("prefill packet={packet_index} frames={}\n", frame_queue.len()));
        }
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
    let first_pts_us = frame_queue.front().map(|frame| frame.pts_us).unwrap_or(0);
    // media_time_us = clock.elapsed_us() + offset_us
    let mut offset_us: i64 = first_pts_us;
    let audio_ap = match audio_device.as_deref_mut() {
        Some(device) => device.register_ap_pump(),
        None => false,
    };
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
    let mut play_error: Option<String> = None;
    let mut paused = false;
    let mut volume: i32 = 100;
    let mut muted = false;
    // Transient OSD message: text, expiry elapsed_us, volume bar.
    let mut overlay: Option<(String, u64, Option<i32>)> = None;
    let mut show_progress = false;
    let mut show_stats = false;
    let mut stats_text = String::new();
    let mut stats_next_us = 0u64;
    let mut stats_window_start_us = 0u64;
    let mut stats_window_rendered = 0u64;
    let mut stats_window_bytes = 0u64;
    let mut display_fps_x10 = 0u64;
    let mut video_kbps = 0u64;
    let mut stream_bytes = 0u64;
    let mut last_frame_width = 0u32;
    let mut last_frame_height = 0u32;
    let mut last_progress_us = clock.elapsed_us();
    let mut last_progress_count = 0u64;
    let mut last_seek_target: i64 = -1;
    let mut last_seek_elapsed_us: u64 = 0;
    // After a seek, watchdog stays disarmed until the first new frame
    // renders; 5s without one logs a recovery and recreates the decoder.
    let mut seek_pending_since: Option<u64> = None;
    let mut rendered_at_seek = 0u64;

    'playback: while !frame_queue.is_empty() || packet_index < video_indices.len() || !decoder_flushed || !index_is_done(indexer) {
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
            8 => Some(Control::ToggleProgress),
            9 => Some(Control::ToggleStats),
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
                    overlay = Some((text, now + 2_000_000, None));
                    renderer.show_osd(&osd_for(&overlay, now, paused, show_progress, media_now, media.duration_us, if show_stats { Some(&stats_text) } else { None }));
                    if let Some(source) = log {
                        let _ = append_audio_log(source, &format!("control pause={paused} at_ms={}\n", media_now / 1000));
                    }
                }
                Control::Volume(delta) => {
                    volume = (volume + delta).clamp(0, 200);
                    muted = volume == 0;
                    if let Some(device) = audio_device.as_deref_mut() {
                        device.set_volume(volume as u32);
                    }
                    let text = format!("VOL {volume}%");
                    let now = clock.elapsed_us();
                    overlay = Some((text, now + 2_000_000, Some(volume)));
                    let media_now = (now as i64 + offset_us).max(0) as u64;
                    renderer.show_osd(&osd_for(&overlay, now, paused, show_progress, media_now, media.duration_us, if show_stats { Some(&stats_text) } else { None }));
                }
                Control::Mute => {
                    muted = !muted;
                    let effective = if muted { 0 } else { volume };
                    if let Some(device) = audio_device.as_deref_mut() {
                        device.set_volume(effective as u32);
                    }
                    let text = if muted { String::from("MUTED") } else { format!("VOL {volume}%") };
                    let now = clock.elapsed_us();
                    overlay = Some((text, now + 2_000_000, Some(if muted { 0 } else { volume })));
                    let media_now = (now as i64 + offset_us).max(0) as u64;
                    renderer.show_osd(&osd_for(&overlay, now, paused, show_progress, media_now, media.duration_us, if show_stats { Some(&stats_text) } else { None }));
                    if let Some(source) = log {
                        let _ = append_audio_log(source, &format!("control mute={muted}\n"));
                    }
                }
                Control::ToggleProgress => {
                    show_progress = !show_progress;
                    let now = clock.elapsed_us();
                    let media_now = (now as i64 + offset_us).max(0) as u64;
                    renderer.show_osd(&osd_for(&overlay, now, paused, show_progress, media_now, media.duration_us, if show_stats { Some(&stats_text) } else { None }));
                    if let Some(source) = log {
                        let _ = append_audio_log(source, &format!("control progress_osd={show_progress}\n"));
                    }
                }
                Control::ToggleStats => {
                    show_stats = !show_stats;
                    stats_next_us = 0;
                    let now = clock.elapsed_us();
                    let media_now = (now as i64 + offset_us).max(0) as u64;
                    renderer.show_osd(&osd_for(&overlay, now, paused, show_progress, media_now, media.duration_us, if show_stats { Some(&stats_text) } else { None }));
                    if let Some(source) = log {
                        let _ = append_audio_log(source, &format!("control stats_osd={show_stats}\n"));
                    }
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
                                    Control::ToggleProgress => 8,
                                    Control::ToggleStats => 9,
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
                    // Lazy index: a target outside the indexed
                    // segment jumps through the Cues (replacing
                    // the segment, like VLC), a target just past
                    // the indexed end extends the walk to it.
                    // Without Cues the walk extends sequentially,
                    // and a backward seek before the segment
                    // restarts indexing from the file start.
                    let mut segment_replaced = false;
                    if let Some(indexer) = indexer.as_mut() {
                        let segment_start = indexer.segment_start_pts_us();
                        let indexed_end = indexer.indexed_end_pts_us();
                        if target < segment_start
                            || (!indexer.is_done() && target > indexed_end + 120_000_000)
                        {
                            match indexer.seek_segment(media, source, target.max(0) as u64) {
                                Ok(true) => segment_replaced = true,
                                Ok(false) if target > indexed_end => {
                                    let _ = indexer.extend_until_pts(
                                        media,
                                        source,
                                        target + 15_000_000,
                                    );
                                }
                                Ok(false) => {
                                    if let Ok((fresh_media, fresh_indexer)) =
                                        container::demux_lazy(source, filename)
                                    {
                                        *media = fresh_media;
                                        if let Some(fresh_indexer) = fresh_indexer {
                                            *indexer = fresh_indexer;
                                        }
                                        let _ = indexer.extend_until_pts(
                                            media,
                                            source,
                                            target + 15_000_000,
                                        );
                                        segment_replaced = true;
                                    }
                                }
                                Err(error) => {
                                    if let Some(log_source) = log {
                                        let _ = append_audio_log(
                                            log_source,
                                            &format!("cue seek failed: {error}\n"),
                                        );
                                    }
                                }
                            }
                        } else if !indexer.is_done() && target > indexed_end {
                            let _ = indexer.extend_until_pts(media, source, target + 15_000_000);
                        }
                    }
                    if segment_replaced {
                        video_indices.clear();
                        scanned_packets = 0;
                        index_done_logged = index_is_done(indexer);
                        if let Some(producer) = producer.as_deref_mut() {
                            producer.reset_index(media);
                        }
                    }
                    sync_video_indices(media, &mut video_indices, &mut scanned_packets);
                    if video_indices.is_empty() {
                        play_error = Some(String::from("seek landed in a segment with no video packets"));
                        break 'playback;
                    }
                    // Last keyframe at or before target; decode restarts
                    // there and PTS catch-up drops frames before target.
                    // Keyframe flags are in the index, so seek
                    // never reads packet payloads to scan.
                    let mut key_index = 0usize;
                    for (index, &packet_index_in_media) in video_indices.iter().enumerate() {
                        let packet = &media.packets[packet_index_in_media as usize];
                        if packet.keyframe && packet.pts_us <= target {
                            key_index = index;
                        }
                    }
                    let cancelled = mp::quiesce_jobs();
                    // Free queued frames before recreating the decoder
                    // so their planes are reusable instead of forcing
                    // fresh arena chunks on every seek.
                    frame_queue.clear();
                    if let Err(error) = decoder.seek_reset() {
                        play_error = Some(error);
                        break 'playback;
                    }
                    decoder_flushed = false;
                    packet_index = key_index;
                    let key_pts = media.packets[video_indices[key_index] as usize].pts_us;
                    offset_us = key_pts - clock.elapsed_us() as i64;
                    seek_pending_since = Some(clock.elapsed_us());
                    rendered_at_seek = rendered;
                    last_progress_us = clock.elapsed_us();
                    last_progress_count = rendered + skipped;
                    seek_audio(media, &mut producer, &mut producer_failed, source, &mut audio_device, key_pts.max(0) as u64, index_is_done(indexer), log);
                    let text = format!("SEEK {} / {}", fmt_time(target.max(0) as u64), fmt_time(media.duration_us));
                    let now = clock.elapsed_us();
                    overlay = Some((text, now + 2_000_000, None));
                    renderer.show_osd(&osd_for(&overlay, now, paused, show_progress, target.max(0) as u64, media.duration_us, if show_stats { Some(&stats_text) } else { None }));
                    if let Some(source) = log {
                        let _ = append_audio_log(source, &format!("control seek target_ms={} key_ms={} cancelled_jobs={cancelled}\n", target / 1000, key_pts / 1000));
                    }
                    continue 'playback;
                }
            }
        }
        // Background indexing: budget by indexed-ahead distance
        // and next-frame slack (see presentation::index_block_budget).
        // The old unconditional 64 Blocks/iteration raced the
        // frontier ~21 media-seconds per real second on Jailer and
        // its firmware seeks starved 24 fps presentation.
        if !index_is_done(indexer) {
            let media_now = clock.elapsed_us() as i64 + offset_us;
            if let Some(indexer) = indexer.as_mut() {
                let slack_us = frame_queue
                    .front()
                    .map(|frame| {
                        ((frame.pts_us - offset_us).max(0) as u64)
                            .saturating_sub(clock.elapsed_us())
                    })
                    .unwrap_or(u64::MAX);
                let budget = presentation::index_block_budget(
                    indexer.indexed_end_pts_us(),
                    media_now,
                    slack_us,
                    frame_queue.len(),
                );
                if budget > 0 {
                    let index_t0 = rdtsc();
                    let result = indexer.extend(media, source, budget);
                    index_us += rdtsc().saturating_sub(index_t0).saturating_mul(1_000_000)
                        / clock.ticks_per_second;
                    if let Err(error) = result {
                        if let Some(log_source) = log {
                            let _ = append_audio_log(
                                log_source,
                                &format!("background index failed: {error}\n"),
                            );
                        }
                    }
                }
            }
            sync_video_indices(media, &mut video_indices, &mut scanned_packets);
            if index_is_done(indexer) && !index_done_logged {
                index_done_logged = true;
                if let Some(log_source) = log {
                    let _ = append_audio_log(
                        log_source,
                        &format!(
                            "[stream] background index done packets={} reads={} read_bytes={}\n",
                            media.packets.len(),
                            media.index_reads,
                            media.index_read_bytes
                        ),
                    );
                }
            }
        }
        // Stats-for-nerds refresh, twice a second, only while
        // the panel is on: normal playback pays nothing.
        if show_stats && clock.elapsed_us() >= stats_next_us {
            let now = clock.elapsed_us();
            let window_us = now.saturating_sub(stats_window_start_us);
            if window_us >= 500_000 {
                display_fps_x10 = rendered.saturating_sub(stats_window_rendered) * 10_000_000 / window_us;
                video_kbps = stream_bytes.saturating_sub(stats_window_bytes) * 8 * 1000 / window_us;
                stats_window_start_us = now;
                stats_window_rendered = rendered;
                stats_window_bytes = stream_bytes;
            }
            let arena = arena::snapshot();
            let audio_ahead_s_x10 = match (producer.as_deref(), audio_device.as_deref()) {
                (Some(producer), Some(device)) => {
                    producer.ring_end_frame().saturating_sub(device.queued_frame()) * 10 / 48_000
                }
                _ => 0,
            };
            // Decode runs for every frame, skipped or not;
            // convert/blit only for rendered ones. Dividing
            // convert/blit by rendered+skipped understated the
            // real per-frame presentation cost by the skip
            // ratio, which hid the 20ms Blt bottleneck.
            let frames_done = (rendered + skipped).max(1);
            let frames_rendered = rendered.max(1);
            stats_text = format!(
                "STATS FOR NERDS\nFILE {}\nVIDEO {} {}X{}\nAUDIO {} VOL {}%{}\nFPS {}.{} RENDERED {} SKIPPED {}\nVIDEO BITRATE {} KBPS\nBUFFER {} FRAMES AUDIO {}.{}S\nDECODE {}US PRESENT {}US BLIT {}US {}\nCORES {} WORKERS {}\nMEMORY POOL {}MIB CURSOR {}MIB LIVE {}\nINDEXED {} PACKETS DONE {}\nPOSITION {} / {}",
                filename,
                video_codec_name(&media.video_codec), last_frame_width, last_frame_height,
                audio_codec_name(&media.audio_codec), volume, if muted { " MUTED" } else { "" },
                display_fps_x10 / 10, display_fps_x10 % 10, rendered, skipped,
                video_kbps,
                frame_queue.len(), audio_ahead_s_x10 / 10, audio_ahead_s_x10 % 10,
                decode_us / frames_done, (renderer.convert_us + renderer.present_us) / frames_rendered, renderer.blit_us / frames_rendered, renderer.present_mode(),
                renderer.workers.total_cores, renderer.workers.count,
                arena.pool_bytes / (1024 * 1024), arena.epoch_cursor_bytes / (1024 * 1024), arena.live_allocations,
                media.packets.len(), index_is_done(indexer),
                fmt_time((now as i64 + offset_us).max(0) as u64), fmt_time(media.duration_us),
            );
            stats_next_us = now + 500_000;
            if paused {
                let media_now = (now as i64 + offset_us).max(0) as u64;
                renderer.show_osd(&osd_for(&overlay, now, paused, show_progress, media_now, media.duration_us, Some(&stats_text)));
            }
        }
        if paused {
            last_progress_us = clock.elapsed_us();
            boot::stall(Duration::from_millis(10));
            continue 'playback;
        }
        // Top the PCM ring up a few seconds ahead of the DAC.
        // Each call decodes only the audio packets needed; the
        // file, packet copies and whole-track PCM never exist.
        if !producer_failed {
            if let (Some(producer), Some(device)) =
                (producer.as_deref_mut(), audio_device.as_deref())
            {
                let target = device.queued_frame() + AUDIO_LOOKAHEAD_FRAMES;
                let audio_t0 = rdtsc();
                let fill_result =
                    producer.fill_until(media, source, target, index_is_done(indexer), 4);
                audio_us += rdtsc().saturating_sub(audio_t0).saturating_mul(1_000_000)
                    / clock.ticks_per_second;
                if let Err(error) = fill_result {
                    producer_failed = true;
                    if let Some(log_source) = log {
                        let _ = append_audio_log(
                            log_source,
                            &format!("audio producer failed, continuing silent: {error}\n"),
                        );
                    }
                }
            }
        }
        // Watchdog arms only after playback actually rendered a frame;
        // v34 could fire before first frame and blank the video.
        if let Some(since) = seek_pending_since {
            if rendered > rendered_at_seek {
                seek_pending_since = None;
                last_progress_us = clock.elapsed_us();
                last_progress_count = rendered + skipped;
            } else if clock.elapsed_us().saturating_sub(since) > 5_000_000
                && packet_index < video_indices.len()
            {
                if let Some(source) = log {
                    let _ = append_audio_log(source, &format!(
                        "seek recovery timeout packet={}/{} queue={} rendered={rendered}\n",
                        packet_index, video_indices.len(), frame_queue.len()));
                }
                let mut key_index = packet_index;
                while key_index < video_indices.len()
                    && !media.packets[video_indices[key_index] as usize].keyframe
                {
                    key_index += 1;
                }
                if key_index >= video_indices.len() {
                    break 'playback;
                }
                let _ = mp::quiesce_jobs();
                frame_queue.clear();
                if let Err(error) = decoder.seek_reset() {
                    play_error = Some(error);
                    break 'playback;
                }
                decoder_flushed = false;
                packet_index = key_index;
                let key_pts = media.packets[video_indices[key_index] as usize].pts_us;
                offset_us = key_pts - clock.elapsed_us() as i64;
                seek_audio(media, &mut producer, &mut producer_failed, source, &mut audio_device, key_pts.max(0) as u64, index_is_done(indexer), log);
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
                && packet_index < video_indices.len()
            {
                if let Some(source) = log {
                    let _ = append_audio_log(source, &format!(
                        "stall watchdog elapsed_ms={} packet={}/{} queue={} rendered={rendered} skipped={skipped}\n",
                        now_wd / 1000, packet_index, video_indices.len(), frame_queue.len()));
                }
                let mut key_index = packet_index;
                while key_index < video_indices.len()
                    && !media.packets[video_indices[key_index] as usize].keyframe
                {
                    key_index += 1;
                }
                if key_index >= video_indices.len() {
                    break 'playback;
                }
                let _ = mp::quiesce_jobs();
                frame_queue.clear();
                if let Err(error) = decoder.seek_reset() {
                    play_error = Some(error);
                    break 'playback;
                }
                decoder_flushed = false;
                packet_index = key_index;
                let key_pts = media.packets[video_indices[key_index] as usize].pts_us;
                offset_us = key_pts - clock.elapsed_us() as i64;
                seek_audio(media, &mut producer, &mut producer_failed, source, &mut audio_device, key_pts.max(0) as u64, index_is_done(indexer), log);
                seek_pending_since = Some(clock.elapsed_us());
                rendered_at_seek = rendered;
                last_progress_us = clock.elapsed_us();
                last_progress_count = rendered + skipped;
                continue 'playback;
            }
        }
        // Top up at most two packets per presentation iteration.
        // Filling to 16 unconditionally blocked the loop inside
        // decode while audio ran on, so the picture froze on the
        // first frame at 0 FPS even though controls still worked.
        let mut fill_budget = 2;
        while frame_queue.len() < 8 && packet_index < video_indices.len() && fill_budget > 0 {
            fill_budget -= 1;
            let decode_t0 = rdtsc();
            let packet = media.packets[video_indices[packet_index] as usize];
            if let Err(error) = decode_next_packet(source, &mut *decoder, &packet, &mut packet_buf, &mut frame_queue, &mut load_us, &mut send_us, clock.ticks_per_second) {
                play_error = Some(error);
                break 'playback;
            }
            decode_us += rdtsc().saturating_sub(decode_t0).saturating_mul(1_000_000)
                / clock.ticks_per_second;
            stream_bytes += u64::from(packet.len);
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
        if packet_index >= video_indices.len() && !decoder_flushed {
            if !index_is_done(indexer) {
                // Indexed segment ran out, file has not: walk
                // more of it instead of flushing the decoder.
                if let Some(indexer) = indexer.as_mut() {
                    let _ = indexer.extend(media, source, 4096);
                }
                sync_video_indices(media, &mut video_indices, &mut scanned_packets);
                continue 'playback;
            }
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
        last_frame_width = frame.width;
        last_frame_height = frame.height;
        let osd = osd_for(&overlay, now, paused, show_progress, pts_us.max(0) as u64, media.duration_us, if show_stats { Some(&stats_text) } else { None });
        if let Err(error) = renderer.render(&frame, if osd.visible() { Some(&osd) } else { None }) {
            play_error = Some(error);
            break 'playback;
        }
        last_blit = Some(now);
        rendered += 1;
        if let Some(device) = audio_device.as_deref_mut() {
            device.pump();
        }
        if let Some(source) = log {
            if now >= next_log_us {
                let arena = arena::snapshot();
                let line = format!(
                    "video {}x{} elapsed_ms={} pts_ms={} rendered={rendered} skipped={skipped} max_late_ms={} cores={} workers={} decode_ms={} convert_ms={} present_ms={} osd_ms={} copy_ms={} blit_ms={} arena_pool_mib={} arena_epoch_cursor_mib={} arena_live_allocations={} arena_alloc_failures={} arena_epoch={} indexed_packets={} index_done={} index_ms={} audio_ms={} index_ahead_s={} load_ms={} send_ms={}\n",
                    frame.width, frame.height, now / 1000, pts_us.max(0) / 1000, max_late_us / 1000,
                    renderer.workers.total_cores, renderer.workers.count,
                    decode_us / 1000, renderer.convert_us / 1000, renderer.present_us / 1000, renderer.osd_us / 1000, renderer.copy_us / 1000, renderer.blit_us / 1000,
                    arena.pool_bytes / (1024 * 1024), arena.epoch_cursor_bytes / (1024 * 1024), arena.live_allocations, arena.alloc_failures, arena.epoch, media.packets.len(), index_is_done(indexer),
                    index_us / 1000, audio_us / 1000,
                    indexer.as_ref().map(|i| (i.indexed_end_pts_us() - (now as i64 + offset_us)) / 1_000_000).unwrap_or(0),
                    load_us / 1000, send_us / 1000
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
                "{outcome} elapsed_ms={} rendered={rendered} skipped={skipped} max_late_ms={} cores={} workers={} decode_ms={} convert_ms={} present_ms={} osd_ms={} copy_ms={} blit_ms={}\n",
                clock.elapsed_us() / 1000,
                max_late_us / 1000,
                renderer.workers.total_cores, renderer.workers.count,
                decode_us / 1000, renderer.convert_us / 1000, renderer.present_us / 1000, renderer.osd_us / 1000, renderer.copy_us / 1000, renderer.blit_us / 1000
            ),
        );
    }
    // Drop the decoder before stopping workers: AV1 tile threads
    // live in dedicated AP slots and only exit when the decoder
    // tells them to die, so they must be gone before STOP is set.
    drop(decoder);
    // rav1d_close tells tile workers to die, but the AP slot is
    // only released when the closure actually returns. Wait for
    // every slot to free before stopping the pool / returning to
    // the picker, otherwise a still-running worker can touch
    // freed decoder state while the picker redraws.
    for _ in 0..500 {
        if mp::rav1d_claimed_count() == 0 {
            break;
        }
        boot::stall(Duration::from_millis(10));
    }
    if let Some(source) = log {
        let _ = append_audio_log(
            source,
            &format!("rav1d slots free, claimed={}\n", mp::rav1d_claimed_count()),
        );
    }
    renderer.workers.stop();
    // Errors return to the picker (with a notice), never exit the app.
    match play_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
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
            Control::ToggleProgress => 8,
            Control::ToggleStats => 9,
        };
        PENDING_CONTROL.store(code, core::sync::atomic::Ordering::Release);
        true
    } else {
        false
    }
}

fn decode_next_packet(
    source: &mut dyn PacketSource,
    decoder: &mut dyn video::VideoDecoder,
    packet: &Packet,
    packet_buf: &mut Vec<u8>,
    frame_queue: &mut VecDeque<VideoFrame>,
    load_us: &mut u64,
    send_us: &mut u64,
    ticks_per_second: u64,
) -> Result<(), String> {
    let load_t0 = rdtsc();
    source.load_packet(packet, packet_buf)?;
    *load_us += rdtsc().saturating_sub(load_t0).saturating_mul(1_000_000) / ticks_per_second;
    let send_t0 = rdtsc();
    decoder.send_packet(packet.pts_us, packet_buf)?;
    *send_us += rdtsc().saturating_sub(send_t0).saturating_mul(1_000_000) / ticks_per_second;
    while let Some(frame) = decoder.receive_frame() {
        frame_queue.push_back(frame);
    }
    Ok(())
}

/// Restart audio at `target_us`: reset the producer (decoder,
/// converter, PCM ring), prefill the lookahead, then point the
/// DMA ring at the target. Producer failures degrade to silence,
/// never to a playback error.
fn seek_audio(
    media: &Media,
    producer: &mut Option<&mut audio::AudioProducer>,
    producer_failed: &mut bool,
    source: &mut dyn PacketSource,
    audio_device: &mut Option<&mut AudioDevice>,
    target_us: u64,
    index_done: bool,
    log: Option<Handle>,
) {
    if !*producer_failed {
        if let Some(producer) = producer.as_deref_mut() {
            producer.sync(media);
            let target_frame = target_us.saturating_mul(48_000) / 1_000_000;
            let result = producer.seek(media, target_us, index_done).and_then(|()| {
                producer.fill_until(media, source, target_frame + AUDIO_LOOKAHEAD_FRAMES, index_done, usize::MAX)
            });
            if let Err(error) = result {
                *producer_failed = true;
                if let Some(log_source) = log {
                    let _ = append_audio_log(
                        log_source,
                        &format!("audio seek failed, continuing silent: {error}\n"),
                    );
                }
            }
        }
    }
    if let Some(device) = audio_device.as_deref_mut() {
        device.seek_to_us(target_us);
    }
}
