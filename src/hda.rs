use alloc::{format, string::String, vec, vec::Vec};
use core::arch::asm;
use core::sync::atomic::{compiler_fence, AtomicBool, AtomicU32, AtomicUsize, Ordering};
use core::time::Duration;

use uefi::boot;

mod dma;
mod playback;
use dma::Dma;
use playback::{Route, ALC256, FORMAT, RAVEN};

const DESCRIPTOR_COUNT: usize = 32;
const FRAMES_PER_DESCRIPTOR: usize = 4096;
const BUFFER_BYTES: usize = FRAMES_PER_DESCRIPTOR * 4; // stereo i16
const CORB_OFFSET: usize = 0;
const RIRB_OFFSET: usize = 4096;
const BDL_OFFSET: usize = 8192;
const BUFFER_OFFSET: usize = 12288;
const DMA_BYTES: usize = BUFFER_OFFSET + DESCRIPTOR_COUNT * BUFFER_BYTES;
const DMA_PAGES: usize = DMA_BYTES.div_ceil(4096);
// One 8-byte position per stream, in unused space after the BDL.
const POSITION_OFFSET: usize = BDL_OFFSET + DESCRIPTOR_COUNT * 16;
const _: () = assert!(POSITION_OFFSET % 128 == 0 && POSITION_OFFSET + 16 * 8 <= BUFFER_OFFSET);

/// Intel High Definition Audio output driver.
///
/// This is the audio controller in almost every x86 laptop/desktop (Intel or
/// AMD controller, usually a Realtek codec) and the "Intel HD Audio"
/// controller VirtualBox/QEMU emulate. The controller streams PCM from a
/// DMA buffer-descriptor list; the codec is configured over CORB/RIRB verbs
/// by discovering a DAC -> ... -> pin path and unmuting it.
pub struct Hda {
    mmio: usize,
    stream_offset: usize,
    dma: Dma,
    codec: u8,
    pci_id: u32,
    pcm: Vec<i16>,
    next_frame: AtomicUsize,
    next_descriptor: AtomicUsize,
    started: AtomicBool,
    ap_pump: AtomicBool,
    volume: AtomicU32,
    paused: AtomicBool,
    pump_lock: AtomicBool,
    pub description: String,
    diagnostics: Vec<String>,
    corb_entries: u16,
    rirb_entries: u16,
    immediate_fallback: Option<(&'static str, u32)>,
    zero_set_acks: u32,
    command_errors: u32,
    score: i32,
    subsystem: u32,
    stream_tag: u32,
}

impl Hda {
    pub fn new(pcm: &mut Vec<i16>) -> Result<Self, String> {
        if pcm.is_empty() {
            return Err(String::from("no PCM"));
        }
        // A laptop exposes several HDA controllers: GPU HDMI/DP audio
        // functions plus the analog codec controller. Try each one until a
        // codec answers with a real vendor ID and an output path.
        let mut all_diagnostics = Vec::new();
        let mut best: Option<Self> = None;
        for controller in find_hda_controllers() {
            match Self::try_controller(controller) {
                Ok(device) => {
                    let score = device.score;
                    if best.as_ref().is_none_or(|current| score < current.score) {
                        best = Some(device);
                    }
                    if score <= 2 {
                        break; // speaker/headphone/line-out found
                    }
                }
                Err(diagnostics) => all_diagnostics.push(diagnostics),
            }
        }
        match best {
            Some(mut device) => {
                // The probe uses its own samples. Move PCM only after success
                // so an AC97 fallback needs no extra copy of the soundtrack.
                device.pcm = core::mem::take(pcm);
                Ok(device)
            }
            None => Err(all_diagnostics.join("\n")),
        }
    }

    fn try_controller(controller: ControllerInfo) -> Result<Self, String> {
        let mmio = controller.mmio;
        let dma = Dma::new(&controller)?;
        // SAFETY: DMA_PAGES covers the whole allocation. No engines are running yet.
        unsafe { core::ptr::write_bytes(dma.as_ptr(), 0, DMA_BYTES) };

        let mut device = Self {
            mmio,
            stream_offset: 0,
            dma,
            codec: 0,
            pci_id: controller.pci_id,
            pcm: Vec::new(),
            next_frame: AtomicUsize::new(0),
            next_descriptor: AtomicUsize::new(0),
            started: AtomicBool::new(false),
            ap_pump: AtomicBool::new(false),
            volume: AtomicU32::new(100),
            paused: AtomicBool::new(false),
            pump_lock: AtomicBool::new(false),
            description: String::new(),
            diagnostics: Vec::new(),
            corb_entries: 256,
            rirb_entries: 256,
            immediate_fallback: None,
            zero_set_acks: 0,
            command_errors: 0,
            score: i32::MAX,
            subsystem: 0,
            stream_tag: 1,
        };
        device.diagnostics.push(format!(
            "PCI {:02x}:{:02x}.{} {:04x}:{:04x} subsystem {:04x}:{:04x}",
            controller.bus,
            controller.device,
            controller.function,
            controller.pci_id & 0xffff,
            controller.pci_id >> 16,
            controller.subsystem & 0xffff,
            controller.subsystem >> 16
        ));
        device.subsystem = controller.subsystem;
        device.diagnostics.push(format!(
            "DMA {} cpu={:#x} bus={:#x}",
            device.dma.mode(),
            device.dma.as_ptr() as usize,
            device.dma.bus
        ));
        let misc = pci_read32(controller.bus, controller.device, controller.function, 0x40);
        device
            .diagnostics
            .push(format!("PCI misc42={:#04x}", (misc >> 16) & 0xff));
        let result = device.initialize();
        let mode = match device.immediate_fallback {
            Some((why, cmd)) => format!("PIO {why} {cmd:08x}"),
            None => String::from("RIRB"),
        };
        device.diagnostics.push(format!(
            "BUILD v23 cmd={mode} zeroSET={} errors={}",
            device.zero_set_acks, device.command_errors
        ));
        match result {
            Ok(description) => {
                device.description = format!("{}\n{}", device.diagnostics.join("\n"), description);
                Ok(device)
            }
            Err(()) => Err(device.diagnostics.join("\n")),
        }
    }

    pub fn start(&mut self) {
        self.paused.store(false, Ordering::Release);
        self.next_frame.store(0, Ordering::Release);
        for descriptor in 0..DESCRIPTOR_COUNT {
            self.fill_descriptor(descriptor);
        }
        self.next_descriptor.store(0, Ordering::Release);
        compiler_fence(Ordering::SeqCst);
        self.run_stream();
    }

    fn run_stream(&mut self) {
        let sd = self.stream_offset;
        let bit = 1u32 << ((sd - 0x80) / 0x20);
        // snd_hdac_stream_sync_trigger: hold the link until the FIFO is ready.
        let sync = self.read32(0x38);
        if self.pci_id == RAVEN {
            self.write32(0x38, sync | bit);
        }
        self.write8(sd, self.read8(sd) | 2);
        self.started.store(true, Ordering::Release);
        if self.pci_id == RAVEN {
            let _ = self.wait_until(|| self.read8(sd + 3) & 0x20 != 0);
            self.write32(0x38, sync & !bit);
        }
    }

    fn position(&self) -> u32 {
        let index = (self.stream_offset - 0x80) / 0x20;
        // SAFETY: the first output has index <= 15 and position entries are 8 bytes.
        unsafe {
            self.dma
                .as_ptr()
                .add(POSITION_OFFSET + 8 * index)
                .cast::<u32>()
                .read_volatile()
        }
    }

    pub fn status_line(&self) -> String {
        format!("started={} paused={} LPIB={} SDSTS={:#04x} next_frame={}",
            self.started.load(Ordering::Acquire), self.paused.load(Ordering::Acquire),
            self.read32(self.stream_offset + 4), self.read8(self.stream_offset + 3),
            self.next_frame.load(Ordering::Acquire))
    }
    pub fn playback_status(&self) -> String {
        let sd = self.stream_offset;
        format!(
            "video LPIB={} DMApos={} SDSTS={:#04x} queued_frames={}\n",
            self.read32(sd + 4),
            self.position(),
            self.read8(sd + 3),
            self.next_frame.load(Ordering::Acquire)
        )
    }

    pub fn pump(&mut self) {
        // When the dedicated AP owns refill, BSP must not race it.
        if self.ap_pump.load(Ordering::Acquire) { return; }
        self.pump_shared();
    }
    fn pump_shared(&self) {
        if !self.started.load(Ordering::Acquire) || self.paused.load(Ordering::Acquire) {
            return;
        }
        // Try-lock: BSP refill (pause/seek/volume) holds this lock, AP
        // pump must never race it (v35 long-pause/resume corruption).
        if self.pump_lock.swap(true, Ordering::AcqRel) {
            return;
        }
        let position = self.read32(self.stream_offset + 0x04) as usize; // LPIB
        let current = (position / BUFFER_BYTES) % DESCRIPTOR_COUNT;
        loop {
            let descriptor = self.next_descriptor.load(Ordering::Acquire);
            if descriptor == current { break; }
            self.fill_descriptor(descriptor);
            self.next_descriptor.store((descriptor + 1) % DESCRIPTOR_COUNT, Ordering::Release);
        }
        self.pump_lock.store(false, Ordering::Release);
    }
    fn lock_pump(&self) {
        while self.pump_lock.swap(true, Ordering::AcqRel) {
            core::hint::spin_loop();
        }
    }
    fn unlock_pump(&self) {
        self.pump_lock.store(false, Ordering::Release);
    }
    extern "C" fn pump_ap(ctx: usize) {
        // SAFETY: ctx is the Hda device, alive until clear_audio_pump()
        // plus a settle stall in play_video before stop/drop.
        unsafe { (*(ctx as *const Self)).pump_shared(); }
    }
    pub fn register_ap_pump(&mut self) -> bool {
        self.ap_pump.store(true, Ordering::Release);
        crate::mp::set_audio_pump(self as *mut Self as usize, Self::pump_ap as usize);
        true
    }

    pub fn stop(&mut self) {
        if self.started.load(Ordering::Acquire) {
            let sd = self.stream_offset;
            self.write8(sd, self.read8(sd) & !2);
            let still = self.wait_until(|| self.read8(sd) & 2 == 0).is_err();
            self.started.store(still, Ordering::Release);
        }
    }

    /// Estimated frame currently reaching the DAC: queued frames minus
    /// the unplayed tail of the DMA ring.
    fn played_frame(&self) -> usize {
        let queued = self.next_frame.load(Ordering::Acquire);
        let lpib = self.read32(self.stream_offset + 0x04) as usize;
        let offset_frames = (lpib % BUFFER_BYTES) / 4;
        let unplayed = DESCRIPTOR_COUNT * FRAMES_PER_DESCRIPTOR - offset_frames;
        queued.saturating_sub(unplayed)
    }

    /// Refill the whole ring in playback order starting at the descriptor
    /// the hardware is reading, from `from_frame`. Caller sets paused
    /// first so the AP pump cannot race the refill.
    fn refill_ring(&self, from_frame: usize) {
        self.lock_pump();
        let current = (self.read32(self.stream_offset + 0x04) as usize / BUFFER_BYTES)
            % DESCRIPTOR_COUNT;
        self.next_descriptor.store(current, Ordering::Release);
        self.next_frame.store(from_frame, Ordering::Release);
        self.paused.store(false, Ordering::Release);
        for step in 0..DESCRIPTOR_COUNT {
            self.fill_descriptor((current + step) % DESCRIPTOR_COUNT);
        }
        self.next_descriptor.store(current, Ordering::Release);
        self.unlock_pump();
    }

    pub fn set_paused(&mut self, pause: bool) {
        if pause {
            let played = self.played_frame();
            self.lock_pump();
            self.paused.store(true, Ordering::Release);
            self.next_frame.store(played, Ordering::Release);
            // Silence the already-buffered ring so pause is immediate.
            for descriptor in 0..DESCRIPTOR_COUNT {
                self.fill_descriptor(descriptor);
            }
            self.next_frame.store(played, Ordering::Release);
            self.unlock_pump();
        } else {
            let from = self.next_frame.load(Ordering::Acquire);
            self.refill_ring(from);
        }
    }

    pub fn seek_to_us(&mut self, target_us: u64) {
        let frame = (target_us.saturating_mul(48_000) / 1_000_000) as usize;
        if self.paused.load(Ordering::Acquire) {
            self.next_frame.store(frame, Ordering::Release);
        } else {
            self.paused.store(true, Ordering::Release);
            self.refill_ring(frame);
        }
    }

    pub fn set_volume(&mut self, percent: u32) {
        self.volume.store(percent.min(100), Ordering::Release);
        if self.paused.load(Ordering::Acquire) || !self.started.load(Ordering::Acquire) {
            return;
        }
        // Rewrite only the descriptors ahead of the one hardware is
        // reading, with exactly the frames they already hold, at the
        // new volume. The old refill restarted the whole 2.7s ring
        // from the played frame, so every volume press replayed the
        // ring and lip sync fell seconds behind the video.
        self.lock_pump();
        let queued_end = self.next_frame.load(Ordering::Acquire);
        let current = (self.read32(self.stream_offset + 0x04) as usize / BUFFER_BYTES)
            % DESCRIPTOR_COUNT;
        // Skip current and next descriptor: hardware may enter the
        // next one while we rewrite. Change is audible ~170ms later.
        for step in 2..DESCRIPTOR_COUNT {
            let descriptor = (current + step) % DESCRIPTOR_COUNT;
            let start = queued_end
                .saturating_sub((DESCRIPTOR_COUNT - step) * FRAMES_PER_DESCRIPTOR);
            self.next_frame.store(start, Ordering::Release);
            self.fill_descriptor(descriptor);
        }
        self.next_frame.store(queued_end, Ordering::Release);
        self.unlock_pump();
    }

    fn initialize(&mut self) -> Result<String, ()> {
        // Acknowledge stale codec presence before the link reset.
        if self.read32(0x08) & 1 != 0 {
            self.write16(0x0e, 0x7fff);
        }
        let wake = self.read16(0x0c);
        self.write16(0x0c, wake | 0x7fff);
        // Controller reset.
        self.write32(0x08, self.read32(0x08) & !0x1); // GCTL.CRST = 0
        self.wait_until(|| self.read32(0x08) & 0x1 == 0)?;
        boot::stall(Duration::from_millis(10));
        self.write32(0x08, self.read32(0x08) | 0x1); // GCTL.CRST = 1
        self.wait_until(|| self.read32(0x08) & 0x1 != 0)?;
        boot::stall(Duration::from_millis(10));

        let state_status = self.read16(0x0e);
        self.diagnostics.push(format!(
            "HDA STATESTS={state_status:#06x} GCAP={:#06x}",
            self.read16(0x00)
        ));
        self.write16(0x0c, wake);
        self.write32(0x20, 0); // polled driver, no interrupt handler
        self.write16(0x0e, state_status);
        self.write8(0x5d, 0x05);
        let gcap = self.read16(0x00);
        (self.stream_offset, self.stream_tag) = playback::first_output(gcap, self.pci_id)
            .ok_or_else(|| self.diagnostics.push(String::from("No output stream")))?;
        self.diagnostics.push(format!(
            "stream_offset={:#x} tag={}",
            self.stream_offset, self.stream_tag
        ));
        self.setup_corb_rirb()?;

        // A physical laptop usually has two codecs: the GPU HDMI/DP codec
        // and the analog Realtek-style codec driving speakers/headphones.
        // Scan every codec and prefer the one with a speaker/headphone pin;
        // picking the first codec often configures HDMI and stays silent.
        let mut best: Option<(i32, u8, u32, Vec<Route>, u8, u32)> = None;
        for codec in 0..15u8 {
            if state_status & (1u16 << codec) == 0 {
                continue;
            }
            let Ok(vendor) = self.verb(codec, 0, 0xf00, 0x00) else {
                self.diagnostics
                    .push(format!("codec slot {codec}: verb timeout"));
                continue;
            };
            self.diagnostics.push(format!(
                "codec slot {codec}: {:04x}:{:04x}",
                vendor >> 16,
                vendor & 0xffff
            ));
            if vendor == 0 || vendor == 0xffff_ffff {
                continue;
            }
            let Ok(root_nodes) = self.verb(codec, 0, 0xf00, 0x04) else {
                continue;
            };
            let Ok(afg) = self.find_audio_function_group(codec, root_nodes) else {
                continue;
            };
            if self.power_up(codec, afg).is_err() {
                self.diagnostics
                    .push(format!("AFG {afg:#04x} failed to reach D0"));
                continue;
            }
            let Ok(widgets) = self.verb(codec, afg, 0xf00, 0x04) else {
                continue;
            };
            let paths = playback::select_routes(self.find_output_paths(codec, widgets));
            for (priority, pin, path) in &paths {
                self.diagnostics.push(format!(
                    "  pin {pin:#04x} priority {priority} path {path:02x?}"
                ));
            }
            let Some(score) = paths.iter().map(|(priority, _, _)| *priority).min() else {
                continue;
            };
            if best
                .as_ref()
                .is_none_or(|(best_score, _, _, _, _, _)| score < *best_score)
            {
                best = Some((score, codec, vendor, paths, afg, widgets));
            }
        }
        let (score, codec, vendor, paths, afg, widgets) = best.ok_or_else(|| {
            self.diagnostics
                .push(String::from("No usable analog codec path"));
        })?;
        self.score = score;
        self.codec = codec;
        // Power every widget to D0, like Linux snd_hda_codec_set_power_to_all.
        let widget_start = (widgets >> 16) as u8;
        let widget_count = (widgets & 0xff) as u8;
        for node in widget_start..widget_start.saturating_add(widget_count) {
            let capabilities = self.verb(codec, node, 0xf00, 0x09).unwrap_or(0);
            if capabilities & (1 << 10) != 0 {
                self.verb(codec, node, 0x705, 0x00)?;
            }
        }
        let afg_power = self.verb(codec, afg, 0xf05, 0x00).unwrap_or(0xffff);
        self.diagnostics.push(format!(
            "AFG {afg:#04x} power={afg_power:#04x} widgets {widget_start:#04x}+{widget_count}"
        ));
        let gpio = if vendor == ALC256 {
            self.init_alc256(codec, afg, &paths)?
        } else {
            0
        };
        let mut pin_list = String::new();
        for (priority, pin, path) in &paths {
            self.configure_path(codec, afg, path, *pin, *priority == 1)?;
            if !pin_list.is_empty() {
                pin_list.push_str(", ");
            }
            pin_list.push_str(&format!("{pin:#04x}"));
        }
        if gpio != 0 {
            self.verb(codec, afg, 0x718, gpio)?;
            self.verb(codec, afg, 0x717, gpio)?;
            self.verb(codec, afg, 0x715, gpio)?;
        }
        boot::stall(Duration::from_millis(50));
        let description = format!(
            "HDA codec {:04x}:{:04x} slot {} pins [{}]",
            vendor >> 16,
            vendor & 0xffff,
            codec,
            pin_list
        );

        self.prepare(&paths)?;
        self.log_routes(&paths);
        // 1 kHz probe at reduced level, independent of the media decoder.
        for descriptor in 0..DESCRIPTOR_COUNT {
            let offset = BUFFER_OFFSET + descriptor * BUFFER_BYTES;
            let buffer = unsafe {
                core::slice::from_raw_parts_mut(
                    self.dma.as_ptr().add(offset).cast::<i16>(),
                    FRAMES_PER_DESCRIPTOR * 2,
                )
            };
            for frame in 0..FRAMES_PER_DESCRIPTOR {
                let phase = (descriptor * FRAMES_PER_DESCRIPTOR + frame) % 48;
                let sample = if phase < 24 { 2400 } else { -2400 };
                buffer[frame * 2] = sample;
                buffer[frame * 2 + 1] = sample;
            }
            self.flush_cache(offset, BUFFER_BYTES);
        }
        self.next_frame.store(0, Ordering::Release);
        self.next_descriptor.store(0, Ordering::Release);
        compiler_fence(Ordering::SeqCst);
        let wall_before = self.read32(0x30);
        self.run_stream();
        boot::stall(Duration::from_millis(1000));
        let lpib = self.read32(self.stream_offset + 0x04);
        let status = self.read8(self.stream_offset + 0x03);
        let wall_after = self.read32(0x30);
        let control = self.read32(self.stream_offset) & 0x00ff_ffff;
        let fmt = self.read16(self.stream_offset + 0x12);
        let dma_pos = self.position();
        self.stop();
        self.diagnostics.push(format!(
            "running SDCTL={control:#08x} FMT={fmt:#06x} DMApos={dma_pos}"
        ));
        self.diagnostics.push(format!(
            "stream probe LPIB={lpib} SDSTS={status:#04x} WALCLK delta={}",
            wall_after.wrapping_sub(wall_before)
        ));
        if self.started.load(Ordering::Acquire) || status & 0x18 != 0 || (lpib == 0 && dma_pos == 0) {
            self.diagnostics
                .push(String::from("HDA probe stalled or DMA error"));
            return Err(());
        }
        self.prepare(&paths)?;
        Ok(description)
    }

    fn setup_corb_rirb(&mut self) -> Result<(), ()> {
        let base = self.dma.bus as u32;
        // Stop CORB/RIRB DMA while programming.
        self.write8(0x4c, 0);
        self.write8(0x5c, 0);

        self.write32(0x40, base + CORB_OFFSET as u32);
        self.write32(0x44, 0);
        self.write32(0x50, base + RIRB_OFFSET as u32);
        self.write32(0x54, 0);

        // Select the largest ring the controller supports. Capability bits:
        // bit4 = 2 entries, bit5 = 16 entries, bit6 = 256 entries.
        let corb_cap = self.read8(0x4e);
        let (corb_size, corb_entries) = if corb_cap & 0x40 != 0 {
            (0x02, 256)
        } else if corb_cap & 0x20 != 0 {
            (0x01, 16)
        } else {
            (0x00, 2)
        };
        self.write8(0x4e, corb_size);
        self.corb_entries = corb_entries;
        let rirb_cap = self.read8(0x5e);
        let (rirb_size, rirb_entries) = if rirb_cap & 0x40 != 0 {
            (0x02, 256)
        } else if rirb_cap & 0x20 != 0 {
            (0x01, 16)
        } else {
            (0x00, 2)
        };
        self.write8(0x5e, rirb_size);
        self.rirb_entries = rirb_entries;
        self.diagnostics.push(format!(
            "CORB cap={corb_cap:#04x} entries={corb_entries} RIRB cap={rirb_cap:#04x} entries={rirb_entries}"
        ));

        // Reset CORB read pointer and RIRB write pointer.
        self.write16(0x4a, 0x8000);
        self.wait_until(|| self.read16(0x4a) & 0x8000 != 0)?;
        self.write16(0x4a, 0x0000);
        let _ = self.wait_until(|| self.read16(0x4a) & 0x8000 == 0);
        self.write16(0x48, 0x0000); // CORBWP
        self.write16(0x58, 0x8000); // RIRBWP reset
        let _ = self.wait_until(|| self.read16(0x58) & 0x8000 == 0);
        self.write16(0x5a, 0x0001); // response interrupt count (unused, polled)

        self.write8(0x4c, 0x03); // CORB DMA run + memory-error interrupt enable
        self.write8(0x5c, 0x03); // RIRB DMA enable + response interrupt control
        boot::stall(Duration::from_millis(1));
        Ok(())
    }

    fn setup_stream(&mut self) -> Result<(), ()> {
        let offset = self.stream_offset;
        // snd_hdac_stream_reset: stop, acknowledge W1C status and pulse SRST.
        self.write8(offset, 0);
        self.wait_until(|| self.read8(offset) & 2 == 0)?;
        self.write8(offset + 3, 0x1c);
        self.write8(offset, 1);
        self.wait_until(|| self.read8(offset) & 1 != 0)?;
        self.write8(offset, 0);
        self.wait_until(|| self.read8(offset) & 1 == 0)?;
        self.write32(0x70, 0);
        // SAFETY: position DMA is disabled and the stream is stopped.
        unsafe { core::ptr::write_bytes(self.dma.as_ptr().add(POSITION_OFFSET), 0, 16 * 8) };
        self.flush_cache(POSITION_OFFSET, 16 * 8);
        for descriptor in 0..DESCRIPTOR_COUNT {
            let buffer_address = self.dma.bus + (BUFFER_OFFSET + descriptor * BUFFER_BYTES) as u64;
            // SAFETY: BDL entry is inside the DMA allocation.
            unsafe {
                let entry = self
                    .dma
                    .as_ptr()
                    .add(BDL_OFFSET + descriptor * 16)
                    .cast::<u64>();
                entry.write_volatile(buffer_address);
                entry.add(1).write_volatile(BUFFER_BYTES as u64); // length, no IOC
            }
        }
        self.flush_cache(BDL_OFFSET, DESCRIPTOR_COUNT * 16);
        compiler_fence(Ordering::SeqCst);
        // snd_hdac_stream_setup: tag, CBL, format, last index, then BDL.
        let bdl = self.dma.bus + BDL_OFFSET as u64;
        self.write32(offset, self.stream_tag << 20);
        self.write32(offset + 0x08, (DESCRIPTOR_COUNT * BUFFER_BYTES) as u32);
        self.write16(offset + 0x12, FORMAT);
        self.write16(offset + 0x0c, (DESCRIPTOR_COUNT - 1) as u16);
        self.write32(offset + 0x18, bdl as u32);
        self.write32(offset + 0x1c, (bdl >> 32) as u32);
        let pos = self.dma.bus + POSITION_OFFSET as u64;
        self.write32(0x74, (pos >> 32) as u32);
        self.write32(0x70, pos as u32 | 1);
        // Some virtual controllers report zero until the first RUN.
        for _ in 0..100 {
            if self.read16(offset + 0x10) != 0 {
                break;
            }
            boot::stall(Duration::from_micros(3));
        }
        Ok(())
    }

    fn prepare(&mut self, routes: &[Route]) -> Result<(), ()> {
        if self.setup_stream().is_err() {
            self.diagnostics
                .push(String::from("HDA stream reset failed"));
            return Err(());
        }
        let tag = self.stream_tag;
        if playback::bind_converters(self, routes, tag).is_err() {
            self.diagnostics
                .push(String::from("HDA converter prepare failed"));
            return Err(());
        }
        Ok(())
    }

    fn find_audio_function_group(&mut self, codec: u8, nodes: u32) -> Result<u8, ()> {
        let start = (nodes >> 16) as u8;
        let count = (nodes & 0xff) as u8;
        for node in start..start.saturating_add(count) {
            if let Ok(kind) = self.verb(codec, node, 0xf00, 0x05) {
                if kind & 0x7f == 0x01 {
                    return Ok(node);
                }
            }
        }
        Err(())
    }

    fn find_output_paths(&mut self, codec: u8, widgets: u32) -> Vec<Route> {
        let start = (widgets >> 16) as u8;
        let count = (widgets & 0xff) as u8;
        let mut pins: Vec<(i32, u8)> = Vec::new();
        for node in start..start.saturating_add(count) {
            let Ok(capabilities) = self.verb(codec, node, 0xf00, 0x09) else {
                continue;
            };
            if (capabilities >> 20) & 0x0f != 0x04 {
                continue; // not a pin complex
            }
            let Ok(pin_capabilities) = self.verb(codec, node, 0xf00, 0x0c) else {
                continue;
            };
            if pin_capabilities & 0x10 == 0 {
                continue; // not output capable
            }
            let Ok(config) = self.verb(codec, node, 0xf1c, 0) else {
                continue;
            };
            if let Some(priority) = playback::output_priority(config, capabilities) {
                pins.push((priority, node));
            }
        }
        pins.sort();
        let mut paths = Vec::new();
        for (priority, pin) in pins {
            let mut routes = Vec::new();
            let mut path = vec![pin];
            self.trace_all_to_dac(codec, pin, &mut path, 0, &mut routes);
            for route in routes {
                paths.push((priority, pin, route));
            }
        }
        paths
    }

    fn trace_all_to_dac(
        &mut self,
        codec: u8,
        node: u8,
        path: &mut Vec<u8>,
        depth: usize,
        routes: &mut Vec<Vec<u8>>,
    ) {
        if depth > 8 || routes.len() >= 8 {
            return;
        }
        let Ok(capabilities) = self.verb(codec, node, 0xf00, 0x09) else {
            return;
        };
        if (capabilities >> 20) & 0x0f == 0x00 && depth > 0 {
            routes.push(path.clone());
            return;
        }
        for input in self.connection_list(codec, node) {
            if path.contains(&input) {
                continue;
            }
            path.push(input);
            self.trace_all_to_dac(codec, input, path, depth + 1, routes);
            path.pop();
        }
    }

    fn connection_list(&mut self, codec: u8, node: u8) -> Vec<u8> {
        let Ok(length) = self.verb(codec, node, 0xf00, 0x0e) else {
            return Vec::new();
        };
        let count = (length & 0x7f) as usize;
        let long_form = length & 0x80 != 0;
        let mut result = Vec::new();
        let mut index = 0usize;
        while result.len() < count && index < 32 {
            let Ok(entry) = self.verb(codec, node, 0xf02, index as u8) else {
                break;
            };
            if long_form {
                result.push((entry & 0xffff) as u8);
                if result.len() < count {
                    result.push((entry >> 16) as u8);
                }
                index += 2;
            } else {
                for shift in [0, 8, 16, 24] {
                    if result.len() < count {
                        result.push((entry >> shift) as u8);
                    }
                }
                index += 4;
            }
        }
        result.retain(|node| *node != 0);
        result
    }

    fn power_up(&mut self, codec: u8, node: u8) -> Result<(), ()> {
        self.verb(codec, node, 0x705, 0)?;
        for _ in 0..100 {
            let state = self.verb(codec, node, 0xf05, 0)?;
            if state & 0x1ff == 0 {
                return Ok(());
            }
            boot::stall(Duration::from_millis(1));
        }
        Err(())
    }

    fn update_coef(
        &mut self,
        codec: u8,
        nid: u8,
        index: u16,
        mask: u16,
        bits: u16,
    ) -> Result<(), ()> {
        self.verb16(codec, nid, 5, index)?;
        let old = self.verb(codec, nid, 0xc00, 0)?;
        if old == u32::MAX {
            return Err(());
        }
        let value = (old as u16 & !mask) | (bits & mask);
        self.verb16(codec, nid, 5, index)?;
        self.verb16(codec, nid, 4, value)?;
        Ok(())
    }

    fn init_alc256(&mut self, codec: u8, afg: u8, routes: &[Route]) -> Result<u8, ()> {
        // alc_subsystem_id validates the pin SKU when PCI and codec IDs match.
        let ssid = self.verb(codec, afg, 0xf20, 0)?;
        let sku = self.verb(codec, 0x1d, 0xf1c, 0)?;
        let gpio = playback::amp_gpio(ssid, self.subsystem >> 16, sku);
        self.diagnostics.push(format!(
            "ALC256 ssid={ssid:08x} sku={sku:08x} gpio={gpio:02x}"
        ));

        // alc_fill_eapd_coef, then the jack-dependent alc256_init sequence.
        self.update_coef(codec, 0x20, 0x36, 1 << 13, 0)?;
        self.update_coef(codec, 0x20, 0x10, 1 << 9, 0)?;
        boot::stall(Duration::from_millis(30));
        if let Some((_, hp, _)) = routes.iter().find(|r| r.0 == 1) {
            let sense = self.verb(codec, *hp, 0xf09, 0)?;
            if sense != u32::MAX && sense & (1 << 31) != 0 {
                boot::stall(Duration::from_millis(2));
                self.update_coef(codec, 0x57, 4, 7, 1)?;
                self.verb(codec, *hp, 0x707, 0x40)?;
                boot::stall(Duration::from_millis(75));
                self.verb16(codec, *hp, 3, 0xb000)?;
                boot::stall(Duration::from_millis(75));
                self.update_coef(codec, 0x57, 4, 7, 4)?;
            }
        }
        self.update_coef(codec, 0x20, 0x46, 3 << 12, 0)?;
        self.update_coef(codec, 0x53, 2, 0x8000, 0x8000)?;
        self.update_coef(codec, 0x53, 2, 0x8000, 0)?;
        self.update_coef(codec, 0x20, 0x36, 0xffff, 0x5757)?;
        Ok(gpio)
    }

    fn configure_path(
        &mut self,
        codec: u8,
        afg: u8,
        path: &[u8],
        pin: u8,
        headphone: bool,
    ) -> Result<(), ()> {
        let pin_caps = self.verb(codec, pin, 0xf00, 0x0c)?;
        let control = if headphone && pin_caps & 8 != 0 {
            0xc0
        } else {
            0x40
        };
        self.verb(codec, pin, 0x707, control)?;
        for (i, &node) in path.iter().enumerate() {
            let wcaps = self.verb(codec, node, 0xf00, 0x09)?;
            let amp_node = if wcaps & 8 != 0 { node } else { afg };
            if let Some(next) = path.get(i + 1) {
                let inputs = self.connection_list(codec, node);
                let index = inputs.iter().position(|n| n == next).ok_or(())?;
                // Mixers use separate input amps. Other widgets use a selector.
                if inputs.len() > 1 && ((wcaps >> 20) & 15) != 2 {
                    self.verb(codec, node, 0x701, index as u8)?;
                }
                if wcaps & 2 != 0 && index < 16 {
                    let gain = playback::unity_gain(self.verb(codec, amp_node, 0xf00, 0x0d)?);
                    self.verb16(codec, node, 3, 0x7000 | (index as u16) << 8 | gain)?;
                }
            }
            if wcaps & 4 != 0 {
                let gain = playback::unity_gain(self.verb(codec, amp_node, 0xf00, 0x12)?);
                self.verb16(codec, node, 3, 0xb000 | gain)?;
            }
        }
        if pin_caps & (1 << 16) != 0 {
            self.verb(codec, pin, 0x70c, 2)?;
        }
        Ok(())
    }

    fn log_routes(&mut self, routes: &[Route]) {
        let c = self.codec;
        for (_, pin, path) in routes {
            let dac = *path.last().unwrap();
            let fmt = self.verb(c, dac, 0xa00, 0).unwrap_or(u32::MAX);
            let stream = self.verb(c, dac, 0xf06, 0).unwrap_or(u32::MAX);
            let left = self.verb16(c, dac, 0xb, 0xa000).unwrap_or(u32::MAX);
            let right = self.verb16(c, dac, 0xb, 0x8000).unwrap_or(u32::MAX);
            let power = self.verb(c, dac, 0xf05, 0).unwrap_or(u32::MAX);
            self.diagnostics.push(format!("DAC {dac:02x} fmt={fmt:04x} stream={stream:02x} L/R={left:02x}/{right:02x} power={power:x}"));
            let ctl = self.verb(c, *pin, 0xf07, 0).unwrap_or(u32::MAX);
            let eapd = self.verb(c, *pin, 0xf0c, 0).unwrap_or(u32::MAX);
            let select = self.verb(c, *pin, 0xf01, 0).unwrap_or(u32::MAX);
            let sense = self.verb(c, *pin, 0xf09, 0).unwrap_or(u32::MAX);
            self.diagnostics.push(format!(
                "pin {pin:02x} ctl={ctl:02x} EAPD={eapd:02x} select={select} sense={sense:08x}"
            ));
        }
    }

    /// Send a 12-bit verb with an 8-bit payload, return the response.
    fn verb(&mut self, codec: u8, node: u8, verb: u32, payload: u8) -> Result<u32, ()> {
        let command =
            (u32::from(codec) << 28) | (u32::from(node) << 20) | (verb << 8) | u32::from(payload);
        self.send_command(command)
    }

    /// Send a 4-bit verb with a 16-bit payload, return the response.
    fn verb16(&mut self, codec: u8, node: u8, verb: u32, payload: u16) -> Result<u32, ()> {
        let command =
            (u32::from(codec) << 28) | (u32::from(node) << 20) | (verb << 16) | u32::from(payload);
        self.send_command(command)
    }

    fn send_command(&mut self, command: u32) -> Result<u32, ()> {
        let result = if self.immediate_fallback.is_some() {
            self.send_command_immediate(command)
        } else {
            self.send_command_ring(command)
        };
        if result.is_err() {
            if self.command_errors == 0 {
                self.diagnostics
                    .push(format!("first command error={command:08x}"));
            }
            self.command_errors += 1;
        }
        result
    }

    fn send_command_ring(&mut self, command: u32) -> Result<u32, ()> {
        let corb_mask = self.corb_entries - 1;
        let corb_write = (self.read16(0x48) + 1) & corb_mask;
        // SAFETY: CORB entry is inside the DMA allocation.
        unsafe {
            self.dma
                .as_ptr()
                .add(CORB_OFFSET + usize::from(corb_write) * 4)
                .cast::<u32>()
                .write_volatile(command);
        }
        compiler_fence(Ordering::SeqCst);
        let rirb_mask = self.rirb_entries - 1;
        let mut rp = self.read16(0x58) & rirb_mask;
        let is_get = command & (1 << 19) != 0;
        let mut reason = "timeout";
        self.write16(0x48, corb_write);
        'poll: for _ in 0..1000 {
            let rirb_write = self.read16(0x58) & rirb_mask;
            while rp != rirb_write {
                rp = (rp + 1) & rirb_mask;
                // SAFETY: rp is masked to the ring size. Each entry is two dwords.
                let (response, ext) = unsafe {
                    let entry = self
                        .dma
                        .as_ptr()
                        .add(RIRB_OFFSET + usize::from(rp) * 8)
                        .cast::<u32>();
                    (entry.read_volatile(), entry.add(1).read_volatile())
                };
                if ext & 0x1f != command >> 28 {
                    continue; // unsolicited event or response from another codec
                }
                // Keep the AMD workaround only for an impossible root vendor ID.
                if command & 0x0fff_ffff == 0x000f_0000 && matches!(response, 0 | u32::MAX) {
                    reason = "bad-id";
                    break 'poll;
                }
                // HDA 7.3.3: most SETs acknowledge with zero. Replaying a
                // coefficient write can overwrite the next coefficient.
                if !is_get && response == 0 {
                    self.zero_set_acks += 1;
                }
                return Ok(response);
            }
            boot::stall(Duration::from_micros(100));
        }
        // HDA 3.4: ring DMA and immediate commands are mutually exclusive.
        self.write8(0x4c, 0);
        self.write8(0x5c, 0);
        self.wait_until(|| (self.read8(0x4c) | self.read8(0x5c)) & 2 == 0)?;
        self.write32(0x08, self.read32(0x08) & !(1 << 8)); // GCTL.UNSOL
        self.immediate_fallback = Some((reason, command));
        if !is_get {
            return Err(()); // a timed-out SET may already have taken effect
        }
        self.send_command_immediate(command)
    }

    fn send_command_immediate(&mut self, command: u32) -> Result<u32, ()> {
        // ICS: bit0 ICB (busy), bit1 IRV (result valid).
        self.wait_until(|| self.read16(0x68) & 0x1 == 0)?;
        self.write16(0x68, 0x2); // discard any stale IRV before issuing ICOI
        self.write32(0x60, command); // ICOI
        self.write16(0x68, 0x1); // ICB
        for _ in 0..1000 {
            let status = self.read16(0x68);
            if status & 3 == 2 {
                let response = self.read32(0x64); // ICII
                self.write16(0x68, 0x2); // clear IRV
                                         // ICVER advertises the optional unsolicited and address bits.
                let address = (status >> 4) & 15;
                if status & 4 != 0 && (status & 8 != 0 || address != (command >> 28) as u16) {
                    return Err(());
                }
                return Ok(response);
            }
            boot::stall(Duration::from_micros(100));
        }
        Err(())
    }

    fn flush_cache(&self, offset: usize, length: usize) {
        // Explicitly write back cache lines so a non-coherent DMA engine
        // sees fresh PCM/BDL data even if snoop is not effective.
        let base = unsafe { self.dma.as_ptr().add(offset) };
        let mut line = 0usize;
        while line < length {
            unsafe {
                core::arch::asm!(
                    "clflush [{}]",
                    in(reg) base.add(line),
                    options(nostack, preserves_flags)
                );
            }
            line += 64;
        }
        unsafe {
            core::arch::asm!("mfence", options(nostack, preserves_flags));
        }
    }

    fn fill_descriptor(&self, descriptor: usize) {
        let offset = BUFFER_OFFSET + descriptor * BUFFER_BYTES;
        // SAFETY: buffer is inside the DMA allocation.
        let buffer = unsafe {
            core::slice::from_raw_parts_mut(
                self.dma.as_ptr().add(offset).cast::<i16>(),
                FRAMES_PER_DESCRIPTOR * 2,
            )
        };
        if self.paused.load(Ordering::Acquire) {
            buffer.fill(0);
            self.flush_cache(offset, BUFFER_BYTES);
            return;
        }
        let volume = self.volume.load(Ordering::Acquire).min(100) as i32;
        let base_frame = self.next_frame.fetch_add(FRAMES_PER_DESCRIPTOR, Ordering::AcqRel);
        for frame in 0..FRAMES_PER_DESCRIPTOR {
            let source = base_frame + frame;
            let (left, right) = if source * 2 + 1 < self.pcm.len() {
                (self.pcm[source * 2], self.pcm[source * 2 + 1])
            } else {
                (0, 0)
            };
            buffer[frame * 2] = (i32::from(left) * volume / 100) as i16;
            buffer[frame * 2 + 1] = (i32::from(right) * volume / 100) as i16;
        }
        self.flush_cache(offset, BUFFER_BYTES);
    }

    fn wait_until(&self, mut condition: impl FnMut() -> bool) -> Result<(), ()> {
        for _ in 0..1000 {
            if condition() {
                return Ok(());
            }
            boot::stall(Duration::from_micros(100));
        }
        Err(())
    }

    fn read8(&self, offset: usize) -> u8 {
        // SAFETY: mmio came from the HDA PCI BAR.
        unsafe { ((self.mmio + offset) as *const u8).read_volatile() }
    }

    fn read16(&self, offset: usize) -> u16 {
        // SAFETY: mmio came from the HDA PCI BAR.
        unsafe { ((self.mmio + offset) as *const u16).read_volatile() }
    }

    fn read32(&self, offset: usize) -> u32 {
        // SAFETY: mmio came from the HDA PCI BAR.
        unsafe { ((self.mmio + offset) as *const u32).read_volatile() }
    }

    fn write8(&self, offset: usize, value: u8) {
        // SAFETY: mmio came from the HDA PCI BAR.
        unsafe { ((self.mmio + offset) as *mut u8).write_volatile(value) }
    }

    fn write16(&self, offset: usize, value: u16) {
        // SAFETY: mmio came from the HDA PCI BAR.
        unsafe { ((self.mmio + offset) as *mut u16).write_volatile(value) }
    }

    fn write32(&self, offset: usize, value: u32) {
        // SAFETY: mmio came from the HDA PCI BAR.
        unsafe { ((self.mmio + offset) as *mut u32).write_volatile(value) }
    }
}

impl playback::Converter for Hda {
    fn stream_id(&mut self, nid: u8, stream: u8) -> Result<(), ()> {
        self.verb(self.codec, nid, 0x706, stream).map(|_| ())
    }
    fn settle(&self) {
        boot::stall(Duration::from_millis(1));
    }
    fn format(&mut self, nid: u8, fmt: u16) -> Result<(), ()> {
        self.verb16(self.codec, nid, 2, fmt).map(|_| ())
    }
}

impl Drop for Hda {
    fn drop(&mut self) {
        self.stop();
        self.write8(0x4c, 0);
        self.write8(0x5c, 0);
        self.write32(0x70, 0);
        // Keep memory pinned if any engine refuses to relinquish the buffer.
        let stopped = self.wait_until(|| {
            (self.read8(0x4c) | self.read8(0x5c)) & 2 == 0
                && self.read32(0x70) & 1 == 0
                && (self.stream_offset == 0 || self.read8(self.stream_offset) & 2 == 0)
        });
        if stopped.is_ok() {
            // SAFETY: no DMA engine can dereference the buffer any more.
            unsafe {
                self.dma.release();
            }
        }
    }
}

struct ControllerInfo {
    mmio: usize,
    pci_id: u32,
    subsystem: u32,
    bus: u8,
    device: u8,
    function: u8,
}

fn find_hda_controllers() -> Vec<ControllerInfo> {
    let mut controllers = Vec::new();
    for bus in 0..=255u8 {
        for device in 0..32u8 {
            for function in 0..8u8 {
                let vendor_device = pci_read32(bus, device, function, 0x00);
                if vendor_device == 0xffff_ffff {
                    if function == 0 {
                        break;
                    }
                    continue;
                }
                let class = pci_read32(bus, device, function, 0x08) >> 8;
                if class != 0x04_03_00 {
                    continue; // multimedia / HD audio
                }
                // The GPU functions are display audio only on the target laptop.
                if matches!(vendor_device, 0xab28_1002 | 0x1637_1002) {
                    continue;
                }
                let bar0 = pci_read32(bus, device, function, 0x10);
                if bar0 & 1 != 0 {
                    continue; // need MMIO BAR
                }
                let mut address = u64::from(bar0 & !0x0f);
                if bar0 & 0x06 == 0x04 {
                    let bar1 = pci_read32(bus, device, function, 0x14);
                    address |= u64::from(bar1) << 32;
                }
                if address == 0 {
                    continue;
                }
                // Wake the function to D0; firmware may leave audio
                // functions in D3, where the codec link stays silent.
                let mut capability = pci_read32(bus, device, function, 0x34) & 0xfc;
                for _ in 0..48 {
                    if !(0x40..=0xf8).contains(&capability) {
                        break;
                    }
                    let header = pci_read32(bus, device, function, capability as u8);
                    if header & 0xff == 0x01 {
                        let pmcsr_offset = (capability + 4) as u8;
                        let pmcsr = pci_read32(bus, device, function, pmcsr_offset);
                        if pmcsr & 3 != 0 {
                            pci_write16(
                                bus,
                                device,
                                function,
                                pmcsr_offset,
                                pmcsr as u16 & !0x8003,
                            );
                            boot::stall(Duration::from_millis(10));
                        }
                        break;
                    }
                    capability = (header >> 8) & 0xfc;
                }
                let command = pci_read32(bus, device, function, 0x04) as u16;
                // Use a word write so PCI status W1C bits are preserved.
                pci_write16(bus, device, function, 0x04, command | 0x0006);
                // Linux azx_init_pci: AMD/ATI controllers need snoop
                // enabled (PCI config 0x42 bits 0-2 = 2), otherwise DMA
                // reads stale cached memory and playback is silent.
                if vendor_device & 0xffff == 0x1022 || vendor_device & 0xffff == 0x1002 {
                    let misc = pci_read32(bus, device, function, 0x40);
                    pci_write32(
                        bus,
                        device,
                        function,
                        0x40,
                        (misc & !(0x07 << 16)) | (0x02 << 16),
                    );
                }
                controllers.push(ControllerInfo {
                    mmio: address as usize,
                    pci_id: vendor_device,
                    subsystem: pci_read32(bus, device, function, 0x2c),
                    bus,
                    device,
                    function,
                });
            }
        }
    }
    controllers
}

fn pci_address(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    0x8000_0000
        | (u32::from(bus) << 16)
        | (u32::from(device) << 11)
        | (u32::from(function) << 8)
        | u32::from(offset & 0xfc)
}

fn pci_read32(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    // SAFETY: 0xcf8/0xcfc are the standard PCI configuration ports.
    unsafe {
        out32(0x0cf8, pci_address(bus, device, function, offset));
        in32(0x0cfc)
    }
}

fn pci_write16(bus: u8, device: u8, function: u8, offset: u8, value: u16) {
    // SAFETY: these are word-aligned PCI command and PM control registers.
    unsafe {
        out32(0x0cf8, pci_address(bus, device, function, offset));
        asm!("out dx, ax", in("dx") (0x0cfcu16 + u16::from(offset & 2)), in("ax") value, options(nomem, nostack));
    }
}

fn pci_write32(bus: u8, device: u8, function: u8, offset: u8, value: u32) {
    // SAFETY: 0xcf8/0xcfc are the standard PCI configuration ports.
    unsafe {
        out32(0x0cf8, pci_address(bus, device, function, offset));
        out32(0x0cfc, value);
    }
}

unsafe fn in32(port: u16) -> u32 {
    let value: u32;
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") value, options(nomem, nostack));
    }
    value
}

unsafe fn out32(port: u16, value: u32) {
    // SAFETY: caller supplies a valid I/O port.
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") value, options(nomem, nostack));
    }
}
