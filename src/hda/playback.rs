//! Hardware-independent HDA playback decisions, also compiled by host-check.
use alloc::vec::Vec;

pub const FORMAT: u16 = 0x0011; // 48 kHz, 16-bit stereo
pub const RAVEN: u32 = 0x15e3_1022;
pub const ALC256: u32 = 0x10ec_0256;
pub type Route = (i32, u8, Vec<u8>);

pub fn first_output(gcap: u16, pci_id: u32) -> Option<(usize, u32)> {
    let inputs = usize::from((gcap >> 8) & 15);
    let outputs = usize::from((gcap >> 12) & 15);
    if outputs == 0 {
        return None;
    }
    // Use the first playback engine. Raven uses Linux's index + 1 tag.
    // The original VirtualBox builds used tag 1 for this single stream.
    let tag = if pci_id == RAVEN && inputs < 15 {
        inputs as u32 + 1
    } else {
        1
    };
    Some((0x80 + 0x20 * inputs, tag))
}

pub fn output_priority(config: u32, wcaps: u32) -> Option<i32> {
    if config >> 30 == 1 || wcaps & (1 << 9) != 0 {
        return None; // disconnected or digital, including HDMI/DP
    }
    match (config >> 20) & 15 {
        1 => Some(0), // speaker
        2 => Some(1), // headphone
        0 => Some(2), // line out
        _ => None,    // never drive a microphone or input as an output
    }
}

// Assign one route per pin in priority order. Keep front L/R on each DAC.
// Prefer independent DACs, but allow a shared converter on simpler codecs.
pub fn select_routes(mut candidates: Vec<Route>) -> Vec<Route> {
    candidates.sort_by_key(|(priority, pin, path)| (*priority, *pin, path.len()));
    let mut selected: Vec<Route> = Vec::new();
    let mut used = Vec::new();
    for group in candidates.chunk_by(|a, b| a.1 == b.1) {
        let Some(route) = group
            .iter()
            .find(|r| r.2.last().is_some_and(|d| !used.contains(d)))
            .or_else(|| group.iter().find(|r| !r.2.is_empty()))
        else {
            continue;
        };
        used.push(*route.2.last().unwrap());
        selected.push(route.clone());
    }
    selected
}

pub fn unity_gain(caps: u32) -> u16 {
    let offset = caps & 0x7f;
    let max = (caps >> 8) & 0x7f;
    offset.min(max) as u16
}

pub fn amp_gpio(codec_ssid: u32, pci_device: u32, pin_cfg: u32) -> u8 {
    let id = codec_ssid & 0xffff;
    let sku = if id != pci_device && id & 1 != 0 {
        id
    } else if pin_cfg >> 30 == 1
        && pin_cfg & 1 != 0
        && ((pin_cfg >> 16) & 15) == (pin_cfg & 0xfffe).count_ones()
    {
        pin_cfg
    } else {
        return 0;
    };
    match (sku >> 3) & 7 {
        1 => 1,
        3 => 2,
        7 => 4,
        _ => 0,
    }
}

pub trait Converter {
    fn stream_id(&mut self, nid: u8, stream: u8) -> Result<(), ()>;
    fn format(&mut self, nid: u8, fmt: u16) -> Result<(), ()>;
    fn settle(&self);
}

// azx_pcm_prepare -> snd_hda_multi_out_analog_prepare -> snd_hda_codec_setup_stream.
// Called only after programming SDnFMT and the descriptor on each preparation.
pub fn bind_converters(io: &mut impl Converter, routes: &[Route], tag: u32) -> Result<(), ()> {
    if !(1..=15).contains(&tag) || routes.is_empty() {
        return Err(());
    }
    let mut bound = [false; 256];
    for (_, _, path) in routes {
        let dac = *path.last().ok_or(())?;
        if !bound[dac as usize] {
            io.stream_id(dac, (tag as u8) << 4)?;
            io.settle();
            io.format(dac, FORMAT)?;
            bound[dac as usize] = true;
        }
    }
    Ok(())
}
