//! Pure-Rust AC-3 (Dolby Digital) decoder, vendored from
//! `oxideav-ac3` 0.0.15 (MIT, see ../LICENSE) and patched for
//! `no_std` UEFI.
//!
//! Only the base AC-3 decode path is vendored: syncinfo, BSI, audio
//! blocks, IMDCT, tables, DRC settings and the §7.8 downmix. The
//! upstream encoder, E-AC-3/Atmos decoder, elementary-stream
//! container and registry glue are left out, and the two
//! `oxideav-core` pieces the decoder needs (error type, bit reader)
//! are replaced by [`core_shim`]. E-AC-3 packets (`bsid > 10`) are
//! rejected rather than mis-decoded.

#![no_std]
#![allow(clippy::needless_range_loop, dead_code)]

#[macro_use]
extern crate alloc;

use alloc::{format, string::String, vec, vec::Vec};

mod audblk;
mod bsi;
mod core_shim;
mod downmix;
mod drc;
mod float_ext;
mod imdct;
mod once;
mod syncinfo;
mod tables;

// `Ac3State` carries an enhanced-coupling state field for the E-AC-3
// path, which is not vendored; the base AC-3 decoder never touches it.
mod eac3 {
    pub mod ecpl {
        #[derive(Clone, Default)]
        pub struct EcplState;
        impl EcplState {
            pub fn new() -> Self {
                Self
            }
        }
    }
}

use audblk::{Ac3State, BLOCKS_PER_FRAME, SAMPLES_PER_BLOCK};
use downmix::{Downmix, DownmixMode};

/// Samples produced per AC-3 syncframe, per channel.
pub const SAMPLES_PER_FRAME: usize = BLOCKS_PER_FRAME * SAMPLES_PER_BLOCK;

/// Stateful AC-3 decoder producing interleaved stereo i16 PCM at the
/// stream's sample rate. Multichannel sources are downmixed with the
/// A/52 §7.8 LoRo equations using the centre/surround mix levels from
/// the bitstream; the LFE channel is dropped, as §7.8 allows.
pub struct Ac3Decoder {
    state: Ac3State,
}

impl Default for Ac3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac3Decoder {
    pub fn new() -> Self {
        Self {
            state: Ac3State::new(),
        }
    }

    /// Decode one packet holding one or more whole AC-3 syncframes.
    /// Returns interleaved stereo samples and the sample rate.
    pub fn decode_packet(&mut self, packet: &[u8]) -> Result<(Vec<i16>, u32), String> {
        let mut output = Vec::new();
        let mut sample_rate = 48_000u32;
        let mut rest = packet;
        while rest.len() >= 6 {
            let si = syncinfo::parse(rest).map_err(|error| format!("{error}"))?;
            let frame_length = si.frame_length as usize;
            if frame_length == 0 || frame_length > rest.len() {
                return Err(format!(
                    "AC-3 frame length {frame_length} exceeds packet of {} bytes",
                    rest.len()
                ));
            }
            let frame = &rest[..frame_length];
            let bsi = bsi::parse(&frame[5..]).map_err(|error| format!("{error}"))?;
            if bsi.bsid > 10 {
                return Err(format!(
                    "E-AC-3 (bsid {}) is not supported, only base AC-3",
                    bsi.bsid
                ));
            }
            sample_rate = si.sample_rate;

            let channels = bsi.nchans as usize;
            let mut floats = vec![0.0f32; SAMPLES_PER_FRAME * channels];
            audblk::decode_frame(&mut self.state, &si, &bsi, frame, &mut floats)
                .map_err(|error| format!("{error}"))?;

            let stereo = downmix_to_stereo(&floats, &bsi);
            output.extend(stereo.iter().map(|sample| float_to_i16(*sample)));
            rest = &rest[frame_length..];
        }
        if output.is_empty() {
            return Err(format!("AC-3 packet of {} bytes held no syncframe", packet.len()));
        }
        Ok((output, sample_rate))
    }
}

fn downmix_to_stereo(floats: &[f32], bsi: &bsi::Bsi) -> Vec<f32> {
    let mode = DownmixMode::resolve_for_source(Some(2), bsi.nfchans, bsi.nchans as u16);
    if matches!(mode, DownmixMode::Passthrough) {
        // Already stereo (or dual-mono treated as L/R by the matrix
        // builder only when a downmix runs; passthrough here means a
        // plain 2.0 source).
        return floats.to_vec();
    }
    let dmx = Downmix::from_bsi(bsi, mode);
    let nfchans = bsi.nfchans as usize;
    let nchans = bsi.nchans as usize;
    let mut out = vec![0.0f32; SAMPLES_PER_FRAME * 2];
    for blk in 0..BLOCKS_PER_FRAME {
        let mut per_ch: [[f32; SAMPLES_PER_BLOCK]; 5] = [[0.0; SAMPLES_PER_BLOCK]; 5];
        let base = blk * SAMPLES_PER_BLOCK * nchans;
        for n in 0..SAMPLES_PER_BLOCK {
            for ch in 0..nfchans.min(5).min(nchans) {
                per_ch[ch][n] = floats[base + n * nchans + ch];
            }
        }
        let out_base = blk * SAMPLES_PER_BLOCK * 2;
        dmx.apply(
            &per_ch,
            SAMPLES_PER_BLOCK,
            &mut out[out_base..out_base + SAMPLES_PER_BLOCK * 2],
        );
    }
    out
}

fn float_to_i16(value: f32) -> i16 {
    (value.clamp(-1.0, 1.0) * 32_767.0) as i16
}
