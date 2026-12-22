//! Pure-Rust AAC decoder, vendored from `oxideav-aac` 0.2.1 (MIT,
//! see ../LICENSE) and patched for `no_std` UEFI.
//!
//! Decoder only: the upstream encoders (AAC-LC / HE-AAC / PS / SBR
//! writers as standalone modules), the BSAC and scalable decoders,
//! the ADTS/LATM container drivers and the `oxideav-core` registry
//! glue are left out. What remains is the decode closure of
//! [`decode::StreamDecoder`] — AAC Main/LC/SSR/LTP, HE-AAC v1 (SBR)
//! and v2 (SBR + parametric stereo) with explicit or implicit
//! signalling, ER AAC LC/LTP/LD/ELD, multichannel up to 7.1 — plus
//! the `AudioSpecificConfig` parser. Per-element syntax writers that
//! are interleaved with the parsers upstream are retained unused.
//! The two `oxideav-core` pieces the decoder needs (bit reader/
//! writer, channel layout vocabulary) are replaced by [`core_shim`];
//! `std` collections/locks become `alloc`/`core` equivalents and
//! float math goes through `libm` ([`float_ext`]).
//!
//! The public surface is [`AacDecoder`]: configured from the
//! container's `AudioSpecificConfig` (MP4 `esds` DecoderSpecificInfo,
//! Matroska `A_AAC` CodecPrivate), fed one bare access unit per
//! packet, returning interleaved i16 PCM at the stream's native
//! rate and channel count in canonical speaker order (5.1 is
//! `L, R, C, LFE, Ls, Rs`). HE-AAC packets produce twice the core
//! frame length at twice the core rate.

#![no_std]
#![allow(
    dead_code,
    unused_imports,
    unreachable_patterns,
    clippy::needless_range_loop
)]

#[macro_use]
extern crate alloc;

use alloc::{format, string::String, vec::Vec};

mod core_shim;
mod float_ext;
mod once;

mod adts;
mod adts_crc;
mod asc;
mod cce;
mod channel_map;
mod crc;
mod decode;
mod decoded_spectrum;
mod dequant;
mod eld_window;
mod element_decode;
mod ep_config;
mod error;
mod extension_payload;
mod filterbank;
mod gain_control;
mod gain_control_data;
mod hcr;
mod hcr_decode;
mod ics_body;
mod ics_info;
mod intensity_stereo;
mod ipqf;
mod ltp;
mod ms_stereo;
mod pce;
mod pcm;
mod pns;
mod predictor;
mod ps_data;
mod ps_decoder;
mod ps_decorr;
mod ps_huffman;
mod ps_hybrid;
mod ps_map;
mod ps_stereo;
mod pulse_data;
mod raw_data_block;
mod rvlc;
mod sbr_decoder;
mod sbr_dequant;
mod sbr_element;
mod sbr_env_adjust;
mod sbr_envelope;
mod sbr_extension;
mod sbr_freq_bands;
mod sbr_grid;
mod sbr_header;
mod sbr_hf_gen;
mod sbr_huffman;
mod sbr_limiter;
mod sbr_lp;
mod sbr_noise_table;
mod sbr_qmf;
mod sbr_reconstruct;
mod sbr_time_grid;
mod scale_factor_data;
mod section_data;
mod spectral_codebook;
mod spectral_data;
mod spectral_fast;
mod spectrum_huffman;
mod ssr;
mod ssr_filterbank;
mod swb_offset;
mod tns_coef;
mod tns_data;
mod tns_frame;
mod tns_max;

use asc::{AudioSpecificConfig, FrameLength};
use decode::StreamDecoder;

pub use error::Error;
type Result<T> = core::result::Result<T, Error>;

/// Stateful AAC decoder for one stream, configured by its
/// `AudioSpecificConfig`.
pub struct AacDecoder {
    stream: StreamDecoder,
    asc: AudioSpecificConfig,
    /// Output geometry of the most recent packet (the ASC-declared
    /// geometry before the first one).
    sample_rate: u32,
    channels: usize,
    frame_len: usize,
}

impl AacDecoder {
    /// Configure from the container extra data: an
    /// `AudioSpecificConfig`, possibly with trailing carrier bytes.
    pub fn new(extra_data: &[u8]) -> core::result::Result<Self, String> {
        let (asc, _) = AudioSpecificConfig::parse(extra_data)
            .map_err(|error| format!("AAC AudioSpecificConfig: {error}"))?;
        // Scalable (AOT 6/20) and ER BSAC (AOT 22) need decoders
        // that are not vendored; reject here so the caller can fall
        // back instead of padding every packet with silence.
        if matches!(asc.aot, 6 | 20 | 22) {
            return Err(format!(
                "AAC audio object type {} is not supported by the vendored decoder",
                asc.aot
            ));
        }
        let mut stream = StreamDecoder::new();
        stream.set_frame_family(swb_offset::FrameFamily::from_aot_and_flag(
            asc.aot,
            asc.ga_body.frame_length == FrameLength::Long960,
        ));
        let sbr = asc.sbr_present;
        let sample_rate = if sbr {
            asc.extension_sample_rate
                .unwrap_or_else(|| asc.sample_rate.saturating_mul(2))
        } else {
            asc.sample_rate
        };
        let channels = if asc.ps_present {
            2
        } else {
            asc.channel_count()
        };
        let frame_len = stream.frame_family().frame_len() * if sbr { 2 } else { 1 };
        Ok(Self {
            stream,
            asc,
            sample_rate,
            channels,
            frame_len,
        })
    }

    /// Native sample rate of the decoded PCM (SBR output rate for
    /// HE-AAC).
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Native channel count of the decoded PCM.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Samples per channel one packet produces; the silence length
    /// for a packet that fails to decode.
    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    /// Decode one access unit (or a whole ADTS frame, if the packet
    /// carries one). Returns interleaved i16 PCM in canonical
    /// speaker order, its sample rate and its channel count.
    pub fn decode_packet(
        &mut self,
        packet: &[u8],
    ) -> core::result::Result<(Vec<i16>, u32, usize), String> {
        let decoded = if is_adts_frame(packet) {
            self.stream.decode_adts_frame(packet)
        } else {
            decode_access_unit(&mut self.stream, &self.asc, packet)
        }
        .map_err(|error| format!("AAC decode: {error}"))?;
        if decoded.channels == 0 || decoded.pcm.is_empty() {
            return Err(String::from("AAC decode: packet held no channel element"));
        }
        self.sample_rate = decoded.sample_rate;
        self.channels = decoded.channels;
        self.frame_len = decoded.pcm.len() / decoded.channels;
        Ok((decoded.pcm, decoded.sample_rate, decoded.channels))
    }
}

/// A packet that is exactly one ADTS frame: 12-bit syncword and a
/// frame length covering the whole packet, so a raw access unit
/// that merely starts with `0xFF 0xF*` is not misrouted.
fn is_adts_frame(packet: &[u8]) -> bool {
    if packet.len() < 7 || packet[0] != 0xFF || packet[1] & 0xF0 != 0xF0 {
        return false;
    }
    let frame_length = (usize::from(packet[3] & 0x03) << 11)
        | (usize::from(packet[4]) << 3)
        | (usize::from(packet[5]) >> 5);
    frame_length == packet.len()
}

/// Decode one out-of-band-configured access unit against `dec`
/// (adapted from upstream `latm::decode_access_unit`; the LATM
/// container driver itself is not vendored).
fn decode_access_unit(
    dec: &mut StreamDecoder,
    asc: &AudioSpecificConfig,
    au: &[u8],
) -> Result<decode::DecodedFrame> {
    // An SBR-signalling ASC needs no pre-rejection: the shared core
    // auto-detects the EXT_SBR_DATA fill payloads in-band and
    // doubles the output rate. The decode runs at the core
    // configuration; a PS payload renders stereo.
    //
    // An explicit SBR ASC whose extensionSamplingFrequency equals
    // the core rate declares downsampled SBR output.
    if asc.sbr_present && asc.extension_sample_rate == Some(asc.sample_rate) {
        dec.set_sbr_downsampled(true);
    }
    // A channelConfiguration-0 stream carries its layout in the
    // ASC's inline program_config_element(); install it so the
    // canonical output reorder applies.
    if asc.channel_configuration == 0
        && let Some(pce) = &asc.ga_body.pce
    {
        dec.set_program_config(pce.clone());
    }
    // The ER General-Audio object types use the fixed-sequence
    // er_raw_data_block() instead of the tagged element walk.
    if asc.aot == 17 || asc.aot == 19 || asc.aot == 23 {
        let resilience = asc
            .ga_body
            .extension_body
            .as_ref()
            .and_then(|ext| ext.resilience)
            .unwrap_or_default();
        return dec.decode_er_raw_data_block(
            asc.aot,
            asc.sampling_frequency_index,
            asc.sample_rate,
            asc.channel_configuration,
            resilience,
            au,
        );
    }
    // ER AAC ELD (AOT 39) shares the ER walk; its low-delay SBR
    // block is not decoded, so such a stream comes out as its core.
    if asc.aot == asc::ELD_AOT {
        let resilience = asc
            .eld
            .as_ref()
            .map(|eld| eld.resilience)
            .unwrap_or_default();
        return dec.decode_er_raw_data_block(
            asc.aot,
            asc.sampling_frequency_index,
            asc.sample_rate,
            asc.channel_configuration,
            resilience,
            au,
        );
    }
    dec.decode_raw_data_block(
        asc.aot,
        asc.sampling_frequency_index,
        asc.sample_rate,
        asc.channel_configuration,
        1,
        au,
    )
}
