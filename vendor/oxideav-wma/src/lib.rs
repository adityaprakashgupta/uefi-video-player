//! Pure-Rust Windows Media Audio (WMA v1/v2) decoder, vendored from
//! `oxideav-wma` 0.0.7 (MIT, see ../LICENSE) and patched for
//! `no_std` UEFI. Decoder only: the upstream encoder and registry
//! glue are left out. WMA Pro and Lossless are not decoded.

#![no_std]
#![allow(dead_code, unused_imports)]

#[macro_use]
extern crate alloc;

mod band_partition;
mod bands;
mod bitio;
mod block;
mod channel_decision;
mod codebook;
mod coef_vlc;
mod decode;
mod dequant;
mod dequant_luts;
mod entropy_mode;
mod envelope_vlc;
mod escape;
mod excitation;
mod exponent_bands;
mod float_ext;
mod frame;
mod frame_bits;
mod gain_ladder;
mod header;
mod huffman;
mod invquant;
mod lsp_envelope;
mod lsp_tables;
mod masking;
mod matrix_coding;
mod mlt;
mod noisefill;
mod once;
mod overlap_add;
mod packet;
mod paircode;
mod qband;
mod qmatrix;
mod quant;
mod registration;
mod runlevel;
mod runlevel_tables;
mod setup;
mod spectral;
mod step_size;
mod stereo;
mod stereo_decode;
mod stereo_synthesis;
mod stream_config;
mod synthesis;
mod terminator;
mod transient;
mod vendor_decode;
mod vendor_frame;
mod window;
mod wire_codes;
mod wire_tables;
mod wire_vlc;

pub use header::Version;
pub use registration::WmaDecoder;

pub use channel_decision::ChannelMode;

/// Crate-local error type.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    NotImplemented,
    ExtradataTooShort { expected: usize, got: usize },
    InvalidContainerField { field: &'static str },
    InvalidBlockSize { samples: u16 },
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::NotImplemented => f.write_str("oxideav-wma: not implemented"),
            Error::ExtradataTooShort { expected, got } => {
                write!(f, "oxideav-wma: extradata too short (expected {expected} bytes, got {got})")
            }
            Error::InvalidContainerField { field } => {
                write!(f, "oxideav-wma: container field `{field}` was zero")
            }
            Error::InvalidBlockSize { samples } => {
                write!(f, "oxideav-wma: block size {samples} samples is not in the WMA set")
            }
        }
    }
}

impl core::error::Error for Error {}

pub type Result<T> = core::result::Result<T, Error>;
