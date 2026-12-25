//! Pure-Rust Dolby TrueHD (MLP) decoder, vendored from `truehd`
//! 0.9.0 (Apache-2.0, see ../LICENSE and ../NOTICE) and patched for
//! `no_std` UEFI. Atmos object metadata parsing is not vendored;
//! channel presentations decode normally.

#![no_std]
#![allow(dead_code, unused_imports)]

#[macro_use]
extern crate alloc;

/// Minimal `std::io` stand-in for the bit reader error paths.
mod float_ext;

pub mod io {
    use alloc::string::String;
    use core::fmt;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ErrorKind {
        UnexpectedEof,
        InvalidInput,
        Other,
    }

    #[derive(Clone, Debug)]
    pub struct Error {
        kind: ErrorKind,
        message: String,
    }

    impl Error {
        pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
            Self { kind, message: message.into() }
        }
        pub fn kind(&self) -> ErrorKind {
            self.kind
        }
    }

    impl fmt::Display for Error {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.message)
        }
    }

    impl core::error::Error for Error {}

    pub type Result<T> = core::result::Result<T, Error>;
}

pub mod process;

/// Data structures representing TrueHD format components.
///
/// - **Access Units** ([`structs::access_unit`]): Presentation units
/// - **Sync Patterns** ([`structs::sync`]): Major/minor sync detection
/// - **Substreams** ([`structs::substream`]): Audio channel groupings
/// - **Blocks** ([`structs::block`]): Compressed audio data
/// - **Restart Headers** ([`structs::restart_header`]): Decoder initialization parameters
/// - **Matrix Operations** ([`structs::matrix`]): Multi-channel decoding
/// - **Filters** ([`structs::filter`]): Prediction filters
pub mod structs;

/// Utility functions and supporting infrastructure.
///
/// - **Bitstream I/O** ([`utils::bitstream_io`]): Bit-level reading
/// - **CRC Validation** ([`utils::crc`]): Error detection
/// - **Error Handling** ([`utils::errors`]): Error types
/// - **Timing** ([`utils::timing`]): FIFO timing calculations
/// - **Dithering** ([`utils::dither`]): Noise shaping
pub mod utils;
