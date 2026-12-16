//! Pure-Rust AMR-NB decoder, vendored from `amr-nb` 0.2.4
//! (Apache-2.0, see ../LICENSE and ../NOTICE) and patched for
//! `no_std` UEFI. Decoder only: the upstream encoder is left out.
//! Bit-exact on the 3GPP TS 26.074 test vectors upstream.
//!
//! Audio is 8 kHz, 16-bit mono PCM in frames of 160 samples.

#![no_std]
#![allow(dead_code, unused_imports)]

#[macro_use]
extern crate alloc;

mod basic_op;
mod cnst;
mod math;
mod decoder;
mod dtx;
mod excitation;
mod gains;
mod lpc;
mod post;
mod simd;
mod stages;
mod tables;

pub mod rfc4867;

pub use cnst::{L_FRAME, Mode, SID_BITS};
pub use decoder::{Decoder, MAX_SERIAL_SIZE, RxFrameType};
