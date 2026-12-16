//! Pure-Rust AMR-WB decoder, vendored from `amr-wb` 0.4.4
//! (Apache-2.0, see ../LICENSE and ../NOTICE) and patched for
//! `no_std` UEFI. Decoder only: the upstream encoder is left out.
//! Bit-exact on the 3GPP TS 26.174 test vectors upstream.
//!
//! Audio is 16 kHz, 16-bit mono PCM in frames of 320 samples.

#![no_std]
#![allow(dead_code, unused_imports)]

#[macro_use]
extern crate alloc;

mod basic_op;
mod bits;
mod cnst;
mod decoder;
mod dtx;
mod excitation;
mod gains;
mod lpc;
mod simd;
mod stages;
mod synthesis;
mod tables;

pub mod rfc4867;

pub use cnst::{L_FRAME, MAX_SERIAL_SIZE, Mode, RxFrameType, SID_BITS};
pub use decoder::Decoder;
