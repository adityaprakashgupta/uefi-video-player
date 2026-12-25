//! Utility functions and supporting infrastructure.
//!
//! Provides bitstream I/O, CRC validation, Huffman decoding, error handling,
//! and other supporting functionality for processing.

#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
pub mod bitstream_io;
pub mod crc;
pub mod diagnostic;
pub mod dither;
pub mod errors;
pub mod fifo;
pub mod perf;
pub mod timing;
