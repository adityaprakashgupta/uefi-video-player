//! Minimal stand-in for `oximedia-codec`'s error type: only the two
//! variants the vendored VP8 decoder constructs.

use alloc::string::String;
use core::fmt;

#[derive(Debug)]
pub enum CodecError {
    InvalidBitstream(String),
    Internal(String),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodecError::InvalidBitstream(message) => write!(f, "invalid bitstream: {message}"),
            CodecError::Internal(message) => write!(f, "internal error: {message}"),
        }
    }
}

pub type CodecResult<T> = Result<T, CodecError>;
