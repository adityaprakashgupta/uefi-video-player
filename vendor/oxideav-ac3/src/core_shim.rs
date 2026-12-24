//! Minimal stand-in for the parts of `oxideav-core` the vendored AC-3
//! decoder modules use: the error type and the MSB-first bit reader.
//! The full crate pulls in registries and `std`, neither of which a
//! UEFI application can use. Bit-reader behaviour matches upstream
//! oxideav-core 0.3 (MIT, see ../LICENSE).

use alloc::string::String;
use core::fmt;

#[derive(Clone, Debug)]
pub enum Error {
    Unsupported(String),
    InvalidData(String),
}

impl Error {
    pub fn invalid(message: impl Into<String>) -> Self {
        Error::InvalidData(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported(message) => write!(f, "unsupported: {message}"),
            Error::InvalidData(message) => write!(f, "invalid data: {message}"),
        }
    }
}

pub type Result<T> = core::result::Result<T, Error>;

pub mod bits {
    use super::{Error, Result};

    /// MSB-first bit reader over a borrowed byte slice, with a 64-bit
    /// accumulator so up to 32 bits can be read per call.
    #[derive(Clone, Copy)]
    pub struct BitReader<'a> {
        data: &'a [u8],
        byte_pos: usize,
        acc: u64,
        bits_in_acc: u32,
    }

    impl<'a> BitReader<'a> {
        pub fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                byte_pos: 0,
                acc: 0,
                bits_in_acc: 0,
            }
        }

        pub fn bit_position(&self) -> u64 {
            self.byte_pos as u64 * 8 - self.bits_in_acc as u64
        }

        fn refill(&mut self) {
            while self.bits_in_acc <= 56 && self.byte_pos < self.data.len() {
                self.acc |= (self.data[self.byte_pos] as u64) << (56 - self.bits_in_acc);
                self.bits_in_acc += 8;
                self.byte_pos += 1;
            }
        }

        pub fn read_u32(&mut self, n: u32) -> Result<u32> {
            debug_assert!(n <= 32, "BitReader::read_u32 supports up to 32 bits");
            if n == 0 {
                return Ok(0);
            }
            if self.bits_in_acc < n {
                self.refill();
                if self.bits_in_acc < n {
                    return Err(Error::invalid("bitreader: out of bits"));
                }
            }
            let value = (self.acc >> (64 - n)) as u32;
            self.acc <<= n;
            self.bits_in_acc -= n;
            Ok(value)
        }

        pub fn skip(&mut self, n: u32) -> Result<()> {
            let mut left = n;
            while left > 32 {
                self.read_u32(32)?;
                left -= 32;
            }
            self.read_u32(left)?;
            Ok(())
        }
    }
}
