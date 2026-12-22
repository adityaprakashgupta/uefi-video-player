//! Minimal stand-in for the parts of `oxideav-core` the vendored AAC
//! decoder modules use: the MSB-first bit reader/writer and the
//! channel-position/layout vocabulary. The full crate pulls in
//! registries and `std`, neither of which a UEFI application can use.
//! Bit order and layout order match upstream oxideav-core 0.3 (MIT,
//! see ../LICENSE): layouts list speakers in WAVE_FORMAT_EXTENSIBLE
//! mask order, so 5.1 is `L, R, C, LFE, Ls, Rs`.

use core::fmt;

/// Error returned by the bit reader when it runs past the input.
/// Callers map it onto their own error type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bitreader: out of bits")
    }
}

pub type Result<T> = core::result::Result<T, Error>;

/// One loudspeaker position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelPosition {
    FrontLeft,
    FrontRight,
    FrontCenter,
    LowFrequency,
    BackLeft,
    BackRight,
    FrontLeftOfCenter,
    FrontRightOfCenter,
    BackCenter,
    SideLeft,
    SideRight,
}

/// A named speaker layout, channels in canonical interleave order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelLayout {
    Mono,
    Stereo,
    Stereo21,
    Surround30,
    Quad,
    Surround40,
    Surround41,
    Surround50,
    Surround51,
    Surround60,
    Surround61,
    Surround70,
    Surround71,
}

impl ChannelLayout {
    pub fn positions(&self) -> &'static [ChannelPosition] {
        use ChannelPosition::*;
        match self {
            ChannelLayout::Mono => &[FrontCenter],
            ChannelLayout::Stereo => &[FrontLeft, FrontRight],
            ChannelLayout::Stereo21 => &[FrontLeft, FrontRight, LowFrequency],
            ChannelLayout::Surround30 => &[FrontLeft, FrontRight, FrontCenter],
            ChannelLayout::Quad => &[FrontLeft, FrontRight, BackLeft, BackRight],
            ChannelLayout::Surround40 => &[FrontLeft, FrontRight, FrontCenter, BackCenter],
            ChannelLayout::Surround41 => {
                &[FrontLeft, FrontRight, FrontCenter, LowFrequency, BackCenter]
            }
            ChannelLayout::Surround50 => {
                &[FrontLeft, FrontRight, FrontCenter, SideLeft, SideRight]
            }
            ChannelLayout::Surround51 => &[
                FrontLeft,
                FrontRight,
                FrontCenter,
                LowFrequency,
                SideLeft,
                SideRight,
            ],
            ChannelLayout::Surround60 => &[
                FrontLeft,
                FrontRight,
                FrontCenter,
                BackCenter,
                SideLeft,
                SideRight,
            ],
            ChannelLayout::Surround61 => &[
                FrontLeft,
                FrontRight,
                FrontCenter,
                LowFrequency,
                BackCenter,
                SideLeft,
                SideRight,
            ],
            ChannelLayout::Surround70 => &[
                FrontLeft,
                FrontRight,
                FrontCenter,
                BackLeft,
                BackRight,
                SideLeft,
                SideRight,
            ],
            ChannelLayout::Surround71 => &[
                FrontLeft,
                FrontRight,
                FrontCenter,
                LowFrequency,
                BackLeft,
                BackRight,
                SideLeft,
                SideRight,
            ],
        }
    }

    pub fn channel_count(&self) -> u16 {
        self.positions().len() as u16
    }
}

pub mod bits {
    use super::{Error, Result};
    use alloc::vec::Vec;

    /// MSB-first bit reader over a borrowed byte slice, with a 64-bit
    /// accumulator so up to 32 bits can be read or peeked per call.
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
            self.byte_pos as u64 * 8 - u64::from(self.bits_in_acc)
        }

        pub fn is_byte_aligned(&self) -> bool {
            self.bit_position() % 8 == 0
        }

        fn refill(&mut self) {
            while self.bits_in_acc <= 56 && self.byte_pos < self.data.len() {
                self.acc |= u64::from(self.data[self.byte_pos]) << (56 - self.bits_in_acc);
                self.bits_in_acc += 8;
                self.byte_pos += 1;
            }
        }

        /// Peek the next `n` bits without consuming them. Fewer
        /// than `n` bits remaining is an error (the Huffman fast
        /// path falls back to the slow walker on it).
        pub fn peek_u32(&mut self, n: u32) -> Result<u32> {
            debug_assert!(n <= 32, "BitReader::peek_u32 supports up to 32 bits");
            if n == 0 {
                return Ok(0);
            }
            if self.bits_in_acc < n {
                self.refill();
                if self.bits_in_acc < n {
                    return Err(Error);
                }
            }
            Ok((self.acc >> (64 - n)) as u32)
        }

        pub fn consume(&mut self, n: u32) -> Result<()> {
            self.read_u32(n).map(|_| ())
        }

        pub fn read_u32(&mut self, n: u32) -> Result<u32> {
            debug_assert!(n <= 32, "BitReader::read_u32 supports up to 32 bits");
            if n == 0 {
                return Ok(0);
            }
            if self.bits_in_acc < n {
                self.refill();
                if self.bits_in_acc < n {
                    return Err(Error);
                }
            }
            let value = (self.acc >> (64 - n)) as u32;
            self.acc <<= n;
            self.bits_in_acc -= n;
            Ok(value)
        }

        pub fn read_bit(&mut self) -> Result<bool> {
            Ok(self.read_u32(1)? != 0)
        }

        pub fn read_bytes(&mut self, n: usize) -> Result<Vec<u8>> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(self.read_u32(8)? as u8);
            }
            Ok(out)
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

        /// Discard bits up to the next byte boundary.
        pub fn align_to_byte(&mut self) {
            let pad = (8 - self.bit_position() % 8) % 8;
            let _ = self.skip(pad as u32);
        }
    }

    /// MSB-first bit writer. `finish` pads the final partial byte
    /// with zero bits.
    #[derive(Clone, Default)]
    pub struct BitWriter {
        bytes: Vec<u8>,
        acc: u32,
        bits_in_acc: u32,
        bit_position: u64,
    }

    impl BitWriter {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn with_capacity(capacity: usize) -> Self {
            Self {
                bytes: Vec::with_capacity(capacity),
                ..Self::default()
            }
        }

        pub fn bit_position(&self) -> u64 {
            self.bit_position
        }

        pub fn write_u32(&mut self, value: u32, n: u32) {
            debug_assert!(n <= 32, "BitWriter::write_u32 supports up to 32 bits");
            for i in (0..n).rev() {
                self.write_bit((value >> i) & 1 != 0);
            }
        }

        pub fn write_bit(&mut self, bit: bool) {
            self.acc = (self.acc << 1) | u32::from(bit);
            self.bits_in_acc += 1;
            self.bit_position += 1;
            if self.bits_in_acc == 8 {
                self.bytes.push(self.acc as u8);
                self.acc = 0;
                self.bits_in_acc = 0;
            }
        }

        pub fn write_byte(&mut self, byte: u8) {
            self.write_u32(u32::from(byte), 8);
        }

        pub fn write_bytes(&mut self, bytes: &[u8]) {
            for &byte in bytes {
                self.write_byte(byte);
            }
        }

        /// Pad with zero bits to the next byte boundary.
        pub fn align_to_byte(&mut self) {
            while self.bits_in_acc != 0 {
                self.write_bit(false);
            }
        }

        pub fn align_to_byte_zero(&mut self) {
            self.align_to_byte();
        }

        pub fn finish(mut self) -> Vec<u8> {
            self.align_to_byte();
            self.bytes
        }

        pub fn into_bytes(self) -> Vec<u8> {
            self.finish()
        }
    }
}
