//! Minimal stand-in for the `oxideav-core` pieces the vendored decoder
//! modules use: the error type and MSB-first bit reader/writer. The
//! full crate pulls in registries and `std`, neither of which a UEFI
//! application can use. Behaviour matches upstream oxideav-core 0.3
//! (MIT, see ../LICENSE).
use alloc::string::String;
use core::fmt;
#[derive(Clone, Debug)]
pub enum Error { Unsupported(String), InvalidData(String) }
impl Error {
    pub fn invalid(message: impl Into<String>) -> Self { Error::InvalidData(message.into()) }
    pub fn unsupported(message: impl Into<String>) -> Self { Error::Unsupported(message.into()) }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self { Error::Unsupported(m) => write!(f, "unsupported: {m}"), Error::InvalidData(m) => write!(f, "invalid data: {m}") }
    }
}
pub type Result<T> = core::result::Result<T, Error>;
pub mod bits {
    use super::{Error, Result};
    use alloc::vec::Vec;
    #[derive(Clone, Copy)]
    pub struct BitReader<'a> { data: &'a [u8], byte_pos: usize, acc: u64, bits_in_acc: u32 }
    impl<'a> BitReader<'a> {
        pub fn new(data: &'a [u8]) -> Self { Self { data, byte_pos: 0, acc: 0, bits_in_acc: 0 } }
        pub fn bit_position(&self) -> u64 { self.byte_pos as u64 * 8 - self.bits_in_acc as u64 }
        pub fn is_byte_aligned(&self) -> bool { self.bit_position() % 8 == 0 }
        pub fn with_position(data: &'a [u8], bit_pos: usize) -> Self {
            let mut reader = Self::new(data);
            let _ = reader.skip(bit_pos as u32);
            reader
        }
        pub fn byte_position(&self) -> usize { (self.bit_position() / 8) as usize }
        pub fn is_empty(&self) -> bool { self.bits_in_acc == 0 && self.byte_pos >= self.data.len() }
        fn refill(&mut self) {
            while self.bits_in_acc <= 56 && self.byte_pos < self.data.len() {
                self.acc |= (self.data[self.byte_pos] as u64) << (56 - self.bits_in_acc);
                self.bits_in_acc += 8; self.byte_pos += 1;
            }
        }
        pub fn peek_u32(&mut self, n: u32) -> Result<u32> {
            if n == 0 { return Ok(0); }
            if self.bits_in_acc < n { self.refill(); }
            if self.bits_in_acc < n { return Err(Error::invalid("bitreader: out of bits")); }
            Ok((self.acc >> (64 - n)) as u32)
        }
        pub fn read_u32(&mut self, n: u32) -> Result<u32> {
            let v = self.peek_u32(n)?; self.acc <<= n; self.bits_in_acc -= n; Ok(v)
        }
        pub fn read_i32(&mut self, n: u32) -> Result<i32> {
            let v = self.read_u32(n)? as i32;
            if n > 0 && n < 32 && v & (1 << (n - 1)) != 0 { Ok(v - (1 << n)) } else { Ok(v) }
        }
        pub fn bits_remaining(&mut self) -> u64 {
            self.refill();
            (self.data.len() - self.byte_pos) as u64 * 8 + self.bits_in_acc as u64
        }
        pub fn consume(&mut self, n: u32) -> Result<()> { self.skip(n) }
        pub fn read_bit(&mut self) -> Result<bool> { Ok(self.read_u32(1)? != 0) }
        pub fn read_u1(&mut self) -> Result<u32> { self.read_u32(1) }
        pub fn skip(&mut self, n: u32) -> Result<()> {
            let mut left = n;
            while left > 32 { self.read_u32(32)?; left -= 32; }
            self.read_u32(left)?; Ok(())
        }
        pub fn align_to_byte(&mut self) {
            let rem = self.bits_in_acc % 8;
            if rem != 0 { self.acc <<= rem; self.bits_in_acc -= rem; }
        }
        pub fn align_to_byte_zero(&mut self) -> Result<()> {
            let rem = (8 - (self.bit_position() % 8)) % 8;
            if rem != 0 && self.read_u32(rem as u32)? != 0 {
                return Err(Error::invalid("bitreader: non-zero alignment bits"));
            }
            Ok(())
        }
    }
    #[derive(Default)]
    pub struct BitWriter { bytes: Vec<u8>, acc: u32, bits: u32 }
    impl BitWriter {
        pub fn new() -> Self { Self::default() }
        pub fn write_u32(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                self.acc = (self.acc << 1) | ((value >> i) & 1); self.bits += 1;
                if self.bits == 8 { self.bytes.push(self.acc as u8); self.acc = 0; self.bits = 0; }
            }
        }
        pub fn write_bit(&mut self, bit: bool) { self.write_u32(bit as u32, 1); }
        pub fn align_to_byte(&mut self) { while self.bits != 0 { self.write_bit(false); } }
        pub fn align_to_byte_zero(&mut self) { self.align_to_byte(); }
        pub fn write_bytes(&mut self, data: &[u8]) { for &b in data { self.write_u32(b as u32, 8); } }
        pub fn bit_position(&self) -> u64 { self.bytes.len() as u64 * 8 + self.bits as u64 }
        pub fn finish(self) -> Vec<u8> { self.into_bytes() }
        pub fn into_bytes(mut self) -> Vec<u8> { self.align_to_byte(); self.bytes }
        pub fn bytes(&self) -> &[u8] { &self.bytes }
    }
}
