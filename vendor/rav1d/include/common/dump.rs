#![deny(unsafe_code)]

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::include::common::bitdepth::BitDepth;
use crate::include::dav1d::picture::Rav1dPictureDataComponentOffset;
use crate::src::strided::Strided as _;
use core::fmt::Display;

struct Sink;
impl fmt::Write for Sink {
    fn write_str(&mut self, _s: &str) -> fmt::Result { Ok(()) }
}
use core::fmt;

#[inline]
pub fn hex_fdump<BD: BitDepth>(
    out: &mut impl fmt::Write,
    buf: &[BD::Pixel],
    stride: usize,
    w: usize,
    h: usize,
    what: &str,
) -> fmt::Result {
    write!(out, "{}", what)?;
    for y in 0..h {
        let buf = &buf[y * stride..][..w];
        for &x in buf {
            write!(out, " {}", BD::display(x))?;
        }
        writeln!(out)?;
    }
    Ok(())
}

#[inline]
pub fn hex_dump<BD: BitDepth>(buf: &[BD::Pixel], stride: usize, w: usize, h: usize, what: &str) {
    let mut sink = Sink; let _ = hex_fdump::<BD>(&mut sink, buf, stride, w, h, what);
}

#[inline]
pub fn hex_fdump_pic<BD: BitDepth>(
    out: &mut impl fmt::Write,
    buf: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    what: &str,
) -> fmt::Result {
    write!(out, "{}", what)?;
    for y in 0..h {
        let buf = buf + (y as isize * buf.pixel_stride::<BD>());
        let buf = &*buf.slice::<BD>(w);
        for &x in buf {
            write!(out, " {}", BD::display(x))?;
        }
        writeln!(out)?;
    }
    Ok(())
}

#[inline]
pub fn hex_dump_pic<BD: BitDepth>(
    buf: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    what: &str,
) {
    let mut sink = Sink; let _ = hex_fdump_pic::<BD>(&mut sink, buf, w, h, what);
}

#[inline]
pub fn coef_dump<Coef: Display>(buf: &[Coef], w: usize, h: usize, len: usize, what: &str) {
    println!("{}", what);
    for row in buf[..w * h].chunks_exact(w).take(h) {
        for coef in row {
            print!(" {:0len$}", coef, len = len);
        }
        println!();
    }
}

#[inline]
pub fn ac_dump(buf: &[i16; 32 * 32], w: usize, h: usize, what: &str) {
    println!("{}", what);
    for buf in buf.chunks_exact(w).take(h) {
        for x in buf {
            print!(" {:03}", x);
        }
        println!();
    }
}
