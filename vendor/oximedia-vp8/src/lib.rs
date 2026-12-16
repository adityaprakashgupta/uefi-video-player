//! Pure-Rust VP8 video decoder, vendored from `oximedia-codec`
//! 0.2.1 (Apache-2.0, see ../LICENSE) and patched for `no_std` UEFI.
//!
//! Only the `vp8::dec` decode pipeline is vendored: the RFC 6386
//! key-frame and inter-frame decoder, verified upstream bit-exact
//! against libvpx on multi-frame conformance streams. The upstream
//! encoder, the other codecs and the framework glue (which pulls in
//! tokio, rayon and friends) are left out, and the one
//! `oximedia-codec` piece the decoder needs, its error type, is
//! replaced by [`error`]. Unit tests and conformance fixtures are
//! stripped; the decode code itself is unchanged apart from
//! `alloc`/`core` imports in place of `std`.

#![no_std]
#![allow(clippy::needless_range_loop, dead_code)]

extern crate alloc;

use alloc::{string::String, vec::Vec};

mod dec;
mod error;

/// One decoded VP8 frame as tightly packed YUV 4:2:0 planes.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// Luma plane, `width * height` bytes.
    pub y: Vec<u8>,
    /// Chroma-blue plane, `ceil(width/2) * ceil(height/2)` bytes.
    pub u: Vec<u8>,
    /// Chroma-red plane, `ceil(width/2) * ceil(height/2)` bytes.
    pub v: Vec<u8>,
    /// Whether this frame belongs to the displayed sequence. Hidden
    /// alternate-reference frames decode and update the reference
    /// buffers but must not be shown.
    pub show_frame: bool,
    pub is_keyframe: bool,
}

/// A VP8 sequence decoder: key frames plus the inter frames that
/// reference them. Packets are whole VP8 frames as stored in
/// MKV/WebM. Decoding is single-core; VP8 has no tile parallelism
/// to spread across cores.
pub struct Vp8Decoder {
    inner: dec::Vp8SequenceDecoder,
}

impl Default for Vp8Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp8Decoder {
    pub fn new() -> Self {
        Self {
            inner: dec::Vp8SequenceDecoder::new(),
        }
    }

    /// Drop all cross-frame state, as after a seek. The next frame
    /// must be a key frame.
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Decode one VP8 frame payload.
    pub fn decode_frame(&mut self, data: &[u8]) -> Result<Frame, String> {
        let frame = self
            .inner
            .decode_frame(data)
            .map_err(|error| alloc::format!("{error}"))?;
        Ok(Frame {
            width: frame.image.width,
            height: frame.image.height,
            y: frame.image.y,
            u: frame.image.u,
            v: frame.image.v,
            show_frame: frame.show_frame,
            is_keyframe: frame.is_keyframe,
        })
    }
}
