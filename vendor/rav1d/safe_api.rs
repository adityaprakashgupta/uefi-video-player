//! Small safe wrapper over the internal rav1d API for the player.
//!
//! `n_threads` above 1 enables tile/sbrow threading
//! (`max_frame_delay` stays 1, so decode is synchronous and no
//! frame threading happens); workers run on the host spawner
//! registered through `crate::shim::thread::set_spawner`. Without
//! a spawner the thread count is clamped to 1. Packets are whole
//! AV1 temporal units as stored in
//! MKV/WebM/MP4; pictures come out in display order with the
//! timestamp of the packet that carried them.

use alloc::{boxed::Box, format, string::String, sync::Arc, vec::Vec};

use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
use crate::include::dav1d::common::Rav1dDataProps;
use crate::include::dav1d::data::Rav1dData;
use crate::include::dav1d::dav1d::Rav1dSettings;
use crate::include::dav1d::headers::Rav1dPixelLayout;
use crate::include::dav1d::picture::Rav1dPicture;
use crate::src::c_arc::CArc;
use crate::src::c_box::CBox;
use crate::src::error::Rav1dError;
use crate::src::internal::Rav1dContext;
use crate::src::lib::{rav1d_close, rav1d_flush, rav1d_get_picture, rav1d_open, rav1d_send_data};

/// One decoded picture, tightly packed planes at native bit depth
/// (one byte per sample at 8 bits, two bytes little-endian above).
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub pts: i64,
    pub bit_depth: u8,
    /// 0 = 4:0:0 monochrome, 1 = 4:2:0, 2 = 4:2:2, 3 = 4:4:4.
    pub layout: u8,
    /// Matrix coefficients code point (0 identity, 1 BT.709,
    /// 2 unknown, 5/6 BT.601, 7 SMPTE 240, 9/10 BT.2020).
    pub matrix: u8,
    pub full_range: bool,
}

pub struct Decoder {
    context: Arc<Rav1dContext>,
    pending: Option<Rav1dData>,
}

impl Decoder {
    pub fn new() -> Result<Self, String> {
        Self::with_threads(1)
    }

    pub fn with_threads(threads: usize) -> Result<Self, String> {
        let threads = if crate::shim::thread::has_spawner() {
            threads.clamp(1, 8)
        } else {
            1
        };
        let settings = Rav1dSettings {
            n_threads: threads as i32,
            max_frame_delay: 1,
            apply_grain: true,
            logger: None,
            ..Default::default()
        };
        let context = rav1d_open(&settings).map_err(|e| format!("rav1d open failed: {e:?}"))?;
        Ok(Self {
            context,
            pending: None,
        })
    }

    /// Feed one packet. Returns Err only on a real decode error;
    /// EAGAIN (previous packet not consumed yet) is handled by
    /// keeping the packet pending for the next call, but callers
    /// should drain pictures between packets.
    pub fn send(&mut self, data: &[u8], pts: i64) -> Result<(), String> {
        if self.pending.is_some() {
            self.retry_pending()?;
        }
        let owned: Box<[u8]> = data.to_vec().into_boxed_slice();
        let wrapped = CArc::wrap(CBox::from_box(owned))
            .map_err(|e| format!("rav1d data wrap failed: {e:?}"))?;
        let mut packet = Rav1dData {
            data: Some(wrapped),
            m: Rav1dDataProps {
                timestamp: pts,
                ..Default::default()
            },
        };
        match rav1d_send_data(&self.context, &mut packet) {
            Ok(()) => Ok(()),
            Err(Rav1dError::EAGAIN) => {
                self.pending = Some(packet);
                Ok(())
            }
            Err(e) => Err(format!("AV1 decode failed: {e:?}")),
        }
    }

    fn retry_pending(&mut self) -> Result<(), String> {
        if let Some(mut packet) = self.pending.take() {
            match rav1d_send_data(&self.context, &mut packet) {
                Ok(()) => Ok(()),
                Err(Rav1dError::EAGAIN) => {
                    self.pending = Some(packet);
                    Ok(())
                }
                Err(e) => Err(format!("AV1 decode failed: {e:?}")),
            }
        } else {
            Ok(())
        }
    }

    /// Take the next picture in display order, if ready. Also
    /// retries a pending packet first so progress is not lost.
    pub fn receive(&mut self) -> Option<Picture> {
        let _ = self.retry_pending();
        let mut picture = Rav1dPicture::default();
        match rav1d_get_picture(&self.context, &mut picture) {
            Ok(()) => Some(convert(&picture)),
            Err(_) => None,
        }
    }

    /// Flush decoder state (seek): drops held frames and references.
    pub fn flush(&mut self) {
        self.pending = None;
        rav1d_flush(&self.context);
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // rav1d_close flushes and tells workers to die; with
        // n_threads=1 there are none. The Arc may still be shared
        // with held pictures, which keep their own references.
        rav1d_close(Arc::clone(&self.context));
    }
}

fn convert(picture: &Rav1dPicture) -> Picture {
    let width = picture.p.w.max(0) as u32;
    let height = picture.p.h.max(0) as u32;
    let bit_depth = picture.p.bpc;
    let layout = match picture.p.layout {
        Rav1dPixelLayout::I400 => 0,
        Rav1dPixelLayout::I420 => 1,
        Rav1dPixelLayout::I422 => 2,
        Rav1dPixelLayout::I444 => 3,
    };
    let (chroma_w, chroma_h) = match layout {
        0 => (0, 0),
        1 => (width.div_ceil(2), height.div_ceil(2)),
        2 => (width.div_ceil(2), height),
        _ => (width, height),
    };
    let plane = |index: usize, w: u32, h: u32| -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let Some(data) = &picture.data else {
            return Vec::new();
        };
        let component = &data.data[index];
        let stride = picture.stride[usize::from(index > 0)];
        let bytes = if bit_depth > 8 { 2usize } else { 1 };
        let mut out = Vec::with_capacity(w as usize * h as usize * bytes);
        for row in 0..h as isize {
            let offset = (row * stride) as usize;
            if bit_depth > 8 {
                let samples = component.slice::<BitDepth16, _>(offset / 2..offset / 2 + w as usize);
                for sample in samples.iter() {
                    out.extend_from_slice(&sample.to_le_bytes());
                }
            } else {
                let samples = component.slice::<BitDepth8, _>(offset..offset + w as usize);
                out.extend_from_slice(&samples);
            }
        }
        out
    };
    let (matrix, full_range) = picture
        .seq_hdr
        .as_ref()
        .map(|hdr| (hdr.rav1d.mtrx.0, hdr.rav1d.color_range != 0))
        .unwrap_or((2, false));
    Picture {
        width,
        height,
        y: plane(0, width, height),
        u: plane(1, chroma_w, chroma_h),
        v: plane(2, chroma_w, chroma_h),
        pts: picture.m.timestamp,
        bit_depth,
        layout,
        matrix,
        full_range,
    }
}
