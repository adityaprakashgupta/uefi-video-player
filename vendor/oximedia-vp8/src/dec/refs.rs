//! VP8 reference-frame surfaces and the decoded-picture buffer (RFC 6386
//! §9.7, §18).
//!
//! An inter frame predicts from one of three reference surfaces — "last",
//! "golden" and "altref". This module owns
//!
//! * [`RefSurface`]: a bordered YUV 4:2:0 surface laid out **exactly** like
//!   the in-progress reconstruction buffer ([`super::Planes`]) so a finished
//!   frame becomes a reference by a plain buffer move, with no re-striding;
//! * [`RefSurface::extend_borders`]: edge-pixel replication into the
//!   [`super::BORDER`]-pixel margin, which is what makes motion vectors that
//!   point outside the frame read defined pixels (RFC 6386 §18.2);
//! * [`Dpb`]: the three reference slots plus the end-of-frame update
//!   ([`Dpb::commit`]) that applies the frame header's refresh/copy flags.
//!
//! # Surface geometry
//!
//! [`super::Planes`] allocates macroblock-aligned planes with a symmetric
//! [`super::BORDER`] (= 32 px) margin:
//!
//! ```text
//! y_stride  = mb_cols * 16 + 2 * BORDER
//! y_origin  = BORDER * y_stride + BORDER      (offset of luma pixel (0,0))
//! y.len()   = y_stride * (mb_rows * 16 + 2 * BORDER)
//! ```
//!
//! and the chroma planes the same with `mb_cols * 8` / `mb_rows * 8`.
//! [`RefSurface`] mirrors that layout field-for-field.
//!
//! # What "inside the frame" means for motion compensation
//!
//! Border replication (and the bounds check in [`super::mc`]) works on the
//! **macroblock-aligned** area, not the visible crop: the decoder
//! reconstructs whole macroblocks, so the alignment padding holds real
//! reconstructed pixels that later frames legitimately predict from. The
//! reference decoder agrees — `predict_inter_emulated_edge` derives its
//! frame extent as `w = ctx->mb_cols * 16; h = ctx->mb_rows * 16;`
//! (rfc6386.txt lines 12281-12284), not from the visible width/height.
//! [`RefSurface::width`] / [`RefSurface::height`] keep the visible size for
//! the eventual crop; [`RefSurface::aligned_width`] /
//! [`RefSurface::aligned_height`] are what motion compensation sees.

//! Wave-2 package stub: populated by its implementation package (P3/P4/P5),
//! wired into the decode path and un-deadcoded at P6.
#![forbid(unsafe_code)]

#[allow(unused_imports)]
use alloc::{borrow::ToOwned, format, string::{String, ToString}, vec, vec::Vec};
use crate::error::{CodecError, CodecResult};
use alloc::sync::Arc;

use super::BORDER;

/// Which decoded-picture-buffer slot a macroblock (or a buffer-copy code)
/// refers to.
///
/// Deliberately named `RefSlot` rather than `RefFrame`: the per-macroblock
/// reference selector decoded in `dec::mode` is a *bitstream* concept, this
/// is a *storage* concept. P6 maps one onto the other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RefSlot {
    /// The previous frame (`LAST_FRAME`).
    Last,
    /// The golden frame (`GOLDEN_FRAME`).
    Golden,
    /// The alternate reference frame (`ALTREF_FRAME`).
    AltRef,
}

/// A bordered YUV 4:2:0 reference surface.
///
/// Field-for-field geometry twin of [`super::Planes`]; see the module docs.
pub(super) struct RefSurface {
    /// Luma plane, `y_stride * (aligned_height + 2 * BORDER)` bytes.
    pub(super) y: Vec<u8>,
    /// Chroma-blue plane.
    pub(super) u: Vec<u8>,
    /// Chroma-red plane.
    pub(super) v: Vec<u8>,
    /// Row length of the luma plane, borders included.
    pub(super) y_stride: usize,
    /// Row length of each chroma plane, borders included.
    pub(super) uv_stride: usize,
    /// Offset of luma pixel (0,0) inside [`RefSurface::y`].
    pub(super) y_origin: usize,
    /// Offset of chroma pixel (0,0) inside [`RefSurface::u`] / `v`.
    pub(super) uv_origin: usize,
    /// Visible luma width in pixels (may be smaller than `mb_cols * 16`).
    pub(super) width: usize,
    /// Visible luma height in pixels (may be smaller than `mb_rows * 16`).
    pub(super) height: usize,
    /// Macroblock columns.
    pub(super) mb_cols: usize,
    /// Macroblock rows.
    pub(super) mb_rows: usize,
}

impl RefSurface {
    /// Macroblock-aligned luma width — the extent motion compensation and
    /// border replication treat as "the frame" (rfc6386.txt lines
    /// 12281-12284).
    pub(super) fn aligned_width(&self) -> usize {
        self.mb_cols * 16
    }

    /// Macroblock-aligned luma height.
    pub(super) fn aligned_height(&self) -> usize {
        self.mb_rows * 16
    }

    /// Macroblock-aligned chroma width (`aligned_width / 2`).
    pub(super) fn aligned_uv_width(&self) -> usize {
        self.mb_cols * 8
    }

    /// Macroblock-aligned chroma height.
    pub(super) fn aligned_uv_height(&self) -> usize {
        self.mb_rows * 8
    }

    /// Consumes a finished reconstruction buffer, reusing its allocations.
    ///
    /// The zero-copy form of [`RefSurface::from_planes`]; borders are
    /// replicated before returning.
    ///
    /// # Errors
    /// Fails when `planes`'s geometry does not match `mb_cols`/`mb_rows`.
    pub(super) fn from_planes_owned(
        planes: super::Planes,
        width: usize,
        height: usize,
        mb_cols: usize,
        mb_rows: usize,
    ) -> CodecResult<Self> {
        let geom = SurfaceGeometry::new(mb_cols, mb_rows)?;
        geom.check_planes(&planes)?;
        let mut surface = Self {
            y: planes.y,
            u: planes.u,
            v: planes.v,
            y_stride: planes.y_stride,
            uv_stride: planes.uv_stride,
            y_origin: planes.y_origin,
            uv_origin: planes.uv_origin,
            width,
            height,
            mb_cols,
            mb_rows,
        };
        surface.extend_borders();
        Ok(surface)
    }

    /// Replicates the outermost row / column of each plane into the whole
    /// [`super::BORDER`]-pixel margin, corners included (RFC 6386 §18.2:
    /// motion vectors may point outside the frame, and the pixels they read
    /// there are the replicated edge pixels).
    ///
    /// Replication starts at the **macroblock-aligned** edge; see the module
    /// documentation for why.
    pub(super) fn extend_borders(&mut self) {
        let (aw, ah) = (self.aligned_width(), self.aligned_height());
        extend_plane(&mut self.y, self.y_stride, self.y_origin, aw, ah);
        let (cw, ch) = (self.aligned_uv_width(), self.aligned_uv_height());
        extend_plane(&mut self.u, self.uv_stride, self.uv_origin, cw, ch);
        extend_plane(&mut self.v, self.uv_stride, self.uv_origin, cw, ch);
    }
}

/// Derived buffer geometry for a macroblock-aligned bordered surface.
///
/// Exists so [`RefSurface`] and [`super::Planes`] can be checked against one
/// single description of the layout instead of two copies of the arithmetic.
struct SurfaceGeometry {
    y_stride: usize,
    uv_stride: usize,
    y_origin: usize,
    uv_origin: usize,
    y_len: usize,
    uv_len: usize,
}

impl SurfaceGeometry {
    /// Computes the layout for an `mb_cols` x `mb_rows` frame.
    fn new(mb_cols: usize, mb_rows: usize) -> CodecResult<Self> {
        if mb_cols == 0 || mb_rows == 0 {
            return Err(CodecError::InvalidBitstream(
                "VP8: zero macroblock dimension for reference surface".to_string(),
            ));
        }
        let overflow =
            || CodecError::InvalidBitstream("VP8: reference surface size overflow".to_string());
        let y_w = mb_cols.checked_mul(16).ok_or_else(overflow)?;
        let y_h = mb_rows.checked_mul(16).ok_or_else(overflow)?;
        let uv_w = mb_cols.checked_mul(8).ok_or_else(overflow)?;
        let uv_h = mb_rows.checked_mul(8).ok_or_else(overflow)?;
        let y_stride = y_w.checked_add(2 * BORDER).ok_or_else(overflow)?;
        let uv_stride = uv_w.checked_add(2 * BORDER).ok_or_else(overflow)?;
        let y_len = y_stride
            .checked_mul(y_h.checked_add(2 * BORDER).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        let uv_len = uv_stride
            .checked_mul(uv_h.checked_add(2 * BORDER).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        Ok(Self {
            y_stride,
            uv_stride,
            y_origin: BORDER * y_stride + BORDER,
            uv_origin: BORDER * uv_stride + BORDER,
            y_len,
            uv_len,
        })
    }

    /// Verifies that a reconstruction buffer really has this layout.
    fn check_planes(&self, planes: &super::Planes) -> CodecResult<()> {
        let ok = planes.y_stride == self.y_stride
            && planes.uv_stride == self.uv_stride
            && planes.y_origin == self.y_origin
            && planes.uv_origin == self.uv_origin
            && planes.y.len() == self.y_len
            && planes.u.len() == self.uv_len
            && planes.v.len() == self.uv_len;
        if ok {
            Ok(())
        } else {
            Err(CodecError::Internal(
                "VP8: reconstruction plane geometry does not match the reference surface"
                    .to_string(),
            ))
        }
    }
}

/// Replicates the edges of one `w` x `h` plane into its whole border.
///
/// Left/right first (so the extended rows are already complete), then the
/// full extended top and bottom rows — which is what fills the corners.
fn extend_plane(buf: &mut [u8], stride: usize, origin: usize, w: usize, h: usize) {
    if w == 0 || h == 0 || stride < w + 2 * BORDER || origin < BORDER * stride + BORDER {
        // Geometry is validated by `SurfaceGeometry`; a mismatch here would
        // mean a caller built a surface by hand. Do nothing rather than
        // index out of bounds.
        return;
    }
    let row_start = origin - BORDER;
    // --- left / right ---
    for row in 0..h {
        let line = origin + row * stride;
        let Some(&left) = buf.get(line) else { return };
        let Some(&right) = buf.get(line + w - 1) else {
            return;
        };
        let Some(slice) = buf.get_mut(line - BORDER..line) else {
            return;
        };
        slice.fill(left);
        let Some(slice) = buf.get_mut(line + w..line + w + BORDER) else {
            return;
        };
        slice.fill(right);
    }
    // --- top / bottom (full extended rows, corners included) ---
    let ext = w + 2 * BORDER;
    let first = row_start;
    let last = row_start + (h - 1) * stride;
    for b in 1..=BORDER {
        let (Some(src), Some(dst)) = (first.checked_sub(b * stride), last.checked_add(b * stride))
        else {
            return;
        };
        if src + ext > buf.len() || dst + ext > buf.len() {
            return;
        }
        buf.copy_within(first..first + ext, src);
        buf.copy_within(last..last + ext, dst);
    }
}

/// The decoded-picture buffer: the three reference slots a VP8 inter frame
/// may predict from.
#[derive(Default)]
pub(super) struct Dpb {
    /// The previous frame.
    pub(super) last: Option<Arc<RefSurface>>,
    /// The golden frame.
    pub(super) golden: Option<Arc<RefSurface>>,
    /// The alternate reference frame.
    pub(super) altref: Option<Arc<RefSurface>>,
}

impl Dpb {
    /// An empty buffer (all three slots unset), as before the first key
    /// frame.
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Borrows a reference slot.
    ///
    /// # Errors
    /// Fails when the slot has never been filled — a bitstream that predicts
    /// from a reference the stream never produced.
    pub(super) fn get(&self, slot: RefSlot) -> CodecResult<&Arc<RefSurface>> {
        let entry = match slot {
            RefSlot::Last => &self.last,
            RefSlot::Golden => &self.golden,
            RefSlot::AltRef => &self.altref,
        };
        entry.as_ref().ok_or_else(|| {
            CodecError::InvalidBitstream(format!(
                "VP8: frame references the {slot:?} buffer, which has never been decoded"
            ))
        })
    }

    /// Applies the end-of-frame reference-buffer update (RFC 6386 §9.7).
    ///
    /// # Copy codes
    ///
    /// Per `decode_reference_header` (rfc6386.txt lines 7793-7806) the copy
    /// codes are read only when the matching refresh flag is clear, and the
    /// update itself (rfc6386.txt lines 8211-8266) reads:
    ///
    /// | code | `copy_to_golden` | `copy_to_alt` |
    /// |------|------------------|---------------|
    /// | 0    | no copy          | no copy       |
    /// | 1    | golden <- last   | altref <- last|
    /// | 2    | golden <- altref | altref <- golden |
    ///
    /// Note the asymmetry: code 2 means "the *other* long-term reference" in
    /// both cases, so it is `altref` for golden and `golden` for altref.
    ///
    /// # Evaluation order — this is *not* a transactional swap
    ///
    /// The reference decoder performs the update **sequentially**, altref
    /// copy first, then golden copy, then the three refreshes (rfc6386.txt
    /// lines 8211-8266; libvpx `swap_frame_buffers` in
    /// `vp8/decoder/onyxd_if.c` is in the same order). So the "exchange
    /// golden and altref" bit pattern `copy_to_alt == 2 && copy_to_golden ==
    /// 2` does **not** exchange them: altref takes the old golden first, and
    /// the golden copy then reads that already-updated altref, leaving
    /// golden unchanged. Bit-exact decoding requires reproducing exactly
    /// that, so this function resolves the copies in the reference decoder's
    /// order (see the `copy_alt2_and_copy_golden2_is_not_a_swap` test).
    ///
    /// What *is* transactional is the write-back: every slot is resolved
    /// into a local before any field of `self` is assigned, so a partially
    /// applied update can never be observed and no slot can alias a
    /// half-updated neighbour.
    ///
    /// # Key frames
    ///
    /// A key frame fills all three slots with the new frame regardless of
    /// the flags — `decode_reference_header` forces `refresh_gf`,
    /// `refresh_arf` and `refresh_last` to 1 and both copy codes to 0 for a
    /// key frame (rfc6386.txt lines 7797-7806). `is_keyframe` re-applies
    /// that here so a caller cannot get it wrong.
    ///
    /// # Errors
    /// Fails when a copy code names a slot that has never been filled, or
    /// when a copy code is outside `0..=2`. Post-key-frame every slot is
    /// filled, so a well-formed stream never hits either.
    pub(super) fn commit(
        &mut self,
        new_frame: Arc<RefSurface>,
        is_keyframe: bool,
        refresh_last: bool,
        refresh_golden: bool,
        refresh_alt: bool,
        copy_to_golden: u8,
        copy_to_alt: u8,
    ) -> CodecResult<()> {
        if is_keyframe {
            self.last = Some(Arc::clone(&new_frame));
            self.golden = Some(Arc::clone(&new_frame));
            self.altref = Some(new_frame);
            return Ok(());
        }

        // Staged copies of the three slots, resolved in the reference
        // decoder's order; `self` is untouched until every branch has run.
        let mut staged_last = self.last.clone();
        let mut staged_golden = self.golden.clone();
        let mut staged_alt = self.altref.clone();

        // 1. altref copy (rfc6386.txt lines 8212-8223), read against the
        //    pre-update buffer.
        if !refresh_alt {
            match copy_to_alt {
                0 => {}
                1 => staged_alt = Some(Arc::clone(copy_source(&staged_last, "last", "altref")?)),
                2 => {
                    staged_alt = Some(Arc::clone(copy_source(&staged_golden, "golden", "altref")?));
                }
                other => return Err(bad_copy_code("altref", other)),
            }
        }

        // 2. golden copy (rfc6386.txt lines 8225-8246). Deliberately reads
        //    `staged_alt`, i.e. the altref slot *after* step 1 — that is what
        //    the reference decoder does.
        if !refresh_golden {
            match copy_to_golden {
                0 => {}
                1 => staged_golden = Some(Arc::clone(copy_source(&staged_last, "last", "golden")?)),
                2 => {
                    staged_golden = Some(Arc::clone(copy_source(&staged_alt, "altref", "golden")?));
                }
                other => return Err(bad_copy_code("golden", other)),
            }
        }

        // 3. refreshes from the frame just decoded (rfc6386.txt lines
        //    8248-8266). A refresh always wins over its copy code.
        if refresh_golden {
            staged_golden = Some(Arc::clone(&new_frame));
        }
        if refresh_alt {
            staged_alt = Some(Arc::clone(&new_frame));
        }
        if refresh_last {
            staged_last = Some(new_frame);
        }

        self.last = staged_last;
        self.golden = staged_golden;
        self.altref = staged_alt;
        Ok(())
    }
}

/// Borrows a buffer-copy source slot, or reports the empty slot honestly.
fn copy_source<'a>(
    slot: &'a Option<Arc<RefSurface>>,
    source: &str,
    target: &str,
) -> CodecResult<&'a Arc<RefSurface>> {
    slot.as_ref().ok_or_else(|| {
        CodecError::InvalidBitstream(format!(
            "VP8: buffer copy into {target} names the {source} buffer, which has never been decoded"
        ))
    })
}

/// Builds the error for a copy code outside `0..=2`.
fn bad_copy_code(target: &str, code: u8) -> CodecError {
    CodecError::InvalidBitstream(format!("VP8: invalid buffer-copy code {code} for {target}"))
}


