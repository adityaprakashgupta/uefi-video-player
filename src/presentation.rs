//! Frame scheduling, nearest-neighbour scaling and YUV colour
//! conversion shared with the host tests.

/// Dropping a blit does not save any H.264 reference-frame decoding. If
/// decoding alone is slower than the video, never let lateness suppress
/// every subsequent display update.
pub fn should_skip(now_us: u64, target_us: u64, last_blit: Option<u64>, more: bool) -> bool {
    // v31 aggressive 60fps policy: a frame already >8ms late cannot be
    // converted+blitted (~18ms at 1080p) inside its 16.7ms slot. Skip its
    // convert/blit entirely, but still display at least every ~33ms so
    // effective output stays near 30fps instead of freezing.
    more && now_us.saturating_sub(target_us) > 8_000
        && last_blit.is_some_and(|last| now_us.saturating_sub(last) < 33_000)
}

/// Blocks of background container indexing allowed in one playback
/// iteration. Each Block costs roughly one firmware seek + small
/// read on the same handle playback reads from, so an unconditional
/// budget races the index frontier far ahead of playback and starves
/// presentation (Jailer MKV: 64 Blocks/iteration, ~21 media-seconds
/// indexed per real second, 24 fps frames dropped while counted
/// decode/convert/present used under a fifth of the frame period).
/// Two minutes indexed ahead is plenty (far seeks use cues); below
/// 15 s the index is starving and gets a bounded emergency budget;
/// in between, defer when the next frame deadline is tight and the
/// queue already protects it.
pub fn index_block_budget(
    indexed_end_us: i64,
    media_now_us: i64,
    slack_us: u64,
    queue_len: usize,
) -> usize {
    let ahead_us = indexed_end_us.saturating_sub(media_now_us);
    if ahead_us >= 120_000_000 {
        0
    } else if ahead_us < 15_000_000 {
        64
    } else if slack_us < 12_000 && queue_len > 0 {
        0
    } else if ahead_us < 30_000_000 {
        16
    } else {
        8
    }
}

/// The layout is constant between resolution changes. Reuse each converted
/// source pixel across repeated columns and each full row across repeated rows.
pub fn scale<T: Copy>(
    out: &mut [T],
    columns: &[usize],
    source_height: usize,
    mut pixel: impl FnMut(usize, usize) -> T,
) {
    let width = columns.len();
    let height = out.len() / width;
    let mut prev_y = usize::MAX;
    for y in 0..height {
        let sy = y * source_height / height;
        let start = y * width;
        if sy == prev_y {
            out.copy_within(start - width..start, start);
            continue;
        }
        prev_y = sy;
        let row = &mut out[start..start + width];
        for (x, &sx) in columns.iter().enumerate() {
            row[x] = if x != 0 && columns[x - 1] == sx {
                row[x - 1]
            } else {
                pixel(sx, sy)
            };
        }
    }
}

/// YUV matrix a frame's samples were encoded with. `Rgb` means the
/// planes are already RGB (VP9 sRGB / H.264 GBR), stored G, B, R in
/// the Y, U, V planes respectively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMatrix {
    Bt601,
    Bt709,
    Bt2020,
    Smpte240,
    Rgb,
}

/// Fixed-point YUV to 8-bit RGB converter for one bit depth, matrix
/// and range combination. Coefficients are precomputed once per frame
/// so the per-pixel path is five multiplies. The common 8-bit BT.601
/// limited-range case keeps the exact integer formula the player has
/// always used, so existing content renders bit-identically.
#[derive(Clone, Copy, Debug)]
pub struct ColorConverter {
    legacy_bt601: bool,
    rgb: bool,
    bit_depth: u8,
    y_offset: i32,
    c_center: i32,
    yy: i32,
    rv: i32,
    gu: i32,
    gv: i32,
    bu: i32,
}

impl ColorConverter {
    pub fn new(bit_depth: u8, matrix: ColorMatrix, full_range: bool) -> Self {
        let legacy_bt601 =
            bit_depth == 8 && matrix == ColorMatrix::Bt601 && !full_range;
        // Kr/Kb in ten-thousandths (ITU-R BT.601/709/2020, SMPTE 240M).
        let (kr, kb): (i64, i64) = match matrix {
            ColorMatrix::Bt601 => (2990, 1140),
            ColorMatrix::Bt709 => (2126, 722),
            ColorMatrix::Bt2020 => (2627, 593),
            ColorMatrix::Smpte240 => (2120, 870),
            ColorMatrix::Rgb => (0, 0),
        };
        let scale = 1i64 << bit_depth.saturating_sub(8).min(8);
        let (y_offset, y_range, c_range) = if full_range {
            (0, 255 * scale, 255 * scale)
        } else {
            (16 * scale, 219 * scale, 224 * scale)
        };
        // Coefficients scaled by 2^14, mapping sample deltas to 0..=255.
        let coef = |num: i64, den: i64| -> i32 {
            ((num * 255 * 16384 + den / 2) / den) as i32
        };
        let kg = 10000 - kr - kb;
        Self {
            legacy_bt601,
            rgb: matrix == ColorMatrix::Rgb,
            bit_depth,
            y_offset: y_offset as i32,
            c_center: (128 * scale) as i32,
            yy: coef(1, y_range),
            rv: coef(2 * (10000 - kr), 10000 * c_range),
            gu: -coef(2 * (10000 - kb) * kb, 10000 * kg * c_range),
            gv: -coef(2 * (10000 - kr) * kr, 10000 * kg * c_range),
            bu: coef(2 * (10000 - kb), 10000 * c_range),
        }
    }

    /// Convert one sample triple. For `ColorMatrix::Rgb` the inputs
    /// are the G, B, R plane samples in that order.
    pub fn convert(&self, y: i32, u: i32, v: i32) -> (u8, u8, u8) {
        if self.legacy_bt601 {
            let c = y - 16;
            let d = u - 128;
            let e = v - 128;
            return (
                ((298 * c + 409 * e + 128) >> 8).clamp(0, 255) as u8,
                ((298 * c - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8,
                ((298 * c + 516 * d + 128) >> 8).clamp(0, 255) as u8,
            );
        }
        if self.rgb {
            let max = (1i32 << self.bit_depth.min(16)) - 1;
            let to8 = |s: i32| ((s.clamp(0, max) * 255 + max / 2) / max) as u8;
            // Planes hold G, B, R.
            return (to8(v), to8(y), to8(u));
        }
        let yy = self.yy * (y - self.y_offset);
        let du = u - self.c_center;
        let dv = v - self.c_center;
        let clamp = |value: i32| ((value + 8192) >> 14).clamp(0, 255) as u8;
        (
            clamp(yy + self.rv * dv),
            clamp(yy + self.gu * du + self.gv * dv),
            clamp(yy + self.bu * du),
        )
    }
}

/// Convert one row of 8-bit 4:2:0 samples to packed BGR/RGB u32
/// pixels at native resolution (no scaling). Bit-identical to
/// calling [`ColorConverter::convert`] per pixel with chroma
/// duplicated horizontally. SSSE3/SSE4.1 path processes four
/// pixels per i32-lane vector; the scalar tail and non-x86_64
/// builds use the reference converter.
pub fn convert_row_420_8bit(
    converter: &ColorConverter,
    y_row: &[u8],
    u_row: &[u8],
    v_row: &[u8],
    out: &mut [u32],
    bgr: bool,
) {
    convert_row_420_8bit_impl(converter, y_row, u_row, v_row, out, bgr, false);
}

/// Copy one row of packed pixels with regular SSE stores.
/// The present copy from the RAM backbuffer to the GOP
/// framebuffer uses these instead of non-temporal streaming
/// stores: on this firmware the framebuffer mapping makes
/// MOVNTDQ serialise (direct streaming convert measured
/// 20-29ms/frame at 1080p60 while the same convert into RAM
/// plus a regular-store copy stays inside the frame slot),
/// and regular stores let write-combining burst full lines.
pub fn copy_row_pixels(src: &[u32], dst: &mut [u32]) {
    let width = src.len().min(dst.len());
    let mut x = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is x86-64 baseline; loads/stores stay
        // inside the checked width.
        unsafe {
            use core::arch::x86_64::*;
            // Two vectors per iteration with the source
            // prefetched 512 bytes ahead: the backbuffer was
            // written by the BSP convert, so other cores read
            // it from L3/DRAM while framebuffer stores drain.
            while x + 8 <= width {
                if x + 128 < width {
                    _mm_prefetch(src.as_ptr().add(x + 128).cast::<i8>(), _MM_HINT_T0);
                }
                let v0 = _mm_loadu_si128(src.as_ptr().add(x).cast::<__m128i>());
                let v1 = _mm_loadu_si128(src.as_ptr().add(x + 4).cast::<__m128i>());
                _mm_storeu_si128(dst.as_mut_ptr().add(x).cast::<__m128i>(), v0);
                _mm_storeu_si128(dst.as_mut_ptr().add(x + 4).cast::<__m128i>(), v1);
                x += 8;
            }
            while x + 4 <= width {
                let v = _mm_loadu_si128(src.as_ptr().add(x).cast::<__m128i>());
                _mm_storeu_si128(dst.as_mut_ptr().add(x).cast::<__m128i>(), v);
                x += 4;
            }
        }
    }
    while x < width {
        dst[x] = src[x];
        x += 1;
    }
}

/// Same conversion, but the packed pixels go out with
/// non-temporal streaming stores. For a GOP framebuffer mapped
/// uncacheable, regular stores serialise on device-memory write
/// latency; streaming stores fill write-combining buffers and
/// burst full cache lines instead. The caller must SFENCE once
/// after the last row so the stores are globally visible before
/// anything else touches the framebuffer. Rows whose start is
/// not 16-byte aligned fall back to regular stores.
pub fn convert_row_420_8bit_stream(
    converter: &ColorConverter,
    y_row: &[u8],
    u_row: &[u8],
    v_row: &[u8],
    out: &mut [u32],
    bgr: bool,
) {
    convert_row_420_8bit_impl(converter, y_row, u_row, v_row, out, bgr, true);
}

fn convert_row_420_8bit_impl(
    converter: &ColorConverter,
    y_row: &[u8],
    u_row: &[u8],
    v_row: &[u8],
    out: &mut [u32],
    bgr: bool,
    stream: bool,
) {
    let width = out.len().min(y_row.len());
    let mut x = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is x86-64 baseline; the i32 multiply
        // (_mm_mullo_epi32) needs SSE4.1, which the UEFI build
        // enables globally via rustflags and host builds get from
        // the same flags in CI. Guard with target_feature cfg so
        // a plain host build falls back to scalar.
        #[cfg(target_feature = "sse4.1")]
        unsafe {
            x = convert_row_420_8bit_sse41(converter, y_row, u_row, v_row, out, bgr, stream);
        }
    }
    while x < width {
        let cx = (x / 2).min(u_row.len().saturating_sub(1));
        let (r, g, b) = converter.convert(
            i32::from(y_row[x]),
            i32::from(u_row[cx]),
            i32::from(v_row[cx]),
        );
        out[x] = if bgr {
            u32::from(b) | u32::from(g) << 8 | u32::from(r) << 16
        } else {
            u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16
        };
        x += 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
unsafe fn convert_row_420_8bit_sse41(
    converter: &ColorConverter,
    y_row: &[u8],
    u_row: &[u8],
    v_row: &[u8],
    out: &mut [u32],
    bgr: bool,
    stream: bool,
) -> usize {
    use core::arch::x86_64::*;
    let width = out.len().min(y_row.len());
    if converter.rgb || width < 4 || u_row.len() < width.div_ceil(2) || v_row.len() < width.div_ceil(2) {
        return 0;
    }
    // Coefficients in the same fixed-point form as convert():
    // legacy BT.601 uses >>8 with +128 rounding, the generic path
    // uses >>14 with +8192. Express both as (yy*c + k*chroma +
    // round) >> shift with per-channel chroma coefficients.
    let (yy_c, rv_c, gu_c, gv_c, bu_c, round, shift, y_off, c_center) =
        if converter.legacy_bt601 {
            (298, 409, -100, -208, 516, 128, 8, 16, 128)
        } else {
            (
                converter.yy,
                converter.rv,
                converter.gu,
                converter.gv,
                converter.bu,
                8192,
                14,
                converter.y_offset,
                converter.c_center,
            )
        };
    let yy_v = _mm_set1_epi32(yy_c);
    let rv_v = _mm_set1_epi32(rv_c);
    let gu_v = _mm_set1_epi32(gu_c);
    let gv_v = _mm_set1_epi32(gv_c);
    let bu_v = _mm_set1_epi32(bu_c);
    let round_v = _mm_set1_epi32(round);
    let y_off_v = _mm_set1_epi32(y_off);
    let c_center_v = _mm_set1_epi32(c_center);
    let zero = _mm_setzero_si128();
    let max_v = _mm_set1_epi32(255);
    let mut x = 0usize;
    while x + 4 <= width {
        // Load 4 luma bytes and 2 chroma bytes, widen to i32 lanes,
        // duplicate chroma lanes horizontally (x/2 mapping).
        let y4 = _mm_cvtsi32_si128(i32::from_le_bytes([
            y_row[x], y_row[x + 1], y_row[x + 2], y_row[x + 3],
        ]));
        let yv = _mm_cvtepu8_epi32(y4);
        let cx = x / 2;
        let u2 = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes([u_row[cx], u_row[cx + 1]])));
        let v2 = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes([v_row[cx], v_row[cx + 1]])));
        let uv = _mm_shuffle_epi32(_mm_cvtepu8_epi32(u2), 0b01_01_00_00);
        let vv = _mm_shuffle_epi32(_mm_cvtepu8_epi32(v2), 0b01_01_00_00);
        let c = _mm_sub_epi32(yv, y_off_v);
        let d = _mm_sub_epi32(uv, c_center_v);
        let e = _mm_sub_epi32(vv, c_center_v);
        let yy = _mm_mullo_epi32(yy_v, c);
        let clamp = |value: __m128i| {
            let shifted = if shift == 8 {
                _mm_srai_epi32(_mm_add_epi32(value, round_v), 8)
            } else {
                _mm_srai_epi32(_mm_add_epi32(value, round_v), 14)
            };
            _mm_min_epi32(_mm_max_epi32(shifted, zero), max_v)
        };
        let r = clamp(_mm_add_epi32(yy, _mm_mullo_epi32(rv_v, e)));
        let g = clamp(_mm_add_epi32(
            yy,
            _mm_add_epi32(_mm_mullo_epi32(gu_v, d), _mm_mullo_epi32(gv_v, e)),
        ));
        let b = clamp(_mm_add_epi32(yy, _mm_mullo_epi32(bu_v, d)));
        let (lo, mid, hi) = if bgr { (b, g, r) } else { (r, g, b) };
        let packed = _mm_or_si128(
            lo,
            _mm_or_si128(_mm_slli_epi32(mid, 8), _mm_slli_epi32(hi, 16)),
        );
        let dest = out.as_mut_ptr().add(x).cast::<__m128i>();
        // Streaming stores need 16-byte alignment; x advances in
        // 4-pixel (16-byte) steps, so the row start decides for
        // the whole row.
        if stream && (dest as usize) % 16 == 0 {
            _mm_stream_si128(dest, packed);
        } else {
            _mm_storeu_si128(dest, packed);
        }
        x += 4;
    }
    x
}
