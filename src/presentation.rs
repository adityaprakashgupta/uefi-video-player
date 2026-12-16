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
