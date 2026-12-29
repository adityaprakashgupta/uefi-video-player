#[path = "../../../src/presentation.rs"]
mod presentation;
use presentation::{
    convert_row_420_8bit, convert_row_420_8bit_stream, copy_row_pixels, index_block_budget,
    scale, should_skip,
    ColorConverter,
    ColorMatrix,
};

#[test]
fn slow_decode_cannot_suppress_display_for_the_rest_of_the_clip() {
    // Simulate 37 decoded fps feeding a 60 fps video with a full queue.
    let mut last = None;
    let mut old_last = 0;
    let mut shown = 0;
    for i in 0..10_008u64 {
        let now = i * 1_000_000 / 37;
        let pts = i * 1_000_000 / 60;
        if now - pts <= 250_000 {
            old_last = pts;
        }
        if !should_skip(now, pts, last, true) {
            if let Some(prev) = last {
                assert!(now - prev <= 100_000 + 27_028);
            }
            last = Some(now);
            shown += 1;
        }
    }
    assert!(old_last < 1_000_000);
    assert!(shown > 2400 && shown < 10_008);
}

#[test]
fn on_time_clip_renders_all_frames() {
    let mut last = None;
    for i in 0..5004u64 {
        let pts = i * 1_000_000 / 30;
        assert!(!should_skip(pts + 5_000, pts, last, true));
        last = Some(pts + 5_000);
    }
}

#[test]
fn first_last_and_recovery() {
    assert!(!should_skip(300_000, 0, None, true));
    assert!(should_skip(399_999, 0, Some(300_000), true));
    assert!(!should_skip(400_000, 0, Some(300_000), true));
    assert!(!should_skip(400_001, 0, Some(400_000), false));
    assert!(!should_skip(410_000, 400_000, Some(400_000), true));
}

#[test]
fn scale_matches_the_old_pixel_coordinates() {
    for (sw, sh, w, h) in [
        (640, 360, 1920, 1080),
        (1920, 1080, 1280, 720),
        (320, 200, 320, 200),
        (11, 5, 23, 9),
        (1, 1, 1, 3),
    ] {
        let cols: Vec<_> = (0..w).map(|x| x * sw / w).collect();
        let mut out = vec![0usize; w * h];
        let mut calls = 0;
        scale(&mut out, &cols, sh, |x, y| {
            calls += 1;
            y * sw + x
        });
        assert_eq!(calls, sw.min(w) * sh.min(h));
        for (i, &src) in out.iter().enumerate() {
            assert_eq!(src, (i / w * sh / h) * sw + (i % w * sw / w));
        }
    }
}


fn close(actual: (u8, u8, u8), expected: (i32, i32, i32), tol: i32) {
    let a = [actual.0 as i32, actual.1 as i32, actual.2 as i32];
    let e = [expected.0, expected.1, expected.2];
    for i in 0..3 {
        assert!((a[i] - e[i]).abs() <= tol, "{actual:?} vs {expected:?}");
    }
}

#[test]
fn bt601_limited_8bit_matches_legacy_formula_exactly() {
    let c = ColorConverter::new(8, ColorMatrix::Bt601, false);
    for (y, u, v) in [(16, 128, 128), (235, 128, 128), (81, 90, 240), (145, 54, 34), (41, 240, 110), (200, 30, 200)] {
        let (cc, d, e) = (y - 16, u - 128, v - 128);
        let legacy = (
            ((298 * cc + 409 * e + 128) >> 8).clamp(0, 255) as u8,
            ((298 * cc - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8,
            ((298 * cc + 516 * d + 128) >> 8).clamp(0, 255) as u8,
        );
        assert_eq!(c.convert(y, u, v), legacy);
    }
}

#[test]
fn bt709_limited_primaries_and_grey() {
    let c = ColorConverter::new(8, ColorMatrix::Bt709, false);
    // Studio-range BT.709 encodings of pure red/green/blue and grey.
    close(c.convert(63, 102, 240), (255, 0, 0), 3);
    close(c.convert(173, 42, 26), (0, 255, 0), 3);
    close(c.convert(32, 240, 118), (0, 0, 255), 3);
    close(c.convert(126, 128, 128), (128, 128, 128), 2);
    close(c.convert(16, 128, 128), (0, 0, 0), 1);
    close(c.convert(235, 128, 128), (255, 255, 255), 1);
}

#[test]
fn high_bit_depth_scales_like_8bit() {
    // Same BT.709 red at 10 and 12 bits (samples x4 / x16).
    let c10 = ColorConverter::new(10, ColorMatrix::Bt709, false);
    close(c10.convert(63 * 4, 102 * 4, 240 * 4), (255, 0, 0), 3);
    close(c10.convert(64, 512, 512), (0, 0, 0), 1);
    close(c10.convert(940, 512, 512), (255, 255, 255), 1);
    let c12 = ColorConverter::new(12, ColorMatrix::Bt709, false);
    close(c12.convert(63 * 16, 102 * 16, 240 * 16), (255, 0, 0), 3);
    close(c12.convert(256, 2048, 2048), (0, 0, 0), 1);
    // 10-bit BT.601 limited grey ramp endpoints.
    let c = ColorConverter::new(10, ColorMatrix::Bt601, false);
    close(c.convert(64, 512, 512), (0, 0, 0), 1);
    close(c.convert(940, 512, 512), (255, 255, 255), 1);
}

#[test]
fn full_range_and_bt2020() {
    // Full-range BT.709 red: Y=54, U=99, V=255 (approx).
    let c = ColorConverter::new(8, ColorMatrix::Bt709, true);
    close(c.convert(54, 99, 255), (255, 0, 0), 4);
    close(c.convert(0, 128, 128), (0, 0, 0), 1);
    close(c.convert(255, 128, 128), (255, 255, 255), 1);
    // Limited BT.2020 red: Y=74, U=97, V=240 (approx).
    let c = ColorConverter::new(8, ColorMatrix::Bt2020, false);
    close(c.convert(74, 97, 240), (255, 0, 0), 4);
    // 10-bit full-range BT.2020 white/black.
    let c = ColorConverter::new(10, ColorMatrix::Bt2020, true);
    close(c.convert(1023, 512, 512), (255, 255, 255), 1);
    close(c.convert(0, 512, 512), (0, 0, 0), 1);
}

#[test]
fn rgb_planes_pass_through_scaled() {
    let c = ColorConverter::new(8, ColorMatrix::Rgb, true);
    assert_eq!(c.convert(10, 20, 30), (30, 10, 20));
    let c = ColorConverter::new(10, ColorMatrix::Rgb, true);
    assert_eq!(c.convert(1023, 0, 512), (128, 255, 0));
}

#[test]
fn convert_row_420_8bit_matches_scalar_converter() {
    for (matrix, full) in [
        (ColorMatrix::Bt601, false),
        (ColorMatrix::Bt709, false),
        (ColorMatrix::Bt2020, true),
        (ColorMatrix::Rgb, false),
    ] {
        let converter = ColorConverter::new(8, matrix, full);
        let width = 1919usize;
        let y: Vec<u8> = (0..width).map(|i| (i * 37 % 256) as u8).collect();
        let u: Vec<u8> = (0..width.div_ceil(2)).map(|i| (i * 91 % 256) as u8).collect();
        let v: Vec<u8> = (0..width.div_ceil(2)).map(|i| (255 - i * 53 % 256) as u8).collect();
        for bgr in [true, false] {
            let mut out = vec![0u32; width];
            convert_row_420_8bit(&converter, &y, &u, &v, &mut out, bgr);
            for x in 0..width {
                let (r, g, b) = converter.convert(
                    i32::from(y[x]),
                    i32::from(u[x / 2]),
                    i32::from(v[x / 2]),
                );
                let expected = if bgr {
                    u32::from(b) | u32::from(g) << 8 | u32::from(r) << 16
                } else {
                    u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16
                };
                assert_eq!(out[x], expected, "matrix={matrix:?} full={full} bgr={bgr} x={x}");
            }
        }
    }
}

#[test]
fn convert_row_420_8bit_stream_matches_regular() {
    // Streaming (non-temporal) stores must produce exactly the
    // same pixels as regular stores, aligned or not; the
    // framebuffer path depends on it.
    let converter = ColorConverter::new(8, ColorMatrix::Bt709, false);
    let width = 1920usize;
    let y: Vec<u8> = (0..width).map(|i| (i * 37 % 256) as u8).collect();
    let u: Vec<u8> = (0..width / 2).map(|i| (i * 91 % 256) as u8).collect();
    let v: Vec<u8> = (0..width / 2).map(|i| (255 - i * 53 % 256) as u8).collect();
    for bgr in [true, false] {
        let mut regular = vec![0u32; width];
        convert_row_420_8bit(&converter, &y, &u, &v, &mut regular, bgr);
        // 16-byte aligned destination: streaming stores taken.
        let mut streamed = vec![0u32; width];
        convert_row_420_8bit_stream(&converter, &y, &u, &v, &mut streamed, bgr);
        assert_eq!(streamed, regular, "aligned bgr={bgr}");
        // Offset destination: alignment fallback taken.
        let mut offset = vec![0u32; width + 1];
        convert_row_420_8bit_stream(&converter, &y, &u, &v, &mut offset[1..], bgr);
        assert_eq!(&offset[1..], &regular[..], "offset bgr={bgr}");
    }
}

#[test]
fn copy_row_pixels_copies_exactly_including_tail() {
    for width in [0usize, 1, 3, 4, 5, 17, 1920] {
        let src: Vec<u32> = (0..width as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let mut dst = vec![0xdeadbeefu32; width];
        copy_row_pixels(&src, &mut dst);
        assert_eq!(dst, src, "width {width}");
    }
    // Shorter destination copies only what fits.
    let src = [1u32, 2, 3, 4, 5];
    let mut dst = [0u32; 3];
    copy_row_pixels(&src, &mut dst);
    assert_eq!(dst, [1, 2, 3]);
}

#[test]
fn background_index_budget_stops_when_far_ahead() {
    // Jailer regression: unconditional 64 Blocks/iteration raced the
    // index ~21 media-seconds per real second and starved 24 fps
    // presentation. Two minutes ahead is plenty; stop entirely.
    assert_eq!(index_block_budget(180_000_000, 60_000_000, 40_000, 8), 0);
    assert_eq!(index_block_budget(600_000_000, 60_000_000, 0, 0), 0);
    // Starving index still gets a bounded emergency budget, even
    // with no frame slack: running out of packets is worse.
    assert_eq!(index_block_budget(70_000_000, 60_000_000, 0, 8), 64);
    // Tight slack with a healthy queue defers indexing this frame.
    assert_eq!(index_block_budget(90_000_000, 60_000_000, 5_000, 8), 0);
    // Mid tiers stay small.
    assert_eq!(index_block_budget(80_000_000, 60_000_000, 40_000, 8), 16);
    assert_eq!(index_block_budget(120_000_000, 60_000_000, 40_000, 8), 8);
    // Never exceeds the old budget, monotonic in ahead distance.
    let mut prev = usize::MAX;
    for ahead_s in 0..200i64 {
        let b = index_block_budget(ahead_s * 1_000_000, 0, 40_000, 8);
        assert!(b <= 64 && b <= prev, "ahead {ahead_s}s budget {b}");
        prev = b;
    }
}

#[test]
fn background_index_budget_keeps_up_without_racing() {
    // Simulate 24 fps playback consuming 47 packets/s (~78 Blocks/s
    // at Jailer's 0.6 packets/Block) for 240 s, starting 20 s ahead.
    let mut ahead_us: i64 = 20_000_000;
    let mut total_blocks = 0usize;
    for _ in 0..(240 * 24) {
        let budget = index_block_budget(ahead_us, 0, 40_000, 8);
        total_blocks += budget;
        // 0.6 packets/Block, 47 packets per media-second.
        ahead_us += (budget as f64 * 0.6 / 47.0 * 1_000_000.0) as i64;
        ahead_us -= 1_000_000 / 24;
        assert!(ahead_us > 10_000_000, "index starved: ahead {ahead_us}us");
    }
    // Old policy: 64 * 5760 = 368640 Blocks. New must be far below.
    assert!(total_blocks < 60_000, "total_blocks {total_blocks}");
    assert!(ahead_us >= 100_000_000, "never built margin: {ahead_us}us");
}
