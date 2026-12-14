#[path = "../../../src/presentation.rs"]
mod presentation;
use presentation::{scale, should_skip};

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
