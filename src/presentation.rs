//! Frame scheduling and nearest-neighbour scaling shared with the host tests.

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
