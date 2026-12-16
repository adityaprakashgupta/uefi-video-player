//! §7.6.4 Forming predictions per ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262), page 88–89 of the 1994/1995 base text — the
//! integer-and-half-pel sample reader that turns a fully-reconstructed
//! motion vector `vector'[r][s][1:0]` into a pel-prediction block.
//!
//! ## What §7.6.4 specifies
//!
//! A reconstructed motion vector has half-pel accuracy. The spec
//! splits each two-component motion vector `vector'[r][s][1:0]` into:
//!
//! ```text
//! for (t = 0; t < 2; t++) {
//!     int_vec[t] = vector[r][s][t] DIV 2;
//!     if ((vector[r][s][t] - (2 * int_vec[t])) != 0)
//!         half_flag[t] = 1;
//!     else
//!         half_flag[t] = 0;
//! }
//! ```
//!
//! `DIV` here is the §4.1 integer division with truncation of the
//! result toward minus infinity (`3 DIV 2 = 1`, `-3 DIV 2 = -2`).
//! The `half_flag[t]` is therefore the parity of the original vector
//! (`half_flag = 1` iff the vector is odd), and `int_vec[t]` is the
//! floor-half integer offset.
//!
//! For every pel `pel_pred[y][x]` in the prediction block the spec
//! reads one, two or four samples from the reference and combines
//! them by the `//` operator (§4.1 integer division with rounding to
//! the nearest integer, half-integer values rounded away from zero —
//! `3//2 = 2`, `-3//2 = -2`):
//!
//! ```text
//! if  !half_flag[0] && !half_flag[1]
//!     pel_pred[y][x] = pel_ref[y + int_vec[1]    ][x + int_vec[0]    ];
//! if  !half_flag[0] &&  half_flag[1]
//!     pel_pred[y][x] = ( pel_ref[y + int_vec[1]  ][x + int_vec[0]    ]
//!                      + pel_ref[y + int_vec[1]+1][x + int_vec[0]    ] ) // 2;
//! if   half_flag[0] && !half_flag[1]
//!     pel_pred[y][x] = ( pel_ref[y + int_vec[1]  ][x + int_vec[0]    ]
//!                      + pel_ref[y + int_vec[1]  ][x + int_vec[0]+1  ] ) // 2;
//! if   half_flag[0] &&  half_flag[1]
//!     pel_pred[y][x] = ( pel_ref[y + int_vec[1]  ][x + int_vec[0]    ]
//!                      + pel_ref[y + int_vec[1]  ][x + int_vec[0]+1  ]
//!                      + pel_ref[y + int_vec[1]+1][x + int_vec[0]    ]
//!                      + pel_ref[y + int_vec[1]+1][x + int_vec[0]+1  ] ) // 4;
//! ```
//!
//! Index convention: `t = 0` is the horizontal axis (x), `t = 1` is
//! the vertical axis (y); positive vector components mean the
//! prediction sample lies right of / below the current sample.
//!
//! Since the integer divisions of two and four positive sums never
//! generate half-integer ties (sum-of-2 is half-integer only when the
//! sum is odd; sum-of-4 similarly), the spec's `//` operator on a sum
//! of unsigned 8-bit samples is identical to the canonical
//! "add half the divisor, integer divide" rule `(sum + d/2) / d`,
//! which is the form this module uses.
//!
//! ## What this module provides
//!
//! * [`HalfPattern`] — the four enumerated outcomes of the
//!   `(half_flag[0], half_flag[1])` pair.
//! * [`SplitVector`] — the per-axis `int_vec` and `half_flag` derived
//!   by [`split_vector`], plus the [`SplitVector::pattern`]
//!   convenience accessor.
//! * [`ReferencePlane`] — a borrowed view over a single reference
//!   sample plane with explicit `(width, height)` so that
//!   [`ReferencePlane::sample`] can clip out-of-bounds reads to the
//!   nearest edge sample (the standard pad-to-edge convention every
//!   MPEG decoder relies on for motion vectors that reach past the
//!   frame boundary; the spec leaves the behaviour outside the
//!   reference picture undefined — see [`BoundaryMode`]).
//! * [`predict_block`] — the inner loop, reading a `width × height`
//!   prediction block at `(top_left_x, top_left_y)` from the
//!   reference plane.
//!
//! The block geometry is intentionally a free `(width, height)` pair
//! so that the §7.6.5 prediction-mode table (16×16 frame, 16×8 MC,
//! 16×16 field, 8×8 4:2:0 chroma, 8×16 4:2:2 chroma, …) can drive
//! this loop directly without per-mode duplication.
//!
//! Spec citations refer to **ISO/IEC 13818-2 (H.262) §7.6.4** plus
//! the §4.1 arithmetic operators (`DIV`, `//`).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::pmv::{Component, ReconstructedComponent};

/// The four `(half_flag[0], half_flag[1])` outcomes that drive the
/// §7.6.4 sample-reading switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalfPattern {
    /// `(half_flag[0], half_flag[1]) = (0, 0)` — single-sample read,
    /// `pel_pred[y][x] = pel_ref[y + int_vec[1]][x + int_vec[0]]`.
    Integer,
    /// `(half_flag[0], half_flag[1]) = (1, 0)` — average of two
    /// horizontally adjacent samples.
    HalfHorizontal,
    /// `(half_flag[0], half_flag[1]) = (0, 1)` — average of two
    /// vertically adjacent samples.
    HalfVertical,
    /// `(half_flag[0], half_flag[1]) = (1, 1)` — bilinear average of
    /// the 2×2 neighbourhood.
    HalfBoth,
}

impl HalfPattern {
    /// Map a `(half_flag[0], half_flag[1])` pair to the matching
    /// pattern. Each flag is `true` iff the corresponding vector
    /// component was odd (see [`split_vector`]).
    pub fn from_flags(half_horiz: bool, half_vert: bool) -> Self {
        match (half_horiz, half_vert) {
            (false, false) => Self::Integer,
            (true, false) => Self::HalfHorizontal,
            (false, true) => Self::HalfVertical,
            (true, true) => Self::HalfBoth,
        }
    }

    /// `(half_flag[0], half_flag[1])` — the raw pair this pattern
    /// represents, with `horiz` first to match the §7.6.4 indexing
    /// (`t = 0` is horizontal).
    pub fn flags(self) -> (bool, bool) {
        match self {
            Self::Integer => (false, false),
            Self::HalfHorizontal => (true, false),
            Self::HalfVertical => (false, true),
            Self::HalfBoth => (true, true),
        }
    }

    /// `true` when at least one component is half-pel — i.e. the
    /// prediction is not just a direct copy.
    pub fn is_half_pel(self) -> bool {
        !matches!(self, Self::Integer)
    }
}

/// Per-axis split of a single motion-vector component into
/// `int_vec[t]` (the `DIV 2` quotient) and `half_flag[t]` (the
/// `true` iff the original component was odd) per §7.6.4 page 88.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentSplit {
    /// `int_vec[t] = vector[r][s][t] DIV 2`, with `DIV` being the
    /// §4.1 floor-toward-minus-infinity operator.
    pub int_vec: i32,
    /// `half_flag[t] = (vector[r][s][t] - 2 * int_vec[t]) != 0`,
    /// equivalent to "the vector component is odd".
    pub half_flag: bool,
}

/// The two-axis split `(horizontal, vertical)` of a complete
/// `vector'[r][s][1:0]` per §7.6.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitVector {
    /// Horizontal axis (`t = 0`): the x-offset of the reference
    /// read, plus its half-flag.
    pub horizontal: ComponentSplit,
    /// Vertical axis (`t = 1`): the y-offset of the reference read,
    /// plus its half-flag.
    pub vertical: ComponentSplit,
}

impl SplitVector {
    /// Map the two `half_flag` bits to the matching [`HalfPattern`].
    pub fn pattern(self) -> HalfPattern {
        HalfPattern::from_flags(self.horizontal.half_flag, self.vertical.half_flag)
    }
}

/// Split a single motion-vector component `vector[r][s][t]` per the
/// inner loop of §7.6.4 page 88:
///
/// ```text
/// int_vec[t]  = vector[r][s][t] DIV 2
/// half_flag[t] = (vector[r][s][t] - 2 * int_vec[t]) != 0
/// ```
///
/// `DIV` is the §4.1 floor-toward-minus-infinity operator, so
/// `(-3) DIV 2 = -2` (not `-1` as truncated-toward-zero division
/// would give); the half-flag is set whenever the original component
/// is odd, including for negative odd vectors.
///
/// Examples (from §4.1 page 9):
///
/// * `split_component(0)`  → `int_vec = 0`,  `half_flag = false`
/// * `split_component(1)`  → `int_vec = 0`,  `half_flag = true`
/// * `split_component(2)`  → `int_vec = 1`,  `half_flag = false`
/// * `split_component(3)`  → `int_vec = 1`,  `half_flag = true`
/// * `split_component(-1)` → `int_vec = -1`, `half_flag = true`
/// * `split_component(-2)` → `int_vec = -1`, `half_flag = false`
/// * `split_component(-3)` → `int_vec = -2`, `half_flag = true`
pub fn split_component(vector: i32) -> ComponentSplit {
    // Rust's `/` truncates toward zero. The spec's `DIV` floors toward
    // minus infinity. For divisor 2 the two agree on non-negatives;
    // for negatives `DIV` rounds *down* one extra step whenever the
    // dividend is odd (`-3 DIV 2 = -2` vs `-3 / 2 = -1`).
    //
    // div_euclid(2) gives floor for any sign, which matches `DIV` for
    // a positive divisor.
    let int_vec = vector.div_euclid(2);
    let half_flag = vector - 2 * int_vec != 0;
    ComponentSplit { int_vec, half_flag }
}

/// Split a two-component motion vector `(horizontal, vertical)` per
/// §7.6.4 page 88 — i.e. apply [`split_component`] to each axis.
///
/// Index convention matches the §7.6.4 pseudocode: `t = 0` is the
/// horizontal axis (x) and `t = 1` is the vertical axis (y).
pub fn split_vector(horizontal: i32, vertical: i32) -> SplitVector {
    SplitVector {
        horizontal: split_component(horizontal),
        vertical: split_component(vertical),
    }
}

/// Convenience: split the two reconstructed components produced by
/// [`crate::pmv::reconstruct_motion_vector`] / [`Component`] for one
/// motion vector. Pass the horizontal and vertical
/// [`ReconstructedComponent::vector_prime`] values directly.
pub fn split_reconstructed(
    horizontal: ReconstructedComponent,
    vertical: ReconstructedComponent,
) -> SplitVector {
    let _ = Component::Horizontal; // index labels (see Component::index)
    let _ = Component::Vertical;
    split_vector(horizontal.vector_prime, vertical.vector_prime)
}

/// How [`ReferencePlane::sample`] handles a read that falls outside
/// `[0, width) × [0, height)` of the reference plane.
///
/// The H.262 base text says nothing about samples beyond the picture
/// boundary; in practice every conformant decoder clips reads to the
/// nearest edge sample (the **pad-to-edge** convention), which keeps
/// the linear-interpolation arithmetic of §7.6.4 well-defined for
/// motion vectors that reach past the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryMode {
    /// Replicate the nearest in-bounds sample — `x` is clamped to
    /// `[0, width-1]` and `y` to `[0, height-1]` before the lookup.
    ///
    /// This is the universally-implemented default.
    PadEdge,
}

/// A borrowed view over one reference sample plane.
///
/// `data` is a flat row-major buffer of length `width * height` (one
/// `u8` per sample). The §7.6.4 boundary case is resolved by the
/// [`BoundaryMode`] field — see [`ReferencePlane::sample`].
#[derive(Debug, Clone, Copy)]
pub struct ReferencePlane<'a> {
    /// Row-major sample buffer of length `width * height`.
    pub data: &'a [u8],
    /// Plane width in samples (number of columns).
    pub width: usize,
    /// Plane height in samples (number of rows).
    pub height: usize,
    /// How [`ReferencePlane::sample`] handles `(x, y)` outside the
    /// plane.
    pub boundary: BoundaryMode,
}

impl<'a> ReferencePlane<'a> {
    /// Build a `ReferencePlane` from a flat `data` buffer plus the
    /// `width × height` extent. Returns `None` if `data.len() !=
    /// width * height`. `boundary` defaults to
    /// [`BoundaryMode::PadEdge`].
    pub fn new(data: &'a [u8], width: usize, height: usize) -> Option<Self> {
        if width.checked_mul(height) != Some(data.len()) {
            return None;
        }
        Some(Self {
            data,
            width,
            height,
            boundary: BoundaryMode::PadEdge,
        })
    }

    /// Build a `ReferencePlane` with an explicit `boundary` mode.
    /// Mirrors [`ReferencePlane::new`] with the boundary override.
    pub fn with_boundary(
        data: &'a [u8],
        width: usize,
        height: usize,
        boundary: BoundaryMode,
    ) -> Option<Self> {
        let mut plane = Self::new(data, width, height)?;
        plane.boundary = boundary;
        Some(plane)
    }

    /// Read a single sample at `(x, y)`, resolving the
    /// `BoundaryMode::PadEdge` clip if `(x, y)` falls outside the
    /// plane.
    ///
    /// Returns `0` only if the plane has zero extent (empty plane);
    /// the [`ReferencePlane::new`] constructor refuses to build an
    /// empty plane unless `data` is also empty, so this is rare in
    /// practice.
    pub fn sample(self, x: i32, y: i32) -> u8 {
        if self.width == 0 || self.height == 0 {
            return 0;
        }
        let max_x = (self.width - 1) as i32;
        let max_y = (self.height - 1) as i32;
        let cx = x.clamp(0, max_x) as usize;
        let cy = y.clamp(0, max_y) as usize;
        self.data[cy * self.width + cx]
    }
}

/// Average two `u8` samples with the §4.1 `// 2` operator. Since
/// `a + b` is a sum of unsigned 8-bit values the result is at most
/// `510`, which fits in `u16`. The `// 2` operator (round to nearest,
/// half-integer away from zero) on a non-negative sum coincides with
/// `(sum + 1) / 2` integer division, i.e. `(a + b).div_ceil(2)`.
#[inline]
fn avg2(a: u8, b: u8) -> u8 {
    (a as u16 + b as u16).div_ceil(2) as u8
}

/// Average four `u8` samples with the §4.1 `// 4` operator. Sum is
/// at most `1020`, fits in `u16`. `// 4` on a non-negative sum is
/// `(sum + 2) / 4` integer division (the spec's "rounded to nearest,
/// half-integer away from zero" coincides with this since the sum
/// can only be `≡ 2 (mod 4)` at the tie boundary), and `(sum + 2) /
/// 4` matches the `u16::div_ceil(4)` for sums that are `>= 2 (mod 4)`
/// while remaining identical to truncating integer division otherwise.
/// Express the rounding explicitly to avoid the
/// `clippy::manual_div_ceil` lint for the `2`-tie case.
#[inline]
fn avg4(a: u8, b: u8, c: u8, d: u8) -> u8 {
    let sum: u16 = a as u16 + b as u16 + c as u16 + d as u16;
    // (sum + 2) >> 2 is the canonical rounded-to-nearest-up form; the
    // sum cannot overflow u16 since each operand is `<= 255`.
    ((sum + 2) >> 2) as u8
}

/// Form a single prediction sample at `(x, y)` of the prediction
/// block, given the §7.6.4 split vector. This is the inner branch
/// of [`predict_block`] exposed for callers that want to sample a
/// single pel without allocating a block buffer.
pub fn predict_sample(reference: ReferencePlane<'_>, x: i32, y: i32, split: SplitVector) -> u8 {
    let ix = split.horizontal.int_vec;
    let iy = split.vertical.int_vec;
    let rx = x + ix;
    let ry = y + iy;
    match split.pattern() {
        HalfPattern::Integer => reference.sample(rx, ry),
        HalfPattern::HalfHorizontal => avg2(reference.sample(rx, ry), reference.sample(rx + 1, ry)),
        HalfPattern::HalfVertical => avg2(reference.sample(rx, ry), reference.sample(rx, ry + 1)),
        HalfPattern::HalfBoth => avg4(
            reference.sample(rx, ry),
            reference.sample(rx + 1, ry),
            reference.sample(rx, ry + 1),
            reference.sample(rx + 1, ry + 1),
        ),
    }
}

/// The dimensions of one §7.6.5 prediction block in samples. The
/// §7.6.4 loop is geometry-agnostic, so this is a free
/// `(width, height)` pair (16×16 frame, 16×8 MC, 16×16 field,
/// 8×8 / 8×16 / 16×16 chroma per the 4:2:0 / 4:2:2 / 4:4:4
/// scaling in §7.6.3.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSize {
    /// Block width in samples.
    pub width: usize,
    /// Block height in samples.
    pub height: usize,
}

impl BlockSize {
    /// Construct a [`BlockSize`]; either axis must be non-zero or
    /// the result is `None` (a zero block would be a no-op).
    pub fn new(width: usize, height: usize) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        Some(Self { width, height })
    }
}

/// Form the `width × height` prediction block starting at
/// `(top_left_x, top_left_y)` per §7.6.4. Returns a `Vec<u8>` of
/// length `width * height` in row-major order.
///
/// The motion vector `(horizontal, vertical)` is the
/// fully-reconstructed `vector'[r][s][1:0]` from §7.6.3.1 (i.e.
/// after PMV reconstruction). Internally the vector is split with
/// [`split_vector`] and each sample is filled by [`predict_sample`].
///
/// A block whose reference area (one extra column and row for the
/// half-sample averages) lies inside the plane is formed a row slice
/// at a time, loops the compiler vectorizes into byte averages; one
/// that reaches past an edge goes sample by sample through the
/// clamped reader. Both give the same samples.
pub fn predict_block(
    reference: ReferencePlane<'_>,
    top_left_x: i32,
    top_left_y: i32,
    size: BlockSize,
    horizontal: i32,
    vertical: i32,
) -> Vec<u8> {
    let split = split_vector(horizontal, vertical);
    predict_block_inside(reference, top_left_x, top_left_y, size, split)
        .unwrap_or_else(|| predict_block_by_sample(reference, top_left_x, top_left_y, size, split))
}

/// [`predict_block`] by whole rows when the block's reference area,
/// with the extra column and row half-sample averaging reads, lies
/// inside the plane; `None` otherwise.
fn predict_block_inside(
    reference: ReferencePlane<'_>,
    top_left_x: i32,
    top_left_y: i32,
    size: BlockSize,
    split: SplitVector,
) -> Option<Vec<u8>> {
    let (w, h) = (size.width, size.height);
    let x = usize::try_from(top_left_x + split.horizontal.int_vec).ok()?;
    let y = usize::try_from(top_left_y + split.vertical.int_vec).ok()?;
    if x + w + 1 > reference.width || y + h + 1 > reference.height {
        return None;
    }
    let stride = reference.width;
    let row = |r: usize| &reference.data[(y + r) * stride + x..][..w + 1];
    let mut out = Vec::with_capacity(w * h);
    for r in 0..h {
        let (a, b) = (row(r), row(r + 1));
        match split.pattern() {
            HalfPattern::Integer => out.extend_from_slice(&a[..w]),
            HalfPattern::HalfHorizontal => {
                out.extend(a[..w].iter().zip(&a[1..]).map(|(&p, &q)| avg2(p, q)));
            }
            HalfPattern::HalfVertical => {
                out.extend(a[..w].iter().zip(&b[..w]).map(|(&p, &q)| avg2(p, q)));
            }
            HalfPattern::HalfBoth => out.extend(
                a[..w]
                    .iter()
                    .zip(&a[1..])
                    .zip(b[..w].iter().zip(&b[1..]))
                    .map(|((&p, &q), (&s, &t))| avg4(p, q, s, t)),
            ),
        }
    }
    Some(out)
}

/// [`predict_block`] one clamped sample at a time: the reference form,
/// used at the plane's edges.
fn predict_block_by_sample(
    reference: ReferencePlane<'_>,
    top_left_x: i32,
    top_left_y: i32,
    size: BlockSize,
    split: SplitVector,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(size.width * size.height);
    for row in 0..size.height as i32 {
        for col in 0..size.width as i32 {
            out.push(predict_sample(
                reference,
                top_left_x + col,
                top_left_y + row,
                split,
            ));
        }
    }
    out
}

/// A §7.6.4 reference **field** view over a frame-organised sample
/// plane.
///
/// In field-based / 16×8-MC / dual-prime prediction the §7.6.4
/// `pel_ref[y][x]` array is "samples in the reference **field**", not
/// the whole frame. A reconstructed reference frame stores its two
/// fields interleaved line-by-line in a single [`ReferencePlane`]
/// (frame row `2*k` is top-field line `k`, frame row `2*k + 1` is
/// bottom-field line `k`); a field view exposes one parity's lines as a
/// half-height plane so the unmodified §7.6.4 pel reader sees a
/// contiguous field.
///
/// Concretely, field row `y` maps to frame row `2*y + parity`, where
/// `parity` is `0` for the top field and `1` for the bottom field. The
/// vertical motion-vector component a caller passes to
/// [`predict_field_block`] / [`predict_field_sample`] is therefore in
/// **field-sample** units — exactly the units §7.6.3 reconstructs a
/// field motion vector in (the field grid is the frame grid decimated
/// by two vertically). The horizontal axis is unchanged: a field has
/// the same width as the frame.
///
/// Boundary handling mirrors [`ReferencePlane`]: an out-of-bounds field
/// row clamps to the nearest in-field line (`[0, field_height-1]`) and
/// then maps to a frame row, so a vector reaching past the field edge
/// pads to the field's own top/bottom line — never crossing into the
/// other parity.
#[derive(Debug, Clone, Copy)]
pub struct FieldReference<'a> {
    /// The underlying frame-organised plane (both fields interleaved).
    plane: ReferencePlane<'a>,
    /// `0` for the top field, `1` for the bottom field — the frame-row
    /// offset of this field's line `0`.
    parity: usize,
    /// Number of lines in this field: `ceil((frame_height - parity) /
    /// 2)`. A top field of an `H`-row frame has `ceil(H/2)` lines; a
    /// bottom field has `floor(H/2)`.
    field_height: usize,
}

impl<'a> FieldReference<'a> {
    /// Build a field view of `plane` for the field whose first line is
    /// frame row `parity` (`0` = top, `1` = bottom). Any `parity >= 2`
    /// is rejected with `None`; a `parity` past the plane's height
    /// produces a zero-height field (every read pads to the plane edge).
    pub fn new(plane: ReferencePlane<'a>, parity: usize) -> Option<Self> {
        if parity > 1 {
            return None;
        }
        // ceil((height - parity) / 2) lines belong to this field; if the
        // plane has fewer rows than `parity` the field is empty.
        let field_height = plane.height.saturating_sub(parity).div_ceil(2);
        Some(Self {
            plane,
            parity,
            field_height,
        })
    }

    /// The field's width (= the frame width) in samples.
    pub fn width(self) -> usize {
        self.plane.width
    }

    /// The field's height in lines.
    pub fn height(self) -> usize {
        self.field_height
    }

    /// Read one field sample at field coordinate `(x, y)`, resolving the
    /// pad-to-edge boundary in field space (the vertical clamp stays
    /// inside this field's lines) before mapping `y` to the frame row
    /// `2*y + parity` and delegating to [`ReferencePlane::sample`].
    pub fn sample(self, x: i32, y: i32) -> u8 {
        if self.field_height == 0 {
            // Empty field: clamp the frame row to the plane edge so a
            // degenerate parity still returns a real sample.
            return self.plane.sample(x, self.parity as i32);
        }
        let max_y = (self.field_height - 1) as i32;
        let cy = y.clamp(0, max_y);
        let frame_y = 2 * cy + self.parity as i32;
        // The horizontal axis is shared with the frame; leave the
        // horizontal pad-to-edge to `ReferencePlane::sample`.
        self.plane.sample(x, frame_y)
    }
}

/// Form one §7.6.4 prediction sample at field coordinate `(x, y)` from a
/// reference **field**, given the already-split motion vector. Mirrors
/// [`predict_sample`] but samples through a [`FieldReference`] so the
/// vertical neighbours used for half-pel interpolation are the adjacent
/// **field** lines (frame rows two apart), never the interleaved
/// opposite-parity line.
pub fn predict_field_sample(
    reference: FieldReference<'_>,
    x: i32,
    y: i32,
    split: SplitVector,
) -> u8 {
    let ix = split.horizontal.int_vec;
    let iy = split.vertical.int_vec;
    let rx = x + ix;
    let ry = y + iy;
    match split.pattern() {
        HalfPattern::Integer => reference.sample(rx, ry),
        HalfPattern::HalfHorizontal => avg2(reference.sample(rx, ry), reference.sample(rx + 1, ry)),
        HalfPattern::HalfVertical => avg2(reference.sample(rx, ry), reference.sample(rx, ry + 1)),
        HalfPattern::HalfBoth => avg4(
            reference.sample(rx, ry),
            reference.sample(rx + 1, ry),
            reference.sample(rx, ry + 1),
            reference.sample(rx + 1, ry + 1),
        ),
    }
}

/// Form a `width × height` prediction block at field coordinate
/// `(top_left_x, top_left_y)` from a reference **field** per §7.6.4.
/// Returns a row-major `Vec<u8>` of length `width * height`.
///
/// This is the field-prediction analogue of [`predict_block`]: the
/// `(horizontal, vertical)` motion vector is the fully-reconstructed
/// field vector (its vertical component already in field-sample units),
/// and the block samples are read out of the [`FieldReference`]'s
/// half-height field. The block's row `r` is field line `top_left_y +
/// r`; the caller stitches the resulting field block back into a frame
/// by writing its rows to the matching parity's frame rows (stride 2).
pub fn predict_field_block(
    reference: FieldReference<'_>,
    top_left_x: i32,
    top_left_y: i32,
    size: BlockSize,
    horizontal: i32,
    vertical: i32,
) -> Vec<u8> {
    let split = split_vector(horizontal, vertical);
    let mut out = Vec::with_capacity(size.width * size.height);
    for row in 0..size.height as i32 {
        for col in 0..size.width as i32 {
            out.push(predict_field_sample(
                reference,
                top_left_x + col,
                top_left_y + row,
                split,
            ));
        }
    }
    out
}


