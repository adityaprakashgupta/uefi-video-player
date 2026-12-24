//! MPEG-1 (ISO/IEC 11172-2:1993) `motion_vector(s)` parsing for the
//! `forward` and `backward` macroblock motion-vector fields per §2.4.2.7
//! (syntax) and §2.4.3.6 (field semantics), driven by Annex B Table B.4
//! (`motion_code` VLC).
//!
//! MPEG-1's motion-vector layer is markedly simpler than MPEG-2's
//! §6.2.5.2: the one-bit `motion_vertical_field_select` flag is absent,
//! the `mv_format` / `dmv` macroblock-mode toggles do not exist (frame
//! pictures and full-frame motion-compensation only — no field-of-frame
//! prediction, no 16×8, no dual-prime), and a "set" of motion vectors
//! is exactly one (horizontal, vertical) pair per direction. The wire
//! shape of `motion_vector(s)` is therefore:
//!
//! ```text
//! motion_horizontal_<dir>_code   1-11 vlclbf  (Table B.4)
//! if (<dir>_f != 1 && motion_horizontal_<dir>_code != 0)
//!     motion_horizontal_<dir>_r  1-7  uimsbf  (<dir>_r_size bits)
//! motion_vertical_<dir>_code     1-11 vlclbf  (Table B.4)
//! if (<dir>_f != 1 && motion_vertical_<dir>_code != 0)
//!     motion_vertical_<dir>_r    1-7  uimsbf  (<dir>_r_size bits)
//! ```
//!
//! where `<dir>` is `forward` or `backward`, the residual width comes
//! from `<dir>_r_size = <dir>_f_code - 1`, and `<dir>_f = 1 << <dir>_r_size` (§2.4.4.2 / §2.4.4.3). MPEG-1's `forward_f_code` /
//! `backward_f_code` are constrained to `1..=7` (§2.4.3.4: "An unsigned
//! integer taking values 1 through 7. The value zero is forbidden.").
//!
//! Table B.4 (single VLC reused for all four `motion_*_code` fields per
//! the column header of B.4) decodes a signed value in `-16..=16` from
//! a 1- to 11-bit codeword. The numerical mapping matches MPEG-2 Annex
//! B Table B-10 row-for-row; the [`match_motion_code`] walker is shared
//! via a `pub(crate)` accessor in [`crate::motion_vector`] so the
//! per-row constants do not get retyped.
//!
//! This module's contract ends at "the bits the §2.4.2.7 syntax says
//! are present have been read into typed fields and the cursor has
//! advanced exactly that far". The §2.4.4.2 reconstruction of
//! `recon_right_for` / `recon_down_for` (and the §2.4.4.3 backward
//! analogues) — which folds in the predictor state and the
//! `full_pel_*_vector` flag — is the next-round concern, mirroring the
//! split between MPEG-2 §6.2.5.2 (parser) and §7.6.3.1
//! (reconstruction).
//!
//! Spec citations refer to ISO/IEC 11172-2:1993 (MPEG-1 Video) §2.4.2.7,
//! §2.4.3.4, §2.4.3.6, §2.4.4.2, §2.4.4.3, Annex B Table B.4.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
// Table B.4 codewords are transcribed (in the test module) with the
// uneven bit-group widths the spec prints (e.g. `0b0000_0011_001` for
// the 11-bit `-16` entry, `0b0000_0011_000` for `+16`). clippy's
// `unusual_byte_groupings` prefers equal 4-bit groups, which would
// obscure the visual mapping back to the printed Annex B table.

use crate::core_shim::bits::BitReader;

use crate::motion_vector::match_motion_code;
use crate::{Error, Result};

/// `s` index — which direction this `motion_vector(s)` element decodes.
/// MPEG-1 §2.4.2.7 lists the forward and backward pairs side by side
/// under the `if (macroblock_motion_forward)` / `if
/// (macroblock_motion_backward)` macroblock-type gates; the same wire
/// shape covers both, parameterised on the matching `<dir>_f_code` and
/// `full_pel_<dir>_vector` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mpeg1MotionDirection {
    /// `forward` — references the past picture (P- and B-pictures).
    Forward,
    /// `backward` — references the future picture (B-pictures only).
    Backward,
}

/// One parsed `motion_vector(s)` element per ISO/IEC 11172-2 §2.4.2.7 —
/// a `(motion_*_code, motion_*_r)` pair per component.
///
/// All four fields here are raw bitstream values. The signed
/// `*_code` ranges over `-16..=16` per Table B.4; the unsigned `*_r`
/// values range over `0..(1 << r_size)` and are only present when the
/// matching residual gate `f != 1 && code != 0` from §2.4.3.6 fires
/// (otherwise [`Option::None`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mpeg1MotionVector {
    /// Which direction (forward or backward) this vector decodes.
    pub direction: Mpeg1MotionDirection,
    /// `motion_horizontal_<dir>_code` decoded against Table B.4
    /// (`-16..=16`).
    pub horizontal_code: i8,
    /// `motion_horizontal_<dir>_r` — `Some(r)` when `<dir>_f != 1 &&
    /// horizontal_code != 0`, else `None`. Width is `<dir>_r_size = <dir>_f_code - 1` bits (range `1..=6` since `f_code ∈ 1..=7`).
    pub horizontal_r: Option<u8>,
    /// `motion_vertical_<dir>_code` decoded against Table B.4
    /// (`-16..=16`).
    pub vertical_code: i8,
    /// `motion_vertical_<dir>_r` — `Some(r)` when `<dir>_f != 1 &&
    /// vertical_code != 0`, else `None`.
    pub vertical_r: Option<u8>,
    /// Bit position right after the consumed bits of this
    /// `motion_vector(s)` call.
    pub bit_position_after: u64,
}

impl Mpeg1MotionVector {
    /// Parse one `motion_vector(s)` element per ISO/IEC 11172-2
    /// §2.4.2.7 for the requested `direction`.
    ///
    /// `f_code` is the matching `forward_f_code` or `backward_f_code`
    /// from the surrounding `picture_header()` (§2.4.2.3 / §2.4.3.4):
    /// an unsigned integer in `1..=7`. Zero is rejected here mirroring
    /// the spec's "zero is forbidden" guard; values above `7` are
    /// rejected as the unused range. (The `r_size = f_code - 1` field
    /// width otherwise would overflow the §2.4.3.6 "1 through 7" bound
    /// on `r_size + 1` and bit-shift past the spec's residual range.)
    ///
    /// The residual presence rule comes from §2.4.3.6:
    /// `motion_horizontal_<dir>_r` (resp. `motion_vertical_<dir>_r`)
    /// appears iff `<dir>_f != 1 && motion_horizontal_<dir>_code != 0`
    /// (resp. `motion_vertical_<dir>_code != 0`). With `<dir>_f = 1 <<
    /// (<dir>_f_code - 1)`, `<dir>_f == 1` iff `<dir>_f_code == 1`,
    /// matching the spec text "If `forward_f_code == 1`, then no
    /// further bits are needed beyond the `motion_*_forward_code`".
    ///
    /// Errors:
    /// * [`Error::InvalidBitstream`] if the `f_code` is out of range
    ///   (`!= 1..=7`) or a `motion_*_code` prefix matches no Table B.4
    ///   row.
    /// * [`Error::ShortHeader`] if the bitstream ends mid-element.
    pub fn parse(
        br: &mut BitReader<'_>,
        direction: Mpeg1MotionDirection,
        f_code: u8,
    ) -> Result<Self> {
        // §2.4.3.4: forward_f_code / backward_f_code take values
        // 1 through 7; zero is forbidden, and values above 7 are
        // outside the spec's range.
        if !(1..=7).contains(&f_code) {
            return Err(Error::InvalidBitstream(
                "mpeg1 motion_vector: f_code outside the §2.4.3.4 1..=7 range",
            ));
        }
        let r_size = u32::from(f_code - 1);
        let horizontal_code = match_motion_code(br)?;
        let horizontal_r = read_residual(br, f_code, r_size, horizontal_code)?;
        let vertical_code = match_motion_code(br)?;
        let vertical_r = read_residual(br, f_code, r_size, vertical_code)?;

        Ok(Self {
            direction,
            horizontal_code,
            horizontal_r,
            vertical_code,
            vertical_r,
            bit_position_after: br.bit_position(),
        })
    }
}

/// Read the `r_size`-bit residual when §2.4.3.6 says it should be
/// present (`f != 1 && code != 0`), or return `None`.
fn read_residual(br: &mut BitReader<'_>, f_code: u8, r_size: u32, code: i8) -> Result<Option<u8>> {
    if f_code == 1 || code == 0 {
        return Ok(None);
    }
    // r_size ∈ 1..=6 since f_code ∈ 2..=7 here, so the read width fits
    // in a `u8`.
    let r = br.read_u32(r_size).map_err(|_| Error::ShortHeader)? as u8;
    Ok(Some(r))
}


