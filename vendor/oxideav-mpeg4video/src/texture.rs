//! §7.4.1.1 intra-DC-coefficient decode — the first stage of the
//! §6.2.7 `block(i)` texture syntax.
//!
//! For an intra-coded macroblock (`derived_mb_type == 3 || == 4`) with
//! `short_video_header == 0` and `use_intra_dc_vlc == 1`, each block's
//! DC coefficient is differentially coded as a `dct_dc_size` VLC plus a
//! `dct_dc_size`-bit `dct_dc_differential` additional code. This module
//! decodes that pair into the *differential* DC value (the value still
//! needs to be added to the §7.4.3.1 spatial predictor — that gathering
//! is later-round work). When `dct_dc_size > 8` a `marker_bit` follows
//! the additional code to prevent start-code emulation, per Table B.15
//! NOTE 2; this module consumes and validates it.
//!
//! AC coefficients (the `while (!last) DCT coefficient` loop of
//! §7.4.1.2), the spatial DC/AC predictor gathering of §7.4.3, the
//! `short_video_header == 1` fixed-8-bit intra DC path, and the
//! inverse quantisation of §7.4.4 are out of scope for this round.
//!
//! ## Spec references
//!
//! All numbers come from ISO/IEC 14496-2:2004 (3rd edition), read by
//! the agent from
//! `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`:
//!
//! * §6.2.7 `block(i)` syntax — the `dct_dc_size_luminance` (i<4) /
//!   `dct_dc_size_chrominance` (i>=4) split, the
//!   `if (dct_dc_size != 0) dct_dc_differential` gate, and the
//!   `if (dct_dc_size > 8) marker_bit` gate.
//! * §6.3.7 macroblock-related semantics — `dct_dc_size_luminance`
//!   (Table B.13), `dct_dc_size_chrominance` (Table B.14), and
//!   `dct_dc_differential` (Table B.15).
//! * §7.4.1.1 — "Differential DC coefficients in blocks in intra
//!   macroblocks are encoded as a variable length code denoting
//!   `dct_dc_size` … and a fixed length code `dct_dc_differential`
//!   (Table B.15). … This is done by appending a fixed length code,
//!   `dct_dc_differential`, of `dct_dc_size` bits."
//! * Table B.13 — VLC for `dct_dc_size_luminance` (sizes 0..=12).
//! * Table B.14 — VLC for `dct_dc_size_chrominance` (sizes 0..=12).
//! * Table B.15 — the differential-DC additional-code mapping. For a
//!   `size`-bit additional code with `half_range = 2^(size-1)`, an
//!   additional code `c >= half_range` decodes to `+c`, while
//!   `c < half_range` decodes to `(c + 1) - 2*half_range` (i.e. the
//!   negative half of the range). `size == 0` decodes to `0` with no
//!   additional code. Table B.15 NOTE 2 inserts a `marker_bit` after
//!   the additional code when `size > 8`.
//!
//! ## §7.4.1.2 AC coefficient (EVENT) decode
//!
//! [`decode_ac_event`] decodes one §7.4.1.2 `DCT coefficient` EVENT — a
//! `(LAST, RUN, LEVEL)` triple — for the `short_video_header == 0`,
//! `reversible_vlc == 0` path, the most common case. The most-frequent
//! EVENTs are a single Tcoef VLC drawn from Table B.16 (intra blocks) or
//! Table B.17 (inter blocks), selected by the [`TcoefTable`] argument; a
//! trailing sign bit `s` (`0` positive, `1` negative) gives the LEVEL
//! sign. Less-frequent EVENTs use the §7.4.1.3 escape coding, whose
//! first three modes (the ones used when `short_video_header == 0` and
//! the reversible tables are not in use) this module decodes:
//!
//! * **Type 1** — `ESC` + `"0"` + a Table B.16/B.17 VLC; LEVEL is
//!   restored as `sign(LEVEL) * (abs(LEVEL) + LMAX(LAST, RUN))` with
//!   `LMAX` from Table B.19 (intra) / Table B.20 (inter).
//! * **Type 2** — `ESC` + `"10"` + a Table B.16/B.17 VLC; RUN is
//!   restored as `RUN + RMAX(LAST, LEVEL) + 1` with `RMAX` from
//!   Table B.21 (intra) / Table B.22 (inter).
//! * **Type 3** — `ESC` + `"11"` + a fixed-length `[1-bit LAST]`
//!   `[6-bit RUN]` `[marker_bit]` `[12-bit LEVEL]` `[marker_bit]`
//!   (Table B.18 a / b). The 12-bit LEVEL is a signed two's-complement
//!   value; `0` and `-2048` are reserved.
//!
//! [`decode_ac_events`] runs the §6.2.7 `while (!last) DCT coefficient`
//! loop, returning every EVENT up to and including the one with
//! `LAST == 1`.
//!
//! ## §7.4.1.3 Type 4 escape (short-video-header path)
//!
//! [`decode_ac_event_short_video_header`] decodes one §7.4.1.2 `DCT
//! coefficient` EVENT for the `short_video_header == 1` path. The common
//! Tcoef VLC + sign bit (Tables B.16 / B.17) is unchanged, but a Type 4
//! escape replaces Types 1..=3:
//!
//! * **Type 4** — `ESC` (`0000 011`) + 1-bit LAST + 6-bit RUN + 8-bit
//!   LEVEL, no marker bits. LEVEL is a signed two's-complement value
//!   per Table B.18 a / c; the codes `0000 0000` (= 0) and
//!   `1000 0000` (= -128) are reserved and rejected as
//!   [`TextureParseError::ReservedEscapeLevel`].
//!
//! [`decode_ac_events_short_video_header`] runs the §6.2.7 `while
//! (!last) DCT coefficient` loop against the Type-4 escape mode.
//!
//! ## Out of scope (this round)
//!
//! * The reversible-VLC EVENT tables (Tables B.23..B.25) and the Type 5
//!   escape used when `reversible_vlc == 1`.
//! * The §7.4.2 inverse scan that places `(RUN, LEVEL)` into the
//!   zigzag-ordered 64-coefficient array.
//! * The §7.4.3.1 / §7.4.3.2 spatial DC/AC prediction (gradient
//!   direction, `dc_scaler`, predictor reset) that turns this
//!   *differential* into the final coefficient.
//! * `short_video_header == 1` (the fixed 8-bit `intra_dc_coefficient`
//!   path of §6.2.7 / §7.4.1.1).
//! * Inverse quantisation (§7.4.4) and the inverse DCT.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::{BitReader, BitReaderError};

/// Which `dct_dc_size` VLC table applies to a block, selected by the
/// `block(i)` index per §6.2.7: luminance for `i < 4`, chrominance for
/// `i >= 4` (the two chroma blocks in 4:2:0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum DcComponent {
    /// Luminance block (`i < 4`) — `dct_dc_size_luminance`, Table B.13.
    Luminance,
    /// Chrominance block (`i >= 4`) — `dct_dc_size_chrominance`,
    /// Table B.14.
    Chrominance,
}

impl DcComponent {
    /// Map a `block(i)` index to its DC component, per §6.2.7: blocks
    /// 0..=3 are luminance, 4 and 5 are chrominance (Cb, Cr) in the
    /// 4:2:0 layout.
    pub fn from_block_index(i: usize) -> Self {
        if i < 4 {
            DcComponent::Luminance
        } else {
            DcComponent::Chrominance
        }
    }
}

/// The decoded intra-DC differential of one block, before the §7.4.3
/// spatial predictor is added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct IntraDcDifferential {
    /// `dct_dc_size` — the decoded size category (0..=12). `0` means the
    /// differential is exactly zero and no additional code follows.
    pub size: u8,
    /// The signed differential DC value derived from `dct_dc_size` +
    /// `dct_dc_differential` via the Table B.15 sign-decode. Add the
    /// §7.4.3.1 spatial predictor to obtain the final DC coefficient.
    pub differential: i32,
}

/// Errors produced by the intra-DC decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TextureParseError {
    /// The supplied bit reader ran out mid-field.
    Truncated,
    /// The leading bits did not match any `dct_dc_size` code in
    /// Table B.13 / Table B.14. The next-13-bits window we tried to
    /// match is reported for diagnostics.
    InvalidDcSize {
        /// The next-13-bits window (right-aligned) we tried to match.
        window: u16,
    },
    /// A `marker_bit` (Table B.15 NOTE 2, inserted when
    /// `dct_dc_size > 8`) was expected to be 1 but was read as 0.
    MarkerBitMissing,
    /// The leading bits matched neither a Table B.16 / B.17 Tcoef code
    /// nor the §7.4.1.3 escape prefix. The next-13-bits window
    /// (right-aligned) we tried to match is reported for diagnostics.
    InvalidTcoef {
        /// The next-13-bits window (right-aligned) we tried to match.
        window: u16,
    },
    /// A Type-3 escape `marker_bit` (one before and one after the 12-bit
    /// LEVEL, per §7.4.1.3) was expected to be 1 but was read as 0.
    EscapeMarkerBitMissing,
    /// A Type-3 escape carried a reserved 12-bit LEVEL value (`0` or
    /// `-2048`, both forbidden by Table B.18 b). Also raised for a
    /// Type-5 (reversible-VLC) escape whose 11-bit LEVEL decoded to the
    /// forbidden value `0` (Table B.25).
    ReservedEscapeLevel,
    /// A Type-5 (reversible-VLC) escape did not terminate with the
    /// closing delimiter `0000` (§7.4.1.3 / Table B.23 ESCAPE row); the
    /// four bits read in its place are reported for diagnostics.
    RvlcEscapeDelimiterMissing {
        /// The four bits read where the closing `0000` delimiter was
        /// expected (right-aligned).
        window: u8,
    },
    /// A backward (reverse-direction) Type-5 escape did not terminate
    /// with the opening `00001` delimiter (read tail-first as `10000`),
    /// per §E.1.4.4.1 / Table B.23 ESCAPE row; the five bits read in its
    /// place are reported (tail-first, right-aligned) for diagnostics.
    RvlcEscapeOpenerMissing {
        /// The five bits read where the `00001` opener was expected
        /// (tail-first order, right-aligned).
        window: u8,
    },
}

impl core::fmt::Display for TextureParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            TextureParseError::Truncated => write!(f, "intra DC field truncated"),
            TextureParseError::InvalidDcSize { window } => {
                write!(
                    f,
                    "invalid dct_dc_size prefix (next-13-bits = 0b{window:013b})"
                )
            }
            TextureParseError::MarkerBitMissing => {
                write!(f, "dct_dc marker_bit was 0 (expected 1)")
            }
            TextureParseError::InvalidTcoef { window } => {
                write!(f, "invalid Tcoef prefix (next-13-bits = 0b{window:013b})")
            }
            TextureParseError::EscapeMarkerBitMissing => {
                write!(f, "Type-3 escape marker_bit was 0 (expected 1)")
            }
            TextureParseError::ReservedEscapeLevel => {
                write!(f, "Type-3 escape LEVEL was a reserved value (0 or -2048)")
            }
            TextureParseError::RvlcEscapeDelimiterMissing { window } => {
                write!(
                    f,
                    "Type-5 escape closing delimiter was 0b{window:04b} (expected 0b0000)"
                )
            }
            TextureParseError::RvlcEscapeOpenerMissing { window } => {
                write!(
                    f,
                    "backward Type-5 escape opener was 0b{window:05b} (expected 0b10000)"
                )
            }
        }
    }
}


impl From<BitReaderError> for TextureParseError {
    fn from(_: BitReaderError) -> Self {
        TextureParseError::Truncated
    }
}

/// Table B.13 — `dct_dc_size_luminance`. Tuple is
/// `(code_bits, code_len, size)`. Prefix-free; sizes 0..=12.
const DC_SIZE_LUMINANCE: &[(u16, u8, u8)] = &[
    (0b011, 3, 0),
    (0b11, 2, 1),
    (0b10, 2, 2),
    (0b010, 3, 3),
    (0b001, 3, 4),
    (0b0001, 4, 5),
    (0b00001, 5, 6),
    (0b000001, 6, 7),
    (0b0000001, 7, 8),
    (0b00000001, 8, 9),
    (0b000000001, 9, 10),
    (0b0000000001, 10, 11),
    (0b00000000001, 11, 12),
];

/// Table B.14 — `dct_dc_size_chrominance`. Tuple is
/// `(code_bits, code_len, size)`. Prefix-free; sizes 0..=12.
const DC_SIZE_CHROMINANCE: &[(u16, u8, u8)] = &[
    (0b11, 2, 0),
    (0b10, 2, 1),
    (0b01, 2, 2),
    (0b001, 3, 3),
    (0b0001, 4, 4),
    (0b00001, 5, 5),
    (0b000001, 6, 6),
    (0b0000001, 7, 7),
    (0b00000001, 8, 8),
    (0b000000001, 9, 9),
    (0b0000000001, 10, 10),
    (0b00000000001, 11, 11),
    (0b000000000001, 12, 12),
];

/// Match a prefix-free `(code_bits, code_len, size)` table against the
/// leading bits of `window`. `window_len` is the number of valid
/// most-significant bits in `window`. Returns `(code_len, size)` on a
/// hit, `None` on no match.
fn match_dc_size(table: &[(u16, u8, u8)], window: u16, window_len: u8) -> Option<(u8, u8)> {
    for &(code, len, size) in table {
        if len <= window_len {
            let shift = window_len - len;
            if (window >> shift) == code {
                return Some((len, size));
            }
        }
    }
    None
}

/// Apply the Table B.15 sign-decode to a `size`-bit `dct_dc_differential`
/// additional code.
///
/// With `half_range = 2^(size-1)`, the high half of the range
/// (`additional >= half_range`) carries the positive differentials and
/// decodes to `+additional`; the low half (`additional < half_range`)
/// carries the negative differentials and decodes to
/// `(additional + 1) - 2*half_range`. `size == 0` yields `0`.
///
/// This is the §7.4.1.1 / Table B.15 mapping; e.g. for `size == 1` the
/// additional code `0` → `-1` and `1` → `+1`; for `size == 2` the
/// codes `00`/`01`/`10`/`11` → `-3`/`-2`/`+2`/`+3`.
fn decode_differential(size: u8, additional: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    let half_range: i64 = 1i64 << (size - 1);
    let additional = additional as i64;
    let value = if additional >= half_range {
        additional
    } else {
        (additional + 1) - (2 * half_range)
    };
    value as i32
}

/// Decode the intra-DC differential of one `block(i)` per §6.2.7 +
/// §7.4.1.1.
///
/// Reads `dct_dc_size_luminance` (Table B.13) or
/// `dct_dc_size_chrominance` (Table B.14) selected by `component`, the
/// `size`-bit `dct_dc_differential` (when `size != 0`), and the trailing
/// `marker_bit` (when `size > 8`). Returns the decoded size plus the
/// signed differential value from the Table B.15 sign-decode.
///
/// The returned `differential` is **not** the final DC coefficient: the
/// caller adds the §7.4.3.1 spatial predictor (`QF[0] = dct_dc_pred +
/// differential`). Predictor gathering is later-round work.
///
/// This path assumes `short_video_header == 0` and
/// `use_intra_dc_vlc == 1` — the §6.2.7 conditions under which the DC
/// coefficient is differentially VLC-coded. The 8-bit fixed
/// `intra_dc_coefficient` of the short-video-header branch is not
/// handled here.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_intra_dc(
    br: &mut BitReader<'_>,
    component: DcComponent,
) -> Result<IntraDcDifferential, TextureParseError> {
    let table = match component {
        DcComponent::Luminance => DC_SIZE_LUMINANCE,
        DcComponent::Chrominance => DC_SIZE_CHROMINANCE,
    };

    // The longest dct_dc_size code is 12 bits (Table B.14, size 12).
    // Peek a 13-bit window (clamped to what's left) so a full code is
    // always visible; matching consumes only the bits the matched code
    // actually used.
    let avail = br.remaining_bits().min(13) as u8;
    if avail == 0 {
        return Err(TextureParseError::Truncated);
    }
    let window = br.next_bits(avail as usize)? as u16;
    let (code_len, size) =
        match_dc_size(table, window, avail).ok_or(TextureParseError::InvalidDcSize { window })?;
    br.skip_bits(code_len as usize)?;

    let differential = if size == 0 {
        0
    } else {
        let additional = br.read_bits(size as usize)?;
        let value = decode_differential(size, additional);
        // Table B.15 NOTE 2: a marker_bit follows the additional code
        // when size > 8, to prevent start-code emulation.
        if size > 8 && !br.read_bool()? {
            return Err(TextureParseError::MarkerBitMissing);
        }
        value
    };

    Ok(IntraDcDifferential { size, differential })
}

// ---------------------------------------------------------------------------
// §7.4.1.2 AC coefficient (EVENT) decode
// ---------------------------------------------------------------------------

/// Which Tcoef VLC table applies to a block per §7.4.1.2: Table B.16 for
/// intra blocks, Table B.17 for inter blocks. The choice also selects the
/// matching LMAX (Table B.19/B.20) and RMAX (Table B.21/B.22) escape
/// tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub enum TcoefTable {
    /// Intra block — Table B.16, LMAX = Table B.19, RMAX = Table B.21.
    Intra,
    /// Inter block — Table B.17, LMAX = Table B.20, RMAX = Table B.22.
    Inter,
}

/// One decoded §7.4.1.2 `DCT coefficient` EVENT: the `(LAST, RUN, LEVEL)`
/// triple. `LEVEL` is the signed non-zero coefficient value (sign already
/// applied); `RUN` is the count of zero coefficients preceding it; `last`
/// marks the final non-zero coefficient of the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub struct AcEvent {
    /// `LAST` flag: `true` if this is the last non-zero coefficient of the
    /// block (no further EVENTs follow), `false` if more follow.
    pub last: bool,
    /// `RUN`: number of zero-valued coefficients preceding this one in the
    /// zigzag scan.
    pub run: u32,
    /// `LEVEL`: the signed non-zero coefficient value.
    pub level: i32,
}

/// The §7.4.1.3 escape prefix `0000 011` (7 bits) shared by Table B.16 and
/// Table B.17. It is followed by a 1- or 2-bit mode selector.
const TCOEF_ESCAPE_CODE: u32 = 0b000_0011;
const TCOEF_ESCAPE_LEN: u8 = 7;

// Table B.16 / Table B.17 entries are `(code_bits, code_len, last, run,
// level)`; `code_bits` is the VLC *without* its trailing sign bit `s`,
// which is read separately. Generated verbatim from the spec tables;
// every code is prefix-free and none collides with TCOEF_ESCAPE_CODE.
include!("tcoef_tables.rs");

// Table B.23 RVLC EVENTs are
// `(code_bits, code_len, intra_last, intra_run, intra_level, inter_last,
//  inter_run, inter_level)`; `code_bits` is the reversible VLC *without*
// its trailing sign bit `s`. The intra / inter triples share one code.
// Generated verbatim from the spec; every code is prefix-free and none
// collides with the escape delimiter `00001` / `0000`.
include!("rvlc_tables.rs");

/// The §7.4.1.3 Type-5 (reversible-VLC) escape opening delimiter `00001`
/// (5 bits), per Table B.23 ESCAPE row. The closing delimiter is `0000`
/// followed by the LEVEL sign bit `s`.
const RVLC_ESCAPE_OPEN: u32 = 0b00001;
const RVLC_ESCAPE_OPEN_LEN: u8 = 5;

/// Encoder-side view of the decode tables: the Table B.16 / B.17
/// Tcoef list for `kind` (each row `(code_bits, code_len, last, run,
/// level)` without the trailing sign bit), used by
/// [`crate::vlc_encode`] to build its reverse lookup.
pub(crate) fn tcoef_table(kind: TcoefTable) -> &'static [(u32, u8, u8, u8, u16)] {
    match kind {
        TcoefTable::Intra => TCOEF_INTRA,
        TcoefTable::Inter => TCOEF_INTER,
    }
}

/// Encoder-side view of the Table B.13 / B.14 `dct_dc_size` VLCs
/// (`(code_bits, code_len, size)` rows), used by
/// [`crate::vlc_encode`].
pub(crate) fn dc_size_table(component: DcComponent) -> &'static [(u16, u8, u8)] {
    match component {
        DcComponent::Luminance => DC_SIZE_LUMINANCE,
        DcComponent::Chrominance => DC_SIZE_CHROMINANCE,
    }
}

/// Encoder-side view of the Table B.23 reversible Tcoef list (rows
/// `(code_bits, code_len, intra_last, intra_run, intra_level,
/// inter_last, inter_run, inter_level)`, sign bit excluded) plus the
/// Type-5 escape opener, used by [`crate::vlc_encode`].
pub(crate) fn rvlc_tcoef_table() -> &'static [RvlcEntry] {
    RVLC_TCOEF
}

/// Encoder-side view of the §7.4.1.3 Type-5 (RVLC) escape opener
/// `00001`.
pub(crate) const RVLC_ESCAPE: (u32, u8) = (RVLC_ESCAPE_OPEN, RVLC_ESCAPE_OPEN_LEN);

/// Encoder-side view of the §7.4.1.3 escape prefix (`0000 011`, 7
/// bits).
pub(crate) const ESCAPE: (u32, u8) = (TCOEF_ESCAPE_CODE, TCOEF_ESCAPE_LEN);

/// Encoder-side LMAX lookup (Table B.19 intra / B.20 inter).
pub(crate) fn lmax(kind: TcoefTable, last: bool, run: u32) -> Option<i32> {
    match kind {
        TcoefTable::Intra => lmax_intra(last, run),
        TcoefTable::Inter => lmax_inter(last, run),
    }
}

/// Encoder-side RMAX lookup (Table B.21 intra / B.22 inter). `level`
/// is the absolute magnitude.
pub(crate) fn rmax(kind: TcoefTable, last: bool, level: i32) -> Option<u32> {
    match kind {
        TcoefTable::Intra => rmax_intra(last, level),
        TcoefTable::Inter => rmax_inter(last, level),
    }
}

/// Match a prefix-free Tcoef table against the leading bits of `window`.
/// Returns `(code_len, last, run, level)` on a hit (before the sign bit),
/// `None` on no match. The linear definition [`match_tcoef_lut`] is
/// checked against.
#[cfg(test)]
fn match_tcoef(
    table: &[(u32, u8, u8, u8, u16)],
    window: u32,
    window_len: u8,
) -> Option<(u8, bool, u32, i32)> {
    for &(code, len, last, run, level) in table {
        if len <= window_len {
            let shift = window_len - len;
            if (window >> shift) == code {
                return Some((len, last != 0, run as u32, level as i32));
            }
        }
    }
    None
}

/// Table B.19 (intra) — LMAX as a function of `(LAST, RUN)`. Returns
/// `None` for the `N/A` cells (a RUN beyond the tabulated range for a
/// given LAST, which a conformant Type-1 escape never produces).
fn lmax_intra(last: bool, run: u32) -> Option<i32> {
    match (last, run) {
        (false, 0) => Some(27),
        (false, 1) => Some(10),
        (false, 2) => Some(5),
        (false, 3) => Some(4),
        (false, 4..=7) => Some(3),
        (false, 8..=9) => Some(2),
        (false, 10..=14) => Some(1),
        (true, 0) => Some(8),
        (true, 1) => Some(3),
        (true, 2..=6) => Some(2),
        (true, 7..=20) => Some(1),
        _ => None,
    }
}

/// Table B.20 (inter) — LMAX as a function of `(LAST, RUN)`.
fn lmax_inter(last: bool, run: u32) -> Option<i32> {
    match (last, run) {
        (false, 0) => Some(12),
        (false, 1) => Some(6),
        (false, 2) => Some(4),
        (false, 3..=6) => Some(3),
        (false, 7..=10) => Some(2),
        (false, 11..=26) => Some(1),
        (true, 0) => Some(3),
        (true, 1) => Some(2),
        (true, 2..=40) => Some(1),
        _ => None,
    }
}

/// Table B.21 (intra) — RMAX as a function of `(LAST, LEVEL)`. `LEVEL`
/// here is the absolute decoded magnitude. Returns `None` for `N/A`.
fn rmax_intra(last: bool, level: i32) -> Option<u32> {
    match (last, level) {
        (false, 1) => Some(14),
        (false, 2) => Some(9),
        (false, 3) => Some(7),
        (false, 4) => Some(3),
        (false, 5) => Some(2),
        (false, 6..=10) => Some(1),
        (false, 11..=27) => Some(0),
        (true, 1) => Some(20),
        (true, 2) => Some(6),
        (true, 3) => Some(1),
        (true, 4..=8) => Some(0),
        _ => None,
    }
}

/// Table B.22 (inter) — RMAX as a function of `(LAST, LEVEL)`.
fn rmax_inter(last: bool, level: i32) -> Option<u32> {
    match (last, level) {
        (false, 1) => Some(26),
        (false, 2) => Some(10),
        (false, 3) => Some(6),
        (false, 4) => Some(2),
        (false, 5..=6) => Some(1),
        (false, 7..=12) => Some(0),
        (true, 1) => Some(40),
        (true, 2) => Some(1),
        (true, 3) => Some(0),
        _ => None,
    }
}

/// Index width of the direct Tcoef lookup — the longest Table B.16 /
/// B.17 code (sign bit excluded).
const TCOEF_LUT_BITS: u8 = 12;

/// Direct lookup over the next [`TCOEF_LUT_BITS`] bits for one Tcoef
/// table: each slot holds the unique (prefix-free) code that leads
/// those bits, packed `len | last << 4 | run << 5 | level << 11`, or
/// zero when no code does. Built once per table from the same rows
/// the linear [`match_tcoef`] scans.
fn tcoef_lut(kind: TcoefTable) -> &'static [u32; 1 << TCOEF_LUT_BITS] {
    use crate::once::OnceLock;
    static INTRA: OnceLock<Box<[u32; 1 << TCOEF_LUT_BITS]>> = OnceLock::new();
    static INTER: OnceLock<Box<[u32; 1 << TCOEF_LUT_BITS]>> = OnceLock::new();
    let (cell, table) = match kind {
        TcoefTable::Intra => (&INTRA, TCOEF_INTRA),
        TcoefTable::Inter => (&INTER, TCOEF_INTER),
    };
    cell.get_or_init(|| {
        let mut lut = Box::new([0u32; 1 << TCOEF_LUT_BITS]);
        for &(code, len, last, run, level) in table {
            debug_assert!((1..=TCOEF_LUT_BITS).contains(&len));
            let free = TCOEF_LUT_BITS - len;
            let packed = u32::from(len)
                | u32::from(last) << 4
                | u32::from(run) << 5
                | u32::from(level) << 11;
            let first = (code << free) as usize;
            for slot in &mut lut[first..first + (1usize << free)] {
                *slot = packed;
            }
        }
        lut
    })
}

/// [`match_tcoef`] through the direct lookup: the code leading the
/// `window_len` (1..=13) bits of `window`, if one fits inside them.
#[inline]
fn match_tcoef_lut(kind: TcoefTable, window: u32, window_len: u8) -> Option<(u8, bool, u32, i32)> {
    let index = if window_len >= TCOEF_LUT_BITS {
        window >> (window_len - TCOEF_LUT_BITS)
    } else {
        // Short tail: zero-extend. A code found this way is the only
        // one that can lead the real bits (prefix-free table); it
        // counts only when it fits inside them.
        window << (TCOEF_LUT_BITS - window_len)
    };
    let packed = tcoef_lut(kind)[index as usize];
    let len = (packed & 15) as u8;
    if packed == 0 || len > window_len {
        return None;
    }
    Some((
        len,
        (packed >> 4) & 1 != 0,
        (packed >> 5) & 63,
        (packed >> 11) as i32,
    ))
}

/// Decode the Table B.16 / B.17 VLC plus its trailing sign bit at the
/// current position, returning `(last, run, signed_level)`. Used for the
/// non-escape common path and for the Type-1 / Type-2 escape sub-VLC
/// (before LMAX / RMAX restoration). Assumes the leading bits are a real
/// Tcoef code, not the escape prefix.
fn decode_tcoef_vlc(
    br: &mut BitReader<'_>,
    table: TcoefTable,
) -> Result<(bool, u32, i32), TextureParseError> {
    let avail = br.remaining_bits().min(13) as u8;
    if avail == 0 {
        return Err(TextureParseError::Truncated);
    }
    let window = br.next_bits(avail as usize)?;
    let (code_len, last, run, level) =
        match_tcoef_lut(table, window, avail).ok_or(TextureParseError::InvalidTcoef {
            window: window as u16,
        })?;
    br.skip_bits(code_len as usize)?;
    let sign_negative = br.read_bool()?;
    let signed = if sign_negative { -level } else { level };
    Ok((last, run, signed))
}

/// Decode one §7.4.1.2 `DCT coefficient` EVENT for the
/// `short_video_header == 0`, `reversible_vlc == 0` path.
///
/// The common case is a single Table B.16 (`TcoefTable::Intra`) /
/// Table B.17 (`TcoefTable::Inter`) VLC plus a sign bit. The §7.4.1.3
/// escape prefix `0000 011` selects one of the first three escape modes:
///
/// * Type 1 (`ESC 0`) — re-decode a Tcoef VLC, then
///   `LEVEL = sign * (abs(LEVEL) + LMAX(LAST, RUN))`.
/// * Type 2 (`ESC 10`) — re-decode a Tcoef VLC, then
///   `RUN = RUN + RMAX(LAST, abs(LEVEL)) + 1`.
/// * Type 3 (`ESC 11`) — fixed-length `LAST(1) RUN(6) marker LEVEL(12)
///   marker`; the 12-bit LEVEL is signed two's-complement (`0` and
///   `-2048` reserved).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_event(
    br: &mut BitReader<'_>,
    table_kind: TcoefTable,
) -> Result<AcEvent, TextureParseError> {
    // Peek the escape prefix without consuming so a real code that merely
    // *shares no* prefix with ESC falls through to the table decode.
    let avail = br.remaining_bits().min(TCOEF_ESCAPE_LEN as usize) as u8;
    if avail == 0 {
        return Err(TextureParseError::Truncated);
    }
    let is_escape =
        avail == TCOEF_ESCAPE_LEN && br.next_bits(TCOEF_ESCAPE_LEN as usize)? == TCOEF_ESCAPE_CODE;

    if !is_escape {
        let (last, run, level) = decode_tcoef_vlc(br, table_kind)?;
        return Ok(AcEvent { last, run, level });
    }

    // Consume the escape prefix, then the mode selector.
    br.skip_bits(TCOEF_ESCAPE_LEN as usize)?;

    if !br.read_bool()? {
        // Type 1: "ESC" + "0" + VLC, LEVEL += LMAX.
        let (last, run, level) = decode_tcoef_vlc(br, table_kind)?;
        let lmax = match table_kind {
            TcoefTable::Intra => lmax_intra(last, run),
            TcoefTable::Inter => lmax_inter(last, run),
        }
        .ok_or(TextureParseError::InvalidTcoef { window: 0 })?;
        let abs = level.abs() + lmax;
        let restored = if level < 0 { -abs } else { abs };
        return Ok(AcEvent {
            last,
            run,
            level: restored,
        });
    }

    if !br.read_bool()? {
        // Type 2: "ESC" + "10" + VLC, RUN += RMAX + 1.
        let (last, run, level) = decode_tcoef_vlc(br, table_kind)?;
        let rmax = match table_kind {
            TcoefTable::Intra => rmax_intra(last, level.abs()),
            TcoefTable::Inter => rmax_inter(last, level.abs()),
        }
        .ok_or(TextureParseError::InvalidTcoef { window: 0 })?;
        return Ok(AcEvent {
            last,
            run: run + rmax + 1,
            level,
        });
    }

    // Type 3: "ESC" + "11" + LAST(1) RUN(6) marker LEVEL(12) marker.
    let last = br.read_bool()?;
    let run = br.read_bits(6)?;
    if !br.read_bool()? {
        return Err(TextureParseError::EscapeMarkerBitMissing);
    }
    let raw_level = br.read_bits(12)?;
    if !br.read_bool()? {
        return Err(TextureParseError::EscapeMarkerBitMissing);
    }
    // 12-bit two's-complement; 0 and -2048 (0b1000_0000_0000) reserved.
    let level = if raw_level >= 0x800 {
        raw_level as i32 - 0x1000
    } else {
        raw_level as i32
    };
    if level == 0 || level == -2048 {
        return Err(TextureParseError::ReservedEscapeLevel);
    }
    Ok(AcEvent { last, run, level })
}

/// Run the §6.2.7 `while (!last) DCT coefficient` loop: decode AC EVENTs
/// until (and including) the one whose `LAST` flag is set, returning them
/// in scan order. An empty stream that never reaches `LAST == 1` returns
/// [`TextureParseError::Truncated`].
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_events(
    br: &mut BitReader<'_>,
    table_kind: TcoefTable,
) -> Result<Vec<AcEvent>, TextureParseError> {
    let mut events = Vec::new();
    loop {
        let ev = decode_ac_event(br, table_kind)?;
        let last = ev.last;
        events.push(ev);
        if last {
            return Ok(events);
        }
    }
}

/// Decode one §7.4.1.2 `DCT coefficient` EVENT for the
/// `short_video_header == 1` path.
///
/// The common Tcoef VLC + sign bit (Table B.16 for intra, Table B.17 for
/// inter) is unchanged from the long-header path. Only the §7.4.1.3 escape
/// changes — Types 1..=3 are not used here; instead Type 4 is the only
/// permitted escape mode. Per §7.4.1.3 paragraph 4:
///
/// > Type 4: The fourth type of escape code is used if and only if
/// > short_video_header is 1. In this case, the 15 bits following ESC
/// > are decoded as fixed length codes represented by 1-bit LAST, 6-bit
/// > RUN and 8-bit LEVEL.
///
/// LEVEL is a signed two's-complement value drawn from Table B.18 c;
/// `0000 0000` (= 0) and `1000 0000` (= -128) are reserved and rejected
/// with [`TextureParseError::ReservedEscapeLevel`].
///
/// Unlike Type 3, there are no marker bits inside the Type 4 escape
/// payload — the short-video-header bitstream uses a different
/// resynchronisation discipline (Annex K) that does not require
/// per-coefficient marker bits.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_event_short_video_header(
    br: &mut BitReader<'_>,
    table_kind: TcoefTable,
) -> Result<AcEvent, TextureParseError> {
    // Peek the 7-bit escape prefix without consuming; a real code that
    // shares no prefix with ESC falls through to the table decode.
    let avail = br.remaining_bits().min(TCOEF_ESCAPE_LEN as usize) as u8;
    if avail == 0 {
        return Err(TextureParseError::Truncated);
    }
    let is_escape =
        avail == TCOEF_ESCAPE_LEN && br.next_bits(TCOEF_ESCAPE_LEN as usize)? == TCOEF_ESCAPE_CODE;

    if !is_escape {
        let (last, run, level) = decode_tcoef_vlc(br, table_kind)?;
        return Ok(AcEvent { last, run, level });
    }

    // Type 4: ESC + LAST(1) + RUN(6) + LEVEL(8); no marker bits.
    br.skip_bits(TCOEF_ESCAPE_LEN as usize)?;
    let last = br.read_bool()?;
    let run = br.read_bits(6)?;
    let raw_level = br.read_bits(8)?;
    // 8-bit two's-complement; 0 and -128 (0b1000_0000) reserved per
    // §7.4.1.3 paragraph 4 + Table B.18 c.
    let level = if raw_level >= 0x80 {
        raw_level as i32 - 0x100
    } else {
        raw_level as i32
    };
    if level == 0 || level == -128 {
        return Err(TextureParseError::ReservedEscapeLevel);
    }
    Ok(AcEvent { last, run, level })
}

/// Run the §6.2.7 `while (!last) DCT coefficient` loop for the
/// `short_video_header == 1` path. See
/// [`decode_ac_event_short_video_header`] for the per-EVENT semantics.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_events_short_video_header(
    br: &mut BitReader<'_>,
    table_kind: TcoefTable,
) -> Result<Vec<AcEvent>, TextureParseError> {
    let mut events = Vec::new();
    loop {
        let ev = decode_ac_event_short_video_header(br, table_kind)?;
        let last = ev.last;
        events.push(ev);
        if last {
            return Ok(events);
        }
    }
}

/// Match the prefix-free reversible Tcoef VLC (Table B.23) against the
/// leading bits of `window`, returning `(code_len, last, run, level)` for
/// the selected table-kind column on a hit (before the sign bit), `None`
/// on no match.
fn match_rvlc_tcoef(
    window: u32,
    window_len: u8,
    table_kind: TcoefTable,
) -> Option<(u8, bool, u32, i32)> {
    for &(code, len, i_last, i_run, i_level, n_last, n_run, n_level) in RVLC_TCOEF {
        if len <= window_len {
            let shift = window_len - len;
            if (window >> shift) == code {
                let (last, run, level) = match table_kind {
                    TcoefTable::Intra => (i_last, i_run, i_level),
                    TcoefTable::Inter => (n_last, n_run, n_level),
                };
                return Some((len, last != 0, run as u32, level as i32));
            }
        }
    }
    None
}

/// Decode one §7.4.1.2 `DCT coefficient` EVENT for the
/// `short_video_header == 0`, `reversible_vlc == 1` path (the
/// reversible-VLC tables of §6.3.3 / §7.4.1.2).
///
/// The common case is a single Table B.23 reversible VLC (its intra or
/// inter column, selected by `table_kind`) plus a trailing sign bit `s`
/// (`0` positive, `1` negative). The combinations not represented in the
/// table use the §7.4.1.3 Type-5 escape — the only escape mode permitted
/// when `reversible_vlc == 1`:
///
/// * **Type 5** — opening delimiter `00001`, then a fixed-length
///   `LAST(1)` `RUN(6)` `marker_bit` `LEVEL(11)` `marker_bit`, then the
///   closing delimiter `0000` and the sign bit `s` (Table B.23 ESCAPE
///   row + the diagram beneath it). The 11-bit LEVEL is the unsigned
///   magnitude per Table B.25 (`0` is forbidden); its sign comes from
///   the closing `s`. The two marker bits prevent `resync_marker`
///   emulation and must both be 1.
///
/// The escape opener `00001` is prefix-disjoint from every Table B.23
/// code (no code begins with `0000`), so an ordinary reversible VLC is
/// distinguished from the escape by inspecting the leading five bits.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_event_rvlc(
    br: &mut BitReader<'_>,
    table_kind: TcoefTable,
) -> Result<AcEvent, TextureParseError> {
    // Peek the 5-bit escape opener without consuming, so an ordinary
    // reversible VLC (none of which begins with `0000`) falls through to
    // the table decode.
    let peek = br.remaining_bits().min(RVLC_ESCAPE_OPEN_LEN as usize) as u8;
    if peek == 0 {
        return Err(TextureParseError::Truncated);
    }
    let is_escape = peek == RVLC_ESCAPE_OPEN_LEN
        && br.next_bits(RVLC_ESCAPE_OPEN_LEN as usize)? == RVLC_ESCAPE_OPEN;

    if !is_escape {
        // Common path: a Table B.23 reversible VLC plus its sign bit.
        let avail = br.remaining_bits().min(16) as u8;
        if avail == 0 {
            return Err(TextureParseError::Truncated);
        }
        let window = br.next_bits(avail as usize)?;
        let (code_len, last, run, level) =
            match_rvlc_tcoef(window, avail, table_kind).ok_or(TextureParseError::InvalidTcoef {
                window: window as u16,
            })?;
        br.skip_bits(code_len as usize)?;
        let sign_negative = br.read_bool()?;
        let signed = if sign_negative { -level } else { level };
        return Ok(AcEvent {
            last,
            run,
            level: signed,
        });
    }

    // Type 5: consume the opener, then the fixed-length payload.
    br.skip_bits(RVLC_ESCAPE_OPEN_LEN as usize)?;
    let last = br.read_bool()?;
    let run = br.read_bits(6)?;
    if !br.read_bool()? {
        return Err(TextureParseError::EscapeMarkerBitMissing);
    }
    let magnitude = br.read_bits(11)?;
    if !br.read_bool()? {
        return Err(TextureParseError::EscapeMarkerBitMissing);
    }
    // Closing delimiter `0000` then sign bit `s`.
    let delimiter = br.read_bits(4)?;
    if delimiter != 0 {
        return Err(TextureParseError::RvlcEscapeDelimiterMissing {
            window: delimiter as u8,
        });
    }
    let sign_negative = br.read_bool()?;
    // LEVEL == 0 is forbidden by Table B.25.
    if magnitude == 0 {
        return Err(TextureParseError::ReservedEscapeLevel);
    }
    let level = if sign_negative {
        -(magnitude as i32)
    } else {
        magnitude as i32
    };
    Ok(AcEvent { last, run, level })
}

/// Run the §6.2.7 `while (!last) DCT coefficient` loop for the
/// `short_video_header == 0`, `reversible_vlc == 1` path. See
/// [`decode_ac_event_rvlc`] for the per-EVENT semantics. An empty stream
/// that never reaches `LAST == 1` returns [`TextureParseError::Truncated`].
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_events_rvlc(
    br: &mut BitReader<'_>,
    table_kind: TcoefTable,
) -> Result<Vec<AcEvent>, TextureParseError> {
    let mut events = Vec::new();
    loop {
        let ev = decode_ac_event_rvlc(br, table_kind)?;
        let last = ev.last;
        events.push(ev);
        if last {
            return Ok(events);
        }
    }
}

/// Reverse the low `len` bits of `code`. A forward Table B.23 codeword,
/// once bit-reversed, is the bit pattern a backward (reverse-direction)
/// decoder reconstructs when it visits those `len` stream bits tail-first
/// and shifts each into the LSB of its accumulator. RVLC codes are
/// designed (§E.1.3) so this bit-reversed pattern uniquely identifies the
/// same EVENT, which is what makes the reverse-direction decode possible.
fn reverse_bits(code: u32, len: u8) -> u32 {
    let mut out = 0u32;
    for i in 0..len {
        out |= ((code >> i) & 1) << (len - 1 - i);
    }
    out
}

/// Match the *bit-reversed* reversible Tcoef VLC against the leading bits
/// of a backward accumulator `window` (whose most-significant valid bit
/// is the bit emitted first, i.e. the last forward bit of the codeword).
/// Returns `(code_len, last, run, level)` for the selected table-kind
/// column on a hit (before the sign bit), `None` on no match.
///
/// The decode direction does not change which `(LAST, RUN, LEVEL)` triple
/// a codeword carries — only the order in which its bits arrive. So this
/// reuses Table B.23 verbatim, comparing each entry's reversed code.
fn match_rvlc_tcoef_reverse(
    window: u32,
    window_len: u8,
    table_kind: TcoefTable,
) -> Option<(u8, bool, u32, i32)> {
    for &(code, len, i_last, i_run, i_level, n_last, n_run, n_level) in RVLC_TCOEF {
        if len <= window_len {
            let shift = window_len - len;
            if (window >> shift) == reverse_bits(code, len) {
                let (last, run, level) = match table_kind {
                    TcoefTable::Intra => (i_last, i_run, i_level),
                    TcoefTable::Inter => (n_last, n_run, n_level),
                };
                return Some((len, last != 0, run as u32, level as i32));
            }
        }
    }
    None
}

/// Decode one §7.4.1.2 `DCT coefficient` EVENT in the **backward**
/// (reverse) direction for the `reversible_vlc == 1` path — the
/// reverse-decode half of the Annex E.1.4.4 two-way RVLC error recovery.
///
/// Reading proceeds from the end of the DCT-coefficient region toward the
/// front (`br` is a [`BackwardBitReader`]). One forward EVENT is laid out,
/// from low to high bit address, as either:
///
/// * **Common** — `code_bits` (a Table B.23 reversible VLC) then the sign
///   bit `s`. Backward, `s` is consumed first, then the codeword bits in
///   reverse; the reversed pattern is matched against
///   [`match_rvlc_tcoef_reverse`].
/// * **Type-5 escape** — forward `00001 LAST RUN m LEVEL m 0000 s`.
///   Backward, the sign bit `s` is consumed first, then the closing
///   delimiter `0000` (which, read tail-first, is the escape marker for
///   the reverse direction per §E.1.4.4.1 — `00001` is *not* used
///   backward), then the fixed-length payload bits in reverse order
///   (`m LEVEL m RUN LAST`), and finally the opening `00001` (whose
///   tail-first form is `10000`).
///
/// An EVENT begins with a 5-bit lookahead: the four bits below the sign
/// bit are the closing `0000` delimiter iff this is an escape. Because no
/// non-escape Table B.23 code, reversed, begins with `0000` (no forward
/// code *ends* with `0000`), the escape is distinguished unambiguously.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_event_rvlc_reverse(
    br: &mut crate::bitreader::BackwardBitReader<'_>,
    table_kind: TcoefTable,
) -> Result<AcEvent, TextureParseError> {
    // Backward, the sign bit `s` is the first bit consumed for every
    // EVENT (it is the last forward bit, common path and escape alike).
    let sign_negative = br.read_bit_reverse()? == 1;

    // Peek the next four bits (tail-first) without committing: an escape
    // EVENT has the closing `0000` delimiter immediately below `s`.
    // Reconstruct them tail-first into `peek`.
    let mut delim = 0u8;
    let mut delim_bits = [0u8; 4];
    let mut have = 0usize;
    for slot in delim_bits.iter_mut() {
        match br.read_bit_reverse() {
            Ok(b) => {
                *slot = b;
                delim = (delim << 1) | b;
                have += 1;
            }
            Err(_) => break,
        }
    }

    if have == 4 && delim == 0 {
        // Escape: the four `0000` bits are consumed; read the payload in
        // reverse order (`m LEVEL m RUN LAST`), then the `00001` opener.
        // First marker (forward second marker, after LEVEL).
        if br.read_bit_reverse()? != 1 {
            return Err(TextureParseError::EscapeMarkerBitMissing);
        }
        // 11-bit LEVEL magnitude. Backward, the bits arrive tail-first,
        // but read_bits_value reassembles the forward-order value.
        let magnitude = br.read_bits_value(11)?;
        // Second marker (forward first marker, before LEVEL).
        if br.read_bit_reverse()? != 1 {
            return Err(TextureParseError::EscapeMarkerBitMissing);
        }
        let run = br.read_bits_value(6)?;
        let last = br.read_bit_reverse()? == 1;
        // Opening `00001` (Table B.23 ESCAPE row); tail-first that is the
        // sequence 1,0,0,0,0.
        let opener = [
            br.read_bit_reverse()?,
            br.read_bit_reverse()?,
            br.read_bit_reverse()?,
            br.read_bit_reverse()?,
            br.read_bit_reverse()?,
        ];
        if opener != [1, 0, 0, 0, 0] {
            return Err(TextureParseError::RvlcEscapeOpenerMissing {
                window: ((opener[0] << 4)
                    | (opener[1] << 3)
                    | (opener[2] << 2)
                    | (opener[3] << 1)
                    | opener[4]),
            });
        }
        if magnitude == 0 {
            return Err(TextureParseError::ReservedEscapeLevel);
        }
        let level = if sign_negative {
            -(magnitude as i32)
        } else {
            magnitude as i32
        };
        return Ok(AcEvent { last, run, level });
    }

    // Common path: the `delim`/`delim_bits` we speculatively read are the
    // first up-to-4 bits of the reversed codeword. Continue accumulating
    // until a reversed Table B.23 code matches (max 15 code bits).
    let mut window: u32 = 0;
    for &b in delim_bits.iter().take(have) {
        window = (window << 1) | u32::from(b);
    }
    let mut window_len = have as u8;
    loop {
        if let Some((_, last, run, level)) =
            match_rvlc_tcoef_reverse(window, window_len, table_kind)
        {
            let signed = if sign_negative { -level } else { level };
            return Ok(AcEvent {
                last,
                run,
                level: signed,
            });
        }
        if window_len >= 15 {
            return Err(TextureParseError::InvalidTcoef {
                window: window as u16,
            });
        }
        let bit = br.read_bit_reverse()?;
        window = (window << 1) | u32::from(bit);
        window_len += 1;
    }
}

/// Run the reverse-direction EVENT loop over the DCT-coefficient region
/// of a video packet for the `reversible_vlc == 1` path — the backward
/// half of Annex E.1.4.4. The region `[start_bit, end_bit)` is decoded
/// from `end_bit` toward `start_bit`; EVENTs are returned in **forward**
/// scan order (the backward decode is reversed before returning).
///
/// The region may span several blocks; in forward order each block ends
/// with its `LAST` EVENT, so backward decoding simply continues across
/// block boundaries until the region is exhausted. The `LAST` flag is
/// preserved on each EVENT so the caller can re-segment the recovered
/// stream into blocks.
///
/// Under Annex E the backward decode is expected to terminate on the
/// first illegal RVLC (the bits past the error are corrupt). When that
/// happens after at least one EVENT was recovered, the recovered tail is
/// returned (the whole point of the two-way decode); if the very first
/// (trailing) EVENT is already illegal, the error is propagated.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn decode_ac_events_rvlc_reverse(
    data: &[u8],
    start_bit: usize,
    end_bit: usize,
    table_kind: TcoefTable,
) -> Result<Vec<AcEvent>, TextureParseError> {
    let mut br = crate::bitreader::BackwardBitReader::new(data, start_bit, end_bit);
    let mut events = Vec::new();
    while br.remaining_bits() > 0 {
        match decode_ac_event_rvlc_reverse(&mut br, table_kind) {
            Ok(ev) => events.push(ev),
            Err(_) if !events.is_empty() => break,
            Err(e) => return Err(e),
        }
    }
    events.reverse();
    Ok(events)
}


