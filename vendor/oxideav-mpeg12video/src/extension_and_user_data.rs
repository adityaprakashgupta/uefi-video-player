//! §6.2.2.2 `extension_and_user_data(i)` dispatcher, §6.2.2.2.1
//! `extension_data(i)`, and §6.2.2.2.2 `user_data()` (ISO/IEC
//! 13818-2 | ITU-T H.262).
//!
//! The §6.2.2 `video_sequence()` syntax invokes
//! `extension_and_user_data(i)` at three points:
//!
//! * `i = 0` — immediately after `sequence_extension()`,
//! * `i = 1` — immediately after `group_of_pictures_header()`,
//! * `i = 2` — immediately after `picture_coding_extension()`.
//!
//! The element is a loop over byte-aligned start codes:
//!
//! ```text
//! extension_and_user_data( i ) {
//!     while ( ( nextbits() == extension_start_code ) ||
//!             ( nextbits() == user_data_start_code ) ) {
//!         if ( ( i != 1 ) && ( nextbits() == extension_start_code ) )
//!             extension_data( i )
//!         if ( nextbits() == user_data_start_code )
//!             user_data()
//!     }
//! }
//! ```
//!
//! `extension_data(i)` then dispatches on the 4-bit
//! `extension_start_code_identifier` (Table 6-2) that follows each
//! `extension_start_code`: at `i == 0` the allowed set is
//! `sequence_display_extension()` / `sequence_scalable_extension()`;
//! at `i == 2` it is `quant_matrix_extension()` /
//! `copyright_extension()` / `picture_display_extension()` /
//! `picture_spatial_scalable_extension()` /
//! `picture_temporal_scalable_extension()`. The §6.2.2.2.1 NOTE
//! pins `i == 1`: *"i never takes the value 1 because
//! extension_data() never follows a group_of_pictures_header()"* —
//! an `extension_start_code` at that point is therefore a bitstream
//! that the pseudocode can never consume, rejected here as
//! [`Error::InvalidBitstream`].
//!
//! Two §6.3.1 semantic rules are enforced on top of the syntax:
//!
//! * *"At each point where extensions are allowed in the bitstream
//!   any number of the extensions from the defined allowable set may
//!   be included. However each type of extension shall not occur
//!   more than once."* — a repeated `extension_start_code_identifier`
//!   within one `extension_and_user_data(i)` is rejected.
//! * *"In the case that a decoder encounters an extension with an
//!   extension identification that is described as 'reserved' in
//!   this specification the decoder shall discard all subsequent
//!   data until the next start code."* — reserved identifiers
//!   (`0000`, `0110`, `1011`..`1111`) are skipped to the next
//!   start code and recorded in
//!   [`ExtensionAndUserData::discarded_reserved_ids`].
//!
//! An identifier that names a *defined* extension outside the
//! location's allowable set (e.g. a Sequence Display Extension ID at
//! `i = 2`) is rejected — §6.3.1 *"The set of allowed extensions is
//! different at each different point in the syntax"*. Every Table 6-2
//! extension this dispatcher can reach now has a parser, including the
//! two picture-layer scalable extensions
//! (`picture_spatial_scalable_extension()` /
//! `picture_temporal_scalable_extension()`).
//!
//! `user_data()` (§6.2.2.2.2 / §6.3.4.1) collects the 8-bit
//! `user_data` bytes that follow a `user_data_start_code`
//! (`0x000001B2`): *"The user data continues until receipt of
//! another start code"*, with the §6.3.4.1 constraint *"In the
//! series of consecutive user_data bytes there shall not be a
//! string of 23 or more consecutive zero bits"* (start-code
//! emulation guard) enforced as a rejection site.
//!
//! Between elements the §5.2.3 `next_start_code()` discipline holds:
//! start codes are byte aligned and may be preceded only by zero
//! stuffing bits / zero stuffing bytes; a non-zero byte that is not
//! part of a `00 00 01` prefix is rejected.
//!
//! The `i = 0` result's [`ExtensionAndUserData::sequence_display_extension`]
//! is exactly the `Option<SequenceDisplayExtension>` the r271
//! [`crate::SequenceDisplayOrderDriver::on_sequence_header_window`]
//! consumes, so a sequence-layer driver can feed the §6.3.5 /
//! §6.3.12 ordering checks straight from this dispatcher.

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::copyright_extension::{COPYRIGHT_EXTENSION_ID, CopyrightExtension};
use crate::picture_display_extension::{
    PICTURE_DISPLAY_EXTENSION_ID, PictureDisplayContext, PictureDisplayExtension,
};
use crate::picture_spatial_scalable_extension::PictureSpatialScalableExtension;
use crate::picture_temporal_scalable_extension::PictureTemporalScalableExtension;
use crate::quant_matrix_extension::{QUANT_MATRIX_EXTENSION_ID, QuantMatrixExtension};
use crate::sequence_display_extension::{SEQUENCE_DISPLAY_EXTENSION_ID, SequenceDisplayExtension};
use crate::sequence_extension::{ChromaFormat, EXTENSION_START_CODE};
use crate::sequence_scalable_extension::{
    SEQUENCE_SCALABLE_EXTENSION_ID, SequenceScalableExtension,
};
use crate::{Error, Result};

/// 32-bit `user_data_start_code`, byte string `00 00 01 B2`
/// (§6.3.4.1 / Table 6-1).
pub const USER_DATA_START_CODE: u32 = 0x0000_01B2;

pub use crate::picture_spatial_scalable_extension::PICTURE_SPATIAL_SCALABLE_EXTENSION_ID;
pub use crate::picture_temporal_scalable_extension::PICTURE_TEMPORAL_SCALABLE_EXTENSION_ID;

/// The `i` argument of `extension_and_user_data(i)` — which of the
/// three §6.2.2 invocation points this dispatch services. The
/// `i = 2` arm carries the two pieces of picture-layer state its
/// allowable extensions need to parse:
/// `quant_matrix_extension()` needs the active `chroma_format`
/// (§6.3.11 `4:2:0 ⇒ load_chroma_* == '0'`), and
/// `picture_display_extension()` needs the §6.3.12
/// [`PictureDisplayContext`] to derive
/// `number_of_frame_centre_offsets`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtensionLocation {
    /// `i = 0` — follows `sequence_extension()`. Allowable
    /// extensions: Sequence Display Extension ID (`0010`),
    /// Sequence Scalable Extension ID (`0101`).
    AfterSequenceExtension,
    /// `i = 1` — follows `group_of_pictures_header()`. Only
    /// `user_data()` may occur (§6.2.2.2.1 NOTE).
    AfterGroupOfPicturesHeader,
    /// `i = 2` — follows `picture_coding_extension()`. Allowable
    /// extensions: Quant Matrix (`0011`), Copyright (`0100`),
    /// Picture Display (`0111`), Picture Spatial Scalable (`1001`),
    /// Picture Temporal Scalable (`1010`).
    AfterPictureCodingExtension {
        /// `chroma_format` from the active `sequence_extension()`
        /// (Table 6-5).
        chroma_format: ChromaFormat,
        /// The §6.3.12 picture-layer flag bundle.
        picture_display: PictureDisplayContext,
    },
}

/// One `user_data()` element (§6.2.2.2.2).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UserData {
    /// The raw `user_data` bytes — *"an 8 bit integer, an arbitrary
    /// number of which may follow one another. User data is defined
    /// by users for their specific applications"* (§6.3.4.1). May be
    /// empty (a `user_data_start_code` immediately followed by
    /// another start code).
    pub bytes: Vec<u8>,
}

/// Everything one `extension_and_user_data(i)` invocation parsed.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExtensionAndUserData {
    /// `sequence_display_extension()` when present (`i = 0` only).
    /// Feed this straight into
    /// [`crate::SequenceDisplayOrderDriver::on_sequence_header_window`].
    pub sequence_display_extension: Option<SequenceDisplayExtension>,
    /// `sequence_scalable_extension()` when present (`i = 0` only).
    pub sequence_scalable_extension: Option<SequenceScalableExtension>,
    /// `quant_matrix_extension()` when present (`i = 2` only).
    pub quant_matrix_extension: Option<QuantMatrixExtension>,
    /// `copyright_extension()` when present (`i = 2` only).
    pub copyright_extension: Option<CopyrightExtension>,
    /// `picture_display_extension()` when present (`i = 2` only).
    pub picture_display_extension: Option<PictureDisplayExtension>,
    /// `picture_spatial_scalable_extension()` when present (`i = 2`
    /// only — legal only in a spatially-scalable sequence).
    pub picture_spatial_scalable_extension: Option<PictureSpatialScalableExtension>,
    /// `picture_temporal_scalable_extension()` when present (`i = 2`
    /// only — legal only in a temporally-scalable sequence).
    pub picture_temporal_scalable_extension: Option<PictureTemporalScalableExtension>,
    /// Every `user_data()` element, in bitstream order. `user_data()`
    /// is not an extension, so the §6.3.1 at-most-once rule does not
    /// bound it.
    pub user_data: Vec<UserData>,
    /// The Table 6-2 *reserved* identifiers whose extensions were
    /// discarded up to the next start code per §6.3.1.
    pub discarded_reserved_ids: Vec<u8>,
    /// Byte offset (into the parsed slice) of the first byte of the
    /// `00 00 01` prefix of the start code that terminated the
    /// `while` loop — i.e. where the caller resumes the §6.2.2
    /// `video_sequence()` walk. Equals the slice length when the
    /// buffer ended in (possibly zero bytes of) zero stuffing.
    pub byte_position_after: usize,
}

/// Locate the next byte-aligned start code at or after `pos`,
/// enforcing the §5.2.3 `next_start_code()` discipline: every byte
/// before the `00 00 01` prefix must be a zero stuffing byte.
///
/// Returns `Ok(Some(prefix_pos))` with `buf[prefix_pos..]` starting
/// `00 00 01`, or `Ok(None)` when the remainder of the buffer is
/// all zero stuffing (no further start code).
fn locate_start_code(buf: &[u8], pos: usize) -> Result<Option<usize>> {
    let mut j = pos;
    while j < buf.len() && buf[j] == 0x00 {
        j += 1;
    }
    if j >= buf.len() {
        // Trailing zero stuffing (possibly empty) and no further
        // start code — the caller's window ends here.
        return Ok(None);
    }
    if buf[j] != 0x01 || j - pos < 2 {
        return Err(Error::InvalidBitstream(
            "next_start_code(): only zero stuffing may precede a start code (§5.2.3)",
        ));
    }
    Ok(Some(j - 2))
}

/// Scan for the next `00 00 01` prefix at or after `pos` with **no**
/// constraint on the intervening bytes. This is the §6.3.1
/// reserved-extension recovery: *"the decoder shall discard all
/// subsequent data until the next start code"* — the discarded
/// payload is arbitrary.
fn scan_start_code(buf: &[u8], pos: usize) -> Option<usize> {
    if buf.len() < 3 {
        return None;
    }
    (pos..buf.len() - 2).find(|&j| buf[j] == 0x00 && buf[j + 1] == 0x00 && buf[j + 2] == 0x01)
}

/// Longest run of consecutive zero **bits** in `bytes` viewed as a
/// contiguous bit string (MSB first), for the §6.3.4.1 constraint
/// *"there shall not be a string of 23 or more consecutive zero
/// bits"*.
fn longest_zero_bit_run(bytes: &[u8]) -> u32 {
    let mut longest = 0u32;
    let mut run = 0u32;
    for &b in bytes {
        for bit in (0..8).rev() {
            if b & (1 << bit) == 0 {
                run += 1;
                longest = longest.max(run);
            } else {
                run = 0;
            }
        }
    }
    longest
}

impl UserData {
    /// Parse one `user_data()` element (§6.2.2.2.2) from a slice
    /// whose first four bytes are the `user_data_start_code`
    /// `00 00 01 B2`. Returns the element plus the byte offset of
    /// the terminating start code's `00 00 01` prefix (*"The user
    /// data continues until receipt of another start code"*,
    /// §6.3.4.1) — the trailing `next_start_code()` is **not**
    /// consumed beyond locating that prefix.
    pub fn parse(buf: &[u8]) -> Result<(Self, usize)> {
        if buf.len() < 4 {
            return Err(Error::ShortHeader);
        }
        let code = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if code != USER_DATA_START_CODE {
            return Err(Error::InvalidBitstream(
                "user_data_start_code: expected 0x000001B2 (§6.3.4.1)",
            ));
        }
        // §6.2.2.2.2: while ( nextbits() != '0000 0000 0000 0000
        // 0000 0001' ) user_data (8 bits). The 24-bit lookahead is
        // exactly the `00 00 01` start-code prefix.
        let mut end = 4usize;
        loop {
            if end + 3 > buf.len() {
                // The element is only terminated by "receipt of
                // another start code" (§6.3.4.1); running out of
                // buffer first is a truncation.
                return Err(Error::ShortHeader);
            }
            if buf[end] == 0x00 && buf[end + 1] == 0x00 && buf[end + 2] == 0x01 {
                break;
            }
            end += 1;
        }
        let bytes = buf[4..end].to_vec();
        // §6.3.4.1: "In the series of consecutive user_data bytes
        // there shall not be a string of 23 or more consecutive
        // zero bits" (start-code emulation guard).
        if longest_zero_bit_run(&bytes) >= 23 {
            return Err(Error::InvalidBitstream(
                "user_data: string of 23 or more consecutive zero bits (§6.3.4.1)",
            ));
        }
        Ok((Self { bytes }, end))
    }
}

impl ExtensionAndUserData {
    /// Parse one `extension_and_user_data(i)` invocation (§6.2.2.2)
    /// from a slice positioned at the byte boundary right after the
    /// preceding syntax element's last data byte (i.e. at the start
    /// of the §5.2.3 zero stuffing, if any). The loop consumes
    /// every `extension_data(i)` / `user_data()` element it finds
    /// and stops — without consuming anything — at the first start
    /// code that is neither `extension_start_code` nor
    /// `user_data_start_code`, reporting that position in
    /// [`Self::byte_position_after`].
    pub fn parse(buf: &[u8], location: ExtensionLocation) -> Result<Self> {
        let mut out = Self::default();
        // §6.3.1: "each type of extension shall not occur more than
        // once" at each point — one presence bit per Table 6-2
        // identifier.
        let mut seen_ids: u16 = 0;
        let mut pos = 0usize;

        loop {
            let Some(sc_pos) = locate_start_code(buf, pos)? else {
                out.byte_position_after = buf.len();
                return Ok(out);
            };
            if sc_pos + 4 > buf.len() {
                // `00 00 01` prefix with the start-code value byte
                // missing.
                return Err(Error::ShortHeader);
            }
            let code = u32::from_be_bytes([
                buf[sc_pos],
                buf[sc_pos + 1],
                buf[sc_pos + 2],
                buf[sc_pos + 3],
            ]);

            if code == USER_DATA_START_CODE {
                let (user_data, end) = UserData::parse(&buf[sc_pos..])?;
                out.user_data.push(user_data);
                pos = sc_pos + end;
                continue;
            }
            if code != EXTENSION_START_CODE {
                // §6.2.2.2 while-condition fails: the element is
                // over. The caller resumes at this start code.
                out.byte_position_after = sc_pos;
                return Ok(out);
            }

            // extension_start_code. §6.2.2.2.1 NOTE: "i never takes
            // the value 1 because extension_data() never follows a
            // group_of_pictures_header()" — the §6.2.2.2 loop body
            // has no arm that could consume it at i = 1.
            if location == ExtensionLocation::AfterGroupOfPicturesHeader {
                return Err(Error::InvalidBitstream(
                    "extension_data() shall not follow a group_of_pictures_header() (§6.2.2.2.1 NOTE)",
                ));
            }
            if sc_pos + 5 > buf.len() {
                return Err(Error::ShortHeader);
            }
            let id = u32::from(buf[sc_pos + 4] >> 4);
            if seen_ids & (1 << id) != 0 {
                return Err(Error::InvalidBitstream(
                    "each type of extension shall not occur more than once (§6.3.1)",
                ));
            }
            seen_ids |= 1 << id;

            // Table 6-2 reserved identifiers: 0000, 0110, 1011..1111.
            // §6.3.1: "the decoder shall discard all subsequent data
            // until the next start code".
            if matches!(id, 0b0000 | 0b0110 | 0b1011..=0b1111) {
                out.discarded_reserved_ids.push(id as u8);
                match scan_start_code(buf, sc_pos + 4) {
                    Some(next) => {
                        pos = next;
                        continue;
                    }
                    None => {
                        out.byte_position_after = buf.len();
                        return Ok(out);
                    }
                }
            }

            // Defined identifier: dispatch per the §6.2.2.2.1
            // location-dependent allowable set.
            let mut br = BitReader::with_position(buf, sc_pos);
            match location {
                ExtensionLocation::AfterSequenceExtension => match id {
                    SEQUENCE_DISPLAY_EXTENSION_ID => {
                        out.sequence_display_extension =
                            Some(SequenceDisplayExtension::parse_with_reader(&mut br)?);
                    }
                    SEQUENCE_SCALABLE_EXTENSION_ID => {
                        out.sequence_scalable_extension =
                            Some(SequenceScalableExtension::parse_with_reader(&mut br)?);
                    }
                    _ => {
                        return Err(Error::InvalidBitstream(
                            "extension not in the allowable set after sequence_extension() (§6.2.2.2.1 / §6.3.1)",
                        ));
                    }
                },
                ExtensionLocation::AfterPictureCodingExtension {
                    chroma_format,
                    picture_display,
                } => match id {
                    QUANT_MATRIX_EXTENSION_ID => {
                        out.quant_matrix_extension = Some(QuantMatrixExtension::parse_with_reader(
                            &mut br,
                            chroma_format,
                        )?);
                    }
                    PICTURE_DISPLAY_EXTENSION_ID => {
                        out.picture_display_extension = Some(
                            PictureDisplayExtension::parse_with_reader(&mut br, picture_display)?,
                        );
                    }
                    COPYRIGHT_EXTENSION_ID => {
                        out.copyright_extension =
                            Some(CopyrightExtension::parse_with_reader(&mut br)?);
                    }
                    PICTURE_SPATIAL_SCALABLE_EXTENSION_ID => {
                        out.picture_spatial_scalable_extension =
                            Some(PictureSpatialScalableExtension::parse_with_reader(&mut br)?);
                    }
                    PICTURE_TEMPORAL_SCALABLE_EXTENSION_ID => {
                        out.picture_temporal_scalable_extension = Some(
                            PictureTemporalScalableExtension::parse_with_reader(&mut br)?,
                        );
                    }
                    _ => {
                        return Err(Error::InvalidBitstream(
                            "extension not in the allowable set after picture_coding_extension() (§6.2.2.2.1 / §6.3.1)",
                        ));
                    }
                },
                ExtensionLocation::AfterGroupOfPicturesHeader => unreachable!("rejected above"),
            }

            // The extension parsers stop after their last syntax
            // field, mid-byte when the bit count is not a multiple
            // of eight. §5.2.3: the remaining bits of that byte are
            // zero stuffing bits ("while ( !bytealigned() )
            // zero_bit '0'").
            let bit_pos = br.bit_position();
            let trailing_bits = (bit_pos % 8) as u32;
            let mut next_pos = (bit_pos / 8) as usize;
            if trailing_bits != 0 {
                let mask = 0xffu8 >> trailing_bits;
                if buf[next_pos] & mask != 0 {
                    return Err(Error::InvalidBitstream(
                        "next_start_code(): non-zero stuffing bits after extension (§5.2.3)",
                    ));
                }
                next_pos += 1;
            }
            pos = next_pos;
        }
    }
}


