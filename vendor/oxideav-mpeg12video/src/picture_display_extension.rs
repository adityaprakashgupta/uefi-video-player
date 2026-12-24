//! Parser for the MPEG-2 video `picture_display_extension()` element.
//!
//! Implements the bitstream syntax in ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §6.2.3.3 and the field semantics in §6.3.12. The
//! picture-display extension carries up to three `(horizontal,
//! vertical)` frame-centre offset pairs that the display process can
//! use to implement pan-scan; §6.3.12 explicitly observes that the
//! information *"does not affect the decoding process and may be
//! ignored by decoders that conform to this specification"*. The
//! parser still consumes the bits exactly so that the byte cursor
//! advances correctly to the trailing `next_start_code()` (§5.2.3)
//! and so encoders that round-trip a stream can preserve the offsets.
//!
//! ## Wire shape (§6.2.3.3)
//!
//! ```text
//! picture_display_extension() {
//!     extension_start_code_identifier        4
//!     for (i = 0; i < number_of_frame_centre_offsets; i++) {
//!         frame_centre_horizontal_offset    16  (signed)
//!         marker_bit                         1
//!         frame_centre_vertical_offset      16  (signed)
//!         marker_bit                         1
//!     }
//!     next_start_code()
//! }
//! ```
//!
//! The 32-bit `extension_start_code` (value `0x000001B5` per §6.3.4)
//! precedes the syntax above; the parser consumes the four start-code
//! bytes plus the 4-bit identifier (Table 6-2 entry `0111`, see
//! [`PICTURE_DISPLAY_EXTENSION_ID`]) so a caller can hand it a slice
//! starting at the start-code prefix exactly as the other
//! `*_extension()` parsers expect.
//!
//! ## `number_of_frame_centre_offsets` (§6.3.12)
//!
//! `number_of_frame_centre_offsets` is **not** carried in the wire
//! payload; the decoder derives it from the active
//! `sequence_extension()` flag `progressive_sequence` plus the active
//! `picture_coding_extension()` flags `picture_structure`,
//! `repeat_first_field`, and `top_field_first` per the §6.3.12 body
//! pseudocode:
//!
//! ```text
//! if (progressive_sequence == 1) {
//!     if (repeat_first_field == '1') {
//!         if (top_field_first == '1')
//!             number_of_frame_centre_offsets = 3
//!         else
//!             number_of_frame_centre_offsets = 2
//!     } else {
//!         number_of_frame_centre_offsets = 1
//!     }
//! } else {
//!     if (picture_structure == "field") {
//!         number_of_frame_centre_offsets = 1
//!     } else {
//!         if (repeat_first_field == '1')
//!             number_of_frame_centre_offsets = 3
//!         else
//!             number_of_frame_centre_offsets = 2
//!     }
//! }
//! ```
//!
//! That derivation is exposed as
//! [`number_of_frame_centre_offsets`] so a caller can compute the
//! value once from already-parsed picture-layer state and hand it to
//! [`PictureDisplayExtension::parse`].
//!
//! ## Marker bits (§6.2.3.3)
//!
//! Per §5.2.1 a `marker_bit` shall be `'1'`. The parser rejects a `0`
//! as `InvalidBitstream` to keep parity with every other §6.2.x
//! marker-bit site in this crate.
//!
//! ## State carry-over (§6.3.12)
//!
//! §6.3.12 also defines two state-carry rules:
//!
//! * *"In the case that a given picture does not have a
//!   `picture_display_extension()` then the most recently decoded
//!   frame centre offset shall be used."*
//! * *"Following a `sequence_header()` the value zero shall be used
//!   for all frame centre offsets until a `picture_display_extension()`
//!   defines non-zero values."*
//!
//! Both rules are exposed by [`FrameCentreOffsetState`]. The shared
//! current pair (a single `(horizontal, vertical)`) is reset to
//! `(0, 0)` on construction (equivalent to the post-`sequence_header()`
//! reset) and updated by [`FrameCentreOffsetState::apply`] whenever a
//! parsed [`PictureDisplayExtension`] arrives. §6.3.12's NOTE clarifies
//! that even when the extension carries two or three offset pairs, the
//! "missing offsets" between pictures all have the same value, so a
//! single carried pair is the correct model for the *between-picture*
//! state.
//!
//! ## Order constraint
//!
//! §6.3.12 requires that *"a `picture_display_extension()` shall not
//! occur unless a `sequence_display_extension()` followed the previous
//! `sequence_header()`"*. That ordering constraint binds two
//! sequence-layer elements that this parser does not handle itself; it
//! is enforced by [`crate::SequenceDisplayOrderDriver`], whose
//! [`crate::SequenceDisplayOrderDriver::check_picture_display_extension`]
//! answers the §6.3.12 gate from the running
//! `sequence_display_extension()` presence fact. [`FieldUsage`]
//! captures the §6.3.12 application context.
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::picture_header::PictureStructure;
use crate::sequence_extension::EXTENSION_START_CODE;
use crate::{Error, Result};

/// `extension_start_code_identifier` value for
/// `picture_display_extension()` (Table 6-2 entry `0111`).
pub const PICTURE_DISPLAY_EXTENSION_ID: u32 = 0b0111;

/// Maximum number of frame-centre offset pairs §6.3.12 may produce
/// (three pairs, the `progressive_sequence == 1 &&
/// repeat_first_field == 1 && top_field_first == 1` branch and the
/// `progressive_sequence == 0 && picture_structure == frame &&
/// repeat_first_field == 1` branch both reach `3`).
pub const MAX_FRAME_CENTRE_OFFSETS: usize = 3;

/// One `(frame_centre_horizontal_offset, frame_centre_vertical_offset)`
/// pair per the §6.2.3.3 loop body.
///
/// Both components are 16-bit signed (`simsbf`) values measured in
/// units of 1/16th sample per §6.3.12.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameCentreOffset {
    /// `frame_centre_horizontal_offset` — positive ⇒ frame centre is
    /// to the right of the display-rectangle centre.
    pub horizontal: i32,
    /// `frame_centre_vertical_offset` — positive ⇒ frame centre is
    /// below the display-rectangle centre. NOTE 2 of §6.3.12: the
    /// vertical offset is in 1/16ths of a *frame* line even for a
    /// field picture.
    pub vertical: i32,
}

/// Parsed `picture_display_extension()` (§6.2.3.3).
///
/// The `offsets` array holds the `count` decoded pairs in transmission
/// order; entries beyond `count` are zeroed-out placeholders. Storing
/// the fixed-capacity array (rather than a `Vec`) keeps the struct
/// `Copy` and suits the §6.3.12 cap of three.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureDisplayExtension {
    /// Number of valid offset pairs in [`Self::offsets`] (1, 2, or 3).
    pub count: u8,
    /// Decoded `(horizontal, vertical)` pairs in transmission order.
    pub offsets: [FrameCentreOffset; MAX_FRAME_CENTRE_OFFSETS],
}

impl PictureDisplayExtension {
    /// Slice accessor returning only the populated `count` entries.
    pub fn offsets(&self) -> &[FrameCentreOffset] {
        &self.offsets[..self.count as usize]
    }
}

impl Default for PictureDisplayExtension {
    fn default() -> Self {
        Self {
            count: 0,
            offsets: [FrameCentreOffset::default(); MAX_FRAME_CENTRE_OFFSETS],
        }
    }
}

/// The four picture-layer flags §6.3.12 needs to derive
/// `number_of_frame_centre_offsets`.
///
/// All four bits originate elsewhere:
///
/// * `progressive_sequence` is on
///   [`crate::sequence_extension::Mpeg2SequenceExtension`].
/// * `picture_structure`, `repeat_first_field`, and `top_field_first`
///   are on [`crate::picture_header::PictureCodingExtension`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureDisplayContext {
    /// `progressive_sequence` from the active
    /// `sequence_extension()`.
    pub progressive_sequence: bool,
    /// `picture_structure` from the active
    /// `picture_coding_extension()`.
    pub picture_structure: PictureStructure,
    /// `repeat_first_field` from the active
    /// `picture_coding_extension()`.
    pub repeat_first_field: bool,
    /// `top_field_first` from the active
    /// `picture_coding_extension()`.
    pub top_field_first: bool,
}

/// Compute `number_of_frame_centre_offsets` per the §6.3.12
/// pseudocode.
///
/// Returns 1, 2, or 3.
pub fn number_of_frame_centre_offsets(ctx: PictureDisplayContext) -> u8 {
    if ctx.progressive_sequence {
        if ctx.repeat_first_field {
            if ctx.top_field_first { 3 } else { 2 }
        } else {
            1
        }
    } else if matches!(
        ctx.picture_structure,
        PictureStructure::TopField | PictureStructure::BottomField
    ) {
        1
    } else if ctx.repeat_first_field {
        3
    } else {
        2
    }
}

impl PictureDisplayExtension {
    /// Parse a `picture_display_extension()` from a slice starting
    /// with the four start-code bytes `00 00 01 B5`. The trailing
    /// `next_start_code()` (§5.2.3) byte-align is not consumed.
    ///
    /// `ctx` carries the four picture-layer flags §6.3.12 needs to
    /// derive `number_of_frame_centre_offsets`.
    pub fn parse(buf: &[u8], ctx: PictureDisplayContext) -> Result<Self> {
        let mut br = BitReader::new(buf);
        Self::parse_with_reader(&mut br, ctx)
    }

    /// Parse from an existing [`BitReader`] positioned at the start
    /// of `picture_display_extension()` (i.e. its 32-bit
    /// `extension_start_code`).
    pub fn parse_with_reader(br: &mut BitReader<'_>, ctx: PictureDisplayContext) -> Result<Self> {
        // §6.2.3.3 / §6.3.4: extension_start_code = 0x000001B5.
        let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
        if code != EXTENSION_START_CODE {
            return Err(Error::InvalidBitstream(
                "extension_start_code: expected 0x000001B5 (§6.3.4)",
            ));
        }
        // 4-bit extension_start_code_identifier; Picture Display
        // Extension ID is '0111' per Table 6-2.
        let id = br.read_u32(4).map_err(|_| Error::ShortHeader)?;
        if id != PICTURE_DISPLAY_EXTENSION_ID {
            return Err(Error::InvalidBitstream(
                "extension_start_code_identifier: expected '0111' Picture Display Extension ID (Table 6-2)",
            ));
        }

        let count = number_of_frame_centre_offsets(ctx);
        debug_assert!((1..=MAX_FRAME_CENTRE_OFFSETS as u8).contains(&count));

        let mut offsets = [FrameCentreOffset::default(); MAX_FRAME_CENTRE_OFFSETS];
        for slot in offsets.iter_mut().take(count as usize) {
            let horizontal = br.read_i32(16).map_err(|_| Error::ShortHeader)?;
            expect_marker_bit(
                br,
                "marker_bit after frame_centre_horizontal_offset (§6.2.3.3)",
            )?;
            let vertical = br.read_i32(16).map_err(|_| Error::ShortHeader)?;
            expect_marker_bit(
                br,
                "marker_bit after frame_centre_vertical_offset (§6.2.3.3)",
            )?;
            *slot = FrameCentreOffset {
                horizontal,
                vertical,
            };
        }

        // §6.2.3.3 / §6.3.4: the 32-bit start code + 4-bit identifier
        // = 36 bits; each loop iteration is 16 + 1 + 16 + 1 = 34
        // bits. The post-loop bit total is 36 + 34 * count, which for
        // counts 1 / 2 / 3 reaches 70 / 104 / 138 bits — none of
        // which are byte-aligned. The trailing `next_start_code()`
        // (§5.2.3) supplies the zero stuffing that gets the cursor
        // back to a byte boundary; we therefore do NOT assert
        // byte-alignment here.
        let _ = br;
        Ok(Self { count, offsets })
    }
}

fn expect_marker_bit(br: &mut BitReader<'_>, msg: &'static str) -> Result<()> {
    let bit = br.read_u32(1).map_err(|_| Error::ShortHeader)?;
    if bit == 1 {
        Ok(())
    } else {
        Err(Error::InvalidBitstream(msg))
    }
}

/// Application context for [`FrameCentreOffsetState`].
///
/// §6.3.12 implicitly distinguishes the "between pictures" case (where
/// the most recently decoded offset is reused) from the per-picture
/// case (where up to three offsets are surfaced for this picture only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldUsage {
    /// The carried pair is the most recently decoded offset, applied
    /// to every picture that does not present its own
    /// `picture_display_extension()`.
    BetweenPictures,
    /// The pair is the explicit per-picture extension; up to three
    /// offsets in [`PictureDisplayExtension::offsets`] are valid.
    PerPicture,
}

/// Per-sequence frame-centre-offset state for §6.3.12 carry-over.
///
/// §6.3.12 imposes two rules:
///
/// 1. *"Following a `sequence_header()` the value zero shall be used
///    for all frame centre offsets until a
///    `picture_display_extension()` defines non-zero values."*
/// 2. *"In the case that a given picture does not have a
///    `picture_display_extension()` then the most recently decoded
///    frame centre offset shall be used."*
///
/// The §6.3.12 NOTE further clarifies that *"each of the missing
/// frame centre offsets have the same value (even if two or three
/// frame centre offsets would have been contained in the
/// `picture_display_extension()` had been present)"*, so the carried
/// state is a single `FrameCentreOffset`.
///
/// [`Self::reset_to_zero`] performs the §6.3.12 post-`sequence_header()`
/// reset; [`Self::apply`] absorbs a parsed
/// [`PictureDisplayExtension`], adopting its first offset pair as the
/// new "most recently decoded" value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameCentreOffsetState {
    /// Most recently decoded `(horizontal, vertical)` frame-centre
    /// offset. Reset to `(0, 0)` on `sequence_header()` (§6.3.12).
    pub current: FrameCentreOffset,
}

impl FrameCentreOffsetState {
    /// Construct a fresh state at the §6.3.12 post-`sequence_header()`
    /// zero baseline.
    pub const fn zero() -> Self {
        Self {
            current: FrameCentreOffset {
                horizontal: 0,
                vertical: 0,
            },
        }
    }

    /// §6.3.12: *"Following a `sequence_header()` the value zero
    /// shall be used for all frame centre offsets until a
    /// `picture_display_extension()` defines non-zero values."*
    pub fn reset_to_zero(&mut self) {
        *self = Self::zero();
    }

    /// Absorb a parsed [`PictureDisplayExtension`]: the first offset
    /// in transmission order becomes the new
    /// "most recently decoded frame centre offset" §6.3.12 quotes.
    /// Subsequent pictures that omit the extension reuse this single
    /// pair per the §6.3.12 NOTE on missing offsets.
    pub fn apply(&mut self, ext: &PictureDisplayExtension) {
        if ext.count > 0 {
            self.current = ext.offsets[0];
        }
    }
}

/// Picture-level state machine that owns the running §6.3.12
/// [`FrameCentreOffsetState`] across the lifetime of one MPEG-2
/// video sequence and emits the snapshot a display-side caller
/// applies to every picture (whether it carries a
/// `picture_display_extension()` or not).
///
/// §6.3.12 imposes two carry-over rules that a picture-level driver
/// has to thread between the §6.2.2.1 `sequence_header()` and §6.2.3.3
/// `picture_display_extension()` events:
///
/// 1. *"Following a `sequence_header()` the value zero shall be used
///    for all frame centre offsets until a `picture_display_extension()`
///    defines non-zero values."*
/// 2. *"In the case that a given picture does not have a
///    `picture_display_extension()` then the most recently decoded
///    frame centre offset shall be used."*
///
/// The driver collapses both rules into two named lifecycle events
/// that mirror the [`crate::QuantMatrixDriver`] shape so callers
/// reading the spec flow line-for-line never have to spell out the
/// `state.reset_to_zero()` / `state.apply(&ext)` dance themselves:
///
/// ```text
/// // Every time a sequence_header_code (§6.2.2.1) is decoded:
/// driver.on_sequence_header();
///
/// // Every time a picture_display_extension() (§6.2.3.3) is decoded:
/// driver.on_picture_display_extension(ext);
///
/// // When dispatching any picture (whether it carries the extension
/// // or not), the §6.3.12 carry-over pair the display side applies:
/// let centre = driver.state().current;
/// ```
///
/// [`Self::on_sequence_header`] implements rule 1 above by deferring
/// to [`FrameCentreOffsetState::reset_to_zero`].
/// [`Self::on_picture_display_extension`] composes a parsed
/// [`PictureDisplayExtension`] onto the running state through
/// [`FrameCentreOffsetState::apply`], adopting the first
/// (transmission-order) offset pair as the new
/// "most recently decoded frame centre offset" §6.3.12 quotes.
/// Pictures that omit the extension simply skip the second call —
/// the driver's `state().current` carries the previous pair verbatim
/// per rule 2.
///
/// The state surface stays small on purpose: the §6.3.12 zero
/// baseline lives behind a single accessor [`Self::state`] (and a
/// `Copy` of that snapshot is what a display-process caller would
/// consume), and the driver itself is `Copy` so callers can keep a
/// freshly-initialised driver alongside the rest of their
/// per-sequence parser state without ceremony. A freshly-`Default`-ed
/// driver is byte-identical to one that just observed a
/// sequence-header reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameCentreOffsetDriver {
    state: FrameCentreOffsetState,
}

impl FrameCentreOffsetDriver {
    /// Construct a fresh driver at the §6.3.12 post-`sequence_header()`
    /// zero baseline. Equivalent to constructing a driver and
    /// immediately calling [`Self::on_sequence_header`] — both paths
    /// reach the same `FrameCentreOffsetState::zero()` snapshot.
    pub const fn new() -> Self {
        Self {
            state: FrameCentreOffsetState::zero(),
        }
    }

    /// §6.3.12 sequence-header event. *"Following a
    /// `sequence_header()` the value zero shall be used for all frame
    /// centre offsets until a `picture_display_extension()` defines
    /// non-zero values."* The driver invokes
    /// [`FrameCentreOffsetState::reset_to_zero`] verbatim.
    pub fn on_sequence_header(&mut self) {
        self.state.reset_to_zero();
    }

    /// §6.2.3.3 / §6.3.12 picture-display-extension event. Composes
    /// the parsed extension onto the running
    /// [`FrameCentreOffsetState`] through
    /// [`FrameCentreOffsetState::apply`], adopting the first
    /// (transmission-order) `(horizontal, vertical)` pair as the new
    /// "most recently decoded frame centre offset" §6.3.12 quotes.
    /// The §6.3.12 NOTE clarifies that even when two or three offset
    /// pairs are carried, the missing offsets between pictures all
    /// have the same value, so the first-pair adoption is sufficient
    /// to model the between-picture carry-over.
    pub fn on_picture_display_extension(&mut self, ext: PictureDisplayExtension) {
        self.state.apply(&ext);
    }

    /// Read-only snapshot of the running [`FrameCentreOffsetState`].
    /// Returns by value so callers can plumb it into a display-side
    /// pipeline without borrowing the driver. The carried
    /// [`FrameCentreOffsetState::current`] pair is what the §6.3.12
    /// rule 2 *"the most recently decoded frame centre offset shall
    /// be used"* applies to any picture that omits the extension.
    pub const fn state(&self) -> FrameCentreOffsetState {
        self.state
    }
}

impl Default for FrameCentreOffsetDriver {
    fn default() -> Self {
        Self::new()
    }
}


