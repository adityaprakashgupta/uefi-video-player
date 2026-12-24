//! Parser for the MPEG-2 video `quant_matrix_extension()` element.
//!
//! Implements the bitstream syntax in ISO/IEC 13818-2 (Recommendation
//! ITU-T H.262) §6.2.3.2 and the field semantics in §6.3.11. The
//! `quant_matrix_extension()` is the second of two §6.3.11 download
//! sites at which a sequence may install user-defined weighting
//! matrices (the first being the optional `intra_quantiser_matrix` /
//! `non_intra_quantiser_matrix` trailers of `sequence_header()`
//! itself, §6.2.2.1).
//!
//! Per §6.3.11 a fresh `sequence_header_code` resets every matrix to
//! its default values from §6.3.7 (default intra matrix; default
//! non-intra matrix is all-16). Subsequent `quant_matrix_extension()`
//! occurrences carry up to four independent `load_*` flags, each
//! gating a 64-byte `*_quantiser_matrix` payload that the decoder
//! must inverse-zig-zag (per §7.3.1) into the row-major `W[v][u]`
//! weighting matrix used by §7.4.2.3 inverse quantisation.
//!
//! Four `load_*` slots are defined:
//!
//! 1. `load_intra_quantiser_matrix` — luminance intra matrix
//!    (`w == 0` in Table 7-5).
//! 2. `load_non_intra_quantiser_matrix` — luminance non-intra matrix
//!    (`w == 1`).
//! 3. `load_chroma_intra_quantiser_matrix` — chrominance intra
//!    matrix (`w == 2`, only used at 4:2:2 / 4:4:4).
//! 4. `load_chroma_non_intra_quantiser_matrix` — chrominance
//!    non-intra matrix (`w == 3`, only used at 4:2:2 / 4:4:4).
//!
//! Two `chroma_format`-driven constraints in §6.3.11 are enforced by
//! this parser:
//!
//! * When `chroma_format == 4:2:0`, both
//!   `load_chroma_*_quantiser_matrix` flags shall take the value
//!   `'0'`. A `'1'` is rejected as a bitstream error.
//! * When the luminance matrix is loaded at 4:2:2 / 4:4:4, the new
//!   values "shall be used for both the luminance ... matrix and the
//!   chrominance ... matrix" (the chroma matrix may be subsequently
//!   loaded with a different matrix later in the same extension —
//!   the §6.3.11 ordering puts the chroma-load flags *after* the
//!   luminance-load flags so the spec wording is naturally
//!   compositional). `QuantiserMatrixState::apply_extension`
//!   implements that ordering: luminance assignment first, then
//!   optional chrominance override.
//!
//! Two §6.3.11 byte-value rules are also enforced:
//!
//! * Every byte of every loaded matrix must be non-zero (`'value
//!   zero is forbidden'`).
//! * The first byte of an intra matrix (either luminance or
//!   chrominance) must be `8` (`'The first value shall always be
//!   8'`). The §6.3.11 wording attaches this constraint to the
//!   intra slots specifically, so this parser does not impose a
//!   first-byte requirement on the non-intra payloads.
//!
//! The encoded `*_quantiser_matrix[64]` payload sits on the bit
//! stream as 64 contiguous 8-bit unsigned values in default
//! zigzag order (§7.3.1). Because the four pre-payload flags
//! land on the same byte (`4 + 1 + 1 + 1 + 1 = 8` bits when none
//! are loaded; loaded payloads are byte-sized at `8 * 64 = 512`
//! bits each), the parser exits naturally byte-aligned and the
//! caller can drive `next_start_code()` (§5.2.3) without further
//! alignment work.
//!
//! Spec citations refer to the 1995 base text of ISO/IEC 13818-2
//! (Recommendation ITU-T H.262 (1995 E)).

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::core_shim::bits::BitReader;

use crate::mpeg2_dequantize::{DEFAULT_INTRA_WEIGHT, DEFAULT_NON_INTRA_WEIGHT};
use crate::mpeg2_inverse_scan::inverse_scan_table;
use crate::sequence_extension::{ChromaFormat, EXTENSION_START_CODE};
use crate::{Error, Result};

/// `extension_start_code_identifier` value for
/// `quant_matrix_extension()` (Table 6-2 entry `0011`).
pub const QUANT_MATRIX_EXTENSION_ID: u32 = 0b0011;

/// One §7.3.1 default-zigzag-ordered 64-byte payload, as it sits on
/// the wire.
///
/// Values are 8-bit unsigned per §6.3.11; an intra payload's first
/// byte (`zz[0]`, which the §7.3.1 inverse zigzag places at
/// `[v=0][u=0]`) must be `8`, and every byte must be non-zero.
/// [`QuantiserMatrixPayload::to_matrix`] applies the §7.3.1 inverse
/// scan and emits the row-major `W[v][u]` weighting matrix consumed
/// by §7.4.2.3 inverse quantisation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantiserMatrixPayload {
    /// 64-byte payload in §7.3.1 default-zigzag order. `bytes[i]`
    /// belongs at `[v][u]` where `(v, u) = scan_table(false)[i]`
    /// (i.e. the default scan table from
    /// [`crate::mpeg2_inverse_scan`]).
    pub bytes: [u8; 64],
}

impl QuantiserMatrixPayload {
    /// Materialise the row-major `W[v][u]` matrix by applying the
    /// §7.3.1 default inverse zigzag scan to [`Self::bytes`].
    ///
    /// The scan used is unconditionally the zigzag scan
    /// (`alternate_scan == 0` in §7.3.1 Figure 7-3); §6.3.11
    /// explicitly says "encoded in the default zigzag scanning
    /// order as described in 7.3.1, replace the previous values".
    pub fn to_matrix(self) -> [[u8; 8]; 8] {
        let inv = inverse_scan_table(false);
        let mut matrix = [[0u8; 8]; 8];
        for (i, &byte) in self.bytes.iter().enumerate() {
            let (v, u) = inv[i];
            matrix[v as usize][u as usize] = byte;
        }
        matrix
    }
}

/// Parsed `quant_matrix_extension()` (§6.2.3.2).
///
/// The four optional payloads mirror the §6.3.11 syntax slot-for-
/// slot. A `None` indicates the matching `load_*_quantiser_matrix`
/// flag was `'0'` — i.e. "there is no change in the values that
/// shall be used" (§6.3.11). [`Self::apply`] composes the four
/// optionals over a current [`QuantiserMatrixState`] under the
/// chroma_format-dependent rules of §6.3.11.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantMatrixExtension {
    /// `intra_quantiser_matrix[64]` when
    /// `load_intra_quantiser_matrix == 1`, else `None`.
    pub intra: Option<QuantiserMatrixPayload>,
    /// `non_intra_quantiser_matrix[64]` when
    /// `load_non_intra_quantiser_matrix == 1`, else `None`.
    pub non_intra: Option<QuantiserMatrixPayload>,
    /// `chroma_intra_quantiser_matrix[64]` when
    /// `load_chroma_intra_quantiser_matrix == 1`, else `None`. Per
    /// §6.3.11 this slot shall not be loaded when
    /// `chroma_format == 4:2:0`; [`Self::parse`] enforces that
    /// constraint.
    pub chroma_intra: Option<QuantiserMatrixPayload>,
    /// `chroma_non_intra_quantiser_matrix[64]` when
    /// `load_chroma_non_intra_quantiser_matrix == 1`, else
    /// `None`. Same `chroma_format == 4:2:0` constraint as
    /// `chroma_intra`.
    pub chroma_non_intra: Option<QuantiserMatrixPayload>,
}

impl QuantMatrixExtension {
    /// Parse `quant_matrix_extension()` from a slice that starts
    /// with the four start-code bytes `00 00 01 B5` (§6.3.4). The
    /// trailing `next_start_code()` (§5.2.3) byte-align + zero
    /// stuffing is not consumed.
    ///
    /// `chroma_format` carries the §6.3.5 value parsed earlier from
    /// the active `sequence_extension()` and is needed to apply the
    /// §6.3.11 `4:2:0 ⇒ load_chroma_* == '0'` rejection rule.
    pub fn parse(buf: &[u8], chroma_format: ChromaFormat) -> Result<Self> {
        let mut br = BitReader::new(buf);
        Self::parse_with_reader(&mut br, chroma_format)
    }

    /// Parse from an existing [`BitReader`] positioned at the
    /// start of `quant_matrix_extension()` (i.e. its 32-bit
    /// `extension_start_code`).
    pub fn parse_with_reader(br: &mut BitReader<'_>, chroma_format: ChromaFormat) -> Result<Self> {
        // §6.2.3.2: extension_start_code, value 0x000001B5
        // (§6.3.4 names the constant).
        let code = br.read_u32(32).map_err(|_| Error::ShortHeader)?;
        if code != EXTENSION_START_CODE {
            return Err(Error::InvalidBitstream(
                "extension_start_code: expected 0x000001B5 (§6.3.4)",
            ));
        }

        // 4-bit extension_start_code_identifier; Quant Matrix
        // Extension ID is `0011` per Table 6-2.
        let id = br.read_u32(4).map_err(|_| Error::ShortHeader)?;
        if id != QUANT_MATRIX_EXTENSION_ID {
            return Err(Error::InvalidBitstream(
                "extension_start_code_identifier: expected '0011' Quant Matrix Extension ID (Table 6-2)",
            ));
        }

        let intra = read_matrix_payload_if(br, MatrixKind::Intra)?;
        let non_intra = read_matrix_payload_if(br, MatrixKind::NonIntra)?;

        // §6.3.11: if chroma_format == 4:2:0, both
        // load_chroma_*_quantiser_matrix flags shall take the
        // value '0'.
        let chroma_intra = read_chroma_matrix_payload(br, MatrixKind::Intra, chroma_format)?;
        let chroma_non_intra = read_chroma_matrix_payload(br, MatrixKind::NonIntra, chroma_format)?;

        // §6.3.11 + §6.2.3.2: the four pre-payload flags total 4
        // bits, every loaded payload is 64 * 8 = 512 bits, so we
        // exit byte-aligned regardless of which flags fired.
        debug_assert!(br.is_byte_aligned());

        Ok(Self {
            intra,
            non_intra,
            chroma_intra,
            chroma_non_intra,
        })
    }

    /// Apply this parsed extension to a [`QuantiserMatrixState`]
    /// per §6.3.11.
    ///
    /// Sequencing:
    ///
    /// 1. If `intra` is `Some`, it replaces the luminance intra
    ///    matrix. At 4:2:2 / 4:4:4 the new value also overwrites
    ///    the chrominance intra matrix per §6.3.11.
    /// 2. If `non_intra` is `Some`, same pattern: luminance
    ///    non-intra always, plus chrominance non-intra at 4:2:2 /
    ///    4:4:4.
    /// 3. If `chroma_intra` is `Some`, it overrides the
    ///    chrominance intra matrix only (parsing already rejected
    ///    this slot at 4:2:0).
    /// 4. If `chroma_non_intra` is `Some`, same — chrominance
    ///    non-intra only.
    ///
    /// The order (1, 2, 3, 4) mirrors the §6.3.11 syntax order, so
    /// a stream that loads both `intra_quantiser_matrix` *and*
    /// `chroma_intra_quantiser_matrix` in the same extension ends
    /// with the chroma-specific value installed on the chroma slot,
    /// matching the spec's "may subsequently be loaded with a
    /// different matrix" note.
    pub fn apply(self, state: &mut QuantiserMatrixState, chroma_format: ChromaFormat) {
        let chroma_follows_luma = !matches!(chroma_format, ChromaFormat::Yuv420);

        if let Some(payload) = self.intra {
            let m = payload.to_matrix();
            state.intra_luma = m;
            if chroma_follows_luma {
                state.intra_chroma = m;
            }
        }
        if let Some(payload) = self.non_intra {
            let m = payload.to_matrix();
            state.non_intra_luma = m;
            if chroma_follows_luma {
                state.non_intra_chroma = m;
            }
        }
        if let Some(payload) = self.chroma_intra {
            state.intra_chroma = payload.to_matrix();
        }
        if let Some(payload) = self.chroma_non_intra {
            state.non_intra_chroma = payload.to_matrix();
        }
    }
}

impl QuantMatrixExtension {
    /// Writer-side §6.3.11 validation for an extension the **encoder**
    /// is about to emit (the parse path enforces the same rules while
    /// reading):
    ///
    /// * every loaded matrix byte is non-zero;
    /// * an intra-kind payload's first (zigzag) byte is `8`;
    /// * the chroma slots are not loaded when `chroma_format == 4:2:0`.
    pub fn validate_for_emission(&self, chroma_format: ChromaFormat) -> Result<()> {
        let check = |payload: &Option<QuantiserMatrixPayload>, kind: MatrixKind| -> Result<()> {
            let Some(p) = payload else { return Ok(()) };
            if p.bytes.contains(&0) {
                return Err(Error::InvalidBitstream(
                    "quantiser matrix payload: every value shall be non-zero (§6.3.11)",
                ));
            }
            if kind == MatrixKind::Intra && p.bytes[0] != 8 {
                return Err(Error::InvalidBitstream(
                    "intra quantiser matrix payload: the first (zigzag) value shall be 8 (§6.3.11)",
                ));
            }
            Ok(())
        };
        check(&self.intra, MatrixKind::Intra)?;
        check(&self.non_intra, MatrixKind::NonIntra)?;
        if matches!(chroma_format, ChromaFormat::Yuv420)
            && (self.chroma_intra.is_some() || self.chroma_non_intra.is_some())
        {
            return Err(Error::InvalidBitstream(
                "load_chroma_*_quantiser_matrix: shall be '0' when chroma_format == 4:2:0 (§6.3.11)",
            ));
        }
        check(&self.chroma_intra, MatrixKind::Intra)?;
        check(&self.chroma_non_intra, MatrixKind::NonIntra)?;
        Ok(())
    }

    /// The [`QuantiserMatrixState`] a decoder holds right after a fresh
    /// `sequence_header_code` (§6.3.7 defaults) followed by these
    /// downloads — the matrices the encoder must therefore quantise
    /// against.
    pub fn resolved_state(&self, chroma_format: ChromaFormat) -> QuantiserMatrixState {
        let mut state = QuantiserMatrixState::defaults();
        self.apply(&mut state, chroma_format);
        state
    }

    /// Whether either chroma-specific slot is loaded (these can only
    /// travel in a `quant_matrix_extension()`, never in the sequence
    /// header — §6.2.2.1 carries just the two luma-and-chroma slots).
    pub fn has_chroma_downloads(&self) -> bool {
        self.chroma_intra.is_some() || self.chroma_non_intra.is_some()
    }
}

/// Write a §6.2.3.2 `quant_matrix_extension()`: extension start code,
/// the Table 6-2 `0011` identifier, then the four
/// `load_*_quantiser_matrix` flag / payload pairs in §6.3.11 syntax
/// order (payloads are the 64 zigzag-ordered bytes as staged in each
/// [`QuantiserMatrixPayload`]). Ends byte-aligned (the four flags plus
/// the 512-bit payloads always sum to a whole number of bytes, as the
/// parse side asserts).
///
/// Callers validate with
/// [`QuantMatrixExtension::validate_for_emission`] first.
pub fn write_quant_matrix_extension(
    bw: &mut crate::core_shim::bits::BitWriter,
    ext: &QuantMatrixExtension,
) {
    bw.write_u32(EXTENSION_START_CODE, 32);
    bw.write_u32(QUANT_MATRIX_EXTENSION_ID, 4);
    let mut slot = |payload: &Option<QuantiserMatrixPayload>| match payload {
        Some(p) => {
            bw.write_bit(true);
            for &b in &p.bytes {
                bw.write_u32(u32::from(b), 8);
            }
        }
        None => bw.write_bit(false),
    };
    slot(&ext.intra);
    slot(&ext.non_intra);
    slot(&ext.chroma_intra);
    slot(&ext.chroma_non_intra);
    bw.align_to_byte();
}

/// Internal selector for the two byte-value rules of §6.3.11.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixKind {
    /// An intra-coded matrix (luminance or chrominance): first
    /// byte must equal `8`, every byte must be non-zero.
    Intra,
    /// A non-intra matrix: every byte must be non-zero, no
    /// first-byte constraint.
    NonIntra,
}

fn read_matrix_payload_if(
    br: &mut BitReader<'_>,
    kind: MatrixKind,
) -> Result<Option<QuantiserMatrixPayload>> {
    let load = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
    if !load {
        return Ok(None);
    }
    Ok(Some(read_matrix_payload(br, kind)?))
}

fn read_chroma_matrix_payload(
    br: &mut BitReader<'_>,
    kind: MatrixKind,
    chroma_format: ChromaFormat,
) -> Result<Option<QuantiserMatrixPayload>> {
    let load = br.read_u32(1).map_err(|_| Error::ShortHeader)? == 1;
    if !load {
        return Ok(None);
    }
    // §6.3.11: "If chroma_format is "4:2:0" this flag shall take
    // the value '0'." A '1' is a bitstream error and is rejected
    // before reading the payload (the payload would not be
    // present in a conformant stream).
    if matches!(chroma_format, ChromaFormat::Yuv420) {
        let msg = match kind {
            MatrixKind::Intra => {
                "load_chroma_intra_quantiser_matrix: shall be '0' when chroma_format == 4:2:0 (§6.3.11)"
            }
            MatrixKind::NonIntra => {
                "load_chroma_non_intra_quantiser_matrix: shall be '0' when chroma_format == 4:2:0 (§6.3.11)"
            }
        };
        return Err(Error::InvalidBitstream(msg));
    }
    Ok(Some(read_matrix_payload(br, kind)?))
}

fn read_matrix_payload(br: &mut BitReader<'_>, kind: MatrixKind) -> Result<QuantiserMatrixPayload> {
    let mut bytes = [0u8; 64];
    for slot in bytes.iter_mut() {
        *slot = br.read_u32(8).map_err(|_| Error::ShortHeader)? as u8;
    }
    // §6.3.11: "For all of the 8-bit unsigned integers, the value
    // zero is forbidden." Applies to every slot in both intra and
    // non-intra payloads.
    if bytes.contains(&0) {
        return Err(Error::InvalidBitstream(
            "quantiser_matrix[64]: value zero is forbidden (§6.3.11)",
        ));
    }
    // §6.3.11: "The first value shall always be 8." Applies to
    // intra_quantiser_matrix and chroma_intra_quantiser_matrix
    // only — the spec attaches this constraint specifically to
    // the intra-matrix paragraphs.
    if matches!(kind, MatrixKind::Intra) && bytes[0] != 8 {
        return Err(Error::InvalidBitstream(
            "intra_quantiser_matrix[0]: shall always be 8 (§6.3.11)",
        ));
    }
    Ok(QuantiserMatrixPayload { bytes })
}

/// The four §7.4.2.1 / Table 7-5 weighting matrices a decoder must
/// carry across a sequence.
///
/// §6.3.11: "Each quantisation matrix has a default set of values.
/// When a sequence_header_code is decoded all matrices shall be
/// reset to their default values." [`Self::reset_to_defaults`]
/// performs that reset; [`QuantMatrixExtension::apply`] applies the
/// per-extension overrides.
///
/// The fields map to the Table 7-5 `w` index:
///
/// * `intra_luma` → `w == 0`
/// * `non_intra_luma` → `w == 1`
/// * `intra_chroma` → `w == 2` (4:2:2 / 4:4:4 only; `w == 0`
///   shares the luma matrix at 4:2:0 per Table 7-5).
/// * `non_intra_chroma` → `w == 3` (same chroma-format gate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantiserMatrixState {
    /// `w == 0` — luminance intra matrix.
    pub intra_luma: [[u8; 8]; 8],
    /// `w == 1` — luminance non-intra matrix.
    pub non_intra_luma: [[u8; 8]; 8],
    /// `w == 2` — chrominance intra matrix.
    pub intra_chroma: [[u8; 8]; 8],
    /// `w == 3` — chrominance non-intra matrix.
    pub non_intra_chroma: [[u8; 8]; 8],
}

impl QuantiserMatrixState {
    /// Construct a fresh state with every matrix at its §6.3.7
    /// default. Equivalent to the post-`sequence_header_code`
    /// reset described in §6.3.11.
    pub const fn defaults() -> Self {
        Self {
            intra_luma: DEFAULT_INTRA_WEIGHT,
            non_intra_luma: DEFAULT_NON_INTRA_WEIGHT,
            intra_chroma: DEFAULT_INTRA_WEIGHT,
            non_intra_chroma: DEFAULT_NON_INTRA_WEIGHT,
        }
    }

    /// Reset every matrix back to its §6.3.7 default. Called from
    /// the sequence-layer driver whenever a fresh
    /// `sequence_header_code` is decoded (§6.3.11).
    pub fn reset_to_defaults(&mut self) {
        *self = Self::defaults();
    }
}

impl Default for QuantiserMatrixState {
    fn default() -> Self {
        Self::defaults()
    }
}

/// Picture-level state machine that owns the running §6.3.11
/// [`QuantiserMatrixState`] across the lifetime of one MPEG-2 video
/// sequence and emits the snapshot the slice walker consumes per
/// dispatch.
///
/// The driver collapses the two §6.3.11 lifecycle events the slice
/// walker requires into named methods so callers reading the spec
/// flow line-for-line never have to spell out the
/// `state.reset_to_defaults()` / `extension.apply(&mut state, ...)`
/// dance themselves:
///
/// ```text
/// // Every time a sequence_header_code (§6.2.2.1) is decoded:
/// driver.on_sequence_header();
///
/// // Every time a quant_matrix_extension() (§6.2.3.2) is decoded:
/// driver.on_quant_matrix_extension(ext, chroma_format);
///
/// // When dispatching a slice (§6.2.4):
/// let ctx = SliceWalkContext::first_slice_with_block_decoding(...)
///     .with_quantiser_matrices(driver.state());
/// ```
///
/// [`Self::on_sequence_header`] implements *"When a
/// sequence_header_code is decoded all matrices shall be reset to
/// their default values"* (§6.3.11) by deferring to
/// [`QuantiserMatrixState::reset_to_defaults`].
/// [`Self::on_quant_matrix_extension`] composes a parsed
/// [`QuantMatrixExtension`] onto the running state through
/// [`QuantMatrixExtension::apply`], which honours the §6.3.11
/// four-flag sequencing (luminance assignment first, then optional
/// chrominance override, with the 4:2:2 / 4:4:4 chroma-follows-luma
/// rule baked in).
///
/// The state surface stays small on purpose: the §6.3.7 default
/// matrices live behind a single accessor [`Self::state`] (and a
/// `Copy` of that snapshot is what
/// [`crate::slice_macroblock_walk::SliceWalkContext::with_quantiser_matrices`]
/// takes), and the driver itself is `Copy` so callers can keep a
/// freshly-initialised driver alongside the rest of their
/// per-sequence parser state without ceremony. A freshly-`Default`-ed
/// driver is byte-identical to one that just observed a
/// sequence-header reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantMatrixDriver {
    state: QuantiserMatrixState,
}

impl QuantMatrixDriver {
    /// Construct a fresh driver with every matrix at its §6.3.7
    /// default. Equivalent to constructing a driver and immediately
    /// calling [`Self::on_sequence_header`] — both paths reach the
    /// same `QuantiserMatrixState::defaults()` snapshot.
    pub const fn new() -> Self {
        Self {
            state: QuantiserMatrixState::defaults(),
        }
    }

    /// §6.3.11 sequence-header event. *"When a sequence_header_code
    /// is decoded all matrices shall be reset to their default
    /// values."* The driver invokes
    /// [`QuantiserMatrixState::reset_to_defaults`] verbatim.
    ///
    /// Note this is the §6.3.11 mandatory reset behaviour and does
    /// **not** absorb the optional `intra_quantiser_matrix` /
    /// `non_intra_quantiser_matrix` trailer that the
    /// `sequence_header()` itself may carry per §6.2.2.1. Those
    /// optional sequence-header loads are a distinct §6.3.11 download
    /// site and are not modelled here — callers that need them can
    /// either dispatch a synthetic [`QuantMatrixExtension`] via
    /// [`Self::on_quant_matrix_extension`] (using the
    /// [`QuantiserMatrixPayload`] reconstructed from the
    /// zigzag-ordered sequence-header bytes) or splice the trailer
    /// matrices into a [`QuantiserMatrixState`] manually before
    /// constructing the driver. Keeping the spec-mandated reset
    /// separate from the optional loads matches the §6.3.11 text and
    /// leaves the higher-level composition decision to the picture
    /// driver author.
    pub fn on_sequence_header(&mut self) {
        self.state.reset_to_defaults();
    }

    /// §6.2.3.2 / §6.3.11 quant-matrix-extension event. Composes the
    /// parsed extension onto the running [`QuantiserMatrixState`]
    /// through [`QuantMatrixExtension::apply`], honouring the
    /// §6.3.11 four-flag sequencing and the §6.3.11
    /// `chroma_format`-driven chroma-follows-luma rule.
    ///
    /// `chroma_format` must come from the active `sequence_extension()`
    /// (§6.3.5) — at 4:2:0 the §6.3.11 parser-side gate already
    /// forbids the chroma `load_*` flags from being `'1'`, and at
    /// 4:2:2 / 4:4:4 a luminance load also overwrites the chrominance
    /// slot (which can then be overridden by an explicit chroma load
    /// in the same extension).
    pub fn on_quant_matrix_extension(
        &mut self,
        ext: QuantMatrixExtension,
        chroma_format: ChromaFormat,
    ) {
        ext.apply(&mut self.state, chroma_format);
    }

    /// Read-only snapshot of the running [`QuantiserMatrixState`].
    /// Returns by value so callers can plumb it into
    /// [`crate::slice_macroblock_walk::SliceWalkContext::with_quantiser_matrices`]
    /// without borrowing the driver.
    pub const fn state(&self) -> QuantiserMatrixState {
        self.state
    }
}

impl Default for QuantMatrixDriver {
    fn default() -> Self {
        Self::new()
    }
}


