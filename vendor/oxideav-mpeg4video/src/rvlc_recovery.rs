//! §E.1.4.4 two-way RVLC error-recovery *driver*.
//!
//! This module assembles the otherwise-composable RVLC pieces — the
//! forward EVENT decoder ([`decode_ac_event_rvlc`]), the backward EVENT
//! decoder ([`decode_ac_event_rvlc_reverse`]), and the §E.1.4.4.2.1
//! arbitration ([`RvlcArbitration`]) — into the actual recovery walk the
//! spec describes: forward-decode the DCT-coefficient region of a video
//! packet macroblock-by-macroblock; if and only if the forward decode
//! hits an error (§E.1.4.4.1), backward-decode from the packet end,
//! gather the `L / N / L1 / L2 / N1 / N2` counters, run the strategy
//! selection, and emit a per-MB keep decision plus the recovered EVENTs.
//!
//! The texture region of a video packet is the third partition of a
//! `data_partitioned` VOP (or the trailing `block()` data of a combined
//! packet). Each macroblock contributes a fixed sequence of *coded*
//! 8×8 blocks (the §6.3.5 `cbpy` / `cbpc` pattern selects which of the
//! six 4:2:0 blocks carry coefficients), and each coded block is one
//! `while (!last)` EVENT run on its per-block Tcoef table (Table B.16
//! intra / B.17 inter). The caller supplies that per-MB block layout via
//! [`MbBlockLayout`]; this driver consumes the EVENT runs and tracks
//! where each macroblock boundary falls in the bitstream so `f_mb` /
//! `b_mb` can be evaluated.
//!
//! ## §E.1.4.4.1 forward error conditions
//!
//! The forward decode is declared to have hit an error when any block's
//! EVENT run fails to decode — an illegal RVLC, a bad escape, a missing
//! `LAST`, or a run-length overflow (more than 64 coefficients in a
//! block). All surface as a [`TextureParseError`] from the per-EVENT
//! decoder, which this driver treats as the §E.1.4.4.1 trigger.
//!
//! Provenance: ISO/IEC 14496-2:2004 (3rd edition) §E.1.4.4, read from
//! `docs/video/mpeg4-visual/ISO_IEC_14496-2-2004-3rd-edition.txt`.
//!
//! [`decode_ac_event_rvlc`]: crate::texture::decode_ac_event_rvlc
//! [`decode_ac_event_rvlc_reverse`]: crate::texture::decode_ac_event_rvlc_reverse

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use crate::bitreader::{BackwardBitReader, BitReader};
use crate::rvlc_arbitration::{RvlcArbitration, RvlcArbitrationInput};
use crate::texture::{
    AcEvent, TcoefTable, TextureParseError, decode_ac_event_rvlc, decode_ac_event_rvlc_reverse,
};

/// The coded-block layout of one macroblock's texture: the Tcoef table
/// for each coded 8×8 block, in decode order. An empty layout means the
/// macroblock carries no coded blocks (all `cbpy` / `cbpc` bits clear).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MbBlockLayout {
    /// One entry per *coded* block, giving its Tcoef table. The §6.3.5
    /// block order is luma 0..3 then chroma 4..5; only coded blocks
    /// appear here.
    pub blocks: Vec<TcoefTable>,
}

impl MbBlockLayout {
    /// A macroblock with no coded texture blocks.
    pub fn empty() -> Self {
        Self { blocks: Vec::new() }
    }
}

/// One recovered macroblock's texture EVENTs, grouped per coded block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredMb {
    /// EVENT runs, one `Vec<AcEvent>` per coded block (parallel to
    /// [`MbBlockLayout::blocks`]). Each inner run ends with its
    /// `LAST == true` EVENT.
    pub blocks: Vec<Vec<AcEvent>>,
}

/// The outcome of a two-way RVLC recovery over one video packet's
/// DCT-coefficient region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RvlcRecovery {
    /// The forward decode completed without error; no recovery was
    /// needed. Every macroblock's EVENTs are present and trusted.
    Clean {
        /// Per-macroblock recovered EVENTs (one entry per MB).
        mbs: Vec<RecoveredMb>,
    },
    /// The forward decode hit a §E.1.4.4.1 error. The forward result is
    /// trusted up to `arbitration.keep_front` macroblocks; the backward
    /// result is trusted for the last `arbitration.keep_back`
    /// macroblocks. The middle (errored) macroblocks are discarded.
    Recovered {
        /// The §E.1.4.4.2.1 strategy + keep counts.
        arbitration: RvlcArbitration,
        /// Forward-decoded macroblocks (valid for indices
        /// `0 .. keep_front`).
        forward: Vec<RecoveredMb>,
        /// Backward-decoded macroblocks in forward scan order (valid for
        /// indices `total - keep_back .. total`).
        backward: Vec<RecoveredMb>,
    },
}

impl RvlcRecovery {
    /// Stitch a recovery into the final per-macroblock decode set,
    /// applying both the §E.1.4.4.2.1 keep decision (forward result for
    /// the first `keep_front` MBs, backward result for the last
    /// `keep_back` MBs, the errored middle discarded) and the
    /// §E.1.4.4.2.2 INTRA-MB concealment (every INTRA MB in an *errored*
    /// packet is concealed, even one the strategy would otherwise keep).
    ///
    /// `total_mbs` is the macroblock count of the video packet (`N`).
    /// `is_intra(i)` reports whether MB `i` is INTRA-coded (from the
    /// already-decoded motion / shape partition). The result has one
    /// entry per macroblock: `Some(mb)` for a kept, displayed MB or
    /// `None` for a discarded (middle) or concealed (INTRA) MB.
    ///
    /// A [`RvlcRecovery::Clean`] result returns every MB as `Some(_)`
    /// (no error → no concealment); `is_intra` is unused in that case.
    pub fn stitch(
        &self,
        total_mbs: usize,
        mut is_intra: impl FnMut(usize) -> bool,
    ) -> Vec<Option<RecoveredMb>> {
        match self {
            RvlcRecovery::Clean { mbs } => mbs.iter().cloned().map(Some).collect(),
            RvlcRecovery::Recovered {
                arbitration,
                forward,
                backward,
            } => {
                let keep_front = arbitration.keep_front.min(total_mbs);
                let keep_back = arbitration.keep_back.min(total_mbs);
                let back_start = total_mbs.saturating_sub(keep_back).max(keep_front);
                let mut out: Vec<Option<RecoveredMb>> = Vec::with_capacity(total_mbs);
                for i in 0..total_mbs {
                    // §E.1.4.4.2.2: conceal every INTRA MB in the packet.
                    if is_intra(i) {
                        out.push(None);
                        continue;
                    }
                    if i < keep_front {
                        out.push(forward.get(i).cloned());
                    } else if i >= back_start {
                        // backward is in forward scan order; its entry for
                        // MB `i` is at index `i - (total - backward.len())`.
                        let off = total_mbs.saturating_sub(backward.len());
                        out.push(backward.get(i.saturating_sub(off)).cloned());
                    } else {
                        // Errored middle region — discarded.
                        out.push(None);
                    }
                }
                out
            }
        }
    }
}

/// Decode one coded block's forward EVENT run (`while (!last)`),
/// returning the EVENTs. Propagates the first per-EVENT error.
fn forward_block(
    br: &mut BitReader<'_>,
    table: TcoefTable,
) -> Result<Vec<AcEvent>, TextureParseError> {
    let mut events = Vec::new();
    loop {
        let ev = decode_ac_event_rvlc(br, table)?;
        let last = ev.last;
        events.push(ev);
        // §E.1.4.4.1: a block carries at most 64 coefficients. The total
        // coefficient count is 1 (this level) + sum of preceding runs.
        let coeff_count: u64 = events.iter().map(|e| u64::from(e.run) + 1).sum();
        if coeff_count > 64 {
            return Err(TextureParseError::InvalidTcoef { window: 0 });
        }
        if last {
            return Ok(events);
        }
    }
}

/// Decode one §7.4.1.2 EVENT in the backward direction. Thin wrapper
/// over [`decode_ac_event_rvlc_reverse`]; the recovery walk in
/// [`recover_video_packet_dct`] handles the per-block grouping on the
/// `LAST` flag (a block, read tail-first, begins with its forward `LAST`
/// EVENT and continues while the next EVENT is non-`LAST`).
fn backward_event(
    br: &mut BackwardBitReader<'_>,
    table: TcoefTable,
) -> Result<AcEvent, TextureParseError> {
    decode_ac_event_rvlc_reverse(br, table)
}

/// Run the two-way RVLC recovery over the DCT-coefficient region
/// `[start_bit, end_bit)` of `data`, given the per-macroblock coded-block
/// layout (`layouts[i]` is macroblock `i`).
///
/// Returns [`RvlcRecovery::Clean`] when the forward decode succeeds for
/// every macroblock, or [`RvlcRecovery::Recovered`] when a forward error
/// fires the §E.1.4.4 two-way path. A backward decode that cannot
/// recover even one macroblock (the trailing bits are themselves
/// corrupt) propagates the backward error.
pub fn recover_video_packet_dct(
    data: &[u8],
    start_bit: usize,
    end_bit: usize,
    layouts: &[MbBlockLayout],
) -> Result<RvlcRecovery, TextureParseError> {
    let total_mbs = layouts.len();

    // ---- Forward pass: decode MB-by-MB, tracking cumulative bits. ----
    let mut fwd = BitReader::new(data);
    fwd.skip_bits(start_bit)
        .map_err(|_| TextureParseError::Truncated)?;

    let mut forward_mbs: Vec<RecoveredMb> = Vec::new();
    // forward_mb_bits[i] = cumulative forward bits *after* finishing MB i.
    let mut forward_mb_bits: Vec<i64> = Vec::new();
    let mut forward_error = false;

    for layout in layouts.iter() {
        if fwd.bit_position() > end_bit {
            forward_error = true;
            break;
        }
        let mut blocks: Vec<Vec<AcEvent>> = Vec::with_capacity(layout.blocks.len());
        let mut mb_ok = true;
        for &table in &layout.blocks {
            match forward_block(&mut fwd, table) {
                Ok(ev) => blocks.push(ev),
                Err(_) => {
                    mb_ok = false;
                    break;
                }
            }
        }
        if !mb_ok || fwd.bit_position() > end_bit {
            forward_error = true;
            break;
        }
        forward_mbs.push(RecoveredMb { blocks });
        // Cumulative forward bits relative to the region start.
        forward_mb_bits.push((fwd.bit_position() - start_bit) as i64);
    }

    let l1 = forward_mb_bits.last().copied().unwrap_or(0);
    let n1 = forward_mbs.len();

    if !forward_error && n1 == total_mbs {
        return Ok(RvlcRecovery::Clean { mbs: forward_mbs });
    }

    // ---- Backward pass: decode from the region end toward the front. ----
    // We decode EVENTs tail-first and segment them into macroblocks using
    // the layouts read in reverse (the last MB's blocks come first), then
    // reverse so the result is in forward scan order.
    let mut back = BackwardBitReader::new(data, start_bit, end_bit);
    let mut backward_mbs_rev: Vec<RecoveredMb> = Vec::new();
    // backward_mb_bits_rev[i] = cumulative backward bits after the i-th MB
    // counted from the END of the region.
    let mut backward_mb_bits_rev: Vec<i64> = Vec::new();
    let mut backward_error: Option<TextureParseError> = None;

    'mbs: for layout in layouts.iter().rev() {
        // Decode this MB's coded blocks in reverse block order. Each
        // block's EVENTs, read backward, arrive `LAST`-first; we collect a
        // block until the forward-first EVENT (the one that, read forward,
        // would begin the block) — but the spec only marks `LAST`, so we
        // read EVENTs until the next `LAST` is seen, which belongs to the
        // *previous* (forward) block. We therefore peek by buffering: read
        // one EVENT, and if it is `LAST` and the current block already has
        // EVENTs, it belongs to the next block.
        let mut mb_blocks_rev: Vec<Vec<AcEvent>> = Vec::with_capacity(layout.blocks.len());
        for _ in 0..layout.blocks.len() {
            // A block, read backward, is `[LAST, then zero or more
            // non-LAST]`: the forward `LAST` EVENT is encountered first,
            // then the block's earlier (forward) EVENTs in reverse. The
            // block ends when the next EVENT would be a `LAST` (the next
            // block's). We read the leading `LAST`, then peek-and-consume
            // while the next EVENT is non-`LAST`.
            let mut run_rev: Vec<AcEvent> = Vec::new();
            // First EVENT of the block (backward) must be a LAST.
            match backward_event(&mut back, layout_block_table(layout, &mb_blocks_rev)) {
                // A block read backward must open with the forward
                // `LAST` EVENT; anything else means the region's tail
                // is itself damaged (a truncated or corrupted last
                // block) — §E.1.4.4.1's "error detected in the backward
                // direction": the backward pass stops here and the
                // stitch falls back to the forward decode.
                Ok(ev) if !ev.last => {
                    backward_error = Some(TextureParseError::Truncated);
                    break 'mbs;
                }
                Ok(ev) => run_rev.push(ev),
                Err(e) => {
                    backward_error = Some(e);
                    break 'mbs;
                }
            }
            // Continue reading non-LAST events for this block.
            loop {
                // Stop if region exhausted.
                if back.remaining_bits() == 0 {
                    break;
                }
                // Peek: decode the next event; if it is a LAST it belongs
                // to the previous (forward) block, so we must not consume
                // it here. We use a cloned reader to peek.
                let mut probe = back_clone(&back);
                match backward_event(&mut probe, layout_block_table(layout, &mb_blocks_rev)) {
                    Ok(ev) if !ev.last => {
                        // Belongs to this block — consume it for real.
                        let consumed =
                            backward_event(&mut back, layout_block_table(layout, &mb_blocks_rev))
                                .expect("re-decode of peeked event must succeed");
                        run_rev.push(consumed);
                    }
                    _ => break, // LAST or error → end of this block.
                }
            }
            // run_rev is LAST-first; reverse to forward order.
            run_rev.reverse();
            mb_blocks_rev.push(run_rev);
        }
        // mb_blocks_rev holds blocks in reverse block order; reverse to
        // forward block order.
        mb_blocks_rev.reverse();
        backward_mbs_rev.push(RecoveredMb {
            blocks: mb_blocks_rev,
        });
        backward_mb_bits_rev.push((end_bit - back.bit_position()) as i64);
    }

    // If the backward decode never recovered a macroblock, propagate.
    if backward_mbs_rev.is_empty() {
        if let Some(e) = backward_error {
            return Err(e);
        }
        return Err(TextureParseError::Truncated);
    }

    let l2 = backward_mb_bits_rev.last().copied().unwrap_or(0);
    let n2 = backward_mbs_rev.len();

    // Reverse the backward result into forward scan order.
    let mut backward_mbs = backward_mbs_rev;
    backward_mbs.reverse();

    // ---- Arbitration. ----
    let l = (end_bit - start_bit) as i64;
    let input = RvlcArbitrationInput {
        total_mbs,
        total_bits: l,
        forward_bits: l1,
        backward_bits: l2,
        forward_complete_mbs: n1.min(total_mbs.saturating_sub(1)),
        backward_complete_mbs: n2.min(total_mbs.saturating_sub(1)),
        forward_mb_bits,
        backward_mb_bits: backward_mb_bits_rev,
    };
    let arbitration = RvlcArbitration::select(&input);

    Ok(RvlcRecovery::Recovered {
        arbitration,
        forward: forward_mbs,
        backward: backward_mbs,
    })
}

/// §7.4 reconstruction of one recovered **inter** macroblock: expand
/// each kept EVENT run through the shared inter-block tail
/// ([`crate::block::inter_block_from_events`]) and assemble the
/// signed-residual [`InterMacroblock`](crate::block::InterMacroblock).
///
/// `coded` is the §6.3.5 `cbpy` / `cbpc` pattern the macroblock's
/// (trusted) header partitions coded — `rec.blocks` holds one EVENT run
/// per **coded** block in Figure 6-8 order, exactly parallel to the
/// [`MbBlockLayout`] the recovery walk consumed. `ctx` carries the
/// per-macroblock texture parameters (quantiser scale after `dquant`,
/// `bits_per_pixel`, `quant_type`, scan selection); `quant_matrix` is
/// the non-intra `W[1]` matrix for method-1 VOLs.
///
/// Returns `None` when `rec.blocks` does not line up with `coded` (a
/// malformed recovery — the caller should fall back to concealment).
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn recovered_inter_macroblock(
    rec: &RecoveredMb,
    coded: [bool; 6],
    ctx: crate::block::MacroblockTextureContext,
    quant_matrix: &[[u8; 8]; 8],
) -> Option<crate::block::InterMacroblock> {
    use crate::block::{InterMacroblock, block_component, inter_block_from_events};

    if rec.blocks.len() != coded.iter().filter(|&&c| c).count() {
        return None;
    }
    let mut blocks: [[[i32; 8]; 8]; 6] = [[[0i32; 8]; 8]; 6];
    let mut next_run = 0usize;
    for (i, block) in blocks.iter_mut().enumerate() {
        if !coded[i] {
            continue; // uncoded → all-zero residual block
        }
        let events = &rec.blocks[next_run];
        next_run += 1;
        *block = inter_block_from_events(events, ctx, quant_matrix, block_component(i)).ok()?;
    }

    let mut luma = [[0i32; 16]; 16];
    const LUMA_OFFSETS: [(usize, usize); 4] = [(0, 0), (0, 8), (8, 0), (8, 8)];
    for (b, &(row_off, col_off)) in LUMA_OFFSETS.iter().enumerate() {
        for y in 0..8 {
            for x in 0..8 {
                luma[row_off + y][col_off + x] = blocks[b][y][x];
            }
        }
    }
    Some(InterMacroblock {
        luma,
        cb: blocks[4],
        cr: blocks[5],
    })
}

/// Locate the end of the current video packet's DCT-coefficient region:
/// the bit position where the §5.2.3-style stuffing (`'0'` then `'1'`s
/// to the byte boundary) that precedes the next byte-aligned
/// `resync_marker` — or the end of the VOP data — begins.
///
/// `data` is the full VOP payload, `from_bit` any position inside the
/// texture region, and `marker_zeros` the number of leading zero bits
/// of the applicable `resync_marker`
/// ([`crate::video_packet::resync_marker_length`]` - 1`). The scan
/// looks for the next byte-aligned marker pattern (`marker_zeros`
/// zeros then a `1`) and then walks the stuffing backward (trailing
/// `'1'`s, then the single `'0'`). When no further marker exists the
/// region runs to the end of `data`, minus the same trailing stuffing.
#[doc(hidden)] // internal decode plumbing, not the crate's stable public API
pub fn texture_region_end(data: &[u8], from_bit: usize, marker_zeros: usize) -> usize {
    let bit_at = |pos: usize| -> u8 { (data[pos / 8] >> (7 - (pos % 8))) & 1 };
    let total_bits = data.len() * 8;

    // Scan byte-aligned positions after `from_bit` for the marker: a
    // run of `marker_zeros` zero bits followed by a one bit.
    let mut marker_bit = total_bits;
    let first_byte = from_bit.div_ceil(8);
    'bytes: for byte in first_byte..data.len() {
        let start = byte * 8;
        if start + marker_zeros + 1 > total_bits {
            break;
        }
        for k in 0..marker_zeros {
            if bit_at(start + k) != 0 {
                continue 'bytes;
            }
        }
        if bit_at(start + marker_zeros) == 1 {
            marker_bit = start;
            break;
        }
    }

    // Strip the stuffing that precedes the marker (or the data end):
    // trailing '1's, then one '0'.
    let mut end = marker_bit;
    while end > from_bit && bit_at(end - 1) == 1 {
        end -= 1;
    }
    if end > from_bit && bit_at(end - 1) == 0 {
        end -= 1;
    }
    end
}

/// Pick the Tcoef table for the next coded block within a macroblock,
/// given the blocks already decoded backward in this MB. Backward block
/// order is the reverse of forward order, so the next block to decode is
/// at index `layout.blocks.len() - 1 - already.len()`.
fn layout_block_table(layout: &MbBlockLayout, already: &[Vec<AcEvent>]) -> TcoefTable {
    let n = layout.blocks.len();
    let idx = n.saturating_sub(1 + already.len());
    layout.blocks.get(idx).copied().unwrap_or(TcoefTable::Inter)
}

/// Clone a [`BackwardBitReader`]'s state for a non-consuming peek.
fn back_clone<'a>(br: &BackwardBitReader<'a>) -> BackwardBitReader<'a> {
    br.clone()
}


