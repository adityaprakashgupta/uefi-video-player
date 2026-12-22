//! Canonical multichannel output ordering — ISO/IEC 14496-3 Table 1.19.
//!
//! A `raw_data_block()` lists its channel elements (SCE / CPE / LFE) in
//! **bitstream order**, and [`crate::decode::StreamDecoder`] decodes each
//! element's time signal into that same element order. For the default
//! `channelConfiguration` values 1–7 (Table 1.19) the spec fixes which
//! loudspeaker each element feeds, but the loudspeaker order is *not* the
//! order a downstream interleaved-PCM sink expects: a 5.1 decoder emits
//! its elements as `SCE(C), CPE(L,R), CPE(Ls,Rs), LFE` — speaker order
//! `[C, L, R, Ls, Rs, LFE]` — whereas the canonical interleaved layout
//! is `[L, R, C, LFE, Ls, Rs]` (the WAVE_FORMAT_EXTENSIBLE / BS.775
//! convention that [`crate::core_shim::ChannelLayout::Surround51`] adopts).
//!
//! This module owns the mapping from a `channelConfiguration` to:
//!
//! * the canonical [`ChannelLayout`] it denotes ([`layout_for_config`]),
//!   and
//! * the **permutation** that reorders the element-order channel buffers
//!   into that layout's canonical order ([`reorder_permutation`]).
//!
//! ## Element → speaker mapping (Table 1.19)
//!
//! Table 1.19's "channel to speaker mapping" column, read against the
//! "audio syntactic elements, listed in order received" column, gives the
//! per-element speaker assignment used here:
//!
//! | cfg | elements (in order)            | element speaker order            |
//! |-----|--------------------------------|----------------------------------|
//! | 1   | SCE                            | `[C]`                            |
//! | 2   | CPE                            | `[L, R]`                         |
//! | 3   | SCE, CPE                       | `[C, L, R]`                      |
//! | 4   | SCE, CPE, SCE                  | `[C, L, R, Cs]`                  |
//! | 5   | SCE, CPE, CPE                  | `[C, L, R, Ls, Rs]`              |
//! | 6   | SCE, CPE, CPE, LFE             | `[C, L, R, Ls, Rs, LFE]`         |
//!
//! Each `ChannelPosition` in that element order is then matched to its
//! slot in the canonical layout (`ChannelLayout::positions()`), producing
//! the index permutation. The reorder is applied by the decode driver
//! before interleaving (see [`crate::decode`]).
//!
//! | 7   | SCE, CPE, CPE, CPE, LFE        | `[C, Lc, Rc, L, R, Ls, Rs, LFE]` |
//!
//! Config 7 is the Table 1.19 7.1 arrangement (centre + inner
//! left/right *centre front* pair + outer left/right front pair +
//! surround pair + LFE); its canonical interleave follows the same
//! WAVE/BS.775 rank order as everything else, giving
//! `[L, R, C, LFE, Lc, Rc, Ls, Rs]`. `channelConfiguration == 0`
//! (custom layout) is handled by the §8.5.2.2 PCE mapping below
//! ([`pce_speaker_assignment`] / [`pce_reorder_permutation`]), driven
//! by the `program_config_element` the decoder captured; without an
//! active PCE the driver keeps bitstream element order.
//!
//! ## Clean-room provenance
//!
//! The element list and speaker mapping are transcribed from ISO/IEC
//! 14496-3:2009 §1.6.3.5 Table 1.19. The canonical interleaved order is
//! the WAVE_FORMAT_EXTENSIBLE / ITU-R BS.775 convention already encoded
//! in [`crate::core_shim::ChannelLayout`].

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::pce::{ElementSelect, Pce};
use crate::core_shim::{ChannelLayout, ChannelPosition};

/// The canonical [`ChannelLayout`] denoted by a Table 1.19
/// `channelConfiguration`, for the default values this crate reorders
/// (1–6). Returns `None` for `0` (PCE-defined), `7` (amendment-specific
/// 7.1), and any reserved value `≥ 8`.
#[must_use]
pub fn layout_for_config(channel_configuration: u8) -> Option<ChannelLayout> {
    Some(match channel_configuration {
        1 => ChannelLayout::Mono,
        2 => ChannelLayout::Stereo,
        3 => ChannelLayout::Surround30,
        4 => ChannelLayout::Surround40,
        5 => ChannelLayout::Surround50,
        6 => ChannelLayout::Surround51,
        _ => return None,
    })
}

/// The Table 1.19 per-element speaker order for a default
/// `channelConfiguration` — the loudspeaker each decoded channel feeds,
/// in the order the elements appear in the `raw_data_block()`.
///
/// Returns `None` for `0` (PCE-defined — see
/// [`pce_speaker_assignment`]) and reserved values.
#[must_use]
pub fn element_speaker_order(channel_configuration: u8) -> Option<&'static [ChannelPosition]> {
    use ChannelPosition::*;
    Some(match channel_configuration {
        1 => &[FrontCenter],
        2 => &[FrontLeft, FrontRight],
        3 => &[FrontCenter, FrontLeft, FrontRight],
        4 => &[FrontCenter, FrontLeft, FrontRight, BackCenter],
        5 => &[FrontCenter, FrontLeft, FrontRight, SideLeft, SideRight],
        6 => &[
            FrontCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
        ],
        // Table 1.19 value 7 — 7+1: centre front; left, right CENTRE
        // front (the inner pair); left, right OUTSIDE front; left,
        // right surround rear (the same surround wording as configs
        // 5/6, mapped to the side-surround positions this crate uses
        // there); LFE.
        7 => &[
            FrontCenter,
            FrontLeftOfCenter,
            FrontRightOfCenter,
            FrontLeft,
            FrontRight,
            SideLeft,
            SideRight,
            LowFrequency,
        ],
        _ => return None,
    })
}

/// The permutation that reorders element-order channel buffers into the
/// canonical [`ChannelLayout`] order for a default `channelConfiguration`.
///
/// The returned vector `perm` has one entry per output channel: output
/// slot `i` (in canonical layout order) is sourced from element-order
/// channel `perm[i]`. Applying it is `out[i] = channels[perm[i]]`.
///
/// Returns `None` when no reordering is defined for this configuration
/// (`0` — PCE-defined — and reserved values); the caller keeps the
/// bitstream element order. An identity permutation (configs 1 and 2,
/// where element order already matches the canonical order) is
/// returned as `Some(vec![0, 1, …])` so the caller can still validate
/// the channel count.
#[must_use]
pub fn reorder_permutation(channel_configuration: u8) -> Option<Vec<usize>> {
    let element_order = element_speaker_order(channel_configuration)?;
    // Sort the element-order channels by their canonical WAVE/BS.775
    // interleave rank. For configs 1–6 this reproduces exactly the
    // `ChannelLayout::positions()` order of `layout_for_config` (the
    // named layouts list their speakers in mask order); config 7 has
    // no named `ChannelLayout` but ranks the same way.
    let mut perm: Vec<usize> = (0..element_order.len()).collect();
    let ranks: Vec<usize> = element_order
        .iter()
        .map(|&p| canonical_rank(p))
        .collect::<Option<Vec<usize>>>()?;
    perm.sort_by_key(|&i| ranks[i]);
    Some(perm)
}

/// Apply [`reorder_permutation`] to a set of element-order channel
/// buffers, returning the reordered set. When no permutation is defined
/// for `channel_configuration`, or the channel count does not match the
/// permutation length, the input order is preserved (returned unchanged).
///
/// This is the entry point the decode driver calls once a frame's
/// element-order channels are assembled.
#[must_use]
pub fn reorder_channels<T>(channel_configuration: u8, channels: Vec<Vec<T>>) -> Vec<Vec<T>> {
    let Some(perm) = reorder_permutation(channel_configuration) else {
        return channels;
    };
    if perm.len() != channels.len() {
        // Element count disagrees with the signalled configuration (a
        // malformed or PCE-overridden stream); leave the order untouched
        // rather than drop or duplicate a channel.
        return channels;
    }
    // `perm[i]` is the source slot for output slot `i`.
    apply_permutation(&perm, channels)
}

// ===== PCE-defined layouts (`channelConfiguration == 0`) =====
//
// ISO/IEC 13818-7 §8.5.2.2 (the PCE channel-configuration rules the
// 14496-3 GA payload inherits): the PCE carries a *list of front
// channels* "using the rule center outwards, left before right" (a
// center-channel SCE first, other SCEs in L/R pairs), then a list of
// *side channels* (CPEs or SCE pairs) "in the order of front to
// back", then a list of *back channels* "listed from outside in"
// (SCEs paired except that a final unpaired SCE is the rear center),
// then the LFE list. Each list references its elements by
// `*_element_is_cpe` + `*_element_tag_select`, so the mapping is by
// (element kind, instance tag), independent of the order the elements
// appear in the `raw_data_block()`.

/// Which channel-element type a PCE list entry (or a decoded element)
/// is — the key half of the PCE (kind, tag) element reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PceElementKind {
    /// `single_channel_element()`.
    Sce,
    /// `channel_pair_element()`.
    Cpe,
    /// `lfe_channel_element()`.
    Lfe,
}

/// Canonical interleave rank of a [`ChannelPosition`] — the
/// WAVE_FORMAT_EXTENSIBLE / BS.775 speaker-mask bit order this crate's
/// default-config reorder already targets. Lower rank interleaves
/// first.
pub(crate) fn canonical_rank(pos: ChannelPosition) -> Option<usize> {
    use ChannelPosition::*;
    Some(match pos {
        FrontLeft => 0,
        FrontRight => 1,
        FrontCenter => 2,
        LowFrequency => 3,
        BackLeft => 4,
        BackRight => 5,
        FrontLeftOfCenter => 6,
        FrontRightOfCenter => 7,
        BackCenter => 8,
        SideLeft => 9,
        SideRight => 10,
        _ => return None,
    })
}

/// The speakers behind a decoded frame's `channels` output channels,
/// in the order the decoder interleaves them (ascending canonical
/// rank), for a default `channelConfiguration` or — for `0` — the
/// active `program_config_element()`.
///
/// A mono configuration rendered to two channels (§8.6.4 parametric
/// stereo) is the stereo pair. `None` when the configuration names no
/// speakers, the PCE has no assignment, or the channel count is not
/// the configuration's.
#[must_use]
pub fn output_positions(
    channel_configuration: u8,
    pce: Option<&Pce>,
    channels: usize,
) -> Option<Vec<ChannelPosition>> {
    let mut positions: Vec<ChannelPosition> = match channel_configuration {
        0 => pce_speaker_assignment(pce?)?
            .into_iter()
            .flat_map(|(_, _, p)| p)
            .collect(),
        cfg => element_speaker_order(cfg)?.to_vec(),
    };
    if positions.len() == 1 && channels == 2 {
        return Some(vec![
            ChannelPosition::FrontLeft,
            ChannelPosition::FrontRight,
        ]);
    }
    if positions.len() != channels {
        return None;
    }
    let mut ranked = Vec::with_capacity(positions.len());
    for p in positions.drain(..) {
        ranked.push((canonical_rank(p)?, p));
    }
    ranked.sort_by_key(|&(r, _)| r);
    Some(ranked.into_iter().map(|(_, p)| p).collect())
}

/// The named [`ChannelLayout`] made of exactly the speakers in
/// `positions`, with the permutation that takes channels from the
/// given order into the layout's own
/// ([`ChannelLayout::positions`]): layout channel `i` is input
/// channel `perm[i]`.
#[must_use]
pub fn named_layout(positions: &[ChannelPosition]) -> Option<(ChannelLayout, Vec<usize>)> {
    const NAMED: [ChannelLayout; 13] = [
        ChannelLayout::Mono,
        ChannelLayout::Stereo,
        ChannelLayout::Stereo21,
        ChannelLayout::Surround30,
        ChannelLayout::Quad,
        ChannelLayout::Surround40,
        ChannelLayout::Surround41,
        ChannelLayout::Surround50,
        ChannelLayout::Surround51,
        ChannelLayout::Surround60,
        ChannelLayout::Surround61,
        ChannelLayout::Surround70,
        ChannelLayout::Surround71,
    ];
    NAMED.into_iter().find_map(|layout| {
        let want = layout.positions();
        if want.len() != positions.len() {
            return None;
        }
        let perm: Option<Vec<usize>> = want
            .iter()
            .map(|w| positions.iter().position(|p| p == w))
            .collect();
        perm.map(|perm| (layout, perm))
    })
}

/// One PCE-addressed element with its speaker assignment: the
/// `(kind, instance tag)` reference and the position(s) its decoded
/// channel(s) feed, in the element's own channel order (`[left,
/// right]` for a CPE).
type PceAssignment = (PceElementKind, u8, Vec<ChannelPosition>);

/// Group a PCE element list into L/R pairs plus at most one unpaired
/// (center) SCE, preserving list order. CPEs are pairs by
/// construction; consecutive SCEs pair up left-then-right
/// (§8.5.2.2). Returns `(pairs, lone_sce_tag)` where each pair is
/// two `(is_cpe, tag)` halves (both halves of a CPE share its tag),
/// or `None` when the list leaves half an SCE pair over (an
/// ambiguous layout this crate leaves in element order).
#[allow(clippy::type_complexity)]
fn pair_up(list: &[ElementSelect], lone_first: bool) -> Option<(Vec<[(bool, u8); 2]>, Option<u8>)> {
    let sce_count = list.iter().filter(|e| !e.is_cpe).count();
    // At most one SCE can be unpaired; §8.5.2.2 puts a front center
    // first, while the back list's lone SCE (rear center) is last.
    // Encoders are seen emitting the front center *last* too, so the
    // rule keyed here is simply the parity: an odd SCE count means
    // exactly one lone (center) SCE, taken at the position
    // `lone_first` prefers when there is a choice.
    let mut lone: Option<u8> = None;
    let mut expect_lone = sce_count % 2 == 1;
    let mut pairs: Vec<[(bool, u8); 2]> = Vec::new();
    let mut pending_sce: Option<u8> = None;
    let sce_positions: Vec<usize> = (0..list.len()).filter(|&i| !list[i].is_cpe).collect();
    let lone_index = if expect_lone {
        if lone_first {
            sce_positions.first().copied()
        } else {
            sce_positions.last().copied()
        }
    } else {
        None
    };
    for (i, e) in list.iter().enumerate() {
        if e.is_cpe {
            pairs.push([(true, e.tag_select), (true, e.tag_select)]);
        } else if expect_lone && Some(i) == lone_index {
            lone = Some(e.tag_select);
            expect_lone = false;
        } else if let Some(left) = pending_sce.take() {
            pairs.push([(false, left), (false, e.tag_select)]);
        } else {
            pending_sce = Some(e.tag_select);
        }
    }
    if pending_sce.is_some() {
        return None; // half an SCE pair left over
    }
    Some((pairs, lone))
}

/// Push one L/R pair's two assignment halves.
fn push_pair(
    out: &mut Vec<PceAssignment>,
    pair: [(bool, u8); 2],
    left: ChannelPosition,
    right: ChannelPosition,
) {
    let [(l_cpe, l_tag), (r_cpe, r_tag)] = pair;
    if l_cpe {
        // One CPE carries both halves.
        debug_assert!(r_cpe && l_tag == r_tag);
        out.push((PceElementKind::Cpe, l_tag, vec![left, right]));
    } else {
        out.push((PceElementKind::Sce, l_tag, vec![left]));
        out.push((PceElementKind::Sce, r_tag, vec![right]));
    }
}

/// Derive the §8.5.2.2 element→speaker assignment of a PCE-defined
/// layout.
///
/// Returns `None` (caller keeps bitstream element order) for layouts
/// this crate cannot express in canonical positions: more than two
/// front pairs, more than one side pair, more than two back pairs,
/// more than one LFE, or a list shape §8.5.2.2 does not describe.
///
/// Position choices, mirroring Table 42's named speakers:
///
/// * front: the lone SCE (odd SCE count) is the front center; one
///   pair is the ordinary L/R; with two pairs, the first-listed
///   (inner — "center outwards") pair is the left/right *center*
///   front (`FrontLeftOfCenter` / `FrontRightOfCenter`) and the
///   second the outside L/R (the Table 42 index-7 arrangement).
/// * side: a single pair is the side surround `SideLeft`/`SideRight`.
/// * back: with two pairs ("listed from outside in") the first is
///   the side-most surround pair (`SideLeft`/`SideRight`) and the
///   second the rear `BackLeft`/`BackRight`; a single pair is the
///   rear `BackLeft`/`BackRight` when something else fixes the side
///   image (a side pair or a rear-center SCE), else the
///   `SideLeft`/`SideRight` surround pair of the 5.1-style layouts
///   (matching this crate's Table 1.19 config-5/6 mapping); a final
///   unpaired SCE is the `BackCenter`.
/// * every LFE-list entry is `LowFrequency` (at most one).
pub fn pce_speaker_assignment(pce: &Pce) -> Option<Vec<PceAssignment>> {
    use ChannelPosition::*;
    let mut out: Vec<PceAssignment> = Vec::new();

    // Front list: center outwards.
    let (front_pairs, front_center) = pair_up(&pce.front_elements, true)?;
    if let Some(tag) = front_center {
        out.push((PceElementKind::Sce, tag, vec![FrontCenter]));
    }
    match front_pairs.len() {
        0 => {}
        1 => push_pair(&mut out, front_pairs[0], FrontLeft, FrontRight),
        2 => {
            push_pair(
                &mut out,
                front_pairs[0],
                FrontLeftOfCenter,
                FrontRightOfCenter,
            );
            push_pair(&mut out, front_pairs[1], FrontLeft, FrontRight);
        }
        _ => return None,
    }

    // Side list: front to back; only one distinct side position pair.
    let (side_pairs, side_lone) = pair_up(&pce.side_elements, false)?;
    if side_lone.is_some() || side_pairs.len() > 1 {
        return None;
    }
    let have_side = side_pairs.len() == 1;
    if have_side {
        push_pair(&mut out, side_pairs[0], SideLeft, SideRight);
    }

    // Back list: outside in; a final lone SCE is the rear center.
    let (back_pairs, back_center) = pair_up(&pce.back_elements, false)?;
    match back_pairs.len() {
        0 => {}
        1 => {
            if have_side || back_center.is_some() {
                push_pair(&mut out, back_pairs[0], BackLeft, BackRight);
            } else {
                // The single surround pair of a 5.1-style layout —
                // the same SideLeft/SideRight this crate's Table 1.19
                // config-5/6 mapping uses.
                push_pair(&mut out, back_pairs[0], SideLeft, SideRight);
            }
        }
        2 => {
            if have_side {
                return None; // three distinct surround pairs
            }
            push_pair(&mut out, back_pairs[0], SideLeft, SideRight);
            push_pair(&mut out, back_pairs[1], BackLeft, BackRight);
        }
        _ => return None,
    }
    if let Some(tag) = back_center {
        out.push((PceElementKind::Sce, tag, vec![BackCenter]));
    }

    // LFE list.
    match pce.lfe_element_tag_selects.len() {
        0 => {}
        1 => out.push((
            PceElementKind::Lfe,
            pce.lfe_element_tag_selects[0],
            vec![LowFrequency],
        )),
        _ => return None, // §8.5.2.3: no mapping for multiple LFEs
    }

    // Every position must be distinct (and canonical-rankable).
    let mut seen = [false; 11];
    for (_, _, positions) in &out {
        for &p in positions {
            let r = canonical_rank(p)?;
            if seen[r] {
                return None;
            }
            seen[r] = true;
        }
    }
    Some(out)
}

/// The permutation that reorders a PCE-defined frame's element-order
/// channel buffers into canonical interleave order.
///
/// `elements` describes the decoded frame in bitstream order: one
/// `(kind, instance tag, channel count)` triple per channel element.
/// Every element must be referenced by the PCE exactly once with a
/// matching channel count, and the PCE's whole audio-element set must
/// appear in the frame; otherwise `None` is returned and the caller
/// keeps element order.
pub fn pce_reorder_permutation(
    pce: &Pce,
    elements: &[(PceElementKind, u8, usize)],
) -> Option<Vec<usize>> {
    let mut assignment = pce_speaker_assignment(pce)?;
    // Per decoded channel (element order): its canonical rank.
    let mut ranks: Vec<usize> = Vec::new();
    for &(kind, tag, n_ch) in elements {
        let idx = assignment
            .iter()
            .position(|&(k, t, _)| k == kind && t == tag)?;
        let (_, _, positions) = assignment.swap_remove(idx);
        if positions.len() != n_ch {
            return None; // e.g. a PS-widened SCE — keep element order
        }
        for p in positions {
            ranks.push(canonical_rank(p)?);
        }
    }
    if !assignment.is_empty() {
        return None; // PCE promises channels the frame did not carry
    }
    // Output slot i takes the source channel with the i-th smallest
    // rank. Ranks are distinct by construction.
    let mut perm: Vec<usize> = (0..ranks.len()).collect();
    perm.sort_by_key(|&i| ranks[i]);
    Some(perm)
}

/// Apply a permutation produced by [`pce_reorder_permutation`] to a
/// set of element-order channel buffers (same contract as
/// [`reorder_channels`]: `out[i] = channels[perm[i]]`).
#[must_use]
pub fn apply_permutation<T>(perm: &[usize], channels: Vec<Vec<T>>) -> Vec<Vec<T>> {
    if perm.len() != channels.len() {
        return channels;
    }
    let mut slots: Vec<Option<Vec<T>>> = channels.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(perm.len());
    for &src in perm {
        out.push(
            slots[src]
                .take()
                .expect("permutation is a bijection over the channel slots"),
        );
    }
    out
}

