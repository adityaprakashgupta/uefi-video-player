//! VP9 backward probability adaptation — core merge math (ISO/VP9 §9.4 /
//! libvpx `vpx_dsp/prob.{h,c}`).
//!
//! Area-1 primitive 1.1. After a frame is decoded, each probability is nudged
//! toward the empirical distribution of the symbols actually decoded. Two merge
//! rules are used: `merge_probs` (coefficients, with a configurable saturation /
//! update factor) and `mode_mv_merge_probs` (everything else, via a fixed
//! count→factor table). Tree-structured probabilities merge bottom-up.

/// `MODE_MV_COUNT_SAT` — the count at which the mode/mv update factor saturates.
use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
const MODE_MV_COUNT_SAT: u32 = 20;

/// `count_to_update_factor[MODE_MV_COUNT_SAT + 1]` = 128 * count / 20.
const COUNT_TO_UPDATE_FACTOR: [u32; 21] = [
    0, 6, 12, 19, 25, 32, 38, 44, 51, 57, 64, 70, 76, 83, 89, 96, 102, 108, 115, 121, 128,
];

#[inline]
fn round_pow2(v: u32, n: u32) -> u32 {
    (v + (1 << (n - 1))) >> n
}

/// `get_prob(num, den)` — `num/den` as a 1..=255 probability (rounded).
#[inline]
pub fn get_prob(num: u32, den: u32) -> u8 {
    debug_assert!(den != 0);
    let p = ((num as u64 * 256 + (den as u64 / 2)) / den as u64) as i32;
    p.clamp(1, 255) as u8
}

/// `get_binary_prob(n0, n1)` — probability of the `n0` branch (128 if no counts).
#[inline]
pub fn get_binary_prob(n0: u32, n1: u32) -> u8 {
    let den = n0 + n1;
    if den == 0 {
        128
    } else {
        get_prob(n0, den)
    }
}

/// `weighted_prob(p1, p2, factor)` — blend two probs by an 8-bit factor.
#[inline]
pub fn weighted_prob(p1: u8, p2: u8, factor: u32) -> u8 {
    round_pow2(p1 as u32 * (256 - factor) + p2 as u32 * factor, 8) as u8
}

/// `merge_probs` — coefficient adaptation (configurable saturation / factor).
#[inline]
pub fn merge_probs(pre: u8, ct: [u32; 2], count_sat: u32, max_update_factor: u32) -> u8 {
    let prob = get_binary_prob(ct[0], ct[1]);
    let count = (ct[0] + ct[1]).min(count_sat);
    let factor = max_update_factor * count / count_sat;
    weighted_prob(pre, prob, factor)
}

/// `mode_mv_merge_probs` — mode / motion-vector adaptation.
#[inline]
pub fn mode_mv_merge_probs(pre: u8, ct: [u32; 2]) -> u8 {
    let den = ct[0] + ct[1];
    if den == 0 {
        pre
    } else {
        let count = den.min(MODE_MV_COUNT_SAT);
        let factor = COUNT_TO_UPDATE_FACTOR[count as usize];
        let prob = get_prob(ct[0], den);
        weighted_prob(pre, prob, factor)
    }
}

/// `vpx_tree_merge_probs` — merge a tree-structured probability set bottom-up.
/// `tree` holds the node layout (leaves are non-positive `-symbol`), `counts`
/// holds per-symbol counts, `pre` the prior probs; writes the merged `probs`.
pub fn tree_merge_probs(tree: &[i8], pre: &[u8], counts: &[u32], probs: &mut [u8]) {
    fn rec(i: usize, tree: &[i8], pre: &[u8], counts: &[u32], probs: &mut [u8]) -> u32 {
        let l = tree[i];
        let left = if l <= 0 {
            counts[(-l) as usize]
        } else {
            rec(l as usize, tree, pre, counts, probs)
        };
        let r = tree[i + 1];
        let right = if r <= 0 {
            counts[(-r) as usize]
        } else {
            rec(r as usize, tree, pre, counts, probs)
        };
        probs[i >> 1] = mode_mv_merge_probs(pre[i >> 1], [left, right]);
        left + right
    }
    rec(0, tree, pre, counts, probs);
}


