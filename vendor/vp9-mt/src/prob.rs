//! VP9 probability model. The default tables live in `prob_tables.rs`
//! (generated from libvpx and validated on extraction); this module holds the
//! algorithms that consume them:
//!
//! * [`inv_remap_prob`] — applies a decoded sub-exp delta to a probability,
//!   used for every compressed-header update (ISO/VP9 §9.3.2; libvpx
//!   `inv_remap_prob`), including the fixed `INV_MAP_TABLE`.
//! * [`model_to_full`] — expands the 3 stored "model" coefficient probabilities
//!   to the full 11-node token-tree probabilities via `PARETO8_FULL`
//!   (libvpx `vp9_model_to_full_probs`).

#![allow(dead_code)]

use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
pub(crate) use crate::prob_tables::*;

const MAX_PROB: i32 = 255;

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

/// Apply a decoded term sub-exp delta `v` (0..=254) to the current probability
/// `m` (1..=255), returning the updated probability. Mirrors libvpx
/// `inv_remap_prob` exactly, including the `INV_MAP_TABLE` indirection.
pub fn inv_remap_prob(v: i32, m: i32) -> u8 {
    let v = INV_MAP_TABLE[v as usize] as i32;
    let m = m - 1;
    if (m << 1) <= MAX_PROB {
        (1 + inv_recenter_nonneg(v, m)) as u8
    } else {
        (MAX_PROB - inv_recenter_nonneg(v, MAX_PROB - 1 - m)) as u8
    }
}

/// Number of internal nodes in the VP9 coefficient token tree.
pub const ENTROPY_NODES: usize = 11;
/// Pivot model node whose probability selects the Pareto tail.
const PIVOT_NODE: usize = 2;

/// Expand a 3-node coefficient *model* probability set to the full
/// 11-node token-tree probabilities: nodes 0..3 are copied from the model,
/// nodes 3..11 come from `PARETO8_FULL[model[PIVOT_NODE] - 1]`.
pub fn model_to_full(model: &[u8; 3]) -> [u8; ENTROPY_NODES] {
    let mut full = [0u8; ENTROPY_NODES];
    full[..3].copy_from_slice(model);
    full[3..].copy_from_slice(&PARETO8_FULL[model[PIVOT_NODE] as usize - 1]);
    full
}


