//! Low-power SBR aliasing detection and reduction — ISO/IEC 14496-3
//! §4.6.18.8.3 / §4.6.18.8.5.
//!
//! The low-power SBR tool processes real-valued subband signals, so
//! the per-subband gains applied by the §4.6.18.7 envelope adjuster
//! can introduce audible aliasing between adjacent QMF subbands. This
//! module implements the countermeasure:
//!
//! * **Aliasing degree** (§4.6.18.8.3 / Figure 4.53) — from the
//!   per-subband reflection coefficients
//!   [`crate::sbr_hf_gen::reflection_coefficient`], the `deg` vector
//!   marking low-band subband pairs whose spectral orientation makes
//!   gain steps alias.
//! * **Patched degree** — `degPatched`, the low-band degrees carried
//!   onto the SBR range through the §4.6.18.6 patch mapping (zero at
//!   every patch start and beyond the patch coverage).
//! * **Gain grouping** (Figure 4.54) — the per-envelope `FGroup`
//!   start/stop index pairs bracketing runs of aliasing-prone,
//!   sinusoid-free subbands.
//! * **Aliasing reduction** (§4.6.18.8.5) — the `GLimBoost → GA` gain
//!   re-calculation: per group, a target gain from the group energies,
//!   the `α(m)`-weighted blend, and the exact energy-restoring
//!   normalization.
//!
//! ## Provenance
//!
//! Every formula and branch is from the §4.6.18.8.3 / §4.6.18.8.5 text
//! and the Figure 4.53 / 4.54 flowcharts of the staged spec. No part
//! of this implementation is derived from any external decoder.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::sbr_env_adjust::EPS0;
use crate::sbr_hf_gen::Patches;
use crate::{Error, Result};

/// §4.6.18.8.3 / Figure 4.53 — the aliasing degree `deg(k)` of every
/// low-band subband, from the reflection coefficients `ref(k)`
/// (`0 ≤ k < k0`). Entries 0 and 1 are always zero (the flowchart
/// starts at `k = 2` after forcing `ref(0) = 0`, `deg(1) = 0`).
#[must_use]
pub fn aliasing_degree(refl: &[f64]) -> Vec<f64> {
    let k0 = refl.len();
    let mut deg = vec![0.0f64; k0];
    let mut refl = refl.to_vec();
    if !refl.is_empty() {
        refl[0] = 0.0;
    }
    let mut k = 2usize;
    while k < k0 {
        deg[k] = 0.0;
        // Even subbands alias on a negative reflection, odd subbands
        // on a positive one; other orientations are alias-free.
        let sign = if k.is_multiple_of(2) && refl[k] < 0.0 {
            1.0
        } else if k % 2 == 1 && refl[k] > 0.0 {
            -1.0
        } else {
            k += 1;
            continue;
        };
        if sign * refl[k - 1] < 0.0 {
            deg[k] = 1.0;
            if sign * refl[k - 2] > 0.0 {
                deg[k - 1] = 1.0 - refl[k - 1] * refl[k - 1];
            }
        } else if sign * refl[k - 2] > 0.0 {
            deg[k] = 1.0 - refl[k - 1] * refl[k - 1];
        }
        k += 1;
    }
    deg
}

/// §4.6.18.8.3 — `degPatched(k)` over the SBR range, `kx`-relative
/// (`m` entries): each patch carries the source subband's degree, the
/// first subband of every patch (`x == 0`) and the region beyond the
/// patch coverage are zero.
pub fn deg_patched(deg: &[f64], patches: &Patches, k_x: i32, m: i32) -> Result<Vec<f64>> {
    let m_cnt = usize::try_from(m).map_err(|_| Error::SbrFreqBandInvalid)?;
    if k_x < 0 {
        return Err(Error::SbrFreqBandInvalid);
    }
    let mut dp = vec![0.0f64; m_cnt];
    let mut k_off = 0usize;
    for (&start, &num) in patches.start.iter().zip(patches.num.iter()) {
        for x in 0..num {
            let rel = k_off + x;
            if rel >= m_cnt {
                break;
            }
            let p = start + x;
            dp[rel] = if x == 0 {
                0.0
            } else {
                deg.get(p).copied().ok_or(Error::SbrFreqBandInvalid)?
            };
        }
        k_off += num;
    }
    Ok(dp)
}

/// Figure 4.54 — the gain groups of one SBR envelope: `(start, stop)`
/// absolute-QMF-subband pairs (`stop` exclusive), bracketing runs
/// where the *next* subband boundary is aliasing-prone
/// (`degPatched(k+1) ≠ 0`) and no sinusoid is mapped.
///
/// `dp` is the `kx`-relative `degPatched` (length `M`), `s_mapped` the
/// envelope's `SMapped` row (length `M`).
#[must_use]
pub fn gain_groups(dp: &[f64], s_mapped: &[bool], k_x: i32) -> Vec<(usize, usize)> {
    let m_cnt = dp.len().min(s_mapped.len());
    let kx = k_x.max(0) as usize;
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut open: Option<usize> = None;
    // k walks kx .. kx + M − 1 (exclusive), exactly the flowchart loop.
    for rel in 0..m_cnt.saturating_sub(1) {
        let k = kx + rel;
        if dp[rel + 1] != 0.0 && !s_mapped[rel] {
            if open.is_none() {
                open = Some(k);
            }
        } else if let Some(start) = open.take() {
            // Close the group: past the current subband when it is
            // sinusoid-free, before it otherwise.
            let stop = if s_mapped[rel] { k } else { k + 1 };
            groups.push((start, stop));
        }
    }
    if let Some(start) = open {
        groups.push((start, kx + m_cnt));
    }
    groups
}

/// §4.6.18.8.5 — recompute the limiter/boost gains `GLimBoost` of one
/// envelope into the aliasing-reduced `GA`, in place.
///
/// `g` is the envelope's `GLimBoost` row and `e_curr` its `ECurr` row
/// (both `kx`-relative, length `M`); `dp` the `kx`-relative
/// `degPatched`; `groups` the Figure 4.54 gain groups (absolute
/// subband indices). Subbands outside every group keep `GLimBoost`.
pub fn aliasing_reduction(
    g: &mut [f64],
    e_curr: &[f64],
    dp: &[f64],
    groups: &[(usize, usize)],
    k_x: i32,
) -> Result<()> {
    let m_cnt = g.len();
    if e_curr.len() != m_cnt || dp.len() != m_cnt || k_x < 0 {
        return Err(Error::SbrFreqBandInvalid);
    }
    let kx = k_x as usize;
    for &(start, stop) in groups {
        if start < kx || stop > kx + m_cnt || start >= stop {
            return Err(Error::SbrFreqBandInvalid);
        }
        let lo = start - kx;
        let hi = stop - kx;
        // ETotal: the group energy the GLimBoost gains would produce.
        let mut e_total = 0.0f64;
        let mut e_curr_sum = 0.0f64;
        for i in lo..hi {
            e_total += g[i] * g[i] * e_curr[i];
            e_curr_sum += e_curr[i];
        }
        // GTarget²: the group-equalized gain.
        let g_target2 = e_total / (EPS0 + e_curr_sum);
        // α(m)-weighted blend into G²ARtemp.
        let mut g_ar2 = vec![0.0f64; hi - lo];
        for i in lo..hi {
            let alpha = if i + 1 < m_cnt {
                dp[i].max(dp[i + 1])
            } else {
                dp[i]
            };
            g_ar2[i - lo] = alpha * g_target2 + (1.0 - alpha) * g[i] * g[i];
        }
        // Restore the exact group output energy.
        let mut e_total_new = 0.0f64;
        for (i, &ga2) in (lo..hi).zip(g_ar2.iter()) {
            e_total_new += ga2 * e_curr[i];
        }
        let scale2 = e_total / (EPS0 + e_total_new);
        for (i, &ga2) in (lo..hi).zip(g_ar2.iter()) {
            g[i] = (ga2 * scale2).sqrt();
        }
    }
    Ok(())
}

