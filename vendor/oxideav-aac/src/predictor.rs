//! MPEG-2 frequency-domain prediction — ISO/IEC 14496-3 §4.6.6
//! (carried over from ISO/IEC 13818-7).
//!
//! Frequency-domain prediction is the backward-adaptive intra-channel
//! predictor of the AAC **Main** object type. It exploits the
//! auto-correlation between the spectral components of consecutive
//! frames: for every MDCT line up to the §4.6.6.2 `PRED_SFB_MAX` limit
//! there is one second-order, backward-adaptive lattice predictor. The
//! predictor coefficients are derived from previously reconstructed
//! values on both encoder and decoder, so no coefficients are
//! transmitted — only the per-frame / per-sfb on/off side information
//! ([`crate::ics_info::PredictorData`], Table 4.6) controls whether the
//! reconstructed prediction error or the reconstructed spectral value is
//! carried.
//!
//! ## Scope of this module
//!
//! Prediction is only ever applied on the three long window sequences
//! (`ONLY_LONG_SEQUENCE`, `LONG_START_SEQUENCE`, `LONG_STOP_SEQUENCE`);
//! an `EIGHT_SHORT_SEQUENCE` disables prediction and resets every
//! predictor (§4.6.6.3.2.1 / §4.6.6.3.3). This module implements:
//!
//! * the §4.6.6.3.2.1 lattice `predict()` (estimate + LMS adaptation);
//! * the §4.6.6.3.2.3 `flt_round_inf()` 16-bit-float rounding used on
//!   every stored state variable and on the predicted value;
//! * the §4.6.6.3.2.1 per-frame reconstruction loop
//!   `x_rec = x_est + y_rec` on the predicted bands;
//! * the §4.6.6.3.3 predictor reset (cyclic group reset + short-block
//!   reset-all), with the 30 reset groups of Table 4.97.
//!
//! The decode steps, transcribed from the §4.6.6.3.2.1 pseudo code:
//!
//! ```text
//! if (ONLY_LONG || LONG_START || LONG_STOP) {
//!     for (sfb = 0; sfb < PRED_SFB_MAX; sfb++) {
//!         for (c = swb[sfb]; c < swb[sfb+1]; c++) {
//!             x_est[c] = predict();                 // lattice estimate
//!             if (predictor_data_present && prediction_used[sfb])
//!                 x_rec[c] = x_est[c] + y_rec[c];
//!             else
//!                 x_rec[c] = y_rec[c];
//!         }
//!     }
//! } else {
//!     reset_all_predictors();
//! }
//! ```
//!
//! Each per-coefficient predictor is run **every** frame (whether or not
//! its band is active) so its coefficients keep tracking the signal
//! statistics (§4.6.6.3.2.1, "all the predictors are run all the time").
//! The post-processing reset of the signalled group then follows
//! (§4.6.6.3.3, "after the normal predictor processing ... has been
//! carried out").
//!
//! Per §4.6.6 the predicted value `x_est` is rounded to a 16-bit float
//! before use ([`flt_round_inf`]), the six saved state variables `r0,
//! r1, COR1, COR2, VAR1, VAR2` are stored as *truncated* 16-msb floats
//! ([`flt_trunc`]), and the `b / VAR_m` ratio is quantized through the
//! §4.6.6.3.2.4 `make_inv_tables()` lookup pair (7-bit-mantissa
//! nearest-even reciprocal). All three fixed-precision forms are
//! transcribed from the printed listings; the ISO/IEC 14496-26
//! `am05_*` conformance vectors (AAC Main with long prediction runs)
//! are the empirical anchor.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::Error;
use crate::ics_info::{IcsInfo, PRED_SFB_MAX, PredictorData, WindowSequence};
use crate::swb_offset::long_window_offsets;

type Result<T> = core::result::Result<T, Error>;

/// §4.6.6.3.2.1 LMS adaptation time constant `α = 0.90625`.
pub const ALPHA: f32 = 0.90625;

/// §4.6.6.3.2.1 attenuation factor `a = 0.953125`.
pub const A: f32 = 0.953125;

/// §4.6.6.3.2.1 attenuation factor `b = 0.953125`.
pub const B: f32 = 0.953125;

/// Number of cyclic reset groups (Table 4.97). Predictor `i` belongs to
/// reset group `(i mod 30) + 1` (the group numbers are 1-based and the
/// values `0` and `31` are reserved, §4.6.6.3.3).
pub const NUM_RESET_GROUPS: usize = 30;

/// §4.6.6.3.2.3 — round a single-precision float toward infinity to a
/// 16-bit float (a 7-bit mantissa: the 16 most-significant bits of the
/// IEEE-754 storage word).
///
/// This is the bit-exact transcription of the spec `flt_round_inf()`
/// pseudo code: the low 16 bits of the mantissa are discarded, and if
/// the most-significant discarded bit (`0x00008000`) was set, half an
/// lsb of the retained representation is added so the result rounds
/// toward (away from zero) infinity rather than truncating. The
/// add/subtract dance reproduces the spec's "add 1 lsb and elided one"
/// trick using only float arithmetic on the exponent/sign field.
pub fn flt_round_inf(pf: f32) -> f32 {
    let bits = pf.to_bits();
    // Most-significant discarded mantissa bit.
    let flg = bits & 0x0000_8000;
    // Truncate to the 16 msb (clears the low 16 mantissa bits).
    let truncated = bits & 0xffff_0000;
    let mut result = f32::from_bits(truncated);
    if flg != 0 {
        // Build "1 lsb" of the 16-bit representation from the retained
        // exponent + sign, then add it (carrying the elided leading
        // one) and subtract the elided one again — exactly the spec's
        // round-half-toward-infinity sequence.
        let exp_sign = truncated & 0xff80_0000;
        let one_lsb = exp_sign | 0x0001_0000;
        result += f32::from_bits(one_lsb);
        result -= f32::from_bits(exp_sign);
    }
    result
}

/// §4.6.6.3.2.2 — truncate a single-precision float to its 16 most
/// significant storage bits (a 7-bit mantissa), the storage format of
/// the six saved predictor state variables ("saved as *truncated*
/// IEEE floating-point numbers" — truncation, not rounding).
#[inline]
pub fn flt_trunc(pf: f32) -> f32 {
    f32::from_bits(pf.to_bits() & 0xffff_0000)
}

/// §4.6.6.3.2.4 `flt_round_even()` — round to an 8-bit mantissa,
/// nearest-even, via the printed `frexp`-based listing. Used when
/// building the `b / VAR` inverse tables.
fn flt_round_even(pf: f32) -> f32 {
    if pf == 0.0 {
        return 0.0;
    }
    // frexp: pf = mant · 2^exp with mant in [0.5, 1).
    let bits = pf.to_bits();
    let biased = ((bits >> 23) & 0xff) as i32;
    let exp = biased - 126;
    let scale = 2f32.powi(8 - exp);
    let tmp = pf * scale;
    let mut a = tmp as i64;
    if (tmp - a as f32) >= 0.5 {
        a += 1;
    }
    if (tmp - a as f32) == 0.5 {
        a &= -2;
    }
    a as f32 / scale
}

/// §4.6.6.3.2.4 `make_inv_tables()` — the two lookup tables through
/// which the `b / VAR_m` ratio is computed: `MNT_TABLE[m]` holds
/// `flt_round_even(b / (1.m))` for each 7-bit mantissa prefix, and
/// `EXP_TABLE[e]` holds `1 / 2^(e-127)` for exponent fields whose
/// value exceeds 1.0 (zero otherwise, exactly as the printed listing
/// guards it). `b_over_var` composes them at the state's stored
/// (truncated) precision.
fn mnt_table(i: usize) -> f32 {
    let f = f32::from_bits(0x3f80_0000 + ((i as u32) << 16));
    flt_round_even(B / f)
}

fn exp_table(i: usize) -> f32 {
    let f = f32::from_bits((i as u32) << 23);
    if f > 1.0 { 1.0 / f } else { 0.0 }
}

/// `b / VAR` computed via the §4.6.6.3.2.4 table pair, keyed by the
/// truncated state's 7 mantissa msbs and its exponent field.
#[inline]
fn b_over_var(var: f32) -> f32 {
    let bits = var.to_bits();
    let mant7 = ((bits >> 16) & 0x7f) as usize;
    let exp = ((bits >> 23) & 0xff) as usize;
    MNT_TABLE[mant7] * EXP_TABLE[exp]
}

/// Precomputed §4.6.6.3.2.4 tables (see [`b_over_var`]).
static MNT_TABLE: crate::once::LazyLock<[f32; 128]> =
    crate::once::LazyLock::new(|| core::array::from_fn(mnt_table));
static EXP_TABLE: crate::once::LazyLock<[f32; 256]> =
    crate::once::LazyLock::new(|| core::array::from_fn(exp_table));

/// State of one second-order backward-adaptive lattice predictor
/// (§4.6.6.3.2.1), i.e. one MDCT line.
///
/// The six saved variables of §4.6.6.3.2.2 (`r0, r1, COR1, COR2, VAR1,
/// VAR2`) are stored as 16-bit-truncated floats. [`Self::new`] applies
/// the §4.6.6.3.3 initialisation `r0 = r1 = 0, COR1 = COR2 = 0,
/// VAR1 = VAR2 = 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Predictor {
    /// `r_q,0(n-1)` — first basic element's delayed register.
    r0: f32,
    /// `r_q,1(n-1)` — second basic element's delayed register.
    r1: f32,
    /// `COR1(n-1)` — first element's running correlation estimate.
    cor1: f32,
    /// `COR2(n-1)` — second element's running correlation estimate.
    cor2: f32,
    /// `VAR1(n-1)` — first element's running variance estimate.
    var1: f32,
    /// `VAR2(n-1)` — second element's running variance estimate.
    var2: f32,
}

impl Default for Predictor {
    fn default() -> Self {
        Self::new()
    }
}

impl Predictor {
    /// §4.6.6.3.3 predictor initialisation: `r0 = r1 = 0,
    /// COR1 = COR2 = 0, VAR1 = VAR2 = 1`.
    pub fn new() -> Self {
        Self {
            r0: 0.0,
            r1: 0.0,
            cor1: 0.0,
            cor2: 0.0,
            var1: 1.0,
            var2: 1.0,
        }
    }

    /// §4.6.6.3.3 reset — re-initialise to the start-of-decoding state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// `b · k_m(n) = COR_m(n-1) · (b / VAR_m(n-1))` for `m = 1, 2`
    /// (§4.6.6.3.2.1), with the `b / VAR` factor quantized through the
    /// §4.6.6.3.2.4 table pair — the normative fixed-precision form
    /// (`VAR_m` is initialised to `1` and never decays to `0`).
    fn coefficients(&self) -> (f32, f32) {
        (
            self.cor1 * b_over_var(self.var1),
            self.cor2 * b_over_var(self.var2),
        )
    }

    /// §4.6.6.3.2.1 `predict()` — form the estimate `x_est(n)` from the
    /// current state, **without** advancing it.
    ///
    /// The two cascaded basic elements compute
    /// `x_est,m(n) = b · k_m(n) · r_q,m-1(n-1)` and
    /// `x_est(n) = x_est,1(n) + x_est,2(n)`, where `r_q,0(n-1) = r0` and
    /// `r_q,1(n-1) = r1`. The result is rounded to a 16-bit float per
    /// §4.6.6.3.2.2 before use.
    pub fn predict(&self) -> f32 {
        let (bk1, bk2) = self.coefficients();
        let x_est1 = bk1 * self.r0;
        let x_est2 = bk2 * self.r1;
        flt_round_inf(x_est1 + x_est2)
    }

    /// §4.6.6.3.2.1 — advance the predictor by one frame given the
    /// reconstructed spectral value `x_rec(n)` of this line, updating the
    /// LMS correlation / variance estimates and the lattice registers.
    ///
    /// This realises the §4.6.6.3.2.1 recursion:
    ///
    /// ```text
    /// e_q,0(n)   = r_q,0(n)   = x_rec(n)                    (for adaptation)
    /// x_est,1(n) = b·k1(n)·r_q,0(n-1)
    /// e_q,1(n)   = e_q,0(n) − x_est,1(n)
    /// r_q,1(n)   = a·(r_q,0(n-1) − b·k1(n)·e_q,0(n))
    /// x_est,2(n) = b·k2(n)·r_q,1(n-1)
    /// COR_m(n)   = α·COR_m(n-1) + r_q,m-1(n-1)·e_q,m-1(n)
    /// VAR_m(n)   = α·VAR_m(n-1) + 0.5·(r_q,m-1²(n-1) + e_q,m-1²(n))
    /// r_q,0(n)   = a·x_rec(n)
    /// ```
    ///
    /// Every stored variable is rounded to a 16-bit float (§4.6.6.3.2.2).
    pub fn update(&mut self, x_rec: f32) {
        // Only element 1's coefficient enters the lattice register
        // update / second-element error; k2 only affects the estimate
        // (computed in `predict`). `b·k1` uses the same §4.6.6.3.2.4
        // table-quantized `b / VAR` factor as the estimate path.
        let bk1 = self.cor1 * b_over_var(self.var1);

        // Element 1: e_q,0(n) = r_q,0(n) = x_rec(n).
        let e0 = x_rec;
        let r0_prev = self.r0;
        let r1_prev = self.r1;

        // x_est,1(n) = b·k1·r_q,0(n-1); e_q,1(n) = e_q,0(n) − x_est,1(n).
        let x_est1 = bk1 * r0_prev;
        let e1 = e0 - x_est1;

        // Adapt element 1: COR1, VAR1 use r_q,0(n-1) and e_q,0(n).
        let cor1 = ALPHA * self.cor1 + r0_prev * e0;
        let var1 = ALPHA * self.var1 + 0.5 * (r0_prev * r0_prev + e0 * e0);

        // Adapt element 2: COR2, VAR2 use r_q,1(n-1) and e_q,1(n).
        let cor2 = ALPHA * self.cor2 + r1_prev * e1;
        let var2 = ALPHA * self.var2 + 0.5 * (r1_prev * r1_prev + e1 * e1);

        // New lattice registers.
        // r_q,1(n) = a·(r_q,0(n-1) − b·k1(n)·e_q,0(n)).
        let r1_new = A * (r0_prev - bk1 * e0);
        // r_q,0(n) = a·x_rec(n).
        let r0_new = A * x_rec;

        // §4.6.6.3.2.2: the six saved state variables are stored as
        // *truncated* 16-msb floats (truncation, not the round-to-
        // infinity used for x_est).
        self.r0 = flt_trunc(r0_new);
        self.r1 = flt_trunc(r1_new);
        self.cor1 = flt_trunc(cor1);
        self.cor2 = flt_trunc(cor2);
        self.var1 = flt_trunc(var1);
        self.var2 = flt_trunc(var2);
    }
}

/// A per-channel bank of §4.6.6 frequency-domain predictors, one for
/// every MDCT line up to the §4.6.6.2 `PRED_SFB_MAX` coefficient limit.
///
/// The bank lives for the whole channel decode (across frames), carrying
/// the backward-adaptive state. Construct one per channel with
/// [`PredictorBank::new`] and call [`PredictorBank::apply_long`] each
/// frame (§4.6.6.3.2.1) — including frames where prediction is off, so
/// the LMS coefficients keep adapting.
#[derive(Clone, Debug)]
pub struct PredictorBank {
    /// One predictor per coefficient index `0 .. num_predictors`.
    predictors: Vec<Predictor>,
}

impl PredictorBank {
    /// Build a fresh bank for the `fs_index` sampling-frequency index.
    ///
    /// The number of predictors is `swb_offset_long_window[fs_index]
    /// [PRED_SFB_MAX[fs_index]]`, i.e. the first MDCT line **above** the
    /// last predictable scalefactor band (§4.6.6.2 / Table 4.96). All
    /// predictors start in the §4.6.6.3.3 initial state.
    ///
    /// Errors: the [`Error`] from [`long_window_offsets`] for a bad
    /// `fs_index`, or [`Error::PredictorInvalid`] if the long-window
    /// offset table is too short to cover `PRED_SFB_MAX`.
    pub fn new(fs_index: u8) -> Result<Self> {
        let offsets = long_window_offsets(fs_index)?;
        let pred_sfb_max = PRED_SFB_MAX[fs_index as usize] as usize;
        let num_predictors = offsets
            .get(pred_sfb_max)
            .copied()
            .ok_or(Error::PredictorInvalid)? as usize;
        Ok(Self {
            predictors: vec![Predictor::new(); num_predictors],
        })
    }

    /// Number of per-line predictors in the bank.
    pub fn len(&self) -> usize {
        self.predictors.len()
    }

    /// Whether the bank carries no predictors.
    pub fn is_empty(&self) -> bool {
        self.predictors.is_empty()
    }

    /// §4.6.6.3.3 — reset every predictor in the bank (the
    /// `reset_all_predictors()` path taken on a short block).
    pub fn reset_all(&mut self) {
        for p in &mut self.predictors {
            p.reset();
        }
    }

    /// §4.6.6.3.3 — reset the predictors of one cyclic reset group.
    ///
    /// `group` is the 1-based `predictor_reset_group_number` (Table 4.97,
    /// valid range `1 ..= 30`). Predictor `i` belongs to group
    /// `(i mod 30) + 1`, so the members of group `g` are the lines
    /// `g-1, g-1+30, g-1+60, …`.
    ///
    /// Errors: [`Error::PredictorInvalid`] if `group` is `0` or `> 30`
    /// (the reserved values of §4.6.6.3.3).
    pub fn reset_group(&mut self, group: u8) -> Result<()> {
        if group == 0 || group as usize > NUM_RESET_GROUPS {
            return Err(Error::PredictorInvalid);
        }
        let start = (group - 1) as usize;
        let mut idx = start;
        while idx < self.predictors.len() {
            self.predictors[idx].reset();
            idx += NUM_RESET_GROUPS;
        }
        Ok(())
    }

    /// §4.6.6.3.2.1 — apply frequency-domain prediction to one channel's
    /// reconstructed long-window spectrum in place, then advance and (if
    /// signalled) reset the predictor bank.
    ///
    /// * `spec` — the decoded coefficients `y_rec` (the reconstructed
    ///   quantised prediction error or spectral value), modified to
    ///   `x_rec` on the predicted bands. Length must be at least the
    ///   bank's predictor count.
    /// * `ics_info` — provides `window_sequence` (prediction only acts on
    ///   the three long sequences; a short sequence resets the whole bank
    ///   and leaves the spectrum untouched) and `max_sfb` (bands at or
    ///   above `max_sfb` carry `prediction_used = 0`).
    /// * `pred` — the parsed §4.6.6.3.1 `predictor_data()` side info, or
    ///   `None` when `predictor_data_present == 0` (prediction off this
    ///   frame, but the bank is still run to keep adapting).
    /// * `fs_index` — selects the §4.5.4 long-window scalefactor-band
    ///   offsets.
    ///
    /// Returns `true` if prediction modified the spectrum, `false`
    /// otherwise (short block, or no active band).
    ///
    /// Errors: the [`Error`] from [`long_window_offsets`] for a bad
    /// `fs_index`; [`Error::PredictorInvalid`] if `spec` is shorter than
    /// the predictor bank or the reset-group number is reserved.
    pub fn apply_long(
        &mut self,
        spec: &mut [f64],
        ics_info: &IcsInfo,
        pred: Option<&PredictorData>,
        fs_index: u8,
    ) -> Result<bool> {
        // Short block: disable prediction and reset every predictor
        // (§4.6.6.3.2.1 else-branch / §4.6.6.3.3).
        if ics_info.window_sequence == WindowSequence::EightShort {
            self.reset_all();
            return Ok(false);
        }

        if spec.len() < self.predictors.len() {
            return Err(Error::PredictorInvalid);
        }

        // Family-aware long-window offsets (the §4.6.6 predictor is a
        // long-window tool; the 960-line family shares every band
        // start below the PRED_SFB_MAX region with the 1024 table, so
        // the bank sizing from `new` stays valid).
        let offsets = ics_info.swb_offsets(fs_index)?;
        let pred_sfb_max = PRED_SFB_MAX[fs_index as usize] as usize;
        let max_sfb = ics_info.max_sfb as usize;

        let mut modified = false;
        let num_predictors = self.predictors.len();
        // §4.6.6.3.2.1 — run every predictor every frame; only the
        // reconstruction differs by `prediction_used[sfb]`.
        for sfb in 0..pred_sfb_max {
            let fc = offsets[sfb] as usize;
            let lc = (offsets[sfb + 1] as usize).min(num_predictors);
            if fc >= lc {
                continue;
            }
            // A band at/above max_sfb has prediction_used = 0 (the bits
            // are not transmitted, §4.6.6.2).
            let active = sfb < max_sfb
                && pred.is_some_and(|p| p.prediction_used.get(sfb).copied().unwrap_or(false));
            for (p, y) in self.predictors[fc..lc]
                .iter_mut()
                .zip(spec[fc..lc].iter_mut())
            {
                // §13.3.2.2 (ISO/IEC 13818-7): "The predicted value
                // xest will be rounded to a 16-bit floating point
                // representation prior to being used in ANY
                // calculation" — the rounding applies to x_est
                // itself, not to the x_est + y_rec sum. Rounding the
                // sum instead leaves a small persistent bias on
                // predicted bands (measured against the ISO/IEC
                // 14496-26 am05_48 vector's reference waveform: the
                // prediction-bearing channel pair decodes ~5e-3
                // err/sig with the sum-rounding form and ~1e-4 with
                // this one).
                let x_est = flt_round_inf(p.predict());
                let y_rec = *y as f32;
                let x_rec = if active {
                    modified = true;
                    x_est + y_rec
                } else {
                    y_rec
                };
                *y = x_rec as f64;
                p.update(x_rec);
            }
        }

        // §4.6.6.3.3 — the signalled group reset is applied *after* the
        // normal per-frame processing.
        if let Some(p) = pred
            && p.reset
            && let Some(group) = p.reset_group_number
        {
            self.reset_group(group)?;
        }

        Ok(modified)
    }
}

