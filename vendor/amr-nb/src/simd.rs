//! Runtime CPU dispatch: the only module allowed to use `unsafe`.
//!
//! Each kernel listed in `kernels!` has one portable body (`#[inline(always)]`, in its own
//! module) and gets two copies: the portable build and an AVX2 build of the *same* source
//! (`#[target_feature(enable = "avx2")]`), picked per call from `is_x86_feature_detected!`
//! (std detects once and caches the answer in an atomic). Same source, so the same wrapping
//! integer results: the AVX2 copy only lets the compiler use 256-bit lanes. An `avx2 other`
//! entry runs another instance instead (a different lane width or a `const` flag): equal
//! results then rest on that body's contract, e.g. `first_min` is lane-width independent, and
//! the diff tests run on both paths.
//!
//! `--cfg portable` compiles the dispatch out, so the diff tests and the conformance
//! vectors run on both paths (`just test` and `just lint` cover both). Detection cost per call:
//! one cached atomic load and a branch, against kernels of 90 ns and up. The SSE2 kernels
//! (x86_64 baseline: both paths, except `vq_subvec_sse2`, the portable body of a dispatched
//! kernel) each have an array form for other targets; `--cfg amr_nb_arrays` selects those on
//! x86 too (`just test` runs the vectors with it).
//!
//! The frame decoder has no AVX2 copy (amr-wb's has, +4% there): here it measured 1.001×, as
//! its hot filters are SSE2 intrinsics already.
#![allow(unsafe_code)] // the approved scope: calls into #[target_feature] copies, below

#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use crate::basic_op::Flag;

/// Whether the AVX2 copies may run on this CPU.
#[cfg(all(target_arch = "x86_64", not(portable)))]
#[inline(always)]
fn avx2() -> bool {
    false
}

/// The first of the given paths.
#[cfg(all(target_arch = "x86_64", not(portable)))]
macro_rules! first {
    ($p:path $(, $rest:path)*) => {
        $p
    };
}

/// `pub fn name(args) = portable_body;` → the dispatching `name`. `= body, avx2 other;` gives
/// the AVX2 copy another instance of the same source (a `const` flag where the best form
/// depends on the lane width).
macro_rules! kernels {
    ($($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?
        = $body:path $(, avx2 $avx:path)?;)*) => {$(
        $(#[$m])*
        #[allow(clippy::too_many_arguments)] // the C signatures
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(all(target_arch = "x86_64", not(portable)))]
            if avx2() {
                #[target_feature(enable = "avx2")]
                fn avx2_copy($($arg: $ty),*) $(-> $ret)? {
                    first!($($avx,)? $body)($($arg),*)
                }
                // SAFETY: `avx2_copy` only requires AVX2, which `avx2()` just confirmed.
                return unsafe { avx2_copy($($arg),*) };
            }
            $body($($arg),*)
        }
    )*};
}



/// Other targets: the array form.
#[cfg(any(not(target_arch = "x86_64"), amr_nb_arrays))]
pub(crate) use cb::transpose8_portable as transpose8;



/// Other targets: the array form.
#[cfg(any(not(target_arch = "x86_64"), amr_nb_arrays))]
pub(crate) use crate::encoder::pitch_cl::norm_lags_portable as norm_lags;





/// Other targets: the array form.
#[cfg(any(not(target_arch = "x86_64"), amr_nb_arrays))]
pub(crate) use dots4_portable as dots4;





/// `residu`'s block of 8 outputs (`filt::residu_block_portable` is the contract and the
/// oracle) over the window w = x[n..n + 18]: wrapping sums 0x800 + sum_k a[k] w[10 - k + i],
/// the taps in pairs (k, k + 1) as `pmaddwd` over windows 10 - k and 9 - k interleaved, the
/// last tap against zeros.
#[cfg(all(target_arch = "x86_64", not(amr_nb_arrays)))]
#[inline(always)]
pub(crate) fn residu_block(a: &[i16; 11], w: &[i16; 18]) -> [i32; 8] {
    // The windows and coefficient pairs below are laid out for order 10.
    const { assert!(crate::post::M == 10) };
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_madd_epi16, _mm_set1_epi32, _mm_setzero_si128,
        _mm_shuffle_epi32, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
    };
    let pair = |lo: i16, hi: i16| (lo as u16 as u32 | (hi as u16 as u32) << 16) as i32;
    // Loads read 8 i16 at w[j..j + 8] (j <= 10) and a[0..8].
    // SAFETY: SSE2 is in the x86_64 baseline; the accesses are in bounds (above).
    unsafe {
        let ld = |p: *const i16| _mm_loadu_si128(p as *const __m128i);
        let a0 = ld(a.as_ptr());
        let c = [
            _mm_shuffle_epi32::<0x00>(a0),
            _mm_shuffle_epi32::<0x55>(a0),
            _mm_shuffle_epi32::<0xaa>(a0),
            _mm_shuffle_epi32::<0xff>(a0),
            _mm_set1_epi32(pair(a[8], a[9])),
            _mm_set1_epi32(pair(a[10], 0)),
        ];
        let (mut lo, mut hi) = (_mm_set1_epi32(0x800), _mm_set1_epi32(0x800));
        for (p, &c) in c.iter().enumerate() {
            let k = 2 * p;
            let u = ld(w.as_ptr().add(10 - k));
            let v = if k < 10 {
                ld(w.as_ptr().add(9 - k))
            } else {
                _mm_setzero_si128()
            };
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(u, v), c));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(u, v), c));
        }
        let mut out = [0i32; 8];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, lo);
        _mm_storeu_si128(out.as_mut_ptr().add(4) as *mut __m128i, hi);
        out
    }
}

/// Other targets: the array form.
#[cfg(any(not(target_arch = "x86_64"), amr_nb_arrays))]
pub(crate) use crate::post::filt::residu_block_portable as residu_block;

/// `pred_lt_3or6`'s block of 8 outputs (`pred_lt::block_portable` is the contract and the
/// oracle): wrapping sums 0x4000 + sum_t src[i + t] k[t], the taps in pairs as `pmaddwd`
/// (windows t and t + 1 interleaved against the broadcast pair (k[t], k[t + 1])). Over arrays
/// the pair form went scalar and the per-tap form is `pmullw`/`pmulhw` + unpacks per tap.
#[cfg(all(target_arch = "x86_64", not(amr_nb_arrays)))]
#[inline(always)]
pub(crate) fn pred_block(src: &[i16; 27], k: &[i16; 20]) -> [i32; 8] {
    // The loads below are laid out for these sizes.
    const { assert!(crate::excitation::pred_lt::BLOCK_IN == 27) };
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_madd_epi16, _mm_set1_epi32, _mm_shuffle_epi32,
        _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
    };
    // Loads read 8 i16 at src[t..t + 8] (t <= 19 < 27 - 7) and k[0..8], k[8..16], k[12..20].
    // SAFETY: SSE2 is in the x86_64 baseline; the accesses are in bounds (above).
    unsafe {
        let ld = |p: *const i16| _mm_loadu_si128(p as *const __m128i);
        let (k0, k1, k2) = (
            ld(k.as_ptr()),
            ld(k.as_ptr().add(8)),
            ld(k.as_ptr().add(12)),
        );
        let c = [
            _mm_shuffle_epi32::<0x00>(k0),
            _mm_shuffle_epi32::<0x55>(k0),
            _mm_shuffle_epi32::<0xaa>(k0),
            _mm_shuffle_epi32::<0xff>(k0),
            _mm_shuffle_epi32::<0x00>(k1),
            _mm_shuffle_epi32::<0x55>(k1),
            _mm_shuffle_epi32::<0xaa>(k1),
            _mm_shuffle_epi32::<0xff>(k1),
            _mm_shuffle_epi32::<0xaa>(k2),
            _mm_shuffle_epi32::<0xff>(k2),
        ];
        let (mut lo, mut hi) = (_mm_set1_epi32(0x4000), _mm_set1_epi32(0x4000));
        for (p, &c) in c.iter().enumerate() {
            let (a, b) = (ld(src.as_ptr().add(2 * p)), ld(src.as_ptr().add(2 * p + 1)));
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(a, b), c));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(a, b), c));
        }
        let mut out = [0i32; 8];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, lo);
        _mm_storeu_si128(out.as_mut_ptr().add(4) as *mut __m128i, hi);
        out
    }
}

/// Other targets: the array form.
#[cfg(any(not(target_arch = "x86_64"), amr_nb_arrays))]
pub(crate) use crate::excitation::pred_lt::block_portable as pred_block;

/// `syn_fast`'s blocks of 8 outputs (`filt::syn_blocks_portable` is the contract and the
/// oracle) in SSE2. Per block: the x term and the terms on the 10 outputs before it as 6
/// `pmaddwd` pairs per half; then per output the y[n-1], y[n-2] terms as scalar `imul`s (the
/// chain), and its terms in later outputs (k >= 3) as one `pmaddwd` per half off the chain.
/// Output m reads its lane right after the update of output m - 3, the last one it needs:
/// read from the latest accumulators, the (zero) updates of m - 2 and m - 1 put a `pmaddwd` on
/// the chain (1.2× slower). The outputs and the history stay in registers from block
/// to block (stored as elements and reloaded as vectors they missed store forwarding). Over
/// arrays, LLVM spilled the lanes (2× slower) and scalarised pair-interleaved columns.
#[cfg(all(target_arch = "x86_64", not(amr_nb_arrays)))]
#[inline(always)]
pub(crate) fn syn_blocks(
    t: &crate::post::filt::SynTab,
    old: &[i16; 16],
    x: &[[i16; 8]],
    y: &mut [[i16; 8]],
) -> u32 {
    use crate::post::filt::syn_out_of_range;
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_madd_epi16, _mm_or_si128,
        _mm_packs_epi32, _mm_set1_epi16, _mm_set1_epi32, _mm_shuffle_epi32, _mm_slli_epi32,
        _mm_storeu_si128, _mm_sub_epi32, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
        _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    };
    // Every load and store touches 16 bytes inside an array of at least that size (`[i32; 8]`
    // halves, `[i16; 8]`, `[i16; 16]` halves).
    // SAFETY: SSE2 is in the x86_64 baseline; the accesses are in bounds (above).
    unsafe {
        let ld = |p: *const i32| _mm_loadu_si128(p as *const __m128i);
        let ld16 = |p: *const i16| _mm_loadu_si128(p as *const __m128i);
        let mul = |c: &[i32; 8], h: usize, w: __m128i| _mm_madd_epi16(ld(c.as_ptr().add(h)), w);
        let (one, a0x) = (_mm_set1_epi16(1), _mm_set1_epi32(t.a0x));
        let low = _mm_set1_epi32(0xffff);
        // (u, v) as one i32 lane pair from two broadcasts, for `pmaddwd`.
        let pair =
            |u: __m128i, v: __m128i| _mm_or_si128(_mm_and_si128(u, low), _mm_slli_epi32::<16>(v));
        // w[q]: (old[2q], old[2q + 1]) broadcast
        let (o0, o1) = (ld16(old.as_ptr()), ld16(old.as_ptr().add(8)));
        let mut w = [
            _mm_shuffle_epi32::<0x00>(o0),
            _mm_shuffle_epi32::<0x55>(o0),
            _mm_shuffle_epi32::<0xaa>(o0),
            _mm_shuffle_epi32::<0xff>(o0),
            _mm_shuffle_epi32::<0x00>(o1),
        ];
        let (mut p2, mut p1) = (old[8] as i32, old[9] as i32);
        let mut bad = 0u32;
        for (xb, yo) in x.iter().zip(y) {
            let xv = ld16(xb.as_ptr());
            let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(xv, one), a0x);
            let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(xv, one), a0x);
            for (c, &w) in t.colp[..4].iter().zip(&w[..4]) {
                lo = _mm_sub_epi32(lo, mul(c, 0, w));
                hi = _mm_sub_epi32(hi, mul(c, 4, w));
            }
            // Output 0 doesn't read pair 4 (the previous block's last two outputs: k = 1, 2
            // there, on the chain), so it goes in after output 0's lane is read.
            let lo_all = _mm_sub_epi32(lo, mul(&t.colp[4], 0, w[4]));
            let hi = _mm_sub_epi32(hi, mul(&t.colp[4], 4, w[4]));
            // Output m from its accumulator (in lane 0); returns it broadcast.
            let mut out = |lane0: __m128i| -> __m128i {
                let s = _mm_cvtsi128_si32(lane0);
                let s = s
                    .wrapping_sub(t.a2.wrapping_mul(p2))
                    .wrapping_sub(t.a1.wrapping_mul(p1));
                bad |= syn_out_of_range(s);
                let v = s >> 12;
                (p2, p1) = (p1, v);
                _mm_set1_epi32(v)
            };
            let u = |m: usize| &t.upd[m];
            let b0 = out(lo);
            let lo3 = _mm_sub_epi32(lo_all, mul(u(0), 0, b0));
            let h0 = _mm_sub_epi32(hi, mul(u(0), 4, b0));
            let b1 = out(_mm_shuffle_epi32::<1>(lo_all));
            let h1 = _mm_sub_epi32(h0, mul(u(1), 4, b1));
            let b2 = out(_mm_shuffle_epi32::<2>(lo_all));
            let h2 = _mm_sub_epi32(h1, mul(u(2), 4, b2));
            let b3 = out(_mm_shuffle_epi32::<3>(lo3));
            let h3 = _mm_sub_epi32(h2, mul(u(3), 4, b3));
            let b4 = out(h1);
            let h4 = _mm_sub_epi32(h3, mul(u(4), 4, b4));
            let b5 = out(_mm_shuffle_epi32::<1>(h2));
            let b6 = out(_mm_shuffle_epi32::<2>(h3));
            let b7 = out(_mm_shuffle_epi32::<3>(h4));
            let (l, h) = (_mm_unpacklo_epi32, _mm_unpacklo_epi64);
            let ys = _mm_packs_epi32(h(l(b0, b1), l(b2, b3)), h(l(b4, b5), l(b6, b7)));
            _mm_storeu_si128(yo.as_mut_ptr() as *mut __m128i, ys);
            // next history pairs: (old[8], old[9]), (y0, y1), .., (y6, y7), each from its own
            // outputs (from the packed `ys`, all of them waited for y7)
            w = [w[4], pair(b0, b1), pair(b2, b3), pair(b4, b5), pair(b6, b7)];
        }
        bad
    }
}

/// Other targets: the array form.
#[cfg(any(not(target_arch = "x86_64"), amr_nb_arrays))]
pub(crate) use crate::post::filt::syn_blocks_portable as syn_blocks;

