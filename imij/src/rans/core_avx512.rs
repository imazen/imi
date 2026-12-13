//! Shared AVX-512 (`X64V4Token`) 16-lane rANS core primitives (`#![forbid(unsafe_code)]`).
//!
//! All primitives target `X64V4Token` (`v4`) so they inline identically into
//! both `X64V4Token` callers (Tag 0 adaptive, Tag 4 North-context) and
//! `X64V4xToken` callers (Tag 1 rANS V2, via `t4x.v4()`).

use super::core::{HybridUintSpec, NL, RANS_L, Words};
use archmage::prelude::*;

/// Hybrid-uint decode constants broadcast into AVX-512 registers.
#[derive(Clone, Copy)]
pub(crate) struct HybridK512 {
    pub vt: __m512i,
    pub dlim_v: __m512i,
    pub dlim_r: __m512i,
    pub mpow: __m512i,
    pub mmask: __m512i,
}

impl HybridK512 {
    #[attune(v4, import_intrinsics)]
    pub(crate) fn from_spec(_t: X64V4Token, s: HybridUintSpec) -> Self {
        Self {
            vt: _mm512_set1_epi32(s.vt as i32),
            dlim_v: _mm512_set1_epi32(s.dlim_v as i32),
            dlim_r: _mm512_set1_epi32(s.dlim_r as i32),
            mpow: _mm512_set1_epi32(s.mpow as i32),
            mmask: _mm512_set1_epi32(s.mmask as i32),
        }
    }
}

#[attune(v4, import_intrinsics)]
pub(crate) fn ld32(_t: X64V4Token, a: &[u32; NL]) -> __m512i {
    _mm512_loadu_si512(a)
}

/// Single-instruction 16-lane hardware `vpexpandd` renormalization refill.
#[attune(v4, import_intrinsics)]
pub(crate) fn refill512(
    _t: X64V4Token,
    x: __m512i,
    need: __mmask16,
    w: &Words<'_>,
    wp: &mut usize,
) -> __m512i {
    let wv = w.chunk(*wp);
    let v = _mm512_maskz_expand_epi32(need, _mm512_cvtepu16_epi32(_mm256_loadu_si256(wv)));
    *wp += need.count_ones() as usize;
    _mm512_mask_mov_epi32(x, need, _mm512_or_si512(_mm512_slli_epi32::<16>(x), v))
}

/// 16-lane hardware `vpgatherdd` with compile-time power-of-2 table length (zero bounds checks).
#[attune(v4, import_intrinsics)]
pub(crate) fn gather_dec512<const TBL_LEN: usize>(
    t: X64V4Token,
    dec: &[u32; TBL_LEN],
    idx: __m512i,
) -> __m512i {
    use magetypes::simd::generic::u32x16;
    u32x16::<X64V4Token>::gather_wrapping(dec, u32x16::<X64V4Token>::from_raw_t(t, idx)).raw()
}

/// Masked 16-lane AVX-512 complete step finish: rANS token advance + refill +
/// fast-path extra-bits check + hybrid-uint value/run decode.
/// Returns the 16 decoded values (`0` for inactive or run-starting lanes).
#[attune(v4, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_step512<const LOG_M: u32>(
    t: X64V4Token,
    k: &HybridK512,
    e: __m512i,
    act: __mmask16,
    w: &Words<'_>,
    x: &mut __m512i,
    run: &mut __m512i,
    wp: &mut usize,
) -> __m512i {
    let one = _mm512_set1_epi32(1);
    let c1023 = _mm512_set1_epi32(1023);
    let lim = _mm512_set1_epi32(RANS_L as i32);
    let f = _mm512_add_epi32(_mm512_and_si512(e, c1023), one);
    let bias = _mm512_and_si512(_mm512_srli_epi32::<10>(e), c1023);
    let nx = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32::<LOG_M>(*x)), bias);
    let mut xv = _mm512_mask_mov_epi32(*x, act, nx);
    let need = _mm512_mask_cmplt_epu32_mask(act, xv, lim);
    xv = refill512(t, xv, need, w, wp);
    let has_extra: __mmask16 =
        _mm512_mask_test_epi32_mask(act, e, _mm512_set1_epi32(0xF000_0000u32 as i32));
    let val = if has_extra == 0 {
        let sym = _mm512_srli_epi32::<20>(e);
        let run_now: __mmask16 = _mm512_mask_cmpge_epu32_mask(act, sym, k.vt);
        let u = _mm512_mask_sub_epi32(sym, run_now, sym, k.vt);
        *run = _mm512_mask_mov_epi32(*run, run_now, u);
        _mm512_maskz_mov_epi32(act & !run_now, u)
    } else {
        let nb = _mm512_srli_epi32::<28>(e);
        let sym = _mm512_and_si512(_mm512_srli_epi32::<20>(e), _mm512_set1_epi32(255));
        let ebits = _mm512_and_si512(xv, _mm512_sub_epi32(_mm512_sllv_epi32(one, nb), one));
        xv = _mm512_mask_mov_epi32(xv, act, _mm512_srlv_epi32(xv, nb));
        let need = _mm512_mask_cmplt_epu32_mask(act, xv, lim);
        xv = refill512(t, xv, need, w, wp);
        let run_now: __mmask16 = _mm512_mask_cmpge_epu32_mask(act, sym, k.vt);
        let tt = _mm512_mask_sub_epi32(sym, run_now, sym, k.vt);
        let dlim = _mm512_mask_mov_epi32(k.dlim_v, run_now, k.dlim_r);
        let direct: __mmask16 = _mm512_cmplt_epu32_mask(tt, dlim);
        let hb = _mm512_sllv_epi32(_mm512_or_si512(k.mpow, _mm512_and_si512(tt, k.mmask)), nb);
        let base = _mm512_mask_mov_epi32(hb, direct, tt);
        let u = _mm512_add_epi32(base, ebits);
        *run = _mm512_mask_mov_epi32(*run, run_now, u);
        _mm512_maskz_mov_epi32(act & !run_now, u)
    };
    *x = xv;
    val
}

/// Bulk all-run skip on AVX-512: computes the minimum remaining run/width
/// across in-width lanes and decrements `run` by `k`.
#[attune(v4, import_intrinsics)]
pub(crate) fn all_run_skip512(
    _t: X64V4Token,
    run: &mut __m512i,
    widv: __m512i,
    colv: __m512i,
    inw: __mmask16,
    rem_steps: usize,
) -> usize {
    let rem = _mm512_min_epu32(*run, _mm512_sub_epi32(widv, colv));
    let m = _mm512_mask_reduce_min_epu32(inw, rem);
    let k = (m as usize).min(rem_steps);
    if k > 0 {
        *run = _mm512_mask_sub_epi32(*run, inw, *run, _mm512_set1_epi32(k as i32));
    }
    k
}
