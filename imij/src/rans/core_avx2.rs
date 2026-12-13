//! Shared AVX2 (`X64V3Token`) 16-lane rANS core primitives (`#![forbid(unsafe_code)]`).
//!
//! Used by Tag 0 adaptive, Tag 1 rANS V2, Tag 4 North-context rANS, `wide.rs`,
//! and `lossy/entropy_avx2.rs`.

use super::core::{HybridUintSpec, Words};
use archmage::prelude::*;

/// Compact 4 KiB byte-shuffle expansion table for 8-lane AVX2 refill.
/// Uses 1-cycle `vpshufb` + 1-cycle `vpmovzxwd` and half the L1d footprint
/// of an 8 KiB `vpermd` rank table.
static EXPAND8: [[u8; 16]; 256] = {
    let mut table = [[0x80u8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut word = 0u8;
        let mut lane = 0usize;
        while lane < 8 {
            if (mask & (1 << lane)) != 0 {
                table[mask][2 * lane] = word;
                table[mask][2 * lane + 1] = word + 1;
                word += 2;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

/// Hybrid-uint decode constants broadcast into AVX2 registers.
#[derive(Clone, Copy)]
pub(crate) struct HybridKAvx2 {
    pub vt: __m256i,
    pub vtm1: __m256i,
    pub dlim_v: __m256i,
    pub dlim_r: __m256i,
    pub mpow: __m256i,
    pub mmask: __m256i,
}

impl HybridKAvx2 {
    #[attune(v3, import_intrinsics)]
    pub(crate) fn from_spec(_t: X64V3Token, s: HybridUintSpec) -> Self {
        Self {
            vt: _mm256_set1_epi32(s.vt as i32),
            vtm1: _mm256_set1_epi32(s.vt as i32 - 1),
            dlim_v: _mm256_set1_epi32(s.dlim_v as i32),
            dlim_r: _mm256_set1_epi32(s.dlim_r as i32),
            mpow: _mm256_set1_epi32(s.mpow as i32),
            mmask: _mm256_set1_epi32(s.mmask as i32),
        }
    }
}

#[attune(v3, import_intrinsics)]
pub(crate) fn ld32(_t: X64V3Token, a: &[u32]) -> __m256i {
    let r: &[u32; 8] = a[..8].try_into().unwrap();
    _mm256_loadu_si256(r)
}

#[attune(v3, import_intrinsics)]
pub(crate) fn st32(_t: X64V3Token, a: &mut [u32], v: __m256i) {
    let r: &mut [u32; 8] = (&mut a[..8]).try_into().unwrap();
    _mm256_storeu_si256(r, v);
}

/// Branchless 8-lane AVX2 rANS renormalization refill from [`Words`].
#[attune(v3, import_intrinsics)]
pub(crate) fn refill(
    _t: X64V3Token,
    x: __m256i,
    need: __m256i,
    w: &Words<'_>,
    wp: &mut usize,
) -> __m256i {
    let m = _mm256_movemask_ps(_mm256_castsi256_ps(need)) as usize;
    let c = w.chunk(*wp);
    let wv: &[u8; 16] = c[..16].try_into().unwrap();
    let packed = _mm_shuffle_epi8(_mm_loadu_si128(wv), _mm_loadu_si128(&EXPAND8[m]));
    let v = _mm256_cvtepu16_epi32(packed);
    *wp += m.count_ones() as usize;
    _mm256_blendv_epi8(x, _mm256_or_si256(_mm256_slli_epi32::<16>(x), v), need)
}

/// Bounds-check-free packed `[u64; 4]` 8-lane software gather (`TBL_LEN` is a power of 2).
#[attune(v3, import_intrinsics)]
pub(crate) fn gather8<const TBL_LEN: usize>(
    _t: X64V3Token,
    dec: &[u32; TBL_LEN],
    ix: __m256i,
) -> __m256i {
    let mut ia = [0u64; 4];
    _mm256_storeu_si256(&mut ia, ix);
    let mut ev = [0u64; 4];
    for j in 0..4 {
        let p = ia[j];
        let lo = dec[(p as usize) & (TBL_LEN - 1)] as u64;
        let hi = dec[((p >> 32) as usize) & (TBL_LEN - 1)] as u64;
        ev[j] = lo | (hi << 32);
    }
    _mm256_loadu_si256(&ev)
}

/// Bounds-check-free packed `[u64; 8]` 16-lane software gather (`TBL_LEN` is a power of 2).
/// Avoids slow `vpextrd`/`vpinsrd` chains and microcoded AVX2 `vpgatherdd`.
#[attune(v3, import_intrinsics)]
pub(crate) fn gather16<const TBL_LEN: usize>(
    _t: X64V3Token,
    dec: &[u32; TBL_LEN],
    i0: __m256i,
    i1: __m256i,
) -> (__m256i, __m256i) {
    let mut ia = [0u64; 8];
    _mm256_storeu_si256(<&mut [u64; 4]>::try_from(&mut ia[..4]).unwrap(), i0);
    _mm256_storeu_si256(<&mut [u64; 4]>::try_from(&mut ia[4..]).unwrap(), i1);
    let mut ev = [0u64; 8];
    for j in 0..8 {
        let p = ia[j];
        let lo = dec[(p as usize) & (TBL_LEN - 1)] as u64;
        let hi = dec[((p >> 32) as usize) & (TBL_LEN - 1)] as u64;
        ev[j] = lo | (hi << 32);
    }
    (
        _mm256_loadu_si256(<&[u64; 4]>::try_from(&ev[..4]).unwrap()),
        _mm256_loadu_si256(<&[u64; 4]>::try_from(&ev[4..]).unwrap()),
    )
}

/// Masked 8-lane rANS state advance + refill at compile-time scale `1 << LOG_M`.
#[attune(v3, import_intrinsics)]
pub(crate) fn token_update<const LOG_M: i32>(
    t: X64V3Token,
    e: __m256i,
    act: __m256i,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut __m256i,
) {
    let zero = _mm256_setzero_si256();
    let m1023 = _mm256_set1_epi32(1023);
    let f = _mm256_add_epi32(_mm256_and_si256(e, m1023), _mm256_set1_epi32(1));
    let bias = _mm256_and_si256(_mm256_srli_epi32::<10>(e), m1023);
    let nx = _mm256_add_epi32(_mm256_mullo_epi32(f, _mm256_srli_epi32::<LOG_M>(*x)), bias);
    let xx = _mm256_blendv_epi8(*x, nx, act);
    let need = _mm256_and_si256(act, _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(xx), zero));
    *x = refill(t, xx, need, w, wp);
}

/// All-active 8-lane rANS state advance + refill at compile-time scale `1 << LOG_M`.
#[attune(v3, import_intrinsics)]
pub(crate) fn token_update_all<const LOG_M: i32>(
    t: X64V3Token,
    e: __m256i,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut __m256i,
) {
    let zero = _mm256_setzero_si256();
    let m1023 = _mm256_set1_epi32(1023);
    let f = _mm256_add_epi32(_mm256_and_si256(e, m1023), _mm256_set1_epi32(1));
    let bias = _mm256_and_si256(_mm256_srli_epi32::<10>(e), m1023);
    let nx = _mm256_add_epi32(_mm256_mullo_epi32(f, _mm256_srli_epi32::<LOG_M>(*x)), bias);
    let need = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(nx), zero);
    *x = refill(t, nx, need, w, wp);
}

/// Masked 8-lane extra-bits pull + hybrid-uint value/run decode.
#[attune(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn extra_phase(
    t: X64V3Token,
    k: &HybridKAvx2,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut __m256i,
    run: &mut __m256i,
    act: __m256i,
    e: __m256i,
) -> __m256i {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let nb = _mm256_srli_epi32::<28>(e);
    let sym = _mm256_and_si256(_mm256_srli_epi32::<20>(e), _mm256_set1_epi32(255));
    let ebits = _mm256_and_si256(*x, _mm256_sub_epi32(_mm256_sllv_epi32(one, nb), one));
    let xx = _mm256_blendv_epi8(*x, _mm256_srlv_epi32(*x, nb), act);
    let need = _mm256_and_si256(act, _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(xx), zero));
    *x = refill(t, xx, need, w, wp);
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let tt = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    let dlim = _mm256_blendv_epi8(k.dlim_v, k.dlim_r, is_run);
    let direct = _mm256_cmpgt_epi32(dlim, tt);
    let hb = _mm256_sllv_epi32(_mm256_or_si256(k.mpow, _mm256_and_si256(tt, k.mmask)), nb);
    let base = _mm256_blendv_epi8(hb, tt, direct);
    let u = _mm256_add_epi32(base, ebits);
    let run_now = _mm256_and_si256(act, is_run);
    *run = _mm256_blendv_epi8(*run, u, run_now);
    _mm256_andnot_si256(run_now, _mm256_and_si256(act, u))
}

/// All-active 8-lane extra-bits pull + hybrid-uint value/run decode.
#[attune(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn extra_phase_all(
    t: X64V3Token,
    k: &HybridKAvx2,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut __m256i,
    run: &mut __m256i,
    e: __m256i,
) -> __m256i {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let nb = _mm256_srli_epi32::<28>(e);
    let sym = _mm256_and_si256(_mm256_srli_epi32::<20>(e), _mm256_set1_epi32(255));
    let ebits = _mm256_and_si256(*x, _mm256_sub_epi32(_mm256_sllv_epi32(one, nb), one));
    let xx = _mm256_srlv_epi32(*x, nb);
    let need = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(xx), zero);
    *x = refill(t, xx, need, w, wp);
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let tt = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    let dlim = _mm256_blendv_epi8(k.dlim_v, k.dlim_r, is_run);
    let direct = _mm256_cmpgt_epi32(dlim, tt);
    let hb = _mm256_sllv_epi32(_mm256_or_si256(k.mpow, _mm256_and_si256(tt, k.mmask)), nb);
    let base = _mm256_blendv_epi8(hb, tt, direct);
    let u = _mm256_add_epi32(base, ebits);
    *run = _mm256_and_si256(is_run, u);
    _mm256_andnot_si256(is_run, u)
}

/// Masked 8-lane hybrid-uint decode when no active lane has extra bits.
#[attune(v3, import_intrinsics)]
pub(crate) fn no_extra(
    _t: X64V3Token,
    k: &HybridKAvx2,
    run: &mut __m256i,
    act: __m256i,
    e: __m256i,
) -> __m256i {
    let sym = _mm256_and_si256(_mm256_srli_epi32::<20>(e), _mm256_set1_epi32(255));
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let u = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    let run_now = _mm256_and_si256(act, is_run);
    *run = _mm256_blendv_epi8(*run, u, run_now);
    _mm256_andnot_si256(run_now, _mm256_and_si256(act, u))
}

/// All-active 8-lane hybrid-uint decode when all lanes have `nb == 0` (top 4 bits of `e` are 0).
#[attune(v3, import_intrinsics)]
pub(crate) fn no_extra_all(
    _t: X64V3Token,
    k: &HybridKAvx2,
    run: &mut __m256i,
    e: __m256i,
) -> __m256i {
    let sym = _mm256_srli_epi32::<20>(e);
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let u = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    *run = _mm256_and_si256(is_run, u);
    _mm256_andnot_si256(is_run, u)
}

/// Computes the bulk all-run skip count `kk` when all 16 lanes are busy (`bm0 & bm1 == 0xFF`).
/// Decrements `r0`/`r1` on in-width lanes and returns `kk`.
#[attune(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn all_run_skip_avx2(
    _t: X64V3Token,
    r0: &mut __m256i,
    r1: &mut __m256i,
    wid0: __m256i,
    wid1: __m256i,
    colv: __m256i,
    inw0: __m256i,
    inw1: __m256i,
    rem_steps: usize,
) -> usize {
    let big = _mm256_set1_epi32(i32::MAX);
    let m0 = _mm256_blendv_epi8(
        big,
        _mm256_min_epu32(*r0, _mm256_sub_epi32(wid0, colv)),
        inw0,
    );
    let m1 = _mm256_blendv_epi8(
        big,
        _mm256_min_epu32(*r1, _mm256_sub_epi32(wid1, colv)),
        inw1,
    );
    let mut mm = [0u32; 8];
    _mm256_storeu_si256(&mut mm, _mm256_min_epu32(m0, m1));
    let kk = (mm.iter().copied().min().unwrap() as usize).min(rem_steps);
    if kk > 0 {
        let kv = _mm256_set1_epi32(kk as i32);
        *r0 = _mm256_sub_epi32(*r0, _mm256_and_si256(kv, inw0));
        *r1 = _mm256_sub_epi32(*r1, _mm256_and_si256(kv, inw1));
    }
    kk
}
