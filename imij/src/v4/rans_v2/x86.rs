use super::*;
use archmage::prelude::*;

static LUT_BL_LO: [u8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
static LUT_BL_HI: [u8; 16] = [0, 5, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7];

/// Pre-shifted by `<< 3` (`0, 8, 16, 24, 32, 40, 48, 56`) so `bitlen_clamped7_sh3_u8`
/// accepts any raw saturated `u8` in `0..=255` directly without clamping to 64 or
/// shifting left by 3. When bit 7 is set (`128..=255`), `pshufb(LO, a8)` returns 0
/// while `hi_n = (a8 >> 4) & 15` (`8..=15`) returns 56, so `max(0, 56) = 56`.
static LUT_BL_LO_SH3: [u8; 16] = [0, 8, 16, 16, 24, 24, 24, 24, 32, 32, 32, 32, 32, 32, 32, 32];
static LUT_BL_HI_SH3: [u8; 16] = [
    0, 40, 48, 48, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56,
];

struct K2 {
    cmap: [[u8; 16]; 4],
    vt: __m256i,
    vtm1: __m256i,
    dlim: __m256i,
    mpow: __m256i,
    mmask: __m256i,
}

#[rite(import_intrinsics)]
#[inline(always)]
fn pack16_u8(_t: X64V3Token, a: __m256i, b: __m256i) -> __m128i {
    let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a, b));
    _mm_packus_epi16(
        _mm256_castsi256_si128(p16),
        _mm256_extracti128_si256::<1>(p16),
    )
}

#[rite(import_intrinsics)]
#[inline(always)]
pub(super) fn ld32(_t: X64V3Token, a: &[u32]) -> __m256i {
    let r: &[u32; 8] = a[..8].try_into().unwrap();
    _mm256_loadu_si256(r)
}

#[rite(import_intrinsics)]
#[inline(always)]
fn st32(_t: X64V3Token, a: &mut [u32], v: __m256i) {
    let r: &mut [u32; 8] = (&mut a[..8]).try_into().unwrap();
    _mm256_storeu_si256(r, v);
}

/// 16-lane `bitlen(a8).min(7)` directly in 128-bit SSE from `u8x16` clamped to `<= 64`.
#[rite(import_intrinsics)]
#[inline(always)]
fn bitlen_clamped7_u8(_t: X64V3Token, a8: __m128i) -> __m128i {
    let lo = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_LO), a8);
    let hi_n = _mm_and_si128(_mm_srli_epi16::<4>(a8), _mm_set1_epi8(15));
    let hi = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_HI), hi_n);
    _mm_max_epu8(lo, hi)
}

/// 16-lane `bitlen(a8).min(7) << 3` directly from any raw `u8x16` (`0..=255`).
#[rite(import_intrinsics)]
#[inline(always)]
fn bitlen_clamped7_sh3_u8(_t: X64V3Token, a8: __m128i) -> __m128i {
    let lo = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_LO_SH3), a8);
    let hi_n = _mm_and_si128(_mm_srli_epi16::<4>(a8), _mm_set1_epi8(15));
    let hi = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_HI_SH3), hi_n);
    _mm_max_epu8(lo, hi)
}

/// 16-lane `bitlen(act).min(7)` directly in 128-bit SSE from `u16x16` `act` (0..=1530).
/// Zero float conversion, 6 instructions total for all 16 lanes!
#[rite(import_intrinsics)]
#[inline(always)]
pub(super) fn bitlen_clamped7_u16(t: X64V3Token, act16: __m256i) -> __m128i {
    let clamped = _mm256_min_epu16(act16, _mm256_set1_epi16(64));
    let a8 = _mm_packus_epi16(
        _mm256_castsi256_si128(clamped),
        _mm256_extracti128_si256::<1>(clamped),
    );
    bitlen_clamped7_u8(t, a8)
}

/// 16-lane 64-entry LUT directly from `raw8` (`0..=63` per byte) -> 16 context bytes.
#[rite(import_intrinsics)]
#[inline(always)]
fn lut64_u8(_t: X64V3Token, cmap: &[[u8; 16]; 4], raw8: __m128i) -> __m128i {
    let lo_idx = _mm_and_si128(raw8, _mm_set1_epi8(15));
    let q0 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[0]), lo_idx);
    let q1 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[1]), lo_idx);
    let q2 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[2]), lo_idx);
    let q3 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[3]), lo_idx);
    // Bit 4 -> bit 7 (sign bit for pblendvb); bit 5 -> bit 7.
    let b4 = _mm_slli_epi16::<3>(raw8);
    let b5 = _mm_slli_epi16::<2>(raw8);
    let q01 = _mm_blendv_epi8(q0, q1, b4);
    let q23 = _mm_blendv_epi8(q2, q3, b4);
    _mm_blendv_epi8(q01, q23, b5)
}

/// 16-lane 64-entry LUT directly from `raw8` (`0..=63` per byte) -> `(ctx0, ctx1)`.
#[rite(import_intrinsics)]
#[inline(always)]
fn lut64_from_u8(t: X64V3Token, cmap: &[[u8; 16]; 4], raw8: __m128i) -> (__m256i, __m256i) {
    let res = lut64_u8(t, cmap, raw8);
    (
        _mm256_cvtepu8_epi32(res),
        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(res)),
    )
}

/// Bounds-check-free packed `[u64; 4]` 8-lane software gather (`TBL_LEN` is power of 2).
#[rite(import_intrinsics)]
#[inline(always)]
fn gather8_avx2<const TBL_LEN: usize>(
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

/// Bounds-check-free packed `[u64; 8]` 16-lane software gather (`TBL_LEN` is power of 2).
#[rite(import_intrinsics)]
#[inline(always)]
fn gather16_avx2<const TBL_LEN: usize>(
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

#[rite(import_intrinsics)]
#[inline(always)]
fn token_update<const LOG_M: i32>(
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
    *x = crate::rans::avx2::refill(t, xx, need, w, wp);
}

#[rite(import_intrinsics)]
#[inline(always)]
fn token_update_all<const LOG_M: i32>(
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
    *x = crate::rans::avx2::refill(t, nx, need, w, wp);
}

#[rite(import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn extra_phase(
    t: X64V3Token,
    k: &K2,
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
    *x = crate::rans::avx2::refill(t, xx, need, w, wp);
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let tt = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    let direct = _mm256_cmpgt_epi32(k.dlim, tt);
    let hb = _mm256_sllv_epi32(_mm256_or_si256(k.mpow, _mm256_and_si256(tt, k.mmask)), nb);
    let base = _mm256_blendv_epi8(hb, tt, direct);
    let u = _mm256_add_epi32(base, ebits);
    let run_now = _mm256_and_si256(act, is_run);
    *run = _mm256_blendv_epi8(*run, u, run_now);
    _mm256_andnot_si256(run_now, _mm256_and_si256(act, u))
}

#[rite(import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn extra_phase_all(
    t: X64V3Token,
    k: &K2,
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
    *x = crate::rans::avx2::refill(t, xx, need, w, wp);
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let tt = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    let direct = _mm256_cmpgt_epi32(k.dlim, tt);
    let hb = _mm256_sllv_epi32(_mm256_or_si256(k.mpow, _mm256_and_si256(tt, k.mmask)), nb);
    let base = _mm256_blendv_epi8(hb, tt, direct);
    let u = _mm256_add_epi32(base, ebits);
    *run = _mm256_and_si256(is_run, u);
    _mm256_andnot_si256(is_run, u)
}

#[rite(import_intrinsics)]
#[inline(always)]
fn no_extra(_t: X64V3Token, k: &K2, run: &mut __m256i, act: __m256i, e: __m256i) -> __m256i {
    let sym = _mm256_and_si256(_mm256_srli_epi32::<20>(e), _mm256_set1_epi32(255));
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let u = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    let run_now = _mm256_and_si256(act, is_run);
    *run = _mm256_blendv_epi8(*run, u, run_now);
    _mm256_andnot_si256(run_now, _mm256_and_si256(act, u))
}

#[rite(import_intrinsics)]
#[inline(always)]
fn no_extra_all(_t: X64V3Token, k: &K2, run: &mut __m256i, e: __m256i) -> __m256i {
    let sym = _mm256_srli_epi32::<20>(e);
    let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
    let u = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
    *run = _mm256_and_si256(is_run, u);
    _mm256_andnot_si256(is_run, u)
}

struct Inst2<'a, 'w, const TBL_LEN: usize> {
    k: K2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    x0: __m256i,
    x1: __m256i,
    r0: __m256i,
    r1: __m256i,
    w8: __m128i,
    wp: usize,
    xi: usize,
    row: usize,
}

#[rite(import_intrinsics)]
#[inline(always)]
fn inst2<'a, 'w, const TBL_LEN: usize>(
    t: X64V3Token,
    md: &'a DecModelV2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    st: &LaneStateV2,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    row: usize,
) -> Inst2<'a, 'w, TBL_LEN> {
    let cmap: [[u8; 16]; 4] =
        core::array::from_fn(|q| md.ctx_map[q * 16..(q + 1) * 16].try_into().unwrap());
    Inst2 {
        k: K2 {
            cmap,
            vt: _mm256_set1_epi32(md.vt as i32),
            vtm1: _mm256_set1_epi32(md.vt as i32 - 1),
            dlim: _mm256_set1_epi32(1 << md.k_low),
            mpow: _mm256_set1_epi32(4),
            mmask: _mm256_set1_epi32(3),
        },
        dec,
        w,
        prev,
        cross,
        x0: ld32(t, &st.x[..8]),
        x1: ld32(t, &st.x[8..]),
        r0: ld32(t, &st.run[..8]),
        r1: ld32(t, &st.run[8..]),
        w8: _mm_setzero_si128(),
        wp: st.wp,
        xi: 0,
        row,
    }
}

#[rite(import_intrinsics)]
#[inline(always)]
fn finish2<const TBL_LEN: usize>(t: X64V3Token, i: &Inst2<'_, '_, TBL_LEN>, st: &mut LaneStateV2) {
    st32(t, &mut st.x[..8], i.x0);
    st32(t, &mut st.x[8..], i.x1);
    st32(t, &mut st.run[..8], i.r0);
    st32(t, &mut st.run[8..], i.r1);
    st.wp = i.wp;
}

/// Interior `Grid3Res` raw class (`0..=63` per byte in `__m128i`) for `row > 0`
/// (`x >= 1` and `x + 1 < widths[l]` for all 16 lanes), specialized on `HAS_CROSS`.
#[rite(import_intrinsics)]
#[inline(always)]
fn grid3res_inner_row_gt0_u8<const HAS_CROSS: bool>(
    t: X64V3Token,
    x: usize,
    w8: __m128i,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> __m128i {
    let c1_8 = _mm_set1_epi8(1);
    let c2_8 = _mm_set1_epi8(2);
    let c4_8 = _mm_set1_epi8(4);

    let un8 = _mm_loadu_si128(&prev[x]);
    let unw8 = _mm_loadu_si128(&prev[x - 1]);
    let une8 = _mm_loadu_si128(&prev[x + 1]);
    let bs_sat = _mm_adds_epu8(w8, un8);
    let diag_sat = _mm_adds_epu8(unw8, une8);
    let act_sat = _mm_adds_epu8(_mm_adds_epu8(bs_sat, bs_sat), diag_sat);
    let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);
    let cr4 = if HAS_CROSS {
        let sign8 = _mm_set1_epi8(0x80u8 as i8);
        let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
        let c8 = _mm_loadu_si128(&cross.unwrap()[x]);
        let gt2 = _mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8);
        _mm_and_si128(gt2, c4_8)
    } else {
        let diag16 = _mm256_add_epi16(_mm256_cvtepu8_epi16(unw8), _mm256_cvtepu8_epi16(une8));
        let bs16 = _mm256_add_epi16(_mm256_cvtepu8_epi16(w8), _mm256_cvtepu8_epi16(un8));
        let gt16 = _mm256_cmpgt_epi16(diag16, _mm256_add_epi16(bs16, _mm256_set1_epi16(2)));
        let gt8 = _mm_packs_epi16(
            _mm256_castsi256_si128(gt16),
            _mm256_extracti128_si256::<1>(gt16),
        );
        _mm_and_si128(gt8, c4_8)
    };
    let sw2 = _mm_and_si128(_mm_add_epi8(w8, w8), c2_8);
    let sn1 = _mm_and_si128(un8, c1_8);
    _mm_or_si128(_mm_or_si128(act_sh3, cr4), _mm_or_si128(sw2, sn1))
}

/// Compute 16-lane `Grid3Res` raw class (`0..=63` per byte in `__m128i`) for interior columns
/// (`x >= 1` and `x + 1 < widths[l]` for all 16 lanes). Shared with AVX-512 path.
#[rite(import_intrinsics)]
#[inline(always)]
pub(super) fn grid3res_inner_u8(
    t: X64V3Token,
    row: usize,
    x: usize,
    w8: __m128i,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> __m128i {
    if row > 0 {
        if cross.is_some() {
            grid3res_inner_row_gt0_u8::<true>(t, x, w8, prev, cross)
        } else {
            grid3res_inner_row_gt0_u8::<false>(t, x, w8, prev, None)
        }
    } else {
        let c2_8 = _mm_set1_epi8(2);
        let c4_8 = _mm_set1_epi8(4);
        let bs2 = _mm_adds_epu8(w8, w8);
        let act_sat = _mm_adds_epu8(bs2, bs2);
        let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);
        let cr4 = if let Some(cr) = cross {
            let sign8 = _mm_set1_epi8(0x80u8 as i8);
            let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
            let c8 = _mm_loadu_si128(&cr[x]);
            let gt2 = _mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8);
            _mm_and_si128(gt2, c4_8)
        } else {
            _mm_setzero_si128()
        };
        let sw2 = _mm_and_si128(_mm_add_epi8(w8, w8), c2_8);
        _mm_or_si128(_mm_or_si128(act_sh3, cr4), sw2)
    }
}

/// General step for edge columns (`x == 0`, `x >= min_w - 1`), `row == 0`, or all-run skip.
#[rite(import_intrinsics)]
fn step_slow<const LOG_M: i32, const TBL_LEN: usize>(
    t: X64V3Token,
    i: &mut Inst2<'_, '_, TBL_LEN>,
    wid0: __m256i,
    wid1: __m256i,
    lw: usize,
    out: &mut [[u8; NL]],
) {
    let zero = _mm256_setzero_si256();
    let zero8 = _mm_setzero_si128();
    let ones = _mm256_set1_epi32(-1);
    let m_mask = _mm256_set1_epi32(((1u32 << LOG_M) - 1) as i32);
    let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
    let (row, x) = (i.row, i.xi);
    let colv = _mm256_set1_epi32(x as i32);
    let inw0 = _mm256_cmpgt_epi32(wid0, colv);
    let inw1 = _mm256_cmpgt_epi32(wid1, colv);
    let inr0 = _mm256_and_si256(_mm256_cmpgt_epi32(i.r0, zero), inw0);
    let inr1 = _mm256_and_si256(_mm256_cmpgt_epi32(i.r1, zero), inw1);
    let idle0 = _mm256_or_si256(inr0, _mm256_andnot_si256(inw0, ones));
    let idle1 = _mm256_or_si256(inr1, _mm256_andnot_si256(inw1, ones));
    let bm0 = _mm256_movemask_ps(_mm256_castsi256_ps(idle0));
    let bm1 = _mm256_movemask_ps(_mm256_castsi256_ps(idle1));

    if (bm0 & bm1) == 0xFF {
        let big = _mm256_set1_epi32(i32::MAX);
        let m0 = _mm256_blendv_epi8(
            big,
            _mm256_min_epu32(i.r0, _mm256_sub_epi32(wid0, colv)),
            inw0,
        );
        let m1 = _mm256_blendv_epi8(
            big,
            _mm256_min_epu32(i.r1, _mm256_sub_epi32(wid1, colv)),
            inw1,
        );
        let mut mm = [0u32; 8];
        _mm256_storeu_si256(&mut mm, _mm256_min_epu32(m0, m1));
        let kk = (mm.iter().copied().min().unwrap() as usize).min(lw - x);
        if kk > 0 {
            let kv = _mm256_set1_epi32(kk as i32);
            i.r0 = _mm256_sub_epi32(i.r0, _mm256_and_si256(kv, inw0));
            i.r1 = _mm256_sub_epi32(i.r1, _mm256_and_si256(kv, inw1));
            for step_row in &mut out[x..x + kk] {
                *step_row = [0u8; NL];
            }
            i.w8 = zero8;
            i.xi += kk;
            return;
        }
    }

    i.r0 = _mm256_add_epi32(i.r0, inr0);
    i.r1 = _mm256_add_epi32(i.r1, inr1);
    let a0 = _mm256_andnot_si256(inr0, inw0);
    let a1 = _mm256_andnot_si256(inr1, inw1);

    let (un8, unw8, une8) = if row > 0 {
        let n8 = _mm_loadu_si128(&i.prev[x]);
        let nw8 = if x > 0 {
            _mm_loadu_si128(&i.prev[x - 1])
        } else {
            n8
        };
        let x_next = (x + 1).min(lw - 1);
        let ne_raw = _mm_loadu_si128(&i.prev[x_next]);
        let next_col = _mm256_set1_epi32((x + 1) as i32);
        let hm0 = _mm256_cmpgt_epi32(wid0, next_col);
        let hm1 = _mm256_cmpgt_epi32(wid1, next_col);
        let hm16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(hm0, hm1));
        let hm8 = _mm_packs_epi16(
            _mm256_castsi256_si128(hm16),
            _mm256_extracti128_si256::<1>(hm16),
        );
        (n8, nw8, _mm_blendv_epi8(n8, ne_raw, hm8))
    } else {
        (zero8, zero8, zero8)
    };

    let uw8 = if x > 0 { i.w8 } else { zero8 };
    let w16 = _mm256_cvtepu8_epi16(uw8);
    let un16 = _mm256_cvtepu8_epi16(un8);
    let bs16 = match (x > 0, row > 0) {
        (true, true) => _mm256_add_epi16(w16, un16),
        (true, false) => _mm256_add_epi16(w16, w16),
        (false, true) => _mm256_add_epi16(un16, un16),
        (false, false) => zero,
    };
    let diag16 = _mm256_add_epi16(_mm256_cvtepu8_epi16(unw8), _mm256_cvtepu8_epi16(une8));
    let act16 = _mm256_add_epi16(_mm256_slli_epi16::<1>(bs16), diag16);
    let act8 = bitlen_clamped7_u16(t, act16);

    let c1_8 = _mm_set1_epi8(1);
    let c2_8 = _mm_set1_epi8(2);
    let c4_8 = _mm_set1_epi8(4);
    let cr4 = if let Some(cr) = i.cross {
        let sign8 = _mm_set1_epi8(0x80u8 as i8);
        let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
        let c8 = _mm_loadu_si128(&cr[x]);
        _mm_and_si128(_mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8), c4_8)
    } else {
        let thr16 = _mm256_add_epi16(_mm256_add_epi16(w16, un16), _mm256_set1_epi16(2));
        let gt16 = _mm256_cmpgt_epi16(diag16, thr16);
        let gt8 = _mm_packs_epi16(
            _mm256_castsi256_si128(gt16),
            _mm256_extracti128_si256::<1>(gt16),
        );
        _mm_and_si128(gt8, c4_8)
    };
    let sw2 = _mm_and_si128(_mm_add_epi8(uw8, uw8), c2_8);
    let sn1 = _mm_and_si128(un8, c1_8);
    let raw8 = _mm_or_si128(
        _mm_or_si128(_mm_slli_epi16::<3>(act8), cr4),
        _mm_or_si128(sw2, sn1),
    );

    let (w0, w1) = if bm0 == 0xFF {
        let ctx = lut64_u8(t, &i.k.cmap, raw8);
        let ctx1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(ctx));
        let idx1 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx1),
            _mm256_and_si256(i.x1, m_mask),
        );
        let e1 = gather8_avx2::<TBL_LEN>(t, i.dec, idx1);
        token_update::<LOG_M>(t, e1, a1, i.w, &mut i.wp, &mut i.x1);
        let v1 = if _mm256_testz_si256(_mm256_and_si256(e1, a1), hi_mask) != 0 {
            no_extra(t, &i.k, &mut i.r1, a1, e1)
        } else {
            extra_phase(t, &i.k, i.w, &mut i.wp, &mut i.x1, &mut i.r1, a1, e1)
        };
        (zero, v1)
    } else if bm1 == 0xFF {
        let ctx = lut64_u8(t, &i.k.cmap, raw8);
        let ctx0 = _mm256_cvtepu8_epi32(ctx);
        let idx0 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx0),
            _mm256_and_si256(i.x0, m_mask),
        );
        let e0 = gather8_avx2::<TBL_LEN>(t, i.dec, idx0);
        token_update::<LOG_M>(t, e0, a0, i.w, &mut i.wp, &mut i.x0);
        let v0 = if _mm256_testz_si256(_mm256_and_si256(e0, a0), hi_mask) != 0 {
            no_extra(t, &i.k, &mut i.r0, a0, e0)
        } else {
            extra_phase(t, &i.k, i.w, &mut i.wp, &mut i.x0, &mut i.r0, a0, e0)
        };
        (v0, zero)
    } else {
        let (ctx0, ctx1) = lut64_from_u8(t, &i.k.cmap, raw8);
        let idx0 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx0),
            _mm256_and_si256(i.x0, m_mask),
        );
        let idx1 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx1),
            _mm256_and_si256(i.x1, m_mask),
        );
        let (e0, e1) = gather16_avx2::<TBL_LEN>(t, i.dec, idx0, idx1);
        token_update::<LOG_M>(t, e0, a0, i.w, &mut i.wp, &mut i.x0);
        token_update::<LOG_M>(t, e1, a1, i.w, &mut i.wp, &mut i.x1);
        let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
        if _mm256_testz_si256(hi, hi_mask) != 0 {
            (
                no_extra(t, &i.k, &mut i.r0, a0, e0),
                no_extra(t, &i.k, &mut i.r1, a1, e1),
            )
        } else {
            (
                extra_phase(t, &i.k, i.w, &mut i.wp, &mut i.x0, &mut i.r0, a0, e0),
                extra_phase(t, &i.k, i.w, &mut i.wp, &mut i.x1, &mut i.r1, a1, e1),
            )
        }
    };
    let w8 = pack16_u8(t, w0, w1);
    _mm_storeu_si128(&mut out[x], w8);
    i.w8 = w8;
    i.xi = x + 1;
}

/// Hot-loop macro for interior columns (`row > 0`, `1 <= x < min_w - 1`):
/// all 16 lanes are guaranteed in-width AND have valid `prev[x-1]` and `prev[x+1]`.
/// Includes fast 8-lane half-skip (`bm0 == 0xFF` / `bm1 == 0xFF`) without breaking 2-way lockstep.
macro_rules! avx2_step_inner {
    ($t:expr, $inst:expr, $wid0:expr, $wid1:expr, $lw:expr, $out_c:expr, $log_m:expr, $tbl_len:expr, $has_cross:expr) => {{
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi32(-1);
        let m_mask = _mm256_set1_epi32(((1u32 << $log_m) - 1) as i32);
        let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
        let or_r = _mm256_or_si256($inst.r0, $inst.r1);
        if _mm256_testz_si256(or_r, or_r) != 0 {
            let x = $inst.xi;
            let raw8 =
                grid3res_inner_row_gt0_u8::<$has_cross>($t, x, $inst.w8, $inst.prev, $inst.cross);
            let (ctx0, ctx1) = lut64_from_u8($t, &$inst.k.cmap, raw8);
            let i0 = _mm256_or_si256(
                _mm256_slli_epi32::<$log_m>(ctx0),
                _mm256_and_si256($inst.x0, m_mask),
            );
            let i1 = _mm256_or_si256(
                _mm256_slli_epi32::<$log_m>(ctx1),
                _mm256_and_si256($inst.x1, m_mask),
            );
            let (e0, e1) = gather16_avx2::<$tbl_len>($t, $inst.dec, i0, i1);
            token_update_all::<$log_m>($t, e0, $inst.w, &mut $inst.wp, &mut $inst.x0);
            token_update_all::<$log_m>($t, e1, $inst.w, &mut $inst.wp, &mut $inst.x1);
            let hi = _mm256_or_si256(e0, e1);
            let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
                (
                    no_extra_all($t, &$inst.k, &mut $inst.r0, e0),
                    no_extra_all($t, &$inst.k, &mut $inst.r1, e1),
                )
            } else {
                (
                    extra_phase_all(
                        $t,
                        &$inst.k,
                        $inst.w,
                        &mut $inst.wp,
                        &mut $inst.x0,
                        &mut $inst.r0,
                        e0,
                    ),
                    extra_phase_all(
                        $t,
                        &$inst.k,
                        $inst.w,
                        &mut $inst.wp,
                        &mut $inst.x1,
                        &mut $inst.r1,
                        e1,
                    ),
                )
            };
            let w8 = pack16_u8($t, w0, w1);
            _mm_storeu_si128(&mut $out_c[x], w8);
            $inst.w8 = w8;
            $inst.xi = x + 1;
        } else {
            let in_r0 = _mm256_cmpgt_epi32($inst.r0, zero);
            let in_r1 = _mm256_cmpgt_epi32($inst.r1, zero);
            let bm0 = _mm256_movemask_ps(_mm256_castsi256_ps(in_r0));
            let bm1 = _mm256_movemask_ps(_mm256_castsi256_ps(in_r1));
            if (bm0 & bm1) == 0xFF {
                step_slow::<$log_m, $tbl_len>($t, &mut $inst, $wid0, $wid1, $lw, $out_c);
            } else {
                $inst.r0 = _mm256_add_epi32($inst.r0, in_r0);
                $inst.r1 = _mm256_add_epi32($inst.r1, in_r1);
                let x = $inst.xi;
                let raw8 = grid3res_inner_row_gt0_u8::<$has_cross>(
                    $t,
                    x,
                    $inst.w8,
                    $inst.prev,
                    $inst.cross,
                );
                let (w0, w1) = if bm0 == 0xFF {
                    let a1 = _mm256_xor_si256(in_r1, ones);
                    let ctx = lut64_u8($t, &$inst.k.cmap, raw8);
                    let ctx1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(ctx));
                    let i1 = _mm256_or_si256(
                        _mm256_slli_epi32::<$log_m>(ctx1),
                        _mm256_and_si256($inst.x1, m_mask),
                    );
                    let e1 = gather8_avx2::<$tbl_len>($t, $inst.dec, i1);
                    token_update::<$log_m>($t, e1, a1, $inst.w, &mut $inst.wp, &mut $inst.x1);
                    let v1 = if _mm256_testz_si256(_mm256_and_si256(e1, a1), hi_mask) != 0 {
                        no_extra($t, &$inst.k, &mut $inst.r1, a1, e1)
                    } else {
                        extra_phase(
                            $t,
                            &$inst.k,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x1,
                            &mut $inst.r1,
                            a1,
                            e1,
                        )
                    };
                    (zero, v1)
                } else if bm1 == 0xFF {
                    let a0 = _mm256_xor_si256(in_r0, ones);
                    let ctx = lut64_u8($t, &$inst.k.cmap, raw8);
                    let ctx0 = _mm256_cvtepu8_epi32(ctx);
                    let i0 = _mm256_or_si256(
                        _mm256_slli_epi32::<$log_m>(ctx0),
                        _mm256_and_si256($inst.x0, m_mask),
                    );
                    let e0 = gather8_avx2::<$tbl_len>($t, $inst.dec, i0);
                    token_update::<$log_m>($t, e0, a0, $inst.w, &mut $inst.wp, &mut $inst.x0);
                    let v0 = if _mm256_testz_si256(_mm256_and_si256(e0, a0), hi_mask) != 0 {
                        no_extra($t, &$inst.k, &mut $inst.r0, a0, e0)
                    } else {
                        extra_phase(
                            $t,
                            &$inst.k,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x0,
                            &mut $inst.r0,
                            a0,
                            e0,
                        )
                    };
                    (v0, zero)
                } else {
                    let a0 = _mm256_xor_si256(in_r0, ones);
                    let a1 = _mm256_xor_si256(in_r1, ones);
                    let (ctx0, ctx1) = lut64_from_u8($t, &$inst.k.cmap, raw8);
                    let i0 = _mm256_or_si256(
                        _mm256_slli_epi32::<$log_m>(ctx0),
                        _mm256_and_si256($inst.x0, m_mask),
                    );
                    let i1 = _mm256_or_si256(
                        _mm256_slli_epi32::<$log_m>(ctx1),
                        _mm256_and_si256($inst.x1, m_mask),
                    );
                    let (e0, e1) = gather16_avx2::<$tbl_len>($t, $inst.dec, i0, i1);
                    token_update::<$log_m>($t, e0, a0, $inst.w, &mut $inst.wp, &mut $inst.x0);
                    token_update::<$log_m>($t, e1, a1, $inst.w, &mut $inst.wp, &mut $inst.x1);
                    let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
                    if _mm256_testz_si256(hi, hi_mask) != 0 {
                        (
                            no_extra($t, &$inst.k, &mut $inst.r0, a0, e0),
                            no_extra($t, &$inst.k, &mut $inst.r1, a1, e1),
                        )
                    } else {
                        (
                            extra_phase(
                                $t,
                                &$inst.k,
                                $inst.w,
                                &mut $inst.wp,
                                &mut $inst.x0,
                                &mut $inst.r0,
                                a0,
                                e0,
                            ),
                            extra_phase(
                                $t,
                                &$inst.k,
                                $inst.w,
                                &mut $inst.wp,
                                &mut $inst.x1,
                                &mut $inst.r1,
                                a1,
                                e1,
                            ),
                        )
                    }
                };
                let w8 = pack16_u8($t, w0, w1);
                _mm_storeu_si128(&mut $out_c[x], w8);
                $inst.w8 = w8;
                $inst.xi = x + 1;
            }
        }
    }};
}

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row_avx2<const LOG_M: i32, const TBL_LEN: usize, const HAS_CROSS: bool>(
    t: X64V3Token,
    md: &DecModelV2,
    dec: &[u32; TBL_LEN],
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
    let mut a = inst2(t, md, dec, words, st, prev, cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, out);
        }
        finish2(t, &a, st);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, out);
    }
    while a.xi < inner_w {
        avx2_step_inner!(t, a, wid0, wid1, lw, out, LOG_M, TBL_LEN, HAS_CROSS);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, out);
    }
    finish2(t, &a, st);
}

/// Lockstep 2-slot AVX2 row decoder (R' and B' sharing `cross = Some(G)`, or G and A).
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row2_avx2<const LOG_M: i32, const TBL_LEN: usize, const HAS_CROSS: bool>(
    t: X64V3Token,
    md: [&DecModelV2; 2],
    dec: [&[u32; TBL_LEN]; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneStateV2; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut [[u8; NL]]; 2],
) {
    let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
    let [sa, sb] = st;
    let [oa, ob] = out;
    let mut a = inst2(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
    let mut b = inst2(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, wid0, wid1, lw, ob);
        }
        finish2(t, &a, sa);
        finish2(t, &b, sb);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut b, wid0, wid1, lw, ob);
    }
    while a.xi < inner_w && b.xi < inner_w {
        avx2_step_inner!(t, a, wid0, wid1, lw, oa, LOG_M, TBL_LEN, HAS_CROSS);
        avx2_step_inner!(t, b, wid0, wid1, lw, ob, LOG_M, TBL_LEN, HAS_CROSS);
    }
    while a.xi < inner_w {
        avx2_step_inner!(t, a, wid0, wid1, lw, oa, LOG_M, TBL_LEN, HAS_CROSS);
    }
    while b.xi < inner_w {
        avx2_step_inner!(t, b, wid0, wid1, lw, ob, LOG_M, TBL_LEN, HAS_CROSS);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut b, wid0, wid1, lw, ob);
    }
    finish2(t, &a, sa);
    finish2(t, &b, sb);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_row_avx2_dispatch(
    t: X64V3Token,
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    macro_rules! go {
        ($lm:expr, $len:expr) => {{
            let dec: &[u32; $len] = md.dec.as_ref().try_into().unwrap();
            if cross.is_some() {
                decode_row_avx2::<$lm, $len, true>(
                    t, md, dec, words, st, widths, lw, row, prev, cross, out,
                );
            } else {
                decode_row_avx2::<$lm, $len, false>(
                    t, md, dec, words, st, widths, lw, row, prev, None, out,
                );
            }
        }};
    }
    match (md.log_m, md.dec.len()) {
        (8, 1024) => go!(8, 1024),
        (8, 2048) => go!(8, 2048),
        (8, 4096) => go!(8, 4096),
        (9, 2048) => go!(9, 2048),
        (9, 4096) => go!(9, 4096),
        _ => go!(9, 8192),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_row2_avx2_dispatch(
    t: X64V3Token,
    md: [&DecModelV2; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneStateV2; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut [[u8; NL]]; 2],
) {
    macro_rules! go2 {
        ($lm:expr, $len:expr) => {{
            let d0: &[u32; $len] = md[0].dec.as_ref().try_into().unwrap();
            let d1: &[u32; $len] = md[1].dec.as_ref().try_into().unwrap();
            if cross.is_some() {
                decode_row2_avx2::<$lm, $len, true>(
                    t,
                    md,
                    [d0, d1],
                    words,
                    st,
                    widths,
                    lw,
                    row,
                    prev,
                    cross,
                    out,
                );
            } else {
                decode_row2_avx2::<$lm, $len, false>(
                    t,
                    md,
                    [d0, d1],
                    words,
                    st,
                    widths,
                    lw,
                    row,
                    prev,
                    None,
                    out,
                );
            }
        }};
    }
    match (md[0].log_m, md[0].dec.len()) {
        (8, 1024) => go2!(8, 1024),
        (8, 2048) => go2!(8, 2048),
        (8, 4096) => go2!(8, 4096),
        (9, 2048) => go2!(9, 2048),
        (9, 4096) => go2!(9, 4096),
        _ => go2!(9, 8192),
    }
}
