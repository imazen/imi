//! Tag 1 (`rans_v2`) AVX2 (`X64V3Token`) 16-lane row decoders built on
//! [`crate::rans::core_avx2`] (`#[attune]` only).

use super::*;
use crate::rans::core_avx2::{
    HybridKAvx2, all_run_skip_avx2, extra_phase, extra_phase_all, gather8, gather16, ld32,
    no_extra, no_extra_all, st32, token_update, token_update_all,
};
use archmage::prelude::*;

static LUT_BL_LO: [u8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
static LUT_BL_HI: [u8; 16] = [0, 5, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7];

/// Pre-shifted by `<< 3` (`0, 8, 16, 24, 32, 40, 48, 56`) so `bitlen_clamped7_sh3_u8`
/// accepts any raw saturated `u8` in `0..=255` directly without clamping to 64 or
/// shifting left by 3.
static LUT_BL_LO_SH3: [u8; 16] = [0, 8, 16, 16, 24, 24, 24, 24, 32, 32, 32, 32, 32, 32, 32, 32];
static LUT_BL_HI_SH3: [u8; 16] = [
    0, 40, 48, 48, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56,
];

#[attune(v3, import_intrinsics)]
fn pack16_u8(_t: X64V3Token, a: __m256i, b: __m256i) -> __m128i {
    let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a, b));
    _mm_packus_epi16(
        _mm256_castsi256_si128(p16),
        _mm256_extracti128_si256::<1>(p16),
    )
}

#[attune(v3, import_intrinsics)]
fn store_row_avx2<const IS_U16: bool>(
    t: X64V3Token,
    w0: __m256i,
    w1: __m256i,
    sh128: __m128i,
    x: usize,
    out: &mut OutRow<'_>,
) -> __m128i {
    let w8 = if IS_U16 {
        let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(w0, w1));
        _mm256_storeu_si256(&mut out.raw16[x], p16);
        let sh16 = _mm256_min_epu16(_mm256_srl_epi16(p16, sh128), _mm256_set1_epi16(255));
        _mm_packus_epi16(
            _mm256_castsi256_si128(sh16),
            _mm256_extracti128_si256::<1>(sh16),
        )
    } else {
        pack16_u8(t, w0, w1)
    };
    _mm_storeu_si128(&mut out.ctx8[x], w8);
    w8
}

/// 16-lane `bitlen(a8).min(7)` directly in 128-bit SSE from `u8x16` clamped to `<= 64`.
#[attune(v3, import_intrinsics)]
fn bitlen_clamped7_u8(_t: X64V3Token, a8: __m128i) -> __m128i {
    let lo = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_LO), a8);
    let hi_n = _mm_and_si128(_mm_srli_epi16::<4>(a8), _mm_set1_epi8(15));
    let hi = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_HI), hi_n);
    _mm_max_epu8(lo, hi)
}

/// 16-lane `bitlen(a8).min(7) << 3` directly from any raw `u8x16` (`0..=255`).
#[attune(v3, import_intrinsics)]
pub(super) fn bitlen_clamped7_sh3_u8(_t: X64V3Token, a8: __m128i) -> __m128i {
    let lo = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_LO_SH3), a8);
    let hi_n = _mm_and_si128(_mm_srli_epi16::<4>(a8), _mm_set1_epi8(15));
    let hi = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_HI_SH3), hi_n);
    _mm_max_epu8(lo, hi)
}

/// 16-lane `bitlen(act).min(7)` directly in 128-bit SSE from `u16x16` `act` (0..=1530).
#[attune(v3, import_intrinsics)]
fn bitlen_clamped7_u16(t: X64V3Token, act16: __m256i) -> __m128i {
    let clamped = _mm256_min_epu16(act16, _mm256_set1_epi16(64));
    let a8 = _mm_packus_epi16(
        _mm256_castsi256_si128(clamped),
        _mm256_extracti128_si256::<1>(clamped),
    );
    bitlen_clamped7_u8(t, a8)
}

/// 16-lane 64-entry LUT directly from `raw8` (`0..=63` per byte) -> 16 context bytes.
#[attune(v3, import_intrinsics)]
fn lut64_u8(_t: X64V3Token, cmap: &[[u8; 16]; 4], raw8: __m128i) -> __m128i {
    let lo_idx = _mm_and_si128(raw8, _mm_set1_epi8(15));
    let q0 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[0]), lo_idx);
    let q1 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[1]), lo_idx);
    let q2 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[2]), lo_idx);
    let q3 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[3]), lo_idx);
    let b4 = _mm_slli_epi16::<3>(raw8);
    let b5 = _mm_slli_epi16::<2>(raw8);
    let q01 = _mm_blendv_epi8(q0, q1, b4);
    let q23 = _mm_blendv_epi8(q2, q3, b4);
    _mm_blendv_epi8(q01, q23, b5)
}

/// 16-lane 64-entry LUT directly from `raw8` (`0..=63` per byte) -> `(ctx0, ctx1)`.
#[attune(v3, import_intrinsics)]
fn lut64_from_u8(t: X64V3Token, cmap: &[[u8; 16]; 4], raw8: __m128i) -> (__m256i, __m256i) {
    let res = lut64_u8(t, cmap, raw8);
    (
        _mm256_cvtepu8_epi32(res),
        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(res)),
    )
}

struct Inst2<'a, 'w, const TBL_LEN: usize> {
    cmap: [[u8; 16]; 4],
    hk: HybridKAvx2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    sh128: __m128i,
    x0: __m256i,
    x1: __m256i,
    r0: __m256i,
    r1: __m256i,
    w8: __m128i,
    wp: usize,
    xi: usize,
    row: usize,
}

#[attune(v3, import_intrinsics)]
fn inst2<'a, 'w, const TBL_LEN: usize>(
    t: X64V3Token,
    md: &'a DecModelV2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    st: &LaneState,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    row: usize,
) -> Inst2<'a, 'w, TBL_LEN> {
    let cmap: [[u8; 16]; 4] =
        core::array::from_fn(|q| md.ctx_map[q * 16..(q + 1) * 16].try_into().unwrap());
    let spec = HybridUintSpec::new(md.vt, u32::from(md.k_low), u32::from(md.k_low), 2);
    Inst2 {
        cmap,
        hk: HybridKAvx2::from_spec(t, spec),
        dec,
        w,
        prev,
        cross,
        sh128: _mm_cvtsi32_si128(i32::from(md.ctx_shift)),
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

#[attune(v3, import_intrinsics)]
fn finish2<const TBL_LEN: usize>(t: X64V3Token, i: &Inst2<'_, '_, TBL_LEN>, st: &mut LaneState) {
    st32(t, &mut st.x[..8], i.x0);
    st32(t, &mut st.x[8..], i.x1);
    st32(t, &mut st.run[..8], i.r0);
    st32(t, &mut st.run[8..], i.r1);
    st.wp = i.wp;
}

/// Interior `Grid3Res` raw class (`0..=63` per byte in `__m128i`) for `row > 0`
/// (`x >= 1` and `x + 1 < widths[l]` for all 16 lanes).
#[attune(v3, import_intrinsics)]
fn grid3res_inner_row_gt0_u8(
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
    let cr4 = if let Some(cr) = cross {
        let sign8 = _mm_set1_epi8(0x80u8 as i8);
        let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
        let c8 = _mm_loadu_si128(&cr[x]);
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

/// Const-specialized wrapper of `grid3res_inner_row_gt0_u8` for hot lockstep loops.
#[attune(v3, import_intrinsics)]
pub(super) fn grid3res_inner_row_gt0_const<const HAS_CROSS: bool>(
    t: X64V3Token,
    x: usize,
    w8: __m128i,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> __m128i {
    if HAS_CROSS {
        grid3res_inner_row_gt0_u8(t, x, w8, prev, Some(cross.unwrap()))
    } else {
        grid3res_inner_row_gt0_u8(t, x, w8, prev, None)
    }
}

/// Compute 16-lane `Grid3Res` raw class (`0..=63` per byte in `__m128i`) for interior columns
/// (`x >= 1` and `x + 1 < widths[l]` for all 16 lanes). Shared with AVX-512 path.
#[cfg(feature = "avx512")]
#[attune(v3, import_intrinsics)]
pub(super) fn grid3res_inner_u8(
    t: X64V3Token,
    row: usize,
    x: usize,
    w8: __m128i,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> __m128i {
    if row > 0 {
        grid3res_inner_row_gt0_u8(t, x, w8, prev, cross)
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
#[attune(v3, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_slow<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V3Token,
    i: &mut Inst2<'_, '_, TBL_LEN>,
    wid0: __m256i,
    wid1: __m256i,
    lw: usize,
    out: &mut OutRow<'_>,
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
        let kk = all_run_skip_avx2(
            t,
            &mut i.r0,
            &mut i.r1,
            wid0,
            wid1,
            colv,
            inw0,
            inw1,
            lw - x,
        );
        if kk > 0 {
            for step_row in &mut out.ctx8[x..x + kk] {
                *step_row = [0u8; NL];
            }
            if IS_U16 {
                for step_row in &mut out.raw16[x..x + kk] {
                    *step_row = [0u16; NL];
                }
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

    let (ctx0, ctx1) = lut64_from_u8(t, &i.cmap, raw8);
    let idx0 = _mm256_or_si256(
        _mm256_slli_epi32::<LOG_M>(ctx0),
        _mm256_and_si256(i.x0, m_mask),
    );
    let idx1 = _mm256_or_si256(
        _mm256_slli_epi32::<LOG_M>(ctx1),
        _mm256_and_si256(i.x1, m_mask),
    );
    let (e0, e1) = gather16::<TBL_LEN>(t, i.dec, idx0, idx1);
    token_update::<LOG_M>(t, e0, a0, i.w, &mut i.wp, &mut i.x0);
    token_update::<LOG_M>(t, e1, a1, i.w, &mut i.wp, &mut i.x1);
    let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
    let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
        (
            no_extra(t, &i.hk, &mut i.r0, a0, e0),
            no_extra(t, &i.hk, &mut i.r1, a1, e1),
        )
    } else {
        (
            extra_phase(t, &i.hk, i.w, &mut i.wp, &mut i.x0, &mut i.r0, a0, e0),
            extra_phase(t, &i.hk, i.w, &mut i.wp, &mut i.x1, &mut i.r1, a1, e1),
        )
    };
    i.w8 = store_row_avx2::<IS_U16>(t, w0, w1, i.sh128, x, out);
    i.xi = x + 1;
}

/// Out-of-line interior step when at least one lane is inside a zero run (`or_r != 0`).
#[attune(v3, import_intrinsics)]
#[inline(never)]
fn step_inner_run<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V3Token,
    i: &mut Inst2<'_, '_, TBL_LEN>,
    wid0: __m256i,
    wid1: __m256i,
    lw: usize,
    out: &mut OutRow<'_>,
) {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi32(-1);
    let m_mask = _mm256_set1_epi32(((1u32 << LOG_M) - 1) as i32);
    let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
    let in_r0 = _mm256_cmpgt_epi32(i.r0, zero);
    let in_r1 = _mm256_cmpgt_epi32(i.r1, zero);
    let bm0 = _mm256_movemask_ps(_mm256_castsi256_ps(in_r0));
    let bm1 = _mm256_movemask_ps(_mm256_castsi256_ps(in_r1));
    if (bm0 & bm1) == 0xFF {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, i, wid0, wid1, lw, out);
        return;
    }
    i.r0 = _mm256_add_epi32(i.r0, in_r0);
    i.r1 = _mm256_add_epi32(i.r1, in_r1);
    let x = i.xi;
    let raw8 = grid3res_inner_row_gt0_u8(t, x, i.w8, i.prev, i.cross);
    let (w0, w1) = if bm0 == 0xFF {
        let a1 = _mm256_xor_si256(in_r1, ones);
        let ctx = lut64_u8(t, &i.cmap, raw8);
        let ctx1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(ctx));
        let i1 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx1),
            _mm256_and_si256(i.x1, m_mask),
        );
        let e1 = gather8::<TBL_LEN>(t, i.dec, i1);
        token_update::<LOG_M>(t, e1, a1, i.w, &mut i.wp, &mut i.x1);
        let v1 = if _mm256_testz_si256(_mm256_and_si256(e1, a1), hi_mask) != 0 {
            no_extra(t, &i.hk, &mut i.r1, a1, e1)
        } else {
            extra_phase(t, &i.hk, i.w, &mut i.wp, &mut i.x1, &mut i.r1, a1, e1)
        };
        (zero, v1)
    } else if bm1 == 0xFF {
        let a0 = _mm256_xor_si256(in_r0, ones);
        let ctx = lut64_u8(t, &i.cmap, raw8);
        let ctx0 = _mm256_cvtepu8_epi32(ctx);
        let i0 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx0),
            _mm256_and_si256(i.x0, m_mask),
        );
        let e0 = gather8::<TBL_LEN>(t, i.dec, i0);
        token_update::<LOG_M>(t, e0, a0, i.w, &mut i.wp, &mut i.x0);
        let v0 = if _mm256_testz_si256(_mm256_and_si256(e0, a0), hi_mask) != 0 {
            no_extra(t, &i.hk, &mut i.r0, a0, e0)
        } else {
            extra_phase(t, &i.hk, i.w, &mut i.wp, &mut i.x0, &mut i.r0, a0, e0)
        };
        (v0, zero)
    } else {
        let a0 = _mm256_xor_si256(in_r0, ones);
        let a1 = _mm256_xor_si256(in_r1, ones);
        let (ctx0, ctx1) = lut64_from_u8(t, &i.cmap, raw8);
        let i0 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx0),
            _mm256_and_si256(i.x0, m_mask),
        );
        let i1 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx1),
            _mm256_and_si256(i.x1, m_mask),
        );
        let (e0, e1) = gather16::<TBL_LEN>(t, i.dec, i0, i1);
        token_update::<LOG_M>(t, e0, a0, i.w, &mut i.wp, &mut i.x0);
        token_update::<LOG_M>(t, e1, a1, i.w, &mut i.wp, &mut i.x1);
        let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
        if _mm256_testz_si256(hi, hi_mask) != 0 {
            (
                no_extra(t, &i.hk, &mut i.r0, a0, e0),
                no_extra(t, &i.hk, &mut i.r1, a1, e1),
            )
        } else {
            (
                extra_phase(t, &i.hk, i.w, &mut i.wp, &mut i.x0, &mut i.r0, a0, e0),
                extra_phase(t, &i.hk, i.w, &mut i.wp, &mut i.x1, &mut i.r1, a1, e1),
            )
        }
    };
    i.w8 = store_row_avx2::<IS_U16>(t, w0, w1, i.sh128, x, out);
    i.xi = x + 1;
}

/// Hot-loop macro for interior columns (`row > 0`, `1 <= x < min_w - 1`).
macro_rules! avx2_step_inner_with_raw {
    ($t:expr, $inst:expr, $wid0:expr, $wid1:expr, $lw:expr, $out_c:expr, $log_m:expr, $tbl_len:expr, $is_u16:expr, $raw8:expr) => {{
        let m_mask = _mm256_set1_epi32(((1u32 << $log_m) - 1) as i32);
        let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
        let or_r = _mm256_or_si256($inst.r0, $inst.r1);
        if _mm256_testz_si256(or_r, or_r) != 0 {
            let x = $inst.xi;
            let raw8 = $raw8;
            let (ctx0, ctx1) = lut64_from_u8($t, &$inst.cmap, raw8);
            let i0 = _mm256_or_si256(
                _mm256_slli_epi32::<$log_m>(ctx0),
                _mm256_and_si256($inst.x0, m_mask),
            );
            let i1 = _mm256_or_si256(
                _mm256_slli_epi32::<$log_m>(ctx1),
                _mm256_and_si256($inst.x1, m_mask),
            );
            let (e0, e1) = gather16::<$tbl_len>($t, $inst.dec, i0, i1);
            token_update_all::<$log_m>($t, e0, $inst.w, &mut $inst.wp, &mut $inst.x0);
            token_update_all::<$log_m>($t, e1, $inst.w, &mut $inst.wp, &mut $inst.x1);
            let hi = _mm256_or_si256(e0, e1);
            let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
                (
                    no_extra_all($t, &$inst.hk, &mut $inst.r0, e0),
                    no_extra_all($t, &$inst.hk, &mut $inst.r1, e1),
                )
            } else {
                (
                    extra_phase_all(
                        $t,
                        &$inst.hk,
                        $inst.w,
                        &mut $inst.wp,
                        &mut $inst.x0,
                        &mut $inst.r0,
                        e0,
                    ),
                    extra_phase_all(
                        $t,
                        &$inst.hk,
                        $inst.w,
                        &mut $inst.wp,
                        &mut $inst.x1,
                        &mut $inst.r1,
                        e1,
                    ),
                )
            };
            $inst.w8 = store_row_avx2::<$is_u16>($t, w0, w1, $inst.sh128, x, $out_c);
            $inst.xi = x + 1;
        } else {
            step_inner_run::<$log_m, $tbl_len, $is_u16>($t, &mut $inst, $wid0, $wid1, $lw, $out_c);
        }
    }};
}

macro_rules! avx2_step_inner {
    ($t:expr, $inst:expr, $wid0:expr, $wid1:expr, $lw:expr, $out_c:expr, $log_m:expr, $tbl_len:expr, $is_u16:expr, $has_cross:expr) => {{
        avx2_step_inner_with_raw!(
            $t,
            $inst,
            $wid0,
            $wid1,
            $lw,
            $out_c,
            $log_m,
            $tbl_len,
            $is_u16,
            grid3res_inner_row_gt0_const::<$has_cross>(
                $t,
                $inst.xi,
                $inst.w8,
                $inst.prev,
                $inst.cross
            )
        );
    }};
}

/// Cold post-lockstep interior drain loop (`row > 0`, `xi < inner_w`).
#[attune(v3, import_intrinsics)]
#[cold]
#[inline(never)]
fn drain_inner_avx2<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V3Token,
    a: &mut Inst2<'_, '_, TBL_LEN>,
    wid0: __m256i,
    wid1: __m256i,
    lw: usize,
    inner_w: usize,
    out: &mut OutRow<'_>,
) {
    while a.xi < inner_w {
        avx2_step_inner_with_raw!(
            t,
            *a,
            wid0,
            wid1,
            lw,
            out,
            LOG_M,
            TBL_LEN,
            IS_U16,
            grid3res_inner_row_gt0_u8(t, a.xi, a.w8, a.prev, a.cross)
        );
    }
}

#[attune(wrap, import_intrinsics)]
fn decode_row_avx2<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V3Token,
    md: &DecModelV2,
    dec: &[u32; TBL_LEN],
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut OutRow<'_>,
) {
    let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
    let mut a = inst2(t, md, dec, words, st, prev, cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, out);
        }
        finish2(t, &a, st);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, out);
    }
    if cross.is_none() {
        while a.xi < inner_w {
            avx2_step_inner!(t, a, wid0, wid1, lw, out, LOG_M, TBL_LEN, IS_U16, false);
        }
    } else if a.xi < inner_w {
        drain_inner_avx2::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, inner_w, out);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, out);
    }
    finish2(t, &a, st);
}

/// Lockstep 2-slot AVX2 row decoder (R' and B' sharing `cross = Some(G)`, or G and A).
#[attune(wrap, import_intrinsics)]
fn decode_row2_avx2<
    const LOG_M: i32,
    const TBL_LEN: usize,
    const HAS_CROSS: bool,
    const IS_U16: bool,
>(
    t: X64V3Token,
    md: [&DecModelV2; 2],
    dec: [&[u32; TBL_LEN]; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut OutRow<'_>; 2],
) {
    let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
    let [sa, sb] = st;
    let [oa, ob] = out;
    let mut a = inst2(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
    let mut b = inst2(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, wid0, wid1, lw, ob);
        }
        finish2(t, &a, sa);
        finish2(t, &b, sb);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, wid0, wid1, lw, ob);
    }
    while a.xi < inner_w && b.xi < inner_w {
        let m_mask = _mm256_set1_epi32(((1u32 << LOG_M) - 1) as i32);
        let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
        let or_a = _mm256_or_si256(a.r0, a.r1);
        let or_b = _mm256_or_si256(b.r0, b.r1);
        if _mm256_testz_si256(_mm256_or_si256(or_a, or_b), _mm256_or_si256(or_a, or_b)) != 0 {
            let xa = a.xi;
            let xb = b.xi;
            let raw_a = grid3res_inner_row_gt0_const::<HAS_CROSS>(t, xa, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<HAS_CROSS>(t, xb, b.w8, b.prev, b.cross);
            let (ca0, ca1) = lut64_from_u8(t, &a.cmap, raw_a);
            let (cb0, cb1) = lut64_from_u8(t, &b.cmap, raw_b);
            let ia0 = _mm256_or_si256(
                _mm256_slli_epi32::<LOG_M>(ca0),
                _mm256_and_si256(a.x0, m_mask),
            );
            let ia1 = _mm256_or_si256(
                _mm256_slli_epi32::<LOG_M>(ca1),
                _mm256_and_si256(a.x1, m_mask),
            );
            let ib0 = _mm256_or_si256(
                _mm256_slli_epi32::<LOG_M>(cb0),
                _mm256_and_si256(b.x0, m_mask),
            );
            let ib1 = _mm256_or_si256(
                _mm256_slli_epi32::<LOG_M>(cb1),
                _mm256_and_si256(b.x1, m_mask),
            );
            let (ea0, ea1) = gather16::<TBL_LEN>(t, a.dec, ia0, ia1);
            let (eb0, eb1) = gather16::<TBL_LEN>(t, b.dec, ib0, ib1);
            token_update_all::<LOG_M>(t, ea0, a.w, &mut a.wp, &mut a.x0);
            token_update_all::<LOG_M>(t, ea1, a.w, &mut a.wp, &mut a.x1);
            let hia = _mm256_or_si256(ea0, ea1);
            let (wa0, wa1) = if _mm256_testz_si256(hia, hi_mask) != 0 {
                (
                    no_extra_all(t, &a.hk, &mut a.r0, ea0),
                    no_extra_all(t, &a.hk, &mut a.r1, ea1),
                )
            } else {
                (
                    extra_phase_all(t, &a.hk, a.w, &mut a.wp, &mut a.x0, &mut a.r0, ea0),
                    extra_phase_all(t, &a.hk, a.w, &mut a.wp, &mut a.x1, &mut a.r1, ea1),
                )
            };
            a.w8 = store_row_avx2::<IS_U16>(t, wa0, wa1, a.sh128, xa, oa);
            a.xi = xa + 1;
            token_update_all::<LOG_M>(t, eb0, b.w, &mut b.wp, &mut b.x0);
            token_update_all::<LOG_M>(t, eb1, b.w, &mut b.wp, &mut b.x1);
            let hib = _mm256_or_si256(eb0, eb1);
            let (wb0, wb1) = if _mm256_testz_si256(hib, hi_mask) != 0 {
                (
                    no_extra_all(t, &b.hk, &mut b.r0, eb0),
                    no_extra_all(t, &b.hk, &mut b.r1, eb1),
                )
            } else {
                (
                    extra_phase_all(t, &b.hk, b.w, &mut b.wp, &mut b.x0, &mut b.r0, eb0),
                    extra_phase_all(t, &b.hk, b.w, &mut b.wp, &mut b.x1, &mut b.r1, eb1),
                )
            };
            b.w8 = store_row_avx2::<IS_U16>(t, wb0, wb1, b.sh128, xb, ob);
            b.xi = xb + 1;
        } else {
            avx2_step_inner!(t, a, wid0, wid1, lw, oa, LOG_M, TBL_LEN, IS_U16, HAS_CROSS);
            avx2_step_inner!(t, b, wid0, wid1, lw, ob, LOG_M, TBL_LEN, IS_U16, HAS_CROSS);
        }
    }
    if a.xi < inner_w {
        drain_inner_avx2::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_avx2::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, wid0, wid1, lw, inner_w, ob);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, wid0, wid1, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, wid0, wid1, lw, ob);
    }
    finish2(t, &a, sa);
    finish2(t, &b, sb);
}

pub(super) fn decode_row_avx2_dispatch(
    t: X64V3Token,
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut OutRow<'_>,
) {
    if md.depth > 8 {
        decode_row_avx2::<9, TBL_LEN_M9, true>(
            t, md, &md.dec, words, st, widths, lw, row, prev, cross, out,
        );
    } else {
        decode_row_avx2::<9, TBL_LEN_M9, false>(
            t, md, &md.dec, words, st, widths, lw, row, prev, cross, out,
        );
    }
}

pub(super) fn decode_row2_avx2_dispatch(
    t: X64V3Token,
    md: [&DecModelV2; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut OutRow<'_>; 2],
) {
    macro_rules! go2 {
        ($u16:expr) => {{
            if cross.is_some() {
                decode_row2_avx2::<9, TBL_LEN_M9, true, $u16>(
                    t,
                    md,
                    [&md[0].dec, &md[1].dec],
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
                decode_row2_avx2::<9, TBL_LEN_M9, false, $u16>(
                    t,
                    md,
                    [&md[0].dec, &md[1].dec],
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
    if md[0].depth > 8 {
        go2!(true);
    } else {
        go2!(false);
    }
}
