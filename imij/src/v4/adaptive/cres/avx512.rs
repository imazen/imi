//! Tag 1 (`rans_v2`) AVX-512 VBMI (`X64V4xToken`) 16-lane row decoders built on
//! [`crate::rans::core_avx512`] (`#[attune]` only).

use super::*;
use crate::rans::core_avx512::{HybridK512, all_run_skip512, finish_step512, gather_dec512, ld32};
use archmage::prelude::*;

/// 16-lane 64-entry context LUT in 1 `vpermb` + 1 `vpmovzxbd` via AVX-512 VBMI.
#[attune(v4x, import_intrinsics)]
fn lut64_vpermb(_t: X64V4xToken, cmap512: __m512i, raw8: __m128i) -> __m512i {
    let idx512 = _mm512_castsi128_si512(raw8);
    let c8 = _mm512_castsi512_si128(_mm512_permutexvar_epi8(idx512, cmap512));
    _mm512_cvtepu8_epi32(c8)
}

struct Inst512<'a, 'w, const TBL_LEN: usize> {
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    cmap512: __m512i,
    hk: HybridK512,
    sh128: __m128i,
    x: __m512i,
    run: __m512i,
    w8: __m128i,
    wp: usize,
    xi: usize,
    row: usize,
}

#[attune(v4x, import_intrinsics)]
fn store_row_avx512<const IS_U16: bool>(
    _t: X64V4xToken,
    val: __m512i,
    sh128: __m128i,
    xi: usize,
    out: &mut OutRow<'_>,
) -> __m128i {
    let val8 = if IS_U16 {
        _mm256_storeu_si256(&mut out.raw16[xi], _mm512_cvtepi32_epi16(val));
        _mm512_cvtusepi32_epi8(_mm512_srl_epi32(val, sh128))
    } else {
        _mm512_cvtepi32_epi8(val)
    };
    _mm_storeu_si128(&mut out.ctx8[xi], val8);
    val8
}

#[attune(v4x, import_intrinsics)]
fn inst512<'a, 'w, const TBL_LEN: usize>(
    t: X64V4xToken,
    md: &'a DecModelV2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    st: &LaneState,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    row: usize,
) -> Inst512<'a, 'w, TBL_LEN> {
    let spec = HybridUintSpec::new(md.vt, u32::from(md.k_low), u32::from(md.k_low), 2);
    Inst512 {
        dec,
        w,
        prev,
        cross,
        cmap512: _mm512_loadu_si512(&md.ctx_map),
        hk: HybridK512::from_spec(t.v4(), spec),
        sh128: _mm_cvtsi32_si128(i32::from(md.ctx_shift)),
        x: _mm512_loadu_si512(&st.x),
        run: _mm512_loadu_si512(&st.run),
        w8: _mm_setzero_si128(),
        wp: st.wp,
        xi: 0,
        row,
    }
}

#[attune(v4x, import_intrinsics)]
fn finish512<const TBL_LEN: usize>(
    _t: X64V4xToken,
    i: &Inst512<'_, '_, TBL_LEN>,
    st: &mut LaneState,
) {
    _mm512_storeu_si512(&mut st.x, i.x);
    _mm512_storeu_si512(&mut st.run, i.run);
    st.wp = i.wp;
}

/// General step for edge columns (`xi == 0`, `xi >= inner_w`) or all-run skip.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn step_slow<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    i: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    out: &mut OutRow<'_>,
) {
    let (t3, t4) = (t.v3(), t.v4());
    let zero8 = _mm_setzero_si128();
    let one = _mm512_set1_epi32(1);
    let m_mask = _mm512_set1_epi32(((1u32 << LOG_M) - 1) as i32);
    let (row, xi) = (i.row, i.xi);
    let colv = _mm512_set1_epi32(xi as i32);
    let inw: __mmask16 = _mm512_cmpgt_epu32_mask(widv, colv);
    let running: __mmask16 = _mm512_test_epi32_mask(i.run, i.run);
    if (running | !inw) == 0xFFFF {
        let k = all_run_skip512(t4, &mut i.run, widv, colv, inw, lw - xi);
        if k > 0 {
            for step_row in &mut out.ctx8[xi..xi + k] {
                *step_row = [0u8; NL];
            }
            if IS_U16 {
                for step_row in &mut out.raw16[xi..xi + k] {
                    *step_row = [0u16; NL];
                }
            }
            i.w8 = zero8;
            i.xi += k;
            return;
        }
    }
    let in_run = running & inw;
    i.run = _mm512_mask_sub_epi32(i.run, in_run, i.run, one);
    let act = inw & !in_run;

    let (un8, unw8, une8) = if row > 0 {
        let n8 = _mm_loadu_si128(&i.prev[xi]);
        let nw8 = if xi > 0 {
            _mm_loadu_si128(&i.prev[xi - 1])
        } else {
            n8
        };
        let x_next = (xi + 1).min(lw - 1);
        let ne_raw = _mm_loadu_si128(&i.prev[x_next]);
        let ne_mask = _mm512_cmpgt_epu32_mask(widv, _mm512_set1_epi32((xi + 1) as i32));
        (n8, nw8, _mm_mask_mov_epi8(n8, ne_mask, ne_raw))
    } else {
        (zero8, zero8, zero8)
    };

    let uw8 = if xi > 0 { i.w8 } else { zero8 };
    let bs_sat = match (xi > 0, row > 0) {
        (true, true) => _mm_adds_epu8(uw8, un8),
        (true, false) => _mm_adds_epu8(uw8, uw8),
        (false, true) => _mm_adds_epu8(un8, un8),
        (false, false) => zero8,
    };
    let diag_sat = _mm_adds_epu8(unw8, une8);
    let act_sat = _mm_adds_epu8(_mm_adds_epu8(bs_sat, bs_sat), diag_sat);
    let act_sh3 = x86::bitlen_clamped7_sh3_u8(t3, act_sat);

    let c1_8 = _mm_set1_epi8(1);
    let c2_8 = _mm_set1_epi8(2);
    let c4_8 = _mm_set1_epi8(4);
    let cr4 = if let Some(cr) = i.cross {
        let sign8 = _mm_set1_epi8(0x80u8 as i8);
        let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
        let c8 = _mm_loadu_si128(&cr[xi]);
        _mm_and_si128(_mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8), c4_8)
    } else if row > 0 {
        let w16 = _mm256_cvtepu8_epi16(uw8);
        let un16 = _mm256_cvtepu8_epi16(un8);
        let diag16 = _mm256_add_epi16(_mm256_cvtepu8_epi16(unw8), _mm256_cvtepu8_epi16(une8));
        let thr16 = _mm256_add_epi16(_mm256_add_epi16(w16, un16), _mm256_set1_epi16(2));
        let gt16 = _mm256_cmpgt_epi16(diag16, thr16);
        let gt8 = _mm_packs_epi16(
            _mm256_castsi256_si128(gt16),
            _mm256_extracti128_si256::<1>(gt16),
        );
        _mm_and_si128(gt8, c4_8)
    } else {
        zero8
    };
    let sw2 = _mm_and_si128(_mm_add_epi8(uw8, uw8), c2_8);
    let sn1 = _mm_and_si128(un8, c1_8);
    let raw8 = _mm_or_si128(_mm_or_si128(act_sh3, cr4), _mm_or_si128(sw2, sn1));
    let ctx = lut64_vpermb(t, i.cmap512, raw8);
    let idx = _mm512_or_si512(
        _mm512_slli_epi32::<LOG_M>(ctx),
        _mm512_and_si512(i.x, m_mask),
    );
    let e = gather_dec512(t4, i.dec, idx);
    let val = finish_step512::<LOG_M>(t4, &i.hk, e, act, i.w, &mut i.x, &mut i.run, &mut i.wp);
    i.w8 = store_row_avx512::<IS_U16>(t, val, i.sh128, xi, out);
    i.xi = xi + 1;
}

macro_rules! avx512_prep_idx {
    ($t:expr, $t3:expr, $i:expr, $act:ident, $idx:ident, $lm:expr) => {
        let one = _mm512_set1_epi32(1);
        let m_mask = _mm512_set1_epi32(((1u32 << $lm) - 1) as i32);
        let running: __mmask16 = _mm512_test_epi32_mask($i.run, $i.run);
        let $act: __mmask16 = !running;
        if running != 0 {
            $i.run = _mm512_mask_sub_epi32($i.run, running, $i.run, one);
        }
        let raw8 = x86::grid3res_inner_u8($t3, $i.row, $i.xi, $i.w8, $i.prev, $i.cross);
        let ctx = lut64_vpermb($t, $i.cmap512, raw8);
        let $idx = _mm512_or_si512(
            _mm512_slli_epi32::<$lm>(ctx),
            _mm512_and_si512($i.x, m_mask),
        );
    };
}

macro_rules! avx512_finish_step {
    ($t:expr, $t4:expr, $i:expr, $act:expr, $e:expr, $out:expr, $lm:expr, $is_u16:expr) => {{
        let xi = $i.xi;
        let val = finish_step512::<$lm>(
            $t4,
            &$i.hk,
            $e,
            $act,
            $i.w,
            &mut $i.x,
            &mut $i.run,
            &mut $i.wp,
        );
        $i.w8 = store_row_avx512::<$is_u16>($t, val, $i.sh128, xi, $out);
        $i.xi = xi + 1;
    }};
}

macro_rules! avx512_step_inner {
    ($t:expr, $t3:expr, $t4:expr, $i:expr, $widv:expr, $lw:expr, $out:expr, $lm:expr, $tlen:expr, $is_u16:expr) => {{
        if _mm512_test_epi32_mask($i.run, $i.run) == 0xFFFF {
            step_slow::<$lm, $tlen, $is_u16>($t, &mut $i, $widv, $lw, $out);
        } else {
            avx512_prep_idx!($t, $t3, $i, act, idx, $lm);
            let e = gather_dec512($t4, $i.dec, idx);
            avx512_finish_step!($t, $t4, $i, act, e, $out, $lm, $is_u16);
        }
    }};
}

/// Out-of-line single-slot interior step used on rare all-lane run transitions in
/// multi-slot lockstep loops.
#[attune(v4x, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_inner_one_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    i: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    out: &mut OutRow<'_>,
) {
    let (t3, t4) = (t.v3(), t.v4());
    avx512_step_inner!(t, t3, t4, *i, widv, lw, out, LOG_M, TBL_LEN, IS_U16);
}

/// Out-of-line single-slot interior loop (`xi < inner_w`), register-promoted
/// on the hot `row > 0 && cross.is_none()` path (Gray8 / Gray16).
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn drain_inner_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    a: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    inner_w: usize,
    out: &mut OutRow<'_>,
) {
    let (t3, t4) = (t.v3(), t.v4());
    if a.row > 0 && a.cross.is_none() && a.xi < inner_w {
        let one = _mm512_set1_epi32(1);
        let m_mask = _mm512_set1_epi32(((1u32 << LOG_M) - 1) as i32);
        let a_dec = a.dec;
        let a_w = a.w;
        let a_prev = &a.prev[..inner_w + 1];
        let a_cmap = a.cmap512;
        let a_hk = a.hk;
        let a_sh = a.sh128;
        let (mut ax, mut ar, mut aw8, mut awp, mut axi) = (a.x, a.run, a.w8, a.wp, a.xi);
        assert!(out.ctx8.len() >= inner_w && (!IS_U16 || out.raw16.len() >= inner_w));
        while axi < inner_w {
            let run_a = _mm512_test_epi32_mask(ar, ar);
            if run_a != 0xFFFF {
                let act: __mmask16 = !run_a;
                if run_a != 0 {
                    ar = _mm512_mask_sub_epi32(ar, run_a, ar, one);
                }
                let raw8 = x86::grid3res_inner_row_gt0_const::<false>(t3, axi, aw8, a_prev, None);
                let ctx = lut64_vpermb(t, a_cmap, raw8);
                let idx = _mm512_or_si512(
                    _mm512_slli_epi32::<LOG_M>(ctx),
                    _mm512_and_si512(ax, m_mask),
                );
                let e = gather_dec512(t4, a_dec, idx);
                let val =
                    finish_step512::<LOG_M>(t4, &a_hk, e, act, a_w, &mut ax, &mut ar, &mut awp);
                aw8 = store_row_avx512::<IS_U16>(t, val, a_sh, axi, out);
                axi += 1;
            } else {
                a.x = ax;
                a.run = ar;
                a.w8 = aw8;
                a.wp = awp;
                a.xi = axi;
                step_slow::<LOG_M, TBL_LEN, IS_U16>(t, a, widv, lw, out);
                ax = a.x;
                ar = a.run;
                aw8 = a.w8;
                awp = a.wp;
                axi = a.xi;
            }
        }
        a.x = ax;
        a.run = ar;
        a.w8 = aw8;
        a.wp = awp;
        a.xi = axi;
        return;
    }
    while a.xi < inner_w {
        avx512_step_inner!(t, t3, t4, *a, widv, lw, out, LOG_M, TBL_LEN, IS_U16);
    }
}

/// Register-promoted, const-cross-specialized 2-way overlapped gather interior loop.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn decode_row2_inner_avx512<
    const LOG_M: u32,
    const TBL_LEN: usize,
    const CA: bool,
    const CB: bool,
    const IS_U16: bool,
>(
    t: X64V4xToken,
    a: &mut Inst512<'_, '_, TBL_LEN>,
    b: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    inner_w: usize,
    oa: &mut OutRow<'_>,
    ob: &mut OutRow<'_>,
) {
    let (t3, t4) = (t.v3(), t.v4());
    let one = _mm512_set1_epi32(1);
    let m_mask = _mm512_set1_epi32(((1u32 << LOG_M) - 1) as i32);

    let (a_dec, b_dec) = (a.dec, b.dec);
    let (a_w, b_w) = (a.w, b.w);
    let (a_prev, b_prev) = (&a.prev[..inner_w + 1], &b.prev[..inner_w + 1]);
    let a_cr = a.cross.map(|s| &s[..inner_w]);
    let b_cr = b.cross.map(|s| &s[..inner_w]);
    let (a_cmap, b_cmap) = (a.cmap512, b.cmap512);
    let (a_hk, b_hk) = (a.hk, b.hk);
    let (a_sh, b_sh) = (a.sh128, b.sh128);

    let (mut ax, mut bx) = (a.x, b.x);
    let (mut ar, mut br) = (a.run, b.run);
    let (mut aw8, mut bw8) = (a.w8, b.w8);
    let (mut awp, mut bwp) = (a.wp, b.wp);
    let (mut axi, mut bxi) = (a.xi, b.xi);

    macro_rules! prep2 {
        ($hc:expr, $prev:expr, $cr:expr, $cmap:expr, $xi:expr, $w8:expr, $x:expr, $r:ident, $running:expr, $act:ident, $idx:ident) => {
            let $act: __mmask16 = !$running;
            if $running != 0 {
                $r = _mm512_mask_sub_epi32($r, $running, $r, one);
            }
            let raw8 = x86::grid3res_inner_row_gt0_const::<$hc>(t3, $xi, $w8, $prev, $cr);
            let ctx = lut64_vpermb(t, $cmap, raw8);
            let $idx = _mm512_or_si512(
                _mm512_slli_epi32::<LOG_M>(ctx),
                _mm512_and_si512($x, m_mask),
            );
        };
    }

    macro_rules! finish2 {
        ($e:expr, $act:expr, $x:ident, $r:ident, $w8:ident, $wp:ident, $xi:ident, $w:expr, $hk:expr, $sh:expr, $out:expr) => {{
            let val = finish_step512::<LOG_M>(t4, &$hk, $e, $act, $w, &mut $x, &mut $r, &mut $wp);
            $w8 = store_row_avx512::<IS_U16>(t, val, $sh, $xi, $out);
            $xi += 1;
        }};
    }

    assert!(
        oa.ctx8.len() >= inner_w
            && ob.ctx8.len() >= inner_w
            && (!IS_U16 || (oa.raw16.len() >= inner_w && ob.raw16.len() >= inner_w))
    );

    while axi < inner_w && bxi < inner_w {
        let run_a = _mm512_test_epi32_mask(ar, ar);
        let run_b = _mm512_test_epi32_mask(br, br);
        if run_a != 0xFFFF && run_b != 0xFFFF {
            prep2!(
                CA, a_prev, a_cr, a_cmap, axi, aw8, ax, ar, run_a, act_a, idx_a
            );
            prep2!(
                CB, b_prev, b_cr, b_cmap, bxi, bw8, bx, br, run_b, act_b, idx_b
            );
            let ea = gather_dec512(t4, a_dec, idx_a);
            let eb = gather_dec512(t4, b_dec, idx_b);
            finish2!(ea, act_a, ax, ar, aw8, awp, axi, a_w, a_hk, a_sh, oa);
            finish2!(eb, act_b, bx, br, bw8, bwp, bxi, b_w, b_hk, b_sh, ob);
        } else {
            a.x = ax;
            a.run = ar;
            a.w8 = aw8;
            a.wp = awp;
            a.xi = axi;
            b.x = bx;
            b.run = br;
            b.w8 = bw8;
            b.wp = bwp;
            b.xi = bxi;
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, a, widv, lw, oa);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, b, widv, lw, ob);
            ax = a.x;
            ar = a.run;
            aw8 = a.w8;
            awp = a.wp;
            axi = a.xi;
            bx = b.x;
            br = b.run;
            bw8 = b.w8;
            bwp = b.wp;
            bxi = b.xi;
        }
    }

    a.x = ax;
    a.run = ar;
    a.w8 = aw8;
    a.wp = awp;
    a.xi = axi;
    b.x = bx;
    b.run = br;
    b.w8 = bw8;
    b.wp = bwp;
    b.xi = bxi;
}

/// Dispatch 2-way lockstep drain when `a.row > 0 && b.row > 0` and both have `xi < inner_w`.
#[attune(v4x, import_intrinsics)]
fn drain_pair_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    a: &mut Inst512<'_, '_, TBL_LEN>,
    b: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    inner_w: usize,
    oa: &mut OutRow<'_>,
    ob: &mut OutRow<'_>,
) {
    if a.row > 0 && b.row > 0 && a.xi < inner_w && b.xi < inner_w {
        match (a.cross.is_some(), b.cross.is_some()) {
            (true, true) => decode_row2_inner_avx512::<LOG_M, TBL_LEN, true, true, IS_U16>(
                t, a, b, widv, lw, inner_w, oa, ob,
            ),
            (true, false) => decode_row2_inner_avx512::<LOG_M, TBL_LEN, true, false, IS_U16>(
                t, a, b, widv, lw, inner_w, oa, ob,
            ),
            (false, true) => decode_row2_inner_avx512::<LOG_M, TBL_LEN, false, true, IS_U16>(
                t, a, b, widv, lw, inner_w, oa, ob,
            ),
            (false, false) => decode_row2_inner_avx512::<LOG_M, TBL_LEN, false, false, IS_U16>(
                t, a, b, widv, lw, inner_w, oa, ob,
            ),
        }
    }
}

/// Register-promoted, const-cross-specialized 3-way overlapped gather interior loop.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn decode_row3_inner_const_avx512<
    const LOG_M: u32,
    const TBL_LEN: usize,
    const CA: bool,
    const CB: bool,
    const CC: bool,
    const IS_U16: bool,
>(
    t: X64V4xToken,
    a: &mut Inst512<'_, '_, TBL_LEN>,
    b: &mut Inst512<'_, '_, TBL_LEN>,
    c: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    inner_w: usize,
    out: [&mut OutRow<'_>; 3],
) {
    let (t3, t4) = (t.v3(), t.v4());
    let [oa, ob, oc] = out;
    let one = _mm512_set1_epi32(1);
    let m_mask = _mm512_set1_epi32(((1u32 << LOG_M) - 1) as i32);

    let (a_dec, b_dec, c_dec) = (a.dec, b.dec, c.dec);
    let (a_w, b_w, c_w) = (a.w, b.w, c.w);
    let (a_prev, b_prev, c_prev) = (
        &a.prev[..inner_w + 1],
        &b.prev[..inner_w + 1],
        &c.prev[..inner_w + 1],
    );
    let a_cr = a.cross.map(|s| &s[..inner_w]);
    let b_cr = b.cross.map(|s| &s[..inner_w]);
    let c_cr = c.cross.map(|s| &s[..inner_w]);
    let (a_cmap, b_cmap, c_cmap) = (a.cmap512, b.cmap512, c.cmap512);
    let (a_hk, b_hk, c_hk) = (a.hk, b.hk, c.hk);
    let (a_sh, b_sh, c_sh) = (a.sh128, b.sh128, c.sh128);

    let (mut ax, mut bx, mut cx) = (a.x, b.x, c.x);
    let (mut ar, mut br, mut cr_r) = (a.run, b.run, c.run);
    let (mut aw8, mut bw8, mut cw8) = (a.w8, b.w8, c.w8);
    let (mut awp, mut bwp, mut cwp) = (a.wp, b.wp, c.wp);
    let (mut axi, mut bxi, mut cxi) = (a.xi, b.xi, c.xi);

    macro_rules! prep3 {
        ($hc:expr, $prev:expr, $cr:expr, $cmap:expr, $xi:expr, $w8:expr, $x:expr, $r:ident, $running:expr, $act:ident, $idx:ident) => {
            let $act: __mmask16 = !$running;
            if $running != 0 {
                $r = _mm512_mask_sub_epi32($r, $running, $r, one);
            }
            let raw8 = x86::grid3res_inner_row_gt0_const::<$hc>(t3, $xi, $w8, $prev, $cr);
            let ctx = lut64_vpermb(t, $cmap, raw8);
            let $idx = _mm512_or_si512(
                _mm512_slli_epi32::<LOG_M>(ctx),
                _mm512_and_si512($x, m_mask),
            );
        };
    }

    macro_rules! finish3 {
        ($e:expr, $act:expr, $x:ident, $r:ident, $w8:ident, $wp:ident, $xi:ident, $w:expr, $hk:expr, $sh:expr, $out:expr) => {{
            let val = finish_step512::<LOG_M>(t4, &$hk, $e, $act, $w, &mut $x, &mut $r, &mut $wp);
            $w8 = store_row_avx512::<IS_U16>(t, val, $sh, $xi, $out);
            $xi += 1;
        }};
    }

    assert!(
        oa.ctx8.len() >= inner_w
            && ob.ctx8.len() >= inner_w
            && oc.ctx8.len() >= inner_w
            && (!IS_U16
                || (oa.raw16.len() >= inner_w
                    && ob.raw16.len() >= inner_w
                    && oc.raw16.len() >= inner_w))
    );

    while axi < inner_w && bxi < inner_w && cxi < inner_w {
        let run_a = _mm512_test_epi32_mask(ar, ar);
        let run_b = _mm512_test_epi32_mask(br, br);
        let run_c = _mm512_test_epi32_mask(cr_r, cr_r);
        if run_a != 0xFFFF && run_b != 0xFFFF && run_c != 0xFFFF {
            prep3!(
                CA, a_prev, a_cr, a_cmap, axi, aw8, ax, ar, run_a, act_a, idx_a
            );
            prep3!(
                CB, b_prev, b_cr, b_cmap, bxi, bw8, bx, br, run_b, act_b, idx_b
            );
            prep3!(
                CC, c_prev, c_cr, c_cmap, cxi, cw8, cx, cr_r, run_c, act_c, idx_c
            );
            let ea = gather_dec512(t4, a_dec, idx_a);
            let eb = gather_dec512(t4, b_dec, idx_b);
            let ec = gather_dec512(t4, c_dec, idx_c);
            finish3!(ea, act_a, ax, ar, aw8, awp, axi, a_w, a_hk, a_sh, oa);
            finish3!(eb, act_b, bx, br, bw8, bwp, bxi, b_w, b_hk, b_sh, ob);
            finish3!(ec, act_c, cx, cr_r, cw8, cwp, cxi, c_w, c_hk, c_sh, oc);
        } else {
            a.x = ax;
            a.run = ar;
            a.w8 = aw8;
            a.wp = awp;
            a.xi = axi;
            b.x = bx;
            b.run = br;
            b.w8 = bw8;
            b.wp = bwp;
            b.xi = bxi;
            c.x = cx;
            c.run = cr_r;
            c.w8 = cw8;
            c.wp = cwp;
            c.xi = cxi;
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, a, widv, lw, oa);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, b, widv, lw, ob);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, c, widv, lw, oc);
            ax = a.x;
            ar = a.run;
            aw8 = a.w8;
            awp = a.wp;
            axi = a.xi;
            bx = b.x;
            br = b.run;
            bw8 = b.w8;
            bwp = b.wp;
            bxi = b.xi;
            cx = c.x;
            cr_r = c.run;
            cw8 = c.w8;
            cwp = c.wp;
            cxi = c.xi;
        }
    }

    a.x = ax;
    a.run = ar;
    a.w8 = aw8;
    a.wp = awp;
    a.xi = axi;
    b.x = bx;
    b.run = br;
    b.w8 = bw8;
    b.wp = bwp;
    b.xi = bxi;
    c.x = cx;
    c.run = cr_r;
    c.w8 = cw8;
    c.wp = cwp;
    c.xi = cxi;
}

/// Out-of-line 3-way overlapped gather interior loop.
#[attune(v4x, import_intrinsics)]
fn decode_row3_inner_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    a: &mut Inst512<'_, '_, TBL_LEN>,
    b: &mut Inst512<'_, '_, TBL_LEN>,
    c: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    inner_w: usize,
    out: [&mut OutRow<'_>; 3],
) {
    if a.row > 0 && b.row > 0 && c.row > 0 {
        match (a.cross.is_some(), b.cross.is_some(), c.cross.is_some()) {
            (true, true, false) => {
                decode_row3_inner_const_avx512::<LOG_M, TBL_LEN, true, true, false, IS_U16>(
                    t, a, b, c, widv, lw, inner_w, out,
                )
            }
            (false, false, false) => {
                decode_row3_inner_const_avx512::<LOG_M, TBL_LEN, false, false, false, IS_U16>(
                    t, a, b, c, widv, lw, inner_w, out,
                )
            }
            _ => {
                let (t3, t4) = (t.v3(), t.v4());
                let [oa, ob, oc] = out;
                while a.xi < inner_w && b.xi < inner_w && c.xi < inner_w {
                    if _mm512_test_epi32_mask(a.run, a.run) != 0xFFFF
                        && _mm512_test_epi32_mask(b.run, b.run) != 0xFFFF
                        && _mm512_test_epi32_mask(c.run, c.run) != 0xFFFF
                    {
                        avx512_prep_idx!(t, t3, *a, act_a, idx_a, LOG_M);
                        avx512_prep_idx!(t, t3, *b, act_b, idx_b, LOG_M);
                        avx512_prep_idx!(t, t3, *c, act_c, idx_c, LOG_M);
                        let ea = gather_dec512(t4, a.dec, idx_a);
                        let eb = gather_dec512(t4, b.dec, idx_b);
                        let ec = gather_dec512(t4, c.dec, idx_c);
                        avx512_finish_step!(t, t4, *a, act_a, ea, oa, LOG_M, IS_U16);
                        avx512_finish_step!(t, t4, *b, act_b, eb, ob, LOG_M, IS_U16);
                        avx512_finish_step!(t, t4, *c, act_c, ec, oc, LOG_M, IS_U16);
                    } else {
                        step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, a, widv, lw, oa);
                        step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, b, widv, lw, ob);
                        step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, c, widv, lw, oc);
                    }
                }
            }
        }
        return;
    }
    let (t3, t4) = (t.v3(), t.v4());
    let [oa, ob, oc] = out;
    while a.xi < inner_w && b.xi < inner_w && c.xi < inner_w {
        if _mm512_test_epi32_mask(a.run, a.run) != 0xFFFF
            && _mm512_test_epi32_mask(b.run, b.run) != 0xFFFF
            && _mm512_test_epi32_mask(c.run, c.run) != 0xFFFF
        {
            avx512_prep_idx!(t, t3, *a, act_a, idx_a, LOG_M);
            avx512_prep_idx!(t, t3, *b, act_b, idx_b, LOG_M);
            avx512_prep_idx!(t, t3, *c, act_c, idx_c, LOG_M);
            let ea = gather_dec512(t4, a.dec, idx_a);
            let eb = gather_dec512(t4, b.dec, idx_b);
            let ec = gather_dec512(t4, c.dec, idx_c);
            avx512_finish_step!(t, t4, *a, act_a, ea, oa, LOG_M, IS_U16);
            avx512_finish_step!(t, t4, *b, act_b, eb, ob, LOG_M, IS_U16);
            avx512_finish_step!(t, t4, *c, act_c, ec, oc, LOG_M, IS_U16);
        } else {
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, a, widv, lw, oa);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, b, widv, lw, ob);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, c, widv, lw, oc);
        }
    }
}

#[attune(wrap, import_intrinsics)]
fn decode_row_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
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
    let t4 = t.v4();
    let widv = ld32(t4, widths);
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let mut a = inst512(t, md, dec, words, st, prev, cross, row);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, out);
    }
    if a.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, inner_w, out);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, out);
    }
    finish512(t, &a, st);
}

/// 2-way phase-interleaved AVX-512 row decoder (overlaps both 512-bit hardware gathers).
#[attune(wrap, import_intrinsics)]
fn decode_row2_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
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
    let (t3, t4) = (t.v3(), t.v4());
    let widv = ld32(t4, widths);
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let [sa, sb] = st;
    let [oa, ob] = out;
    let mut a = inst512(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
    let mut b = inst512(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
    }
    if a.xi < inner_w && b.xi < inner_w {
        if row > 0 {
            drain_pair_avx512::<LOG_M, TBL_LEN, IS_U16>(
                t, &mut a, &mut b, widv, lw, inner_w, oa, ob,
            );
        } else {
            while a.xi < inner_w && b.xi < inner_w {
                if _mm512_test_epi32_mask(a.run, a.run) != 0xFFFF
                    && _mm512_test_epi32_mask(b.run, b.run) != 0xFFFF
                {
                    avx512_prep_idx!(t, t3, a, act_a, idx_a, LOG_M);
                    avx512_prep_idx!(t, t3, b, act_b, idx_b, LOG_M);
                    let ea = gather_dec512(t4, a.dec, idx_a);
                    let eb = gather_dec512(t4, b.dec, idx_b);
                    avx512_finish_step!(t, t4, a, act_a, ea, oa, LOG_M, IS_U16);
                    avx512_finish_step!(t, t4, b, act_b, eb, ob, LOG_M, IS_U16);
                } else {
                    step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
                    step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
                }
            }
        }
    }
    if a.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, inner_w, ob);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
    }
    finish512(t, &a, sa);
    finish512(t, &b, sb);
}

/// 3-way overlapped edge step (`xi == 0` or `xi >= inner_w`).
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn step_edge3_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    a: &mut Inst512<'_, '_, TBL_LEN>,
    b: &mut Inst512<'_, '_, TBL_LEN>,
    c: &mut Inst512<'_, '_, TBL_LEN>,
    widv: __m512i,
    lw: usize,
    out: [&mut OutRow<'_>; 3],
) {
    let (t3, t4) = (t.v3(), t.v4());
    let [oa, ob, oc] = out;
    let zero8 = _mm_setzero_si128();
    let one = _mm512_set1_epi32(1);
    let m_mask = _mm512_set1_epi32(((1u32 << LOG_M) - 1) as i32);
    let c1_8 = _mm_set1_epi8(1);
    let c2_8 = _mm_set1_epi8(2);
    let c4_8 = _mm_set1_epi8(4);

    let inw_a = _mm512_cmpgt_epu32_mask(widv, _mm512_set1_epi32(a.xi as i32));
    let inw_b = _mm512_cmpgt_epu32_mask(widv, _mm512_set1_epi32(b.xi as i32));
    let inw_c = _mm512_cmpgt_epu32_mask(widv, _mm512_set1_epi32(c.xi as i32));
    let run_a = _mm512_test_epi32_mask(a.run, a.run);
    let run_b = _mm512_test_epi32_mask(b.run, b.run);
    let run_c = _mm512_test_epi32_mask(c.run, c.run);
    if (run_a | !inw_a) == 0xFFFF || (run_b | !inw_b) == 0xFFFF || (run_c | !inw_c) == 0xFFFF {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, a, widv, lw, oa);
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, b, widv, lw, ob);
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, c, widv, lw, oc);
        return;
    }

    macro_rules! prep_edge {
        ($i:expr, $inw:expr, $run:expr, $act:ident, $idx:ident) => {
            let in_run = $run & $inw;
            $i.run = _mm512_mask_sub_epi32($i.run, in_run, $i.run, one);
            let $act = $inw & !in_run;
            let (row, xi) = ($i.row, $i.xi);
            let (un8, unw8, une8) = if row > 0 {
                let n8 = _mm_loadu_si128(&$i.prev[xi]);
                let nw8 = if xi > 0 {
                    _mm_loadu_si128(&$i.prev[xi - 1])
                } else {
                    n8
                };
                let x_next = (xi + 1).min(lw - 1);
                let ne_raw = _mm_loadu_si128(&$i.prev[x_next]);
                let ne_mask = _mm512_cmpgt_epu32_mask(widv, _mm512_set1_epi32((xi + 1) as i32));
                (n8, nw8, _mm_mask_mov_epi8(n8, ne_mask, ne_raw))
            } else {
                (zero8, zero8, zero8)
            };
            let uw8 = if xi > 0 { $i.w8 } else { zero8 };
            let bs_sat = match (xi > 0, row > 0) {
                (true, true) => _mm_adds_epu8(uw8, un8),
                (true, false) => _mm_adds_epu8(uw8, uw8),
                (false, true) => _mm_adds_epu8(un8, un8),
                (false, false) => zero8,
            };
            let diag_sat = _mm_adds_epu8(unw8, une8);
            let act_sat = _mm_adds_epu8(_mm_adds_epu8(bs_sat, bs_sat), diag_sat);
            let act_sh3 = x86::bitlen_clamped7_sh3_u8(t3, act_sat);
            let cr4 = if let Some(cr) = $i.cross {
                let sign8 = _mm_set1_epi8(0x80u8 as i8);
                let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
                let c8 = _mm_loadu_si128(&cr[xi]);
                _mm_and_si128(_mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8), c4_8)
            } else if row > 0 {
                let w16 = _mm256_cvtepu8_epi16(uw8);
                let un16 = _mm256_cvtepu8_epi16(un8);
                let diag16 =
                    _mm256_add_epi16(_mm256_cvtepu8_epi16(unw8), _mm256_cvtepu8_epi16(une8));
                let thr16 = _mm256_add_epi16(_mm256_add_epi16(w16, un16), _mm256_set1_epi16(2));
                let gt16 = _mm256_cmpgt_epi16(diag16, thr16);
                let gt8 = _mm_packs_epi16(
                    _mm256_castsi256_si128(gt16),
                    _mm256_extracti128_si256::<1>(gt16),
                );
                _mm_and_si128(gt8, c4_8)
            } else {
                zero8
            };
            let sw2 = _mm_and_si128(_mm_add_epi8(uw8, uw8), c2_8);
            let sn1 = _mm_and_si128(un8, c1_8);
            let raw8 = _mm_or_si128(_mm_or_si128(act_sh3, cr4), _mm_or_si128(sw2, sn1));
            let ctx = lut64_vpermb(t, $i.cmap512, raw8);
            let $idx = _mm512_or_si512(
                _mm512_slli_epi32::<LOG_M>(ctx),
                _mm512_and_si512($i.x, m_mask),
            );
        };
    }

    prep_edge!(*a, inw_a, run_a, act_a, idx_a);
    prep_edge!(*b, inw_b, run_b, act_b, idx_b);
    prep_edge!(*c, inw_c, run_c, act_c, idx_c);
    let ea = gather_dec512(t4, a.dec, idx_a);
    let eb = gather_dec512(t4, b.dec, idx_b);
    let ec = gather_dec512(t4, c.dec, idx_c);
    avx512_finish_step!(t, t4, *a, act_a, ea, oa, LOG_M, IS_U16);
    avx512_finish_step!(t, t4, *b, act_b, eb, ob, LOG_M, IS_U16);
    avx512_finish_step!(t, t4, *c, act_c, ec, oc, LOG_M, IS_U16);
}

/// 3-way phase-interleaved AVX-512 row decoder.
#[attune(wrap, import_intrinsics)]
fn decode_row3_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    md: [&DecModelV2; 3],
    dec: [&[u32; TBL_LEN]; 3],
    words: [&Words<'_>; 3],
    st: [&mut LaneState; 3],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 3],
    prev: [&[[u8; NL]]; 3],
    cross: [Option<&[[u8; NL]]>; 3],
    out: [&mut OutRow<'_>; 3],
) {
    let t4 = t.v4();
    let widv = ld32(t4, widths);
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let [sa, sb, sc] = st;
    let [oa, ob, oc] = out;
    let mut a = inst512(t, md[0], dec[0], words[0], sa, prev[0], cross[0], rows[0]);
    let mut b = inst512(t, md[1], dec[1], words[1], sb, prev[1], cross[1], rows[1]);
    let mut c = inst512(t, md[2], dec[2], words[2], sc, prev[2], cross[2], rows[2]);
    if a.xi < lw && b.xi < lw && c.xi < lw {
        step_edge3_avx512::<LOG_M, TBL_LEN, IS_U16>(
            t,
            &mut a,
            &mut b,
            &mut c,
            widv,
            lw,
            [oa, ob, oc],
        );
    } else {
        if a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
        }
        if b.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
        }
        if c.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, widv, lw, oc);
        }
    }
    if a.xi < inner_w && b.xi < inner_w && c.xi < inner_w {
        decode_row3_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(
            t,
            &mut a,
            &mut b,
            &mut c,
            widv,
            lw,
            inner_w,
            [oa, ob, oc],
        );
    }
    drain_pair_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &mut b, widv, lw, inner_w, oa, ob);
    drain_pair_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &mut c, widv, lw, inner_w, oa, oc);
    drain_pair_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &mut c, widv, lw, inner_w, ob, oc);
    if a.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, inner_w, ob);
    }
    if c.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, widv, lw, inner_w, oc);
    }
    while a.xi < lw && b.xi < lw && c.xi < lw {
        step_edge3_avx512::<LOG_M, TBL_LEN, IS_U16>(
            t,
            &mut a,
            &mut b,
            &mut c,
            widv,
            lw,
            [oa, ob, oc],
        );
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
    }
    while c.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, widv, lw, oc);
    }
    finish512(t, &a, sa);
    finish512(t, &b, sb);
    finish512(t, &c, sc);
}

/// 4-way phase-interleaved AVX-512 row decoder for RGBA8/RGBA16.
#[attune(wrap, import_intrinsics)]
fn decode_row4_avx512<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: X64V4xToken,
    md: [&DecModelV2; 4],
    dec: [&[u32; TBL_LEN]; 4],
    words: [&Words<'_>; 4],
    st: [&mut LaneState; 4],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 4],
    prev: [&[[u8; NL]]; 4],
    cross: [Option<&[[u8; NL]]>; 4],
    out: [&mut OutRow<'_>; 4],
) {
    let (t3, t4) = (t.v3(), t.v4());
    let widv = ld32(t4, widths);
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let [sa, sb, sc, sd] = st;
    let [oa, ob, oc, od] = out;
    let mut a = inst512(t, md[0], dec[0], words[0], sa, prev[0], cross[0], rows[0]);
    let mut b = inst512(t, md[1], dec[1], words[1], sb, prev[1], cross[1], rows[1]);
    let mut c = inst512(t, md[2], dec[2], words[2], sc, prev[2], cross[2], rows[2]);
    let mut d = inst512(t, md[3], dec[3], words[3], sd, prev[3], cross[3], rows[3]);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
    }
    if c.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, widv, lw, oc);
    }
    if d.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut d, widv, lw, od);
    }
    while a.xi < inner_w && b.xi < inner_w && c.xi < inner_w && d.xi < inner_w {
        if _mm512_test_epi32_mask(d.run, d.run) == 0xFFFF {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut d, widv, lw, od);
            continue;
        }
        if _mm512_test_epi32_mask(a.run, a.run) != 0xFFFF
            && _mm512_test_epi32_mask(b.run, b.run) != 0xFFFF
            && _mm512_test_epi32_mask(c.run, c.run) != 0xFFFF
        {
            avx512_prep_idx!(t, t3, a, act_a, idx_a, LOG_M);
            avx512_prep_idx!(t, t3, b, act_b, idx_b, LOG_M);
            avx512_prep_idx!(t, t3, c, act_c, idx_c, LOG_M);
            avx512_prep_idx!(t, t3, d, act_d, idx_d, LOG_M);
            let ea = gather_dec512(t4, a.dec, idx_a);
            let eb = gather_dec512(t4, b.dec, idx_b);
            let ec = gather_dec512(t4, c.dec, idx_c);
            let ed = gather_dec512(t4, d.dec, idx_d);
            avx512_finish_step!(t, t4, a, act_a, ea, oa, LOG_M, IS_U16);
            avx512_finish_step!(t, t4, b, act_b, eb, ob, LOG_M, IS_U16);
            avx512_finish_step!(t, t4, c, act_c, ec, oc, LOG_M, IS_U16);
            avx512_finish_step!(t, t4, d, act_d, ed, od, LOG_M, IS_U16);
        } else {
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, widv, lw, oc);
            step_inner_one_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut d, widv, lw, od);
        }
    }
    if a.xi < inner_w && b.xi < inner_w && c.xi < inner_w {
        decode_row3_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(
            t,
            &mut a,
            &mut b,
            &mut c,
            widv,
            lw,
            inner_w,
            [oa, ob, oc],
        );
    }
    drain_pair_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &mut b, widv, lw, inner_w, oa, ob);
    drain_pair_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &mut c, widv, lw, inner_w, oa, oc);
    drain_pair_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &mut c, widv, lw, inner_w, ob, oc);
    if a.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, inner_w, ob);
    }
    if c.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, widv, lw, inner_w, oc);
    }
    if d.xi < inner_w {
        drain_inner_avx512::<LOG_M, TBL_LEN, IS_U16>(t, &mut d, widv, lw, inner_w, od);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, widv, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, widv, lw, ob);
    }
    while c.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, widv, lw, oc);
    }
    while d.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut d, widv, lw, od);
    }
    finish512(t, &a, sa);
    finish512(t, &b, sb);
    finish512(t, &c, sc);
    finish512(t, &d, sd);
}

pub(super) fn decode_row4_avx512_dispatch(
    t: X64V4xToken,
    md: [&DecModelV2; 4],
    words: [&Words<'_>; 4],
    st: [&mut LaneState; 4],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 4],
    prev: [&[[u8; NL]]; 4],
    cross: [Option<&[[u8; NL]]>; 4],
    out: [&mut OutRow<'_>; 4],
) {
    match (&md[0].dec, md[0].depth > 8) {
        (DecTableV2::M8(d0), false) => {
            let dec = [d0, md[1].dec.as_m8(), md[2].dec.as_m8(), md[3].dec.as_m8()];
            decode_row4_avx512::<8, TBL_LEN_M8, false>(
                t, md, dec, words, st, widths, lw, rows, prev, cross, out,
            );
        }
        (DecTableV2::M9(d0), false) => {
            let dec = [d0, md[1].dec.as_m9(), md[2].dec.as_m9(), md[3].dec.as_m9()];
            decode_row4_avx512::<9, TBL_LEN_M9, false>(
                t, md, dec, words, st, widths, lw, rows, prev, cross, out,
            );
        }
        (DecTableV2::M9(d0), true) => {
            let dec = [d0, md[1].dec.as_m9(), md[2].dec.as_m9(), md[3].dec.as_m9()];
            decode_row4_avx512::<9, TBL_LEN_M9, true>(
                t, md, dec, words, st, widths, lw, rows, prev, cross, out,
            );
        }
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}

pub(super) fn decode_row3_avx512_dispatch(
    t: X64V4xToken,
    md: [&DecModelV2; 3],
    words: [&Words<'_>; 3],
    st: [&mut LaneState; 3],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 3],
    prev: [&[[u8; NL]]; 3],
    cross: [Option<&[[u8; NL]]>; 3],
    out: [&mut OutRow<'_>; 3],
) {
    match (&md[0].dec, md[0].depth > 8) {
        (DecTableV2::M8(d0), false) => {
            let dec = [d0, md[1].dec.as_m8(), md[2].dec.as_m8()];
            decode_row3_avx512::<8, TBL_LEN_M8, false>(
                t, md, dec, words, st, widths, lw, rows, prev, cross, out,
            );
        }
        (DecTableV2::M9(d0), false) => {
            let dec = [d0, md[1].dec.as_m9(), md[2].dec.as_m9()];
            decode_row3_avx512::<9, TBL_LEN_M9, false>(
                t, md, dec, words, st, widths, lw, rows, prev, cross, out,
            );
        }
        (DecTableV2::M9(d0), true) => {
            let dec = [d0, md[1].dec.as_m9(), md[2].dec.as_m9()];
            decode_row3_avx512::<9, TBL_LEN_M9, true>(
                t, md, dec, words, st, widths, lw, rows, prev, cross, out,
            );
        }
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}

pub(super) fn decode_row_avx512_dispatch(
    t: X64V4xToken,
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
    match (&md.dec, md.depth > 8) {
        (DecTableV2::M8(dec), false) => {
            decode_row_avx512::<8, TBL_LEN_M8, false>(
                t, md, dec, words, st, widths, lw, row, prev, cross, out,
            );
        }
        (DecTableV2::M9(dec), false) => {
            decode_row_avx512::<9, TBL_LEN_M9, false>(
                t, md, dec, words, st, widths, lw, row, prev, cross, out,
            );
        }
        (DecTableV2::M9(dec), true) => {
            decode_row_avx512::<9, TBL_LEN_M9, true>(
                t, md, dec, words, st, widths, lw, row, prev, cross, out,
            );
        }
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}

pub(super) fn decode_row2_avx512_dispatch(
    t: X64V4xToken,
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
    match (&md[0].dec, md[0].depth > 8) {
        (DecTableV2::M8(d0), false) => {
            let dec = [d0, md[1].dec.as_m8()];
            decode_row2_avx512::<8, TBL_LEN_M8, false>(
                t, md, dec, words, st, widths, lw, row, prev, cross, out,
            );
        }
        (DecTableV2::M9(d0), false) => {
            let dec = [d0, md[1].dec.as_m9()];
            decode_row2_avx512::<9, TBL_LEN_M9, false>(
                t, md, dec, words, st, widths, lw, row, prev, cross, out,
            );
        }
        (DecTableV2::M9(d0), true) => {
            let dec = [d0, md[1].dec.as_m9()];
            decode_row2_avx512::<9, TBL_LEN_M9, true>(
                t, md, dec, words, st, widths, lw, row, prev, cross, out,
            );
        }
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}
