//! Safe AArch64 NEON 16-lane Tag 1 (`rans_v2`) row decoder built on
//! [`crate::rans::core_neon`] (`#![forbid(unsafe_code)]`, `#[attune]` only).

use super::*;
use crate::rans::core_neon::{
    HybridKNeon, all_in_run_neon, all_run_skip_neon, extra_phase_all4, extra_phase4, gather_all,
    is_all_zero_u32, ld16_u32, no_extra_all4, no_extra_bits, no_extra4, st16_u32,
    step_run_mask_neon, token_update_all4, token_update4,
};
use archmage::prelude::*;

struct InstNeon<'a, 'w, const TBL_LEN: usize> {
    cmap: uint8x16x4_t,
    hk: HybridKNeon,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    neg_sh: int16x8_t,
    x: [uint32x4_t; 4],
    r: [uint32x4_t; 4],
    w8: uint8x16_t,
    wp: usize,
    xi: usize,
    row: usize,
}

#[attune(neon, import_intrinsics)]
fn pack16_u8(_t: NeonToken, v: [uint32x4_t; 4]) -> uint8x16_t {
    let p01 = vcombine_u16(vmovn_u32(v[0]), vmovn_u32(v[1]));
    let p23 = vcombine_u16(vmovn_u32(v[2]), vmovn_u32(v[3]));
    vcombine_u8(vmovn_u16(p01), vmovn_u16(p23))
}

#[attune(neon, import_intrinsics)]
fn store_row_neon<const IS_U16: bool>(
    t: NeonToken,
    v: [uint32x4_t; 4],
    neg_sh: int16x8_t,
    x: usize,
    out: &mut OutRow<'_>,
) -> uint8x16_t {
    let w8 = if IS_U16 {
        let p01 = vcombine_u16(vmovn_u32(v[0]), vmovn_u32(v[1]));
        let p23 = vcombine_u16(vmovn_u32(v[2]), vmovn_u32(v[3]));
        let q16 = bytemuck::cast_mut::<[u16; NL], [[u16; 8]; 2]>(&mut out.raw16[x]);
        vst1q_u16(&mut q16[0], p01);
        vst1q_u16(&mut q16[1], p23);
        let s01 = vshlq_u16(p01, neg_sh);
        let s23 = vshlq_u16(p23, neg_sh);
        vcombine_u8(vqmovn_u16(s01), vqmovn_u16(s23))
    } else {
        pack16_u8(t, v)
    };
    vst1q_u8(&mut out.ctx8[x], w8);
    w8
}

#[attune(neon, import_intrinsics)]
fn inst_neon<'a, 'w, const TBL_LEN: usize>(
    t: NeonToken,
    md: &'a DecModelV2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    st: &LaneState,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    row: usize,
) -> InstNeon<'a, 'w, TBL_LEN> {
    let [c0, c1, c2, c3] = bytemuck::cast_ref::<[u8; RAW_CLASSES], [[u8; 16]; 4]>(&md.ctx_map);
    let cmap = uint8x16x4_t(vld1q_u8(c0), vld1q_u8(c1), vld1q_u8(c2), vld1q_u8(c3));
    let spec = HybridUintSpec::new(md.vt, u32::from(md.k_low), u32::from(md.k_low), 2);
    InstNeon {
        cmap,
        hk: HybridKNeon::from_spec(t, spec),
        dec,
        w,
        prev,
        cross,
        neg_sh: vdupq_n_s16(-i16::from(md.ctx_shift)),
        x: ld16_u32(t, &st.x),
        r: ld16_u32(t, &st.run),
        w8: vdupq_n_u8(0),
        wp: st.wp,
        xi: 0,
        row,
    }
}

#[attune(neon, import_intrinsics)]
fn finish_neon<const TBL_LEN: usize>(
    t: NeonToken,
    i: &InstNeon<'_, '_, TBL_LEN>,
    st: &mut LaneState,
) {
    st16_u32(t, &mut st.x, &i.x);
    st16_u32(t, &mut st.run, &i.r);
    st.wp = i.wp;
}

/// 16-lane `bitlen(act_sat).min(7) << 3` directly in 4 NEON instructions via `vclzq_u8`.
#[attune(neon, import_intrinsics)]
fn bitlen_clamped7_sh3_u8(_t: NeonToken, act_sat: uint8x16_t) -> uint8x16_t {
    let clz = vclzq_u8(act_sat);
    let act8 = vsubq_u8(vdupq_n_u8(8), vmaxq_u8(clz, vdupq_n_u8(1)));
    vshlq_n_u8::<3>(act8)
}

/// Interior `Grid3Res` raw class (`0..=63` per byte in `uint8x16_t`) for `row > 0`.
#[attune(neon, import_intrinsics)]
fn grid3res_inner_row_gt0_const<const HAS_CROSS: bool>(
    t: NeonToken,
    x: usize,
    w8: uint8x16_t,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> uint8x16_t {
    let c1_8 = vdupq_n_u8(1);
    let c2_8 = vdupq_n_u8(2);
    let c4_8 = vdupq_n_u8(4);

    let un8 = vld1q_u8(&prev[x]);
    let unw8 = vld1q_u8(&prev[x - 1]);
    let une8 = vld1q_u8(&prev[x + 1]);
    let bs_sat = vqaddq_u8(w8, un8);
    let diag_sat = vqaddq_u8(unw8, une8);
    let act_sat = vqaddq_u8(vqaddq_u8(bs_sat, bs_sat), diag_sat);
    let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);
    let cr4 = if HAS_CROSS {
        let cr = cross.unwrap();
        vandq_u8(vcgtq_u8(vld1q_u8(&cr[x]), c2_8), c4_8)
    } else {
        let c2_16 = vdupq_n_u16(2);
        let d_lo = vaddl_u8(vget_low_u8(unw8), vget_low_u8(une8));
        let d_hi = vaddl_high_u8(unw8, une8);
        let b_lo = vaddq_u16(vaddl_u8(vget_low_u8(w8), vget_low_u8(un8)), c2_16);
        let b_hi = vaddq_u16(vaddl_high_u8(w8, un8), c2_16);
        let gt8 = vcombine_u8(
            vmovn_u16(vcgtq_u16(d_lo, b_lo)),
            vmovn_u16(vcgtq_u16(d_hi, b_hi)),
        );
        vandq_u8(gt8, c4_8)
    };
    let sw2 = vandq_u8(vshlq_n_u8::<1>(w8), c2_8);
    let sn1 = vandq_u8(un8, c1_8);
    vorrq_u8(vorrq_u8(act_sh3, cr4), vorrq_u8(sw2, sn1))
}

#[attune(neon, import_intrinsics)]
fn grid3res_inner_row_gt0_dyn(
    t: NeonToken,
    x: usize,
    w8: uint8x16_t,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> uint8x16_t {
    if cross.is_some() {
        grid3res_inner_row_gt0_const::<true>(t, x, w8, prev, cross)
    } else {
        grid3res_inner_row_gt0_const::<false>(t, x, w8, prev, None)
    }
}

/// Computes all 16 table indices via single-instruction `vqtbl4q_u8` 64-byte context lookup.
#[attune(neon, import_intrinsics)]
fn idx_all<const LOG_M: i32>(
    _t: NeonToken,
    cmap: uint8x16x4_t,
    raw8: uint8x16_t,
    x: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let ctx8 = vqtbl4q_u8(cmap, raw8);
    let lo16 = vmovl_u8(vget_low_u8(ctx8));
    let hi16 = vmovl_high_u8(ctx8);
    let c = [
        vmovl_u16(vget_low_u16(lo16)),
        vmovl_high_u16(lo16),
        vmovl_u16(vget_low_u16(hi16)),
        vmovl_high_u16(hi16),
    ];
    let m_mask = vdupq_n_u32((1u32 << LOG_M) - 1);
    [
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[0]), vandq_u32(x[0], m_mask)),
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[1]), vandq_u32(x[1], m_mask)),
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[2]), vandq_u32(x[2], m_mask)),
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[3]), vandq_u32(x[3], m_mask)),
    ]
}

/// Finish an all-active interior step given gathered `e[0..4]`.
#[attune(neon, import_intrinsics)]
fn finish_all4<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
    inst: &mut InstNeon<'_, '_, TBL_LEN>,
    e: &[uint32x4_t; 4],
    out: &mut OutRow<'_>,
) {
    let x = inst.xi;
    token_update_all4::<LOG_M>(
        t,
        inst.hk.m1248_8,
        inst.hk.rans_l,
        e,
        inst.w,
        &mut inst.wp,
        &mut inst.x,
    );
    let hi = vorrq_u32(vorrq_u32(e[0], e[1]), vorrq_u32(e[2], e[3]));
    let w = if no_extra_bits(t, hi) {
        no_extra_all4(t, &inst.hk, &mut inst.r, e)
    } else {
        extra_phase_all4::<true>(
            t,
            &inst.hk,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.r,
            e,
        )
    };
    inst.w8 = store_row_neon::<IS_U16>(t, w, inst.neg_sh, x, out);
    inst.xi = x + 1;
}

/// Finish a masked interior step given gathered `e[0..4]` and active mask `act[0..4]`.
#[attune(neon, import_intrinsics)]
fn finish_masked4<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
    inst: &mut InstNeon<'_, '_, TBL_LEN>,
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
    out: &mut OutRow<'_>,
) {
    let x = inst.xi;
    token_update4::<LOG_M>(t, &inst.hk, e, act, inst.w, &mut inst.wp, &mut inst.x);
    let hi = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let w = if no_extra_bits(t, hi) {
        no_extra4(t, &inst.hk, &mut inst.r, act, e)
    } else {
        extra_phase4::<true>(
            t,
            &inst.hk,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.r,
            act,
            e,
        )
    };
    inst.w8 = store_row_neon::<IS_U16>(t, w, inst.neg_sh, x, out);
    inst.xi = x + 1;
}

/// General step for edge columns (`x == 0`, `x >= min_w - 1`), `row == 0`, or all-run skip.
#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_slow<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
    i: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut OutRow<'_>,
) {
    let zero = vdupq_n_u32(0);
    let zero8 = vdupq_n_u8(0);
    let (row, x) = (i.row, i.xi);
    let colv = vdupq_n_u32(x as u32);
    let inw = [
        vcgtq_u32(wid[0], colv),
        vcgtq_u32(wid[1], colv),
        vcgtq_u32(wid[2], colv),
        vcgtq_u32(wid[3], colv),
    ];
    let inr = [
        vandq_u32(vcgtq_u32(i.r[0], zero), inw[0]),
        vandq_u32(vcgtq_u32(i.r[1], zero), inw[1]),
        vandq_u32(vcgtq_u32(i.r[2], zero), inw[2]),
        vandq_u32(vcgtq_u32(i.r[3], zero), inw[3]),
    ];
    let idle = [
        vorrq_u32(inr[0], vmvnq_u32(inw[0])),
        vorrq_u32(inr[1], vmvnq_u32(inw[1])),
        vorrq_u32(inr[2], vmvnq_u32(inw[2])),
        vorrq_u32(inr[3], vmvnq_u32(inw[3])),
    ];
    let all_idle = vandq_u32(vandq_u32(idle[0], idle[1]), vandq_u32(idle[2], idle[3]));
    if vminvq_u32(all_idle) != 0 {
        let kk = all_run_skip_neon(t, &mut i.r, wid, colv, &inw, lw - x);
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

    let mut act = [zero; 4];
    for g in 0..4 {
        i.r[g] = vaddq_u32(i.r[g], inr[g]);
        act[g] = vbicq_u32(inw[g], inr[g]);
    }

    let (un8, unw8, une8) = if row > 0 {
        let n8 = vld1q_u8(&i.prev[x]);
        let nw8 = if x > 0 { vld1q_u8(&i.prev[x - 1]) } else { n8 };
        let x_next = (x + 1).min(lw - 1);
        let ne_raw = vld1q_u8(&i.prev[x_next]);
        let next_col = vdupq_n_u32((x + 1) as u32);
        let hm = [
            vcgtq_u32(wid[0], next_col),
            vcgtq_u32(wid[1], next_col),
            vcgtq_u32(wid[2], next_col),
            vcgtq_u32(wid[3], next_col),
        ];
        let hm8 = pack16_u8(t, hm);
        (n8, nw8, vbslq_u8(hm8, ne_raw, n8))
    } else {
        (zero8, zero8, zero8)
    };

    let uw8 = if x > 0 { i.w8 } else { zero8 };
    let bs_sat = match (x > 0, row > 0) {
        (true, true) => vqaddq_u8(uw8, un8),
        (true, false) => vqaddq_u8(uw8, uw8),
        (false, true) => vqaddq_u8(un8, un8),
        (false, false) => zero8,
    };
    let diag_sat = vqaddq_u8(unw8, une8);
    let act_sat = vqaddq_u8(vqaddq_u8(bs_sat, bs_sat), diag_sat);
    let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);

    let c1_8 = vdupq_n_u8(1);
    let c2_8 = vdupq_n_u8(2);
    let c4_8 = vdupq_n_u8(4);
    let cr4 = if let Some(cr) = i.cross {
        vandq_u8(vcgtq_u8(vld1q_u8(&cr[x]), c2_8), c4_8)
    } else {
        let c2_16 = vdupq_n_u16(2);
        let d_lo = vaddl_u8(vget_low_u8(unw8), vget_low_u8(une8));
        let d_hi = vaddl_high_u8(unw8, une8);
        let b_lo = vaddq_u16(vaddl_u8(vget_low_u8(uw8), vget_low_u8(un8)), c2_16);
        let b_hi = vaddq_u16(vaddl_high_u8(uw8, un8), c2_16);
        let gt8 = vcombine_u8(
            vmovn_u16(vcgtq_u16(d_lo, b_lo)),
            vmovn_u16(vcgtq_u16(d_hi, b_hi)),
        );
        vandq_u8(gt8, c4_8)
    };
    let sw2 = vandq_u8(vshlq_n_u8::<1>(uw8), c2_8);
    let sn1 = vandq_u8(un8, c1_8);
    let raw8 = vorrq_u8(vorrq_u8(act_sh3, cr4), vorrq_u8(sw2, sn1));

    let idx = idx_all::<LOG_M>(t, i.cmap, raw8, &i.x);
    let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
    finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, i, &act, &e, out);
}

/// Out-of-line interior step when at least one lane is inside a zero run (`or_r != 0`).
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn step_inner_run<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
    i: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut OutRow<'_>,
) {
    if all_in_run_neon(t, &i.r) {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, i, wid, lw, out);
        return;
    }
    let act = step_run_mask_neon(t, &mut i.r);
    let raw8 = grid3res_inner_row_gt0_dyn(t, i.xi, i.w8, i.prev, i.cross);
    let idx = idx_all::<LOG_M>(t, i.cmap, raw8, &i.x);
    let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
    finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, i, &act, &e, out);
}

/// Out-of-line single-slot interior step (handles both all-active and run lanes).
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn step_inner_one_neon<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
    i: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut OutRow<'_>,
) {
    let or_r = vorrq_u32(vorrq_u32(i.r[0], i.r[1]), vorrq_u32(i.r[2], i.r[3]));
    if is_all_zero_u32(t, or_r) {
        let raw8 = grid3res_inner_row_gt0_dyn(t, i.xi, i.w8, i.prev, i.cross);
        let idx = idx_all::<LOG_M>(t, i.cmap, raw8, &i.x);
        let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
        finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, i, &e, out);
    } else {
        step_inner_run::<LOG_M, TBL_LEN, IS_U16>(t, i, wid, lw, out);
    }
}

#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
fn drain_inner_neon<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
    a: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    inner_w: usize,
    out: &mut OutRow<'_>,
) {
    while a.xi < inner_w {
        let or_r = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
        if is_all_zero_u32(t, or_r) {
            let raw8 = grid3res_inner_row_gt0_dyn(t, a.xi, a.w8, a.prev, a.cross);
            let idx = idx_all::<LOG_M>(t, a.cmap, raw8, &a.x);
            let e = gather_all::<TBL_LEN>(t, a.dec, &idx);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, a, &e, out);
        } else {
            step_inner_run::<LOG_M, TBL_LEN, IS_U16>(t, a, wid, lw, out);
        }
    }
}

#[attune(wrap, import_intrinsics)]
fn decode_row_neon<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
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
    let wid = ld16_u32(t, widths);
    let mut a = inst_neon(t, md, dec, words, st, prev, cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
        }
        finish_neon(t, &a, st);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
    }
    if cross.is_none() {
        while a.xi < inner_w {
            let or_r = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
            if is_all_zero_u32(t, or_r) {
                let raw8 = grid3res_inner_row_gt0_const::<false>(t, a.xi, a.w8, a.prev, None);
                let idx = idx_all::<LOG_M>(t, a.cmap, raw8, &a.x);
                let e = gather_all::<TBL_LEN>(t, a.dec, &idx);
                finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &e, out);
            } else {
                step_inner_run::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
            }
        }
    } else if a.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, inner_w, out);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
    }
    finish_neon(t, &a, st);
}

/// Phase-interleaved 2-slot NEON row decoder.
#[attune(wrap, import_intrinsics)]
fn decode_row2_neon<
    const LOG_M: i32,
    const TBL_LEN: usize,
    const HAS_CROSS: bool,
    const IS_U16: bool,
>(
    t: NeonToken,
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
    let wid = ld16_u32(t, widths);
    let [sa, sb] = st;
    let [oa, ob] = out;
    let mut a = inst_neon(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
    let mut b = inst_neon(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
        }
        finish_neon(t, &a, sa);
        finish_neon(t, &b, sb);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
    }
    if a.xi < inner_w && b.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, HAS_CROSS, HAS_CROSS, IS_U16>(
            t, &mut a, &mut b, &wid, lw, inner_w, oa, ob,
        );
    }
    if a.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, inner_w, ob);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
    }
    finish_neon(t, &a, sa);
    finish_neon(t, &b, sb);
}

/// 2-way lockstep interior drain preserving overlapped 32-lane gathers.
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn drain_pair_neon<
    const LOG_M: i32,
    const TBL_LEN: usize,
    const CA: bool,
    const CB: bool,
    const IS_U16: bool,
>(
    t: NeonToken,
    a: &mut InstNeon<'_, '_, TBL_LEN>,
    b: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    inner_w: usize,
    oa: &mut OutRow<'_>,
    ob: &mut OutRow<'_>,
) {
    while a.xi < inner_w && b.xi < inner_w {
        let or_a = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
        let or_b = vorrq_u32(vorrq_u32(b.r[0], b.r[1]), vorrq_u32(b.r[2], b.r[3]));
        if is_all_zero_u32(t, vorrq_u32(or_a, or_b)) {
            let raw_a = grid3res_inner_row_gt0_const::<CA>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<CB>(t, b.xi, b.w8, b.prev, b.cross);
            let idx_a = idx_all::<LOG_M>(t, a.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.cmap, raw_b, &b.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, a, &ea, oa);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, b, &eb, ob);
        } else if !all_in_run_neon(t, &a.r) && !all_in_run_neon(t, &b.r) {
            let act_a = step_run_mask_neon(t, &mut a.r);
            let act_b = step_run_mask_neon(t, &mut b.r);
            let raw_a = grid3res_inner_row_gt0_const::<CA>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<CB>(t, b.xi, b.w8, b.prev, b.cross);
            let idx_a = idx_all::<LOG_M>(t, a.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.cmap, raw_b, &b.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, a, &act_a, &ea, oa);
            finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, b, &act_b, &eb, ob);
        } else {
            step_inner_one_neon::<LOG_M, TBL_LEN, IS_U16>(t, a, wid, lw, oa);
            step_inner_one_neon::<LOG_M, TBL_LEN, IS_U16>(t, b, wid, lw, ob);
        }
    }
}

/// Phase-interleaved 3-slot NEON row decoder: `[R'(dy), B'(dy), G(dy+1)]`.
#[attune(wrap, import_intrinsics)]
fn decode_row3_neon<const LOG_M: i32, const TBL_LEN: usize, const IS_U16: bool>(
    t: NeonToken,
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
    let wid = ld16_u32(t, widths);
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let [sa, sb, sc] = st;
    let [oa, ob, oc] = out;
    let mut a = inst_neon(t, md[0], dec[0], words[0], sa, prev[0], cross[0], rows[0]);
    let mut b = inst_neon(t, md[1], dec[1], words[1], sb, prev[1], cross[1], rows[1]);
    let mut c = inst_neon(t, md[2], dec[2], words[2], sc, prev[2], cross[2], rows[2]);

    if rows[0] == 0 || rows[1] == 0 || rows[2] == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
        }
        if rows[2] == 0 {
            while c.xi < lw {
                step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, oc);
            }
        } else {
            if c.xi < lw {
                step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, oc);
            }
            if c.xi < inner_w {
                drain_inner_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, inner_w, oc);
            }
            while c.xi < lw {
                step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, oc);
            }
        }
        finish_neon(t, &a, sa);
        finish_neon(t, &b, sb);
        finish_neon(t, &c, sc);
        return;
    }

    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
    }
    if c.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, oc);
    }
    while a.xi < inner_w && b.xi < inner_w && c.xi < inner_w {
        let or_a = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
        let or_b = vorrq_u32(vorrq_u32(b.r[0], b.r[1]), vorrq_u32(b.r[2], b.r[3]));
        let or_c = vorrq_u32(vorrq_u32(c.r[0], c.r[1]), vorrq_u32(c.r[2], c.r[3]));
        if is_all_zero_u32(t, vorrq_u32(vorrq_u32(or_a, or_b), or_c)) {
            let raw_a = grid3res_inner_row_gt0_const::<true>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<true>(t, b.xi, b.w8, b.prev, b.cross);
            let raw_c = grid3res_inner_row_gt0_const::<false>(t, c.xi, c.w8, c.prev, None);
            let idx_a = idx_all::<LOG_M>(t, a.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.cmap, raw_b, &b.x);
            let idx_c = idx_all::<LOG_M>(t, c.cmap, raw_c, &c.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            let ec = gather_all::<TBL_LEN>(t, c.dec, &idx_c);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &ea, oa);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &eb, ob);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &ec, oc);
        } else if !all_in_run_neon(t, &a.r)
            && !all_in_run_neon(t, &b.r)
            && !all_in_run_neon(t, &c.r)
        {
            let act_a = step_run_mask_neon(t, &mut a.r);
            let act_b = step_run_mask_neon(t, &mut b.r);
            let act_c = step_run_mask_neon(t, &mut c.r);
            let raw_a = grid3res_inner_row_gt0_const::<true>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<true>(t, b.xi, b.w8, b.prev, b.cross);
            let raw_c = grid3res_inner_row_gt0_const::<false>(t, c.xi, c.w8, c.prev, None);
            let idx_a = idx_all::<LOG_M>(t, a.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.cmap, raw_b, &b.x);
            let idx_c = idx_all::<LOG_M>(t, c.cmap, raw_c, &c.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            let ec = gather_all::<TBL_LEN>(t, c.dec, &idx_c);
            finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &act_a, &ea, oa);
            finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &act_b, &eb, ob);
            finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &act_c, &ec, oc);
        } else {
            step_inner_one_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
            step_inner_one_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
            step_inner_one_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, oc);
        }
    }
    if a.xi < inner_w && b.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, true, true, IS_U16>(
            t, &mut a, &mut b, &wid, lw, inner_w, oa, ob,
        );
    }
    if a.xi < inner_w && c.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, true, false, IS_U16>(
            t, &mut a, &mut c, &wid, lw, inner_w, oa, oc,
        );
    }
    if b.xi < inner_w && c.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, true, false, IS_U16>(
            t, &mut b, &mut c, &wid, lw, inner_w, ob, oc,
        );
    }
    if a.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, inner_w, ob);
    }
    if c.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, inner_w, oc);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
    }
    while c.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut c, &wid, lw, oc);
    }
    finish_neon(t, &a, sa);
    finish_neon(t, &b, sb);
    finish_neon(t, &c, sc);
}

pub(super) fn decode_row_neon_dispatch(
    t: NeonToken,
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
        (DecTableV2::M8(dec), false) => decode_row_neon::<8, TBL_LEN_M8, false>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
        (DecTableV2::M9(dec), false) => decode_row_neon::<9, TBL_LEN_M9, false>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
        (DecTableV2::M9(dec), true) => decode_row_neon::<9, TBL_LEN_M9, true>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}

pub(super) fn decode_row2_neon_dispatch(
    t: NeonToken,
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
        ($lm:expr, $len:expr, $u16:expr, $d0:expr, $d1:expr) => {{
            if cross.is_some() {
                decode_row2_neon::<$lm, $len, true, $u16>(
                    t,
                    md,
                    [$d0, $d1],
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
                decode_row2_neon::<$lm, $len, false, $u16>(
                    t,
                    md,
                    [$d0, $d1],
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
    match (&md[0].dec, md[0].depth > 8) {
        (DecTableV2::M8(d0), false) => go2!(8, TBL_LEN_M8, false, d0, md[1].dec.as_m8()),
        (DecTableV2::M9(d0), false) => go2!(9, TBL_LEN_M9, false, d0, md[1].dec.as_m9()),
        (DecTableV2::M9(d0), true) => go2!(9, TBL_LEN_M9, true, d0, md[1].dec.as_m9()),
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}

pub(super) fn decode_row3_neon_dispatch(
    t: NeonToken,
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
        (DecTableV2::M8(d0), false) => decode_row3_neon::<8, TBL_LEN_M8, false>(
            t,
            md,
            [d0, md[1].dec.as_m8(), md[2].dec.as_m8()],
            words,
            st,
            widths,
            lw,
            rows,
            prev,
            cross,
            out,
        ),
        (DecTableV2::M9(d0), false) => decode_row3_neon::<9, TBL_LEN_M9, false>(
            t,
            md,
            [d0, md[1].dec.as_m9(), md[2].dec.as_m9()],
            words,
            st,
            widths,
            lw,
            rows,
            prev,
            cross,
            out,
        ),
        (DecTableV2::M9(d0), true) => decode_row3_neon::<9, TBL_LEN_M9, true>(
            t,
            md,
            [d0, md[1].dec.as_m9(), md[2].dec.as_m9()],
            words,
            st,
            widths,
            lw,
            rows,
            prev,
            cross,
            out,
        ),
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}
