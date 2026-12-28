//! Tag 0 adaptive aarch64 NEON row decoders built on the shared
//! [`super::core_neon`] primitives (`#![forbid(unsafe_code)]`, `#[attune]` only).

use super::core::{HybridUintSpec, LaneState, NL, Words};
use super::core_neon::{
    HybridKNeon, all_in_run_neon, all_run_skip_neon, extra_phase_all4, extra_phase4, gather_all,
    is_all_zero_u32, ld16_u32, no_extra_all4, no_extra_bits, no_extra4, st16_u32,
    step_run_mask_neon, token_update_all4, token_update4,
};
use super::{DecModel, LOG_M, TABLE};
use archmage::prelude::*;

const LOG_M_I32: i32 = LOG_M as i32;

struct Inst<'a, 'w> {
    cmapv: uint8x16_t,
    hk: HybridKNeon,
    dec: &'a [u32; TABLE],
    w: &'a Words<'w>,
    prev: &'a [[u16; NL]],
    cross: Option<&'a [[u16; NL]]>,
    x: [uint32x4_t; 4],
    run: [uint32x4_t; 4],
    west: [uint32x4_t; 4],
    wp: usize,
    xi: usize,
    row: usize,
}

#[attune(neon, import_intrinsics)]
fn ld16_all(_t: NeonToken, p: &[u16; NL]) -> [uint32x4_t; 4] {
    let [lo_a, hi_a] = bytemuck::cast_ref::<[u16; NL], [[u16; 8]; 2]>(p);
    let lo = vld1q_u16(lo_a);
    let hi = vld1q_u16(hi_a);
    [
        vmovl_u16(vget_low_u16(lo)),
        vmovl_high_u16(lo),
        vmovl_u16(vget_low_u16(hi)),
        vmovl_high_u16(hi),
    ]
}

#[attune(neon, import_intrinsics)]
fn st16_all(_t: NeonToken, dst: &mut [u16; NL], v: [uint32x4_t; 4]) {
    let [lo_d, hi_d] = bytemuck::cast_mut::<[u16; NL], [[u16; 8]; 2]>(dst);
    let lo = vcombine_u16(vmovn_u32(v[0]), vmovn_u32(v[1]));
    let hi = vcombine_u16(vmovn_u32(v[2]), vmovn_u32(v[3]));
    vst1q_u16(lo_d, lo);
    vst1q_u16(hi_d, hi);
}

#[attune(neon, import_intrinsics)]
fn idx_all(
    _t: NeonToken,
    cmapv: uint8x16_t,
    x: &[uint32x4_t; 4],
    sum: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let c32 = vdupq_n_u32(32);
    let c17 = vdupq_n_u32(17);
    let cls: [uint32x4_t; 4] = [
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[0]), c17)),
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[1]), c17)),
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[2]), c17)),
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[3]), c17)),
    ];
    let c01 = vcombine_u16(vmovn_u32(cls[0]), vmovn_u32(cls[1]));
    let c23 = vcombine_u16(vmovn_u32(cls[2]), vmovn_u32(cls[3]));
    let c_all = vcombine_u8(vmovn_u16(c01), vmovn_u16(c23));
    let ctx_all = vandq_u8(vqtbl1q_u8(cmapv, c_all), vdupq_n_u8(3));
    let lo16 = vmovl_u8(vget_low_u8(ctx_all));
    let hi16 = vmovl_high_u8(ctx_all);
    let c1023 = vdupq_n_u32(1023);
    [
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_u16(vget_low_u16(lo16))),
            vandq_u32(x[0], c1023),
        ),
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_high_u16(lo16)),
            vandq_u32(x[1], c1023),
        ),
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_u16(vget_low_u16(hi16))),
            vandq_u32(x[2], c1023),
        ),
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_high_u16(hi16)),
            vandq_u32(x[3], c1023),
        ),
    ]
}

#[attune(neon, import_intrinsics)]
fn context_sum(t: NeonToken, i: &Inst<'_, '_>, x: usize) -> [uint32x4_t; 4] {
    let zero = vdupq_n_u32(0);
    let mut s = if i.row > 0 {
        let n = ld16_all(t, &i.prev[x]);
        if x > 0 {
            [
                vaddq_u32(i.west[0], n[0]),
                vaddq_u32(i.west[1], n[1]),
                vaddq_u32(i.west[2], n[2]),
                vaddq_u32(i.west[3], n[3]),
            ]
        } else {
            [
                vaddq_u32(n[0], n[0]),
                vaddq_u32(n[1], n[1]),
                vaddq_u32(n[2], n[2]),
                vaddq_u32(n[3], n[3]),
            ]
        }
    } else if x > 0 {
        [
            vaddq_u32(i.west[0], i.west[0]),
            vaddq_u32(i.west[1], i.west[1]),
            vaddq_u32(i.west[2], i.west[2]),
            vaddq_u32(i.west[3], i.west[3]),
        ]
    } else {
        [zero; 4]
    };
    if let Some(cr) = i.cross {
        let c = ld16_all(t, &cr[x]);
        for g in 0..4 {
            s[g] = vaddq_u32(s[g], c[g]);
        }
    }
    s
}

#[attune(neon, import_intrinsics)]
fn context_sum_inner<const HAS_CROSS: bool>(
    t: NeonToken,
    i: &Inst<'_, '_>,
    x: usize,
) -> [uint32x4_t; 4] {
    let n = ld16_all(t, &i.prev[x]);
    if HAS_CROSS {
        let c = ld16_all(t, &i.cross.unwrap()[x]);
        [
            vaddq_u32(vaddq_u32(i.west[0], n[0]), c[0]),
            vaddq_u32(vaddq_u32(i.west[1], n[1]), c[1]),
            vaddq_u32(vaddq_u32(i.west[2], n[2]), c[2]),
            vaddq_u32(vaddq_u32(i.west[3], n[3]), c[3]),
        ]
    } else {
        [
            vaddq_u32(i.west[0], n[0]),
            vaddq_u32(i.west[1], n[1]),
            vaddq_u32(i.west[2], n[2]),
            vaddq_u32(i.west[3], n[3]),
        ]
    }
}

#[attune(neon, import_intrinsics)]
fn finish_all4(t: NeonToken, inst: &mut Inst<'_, '_>, e: &[uint32x4_t; 4], out: &mut [[u16; NL]]) {
    let x = inst.xi;
    token_update_all4::<LOG_M_I32>(
        t,
        inst.hk.m1248_8,
        inst.hk.rans_l,
        e,
        inst.w,
        &mut inst.wp,
        &mut inst.x,
    );
    let hi = vorrq_u32(vorrq_u32(e[0], e[1]), vorrq_u32(e[2], e[3]));
    let u = if no_extra_bits(t, hi) {
        no_extra_all4(t, &inst.hk, &mut inst.run, e)
    } else {
        extra_phase_all4::<false>(
            t,
            &inst.hk,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.run,
            e,
        )
    };
    st16_all(t, &mut out[x], u);
    inst.west = u;
    inst.xi = x + 1;
}

#[attune(neon, import_intrinsics)]
fn finish_masked4(
    t: NeonToken,
    inst: &mut Inst<'_, '_>,
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
    out: &mut [[u16; NL]],
) {
    let x = inst.xi;
    token_update4::<LOG_M_I32>(t, &inst.hk, e, act, inst.w, &mut inst.wp, &mut inst.x);
    let any_nb = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let u = if no_extra_bits(t, any_nb) {
        no_extra4(t, &inst.hk, &mut inst.run, act, e)
    } else {
        extra_phase4::<false>(
            t,
            &inst.hk,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.run,
            act,
            e,
        )
    };
    st16_all(t, &mut out[x], u);
    inst.west = u;
    inst.xi = x + 1;
}

#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_slow(
    t: NeonToken,
    i: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u16; NL]],
) {
    let zero = vdupq_n_u32(0);
    let x = i.xi;
    let colv = vdupq_n_u32(x as u32);
    let inw: [uint32x4_t; 4] = core::array::from_fn(|g| {
        vcgtq_s32(vreinterpretq_s32_u32(wid[g]), vreinterpretq_s32_u32(colv))
    });
    let busy: [uint32x4_t; 4] = core::array::from_fn(|g| {
        vorrq_u32(
            vcgtq_s32(vreinterpretq_s32_u32(i.run[g]), vdupq_n_s32(0)),
            vmvnq_u32(inw[g]),
        )
    });
    let all_busy = vandq_u32(vandq_u32(busy[0], busy[1]), vandq_u32(busy[2], busy[3]));
    if vminvq_u32(all_busy) != 0 {
        let kk = all_run_skip_neon(t, &mut i.run, wid, colv, &inw, lw - x);
        if kk > 0 {
            i.west = [zero; 4];
            for step_row in &mut out[x..x + kk] {
                *step_row = [0u16; NL];
            }
            i.xi += kk;
            return;
        }
    }
    let s = context_sum(t, i, x);
    let mut act = [zero; 4];
    for g in 0..4 {
        let in_run = vandq_u32(
            vcgtq_s32(vreinterpretq_s32_u32(i.run[g]), vdupq_n_s32(0)),
            inw[g],
        );
        i.run[g] = vaddq_u32(i.run[g], in_run);
        act[g] = vbicq_u32(inw[g], in_run);
    }
    let idx = idx_all(t, i.cmapv, &i.x, &s);
    let e = gather_all::<TABLE>(t, i.dec, &idx);
    token_update4::<LOG_M_I32>(t, &i.hk, &e, &act, i.w, &mut i.wp, &mut i.x);
    let any_nb = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let u = if no_extra_bits(t, any_nb) {
        no_extra4(t, &i.hk, &mut i.run, &act, &e)
    } else {
        extra_phase4::<false>(t, &i.hk, i.w, &mut i.wp, &mut i.x, &mut i.run, &act, &e)
    };
    st16_all(t, &mut out[x], u);
    i.west = u;
    i.xi = x + 1;
}

#[attune(neon, import_intrinsics)]
#[inline(never)]
fn step_inw_run(
    t: NeonToken,
    i: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u16; NL]],
) {
    let z = vdupq_n_s32(0);
    let in_r: [uint32x4_t; 4] = [
        vcgtq_s32(vreinterpretq_s32_u32(i.run[0]), z),
        vcgtq_s32(vreinterpretq_s32_u32(i.run[1]), z),
        vcgtq_s32(vreinterpretq_s32_u32(i.run[2]), z),
        vcgtq_s32(vreinterpretq_s32_u32(i.run[3]), z),
    ];
    let all_r = vandq_u32(vandq_u32(in_r[0], in_r[1]), vandq_u32(in_r[2], in_r[3]));
    if vminvq_u32(all_r) != 0 {
        step_slow(t, i, wid, lw, out);
        return;
    }
    let x = i.xi;
    let s = context_sum(t, i, x);
    let mut act = [vdupq_n_u32(0); 4];
    for g in 0..4 {
        i.run[g] = vaddq_u32(i.run[g], in_r[g]);
        act[g] = vmvnq_u32(in_r[g]);
    }
    let idx = idx_all(t, i.cmapv, &i.x, &s);
    let e = gather_all::<TABLE>(t, i.dec, &idx);
    token_update4::<LOG_M_I32>(t, &i.hk, &e, &act, i.w, &mut i.wp, &mut i.x);
    let any_nb = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let u = if no_extra_bits(t, any_nb) {
        no_extra4(t, &i.hk, &mut i.run, &act, &e)
    } else {
        extra_phase4::<false>(t, &i.hk, i.w, &mut i.wp, &mut i.x, &mut i.run, &act, &e)
    };
    st16_all(t, &mut out[x], u);
    i.west = u;
    i.xi = x + 1;
}

#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_inw_one(
    t: NeonToken,
    i: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u16; NL]],
) {
    let any_run = vorrq_u32(vorrq_u32(i.run[0], i.run[1]), vorrq_u32(i.run[2], i.run[3]));
    if is_all_zero_u32(t, any_run) {
        let s = context_sum(t, i, i.xi);
        let idx = idx_all(t, i.cmapv, &i.x, &s);
        let e = gather_all::<TABLE>(t, i.dec, &idx);
        finish_all4(t, i, &e, out);
    } else {
        step_inw_run(t, i, wid, lw, out);
    }
}

#[attune(neon, import_intrinsics)]
fn inst<'a, 'w>(
    t: NeonToken,
    md: &'a DecModel,
    w: &'a Words<'w>,
    st: &LaneState,
    prev: &'a [[u16; NL]],
    cross: Option<&'a [[u16; NL]]>,
    row: usize,
) -> Inst<'a, 'w> {
    Inst {
        cmapv: vld1q_u8(&md.ctx_map),
        hk: HybridKNeon::from_spec(t, HybridUintSpec::new(md.vt, md.k, md.kr, md.m)),
        dec: &md.dec,
        w,
        prev,
        cross,
        x: ld16_u32(t, &st.x),
        run: ld16_u32(t, &st.run),
        west: [vdupq_n_u32(0); 4],
        wp: st.wp,
        xi: 0,
        row,
    }
}

#[attune(neon, import_intrinsics)]
fn finish(t: NeonToken, i: &Inst<'_, '_>, st: &mut LaneState) {
    st16_u32(t, &mut st.x, &i.x);
    st16_u32(t, &mut st.run, &i.run);
    st.wp = i.wp;
}

#[attune(neon, import_intrinsics)]
fn all_in_run_active(_t: NeonToken, run: &[uint32x4_t; 4], active: &[uint32x4_t; 4]) -> bool {
    let z = vdupq_n_s32(0);
    let b0 = vorrq_u32(
        vcgtq_s32(vreinterpretq_s32_u32(run[0]), z),
        vmvnq_u32(active[0]),
    );
    let b1 = vorrq_u32(
        vcgtq_s32(vreinterpretq_s32_u32(run[1]), z),
        vmvnq_u32(active[1]),
    );
    let b2 = vorrq_u32(
        vcgtq_s32(vreinterpretq_s32_u32(run[2]), z),
        vmvnq_u32(active[2]),
    );
    let b3 = vorrq_u32(
        vcgtq_s32(vreinterpretq_s32_u32(run[3]), z),
        vmvnq_u32(active[3]),
    );
    vminvq_u32(vandq_u32(vandq_u32(b0, b1), vandq_u32(b2, b3))) != 0
}

#[attune(neon, import_intrinsics)]
fn step_run_mask_active(
    _t: NeonToken,
    run: &mut [uint32x4_t; 4],
    active: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let z = vdupq_n_s32(0);
    let mut act = [vdupq_n_u32(0); 4];
    for g in 0..4 {
        let in_r = vandq_u32(vcgtq_s32(vreinterpretq_s32_u32(run[g]), z), active[g]);
        run[g] = vaddq_u32(run[g], in_r);
        act[g] = vbicq_u32(active[g], in_r);
    }
    act
}

#[attune(neon, import_intrinsics)]
#[inline(never)]
fn step_inw_masked_one(
    t: NeonToken,
    i: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    active: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u16; NL]],
) {
    let any_run = vorrq_u32(
        vorrq_u32(
            vandq_u32(i.run[0], active[0]),
            vandq_u32(i.run[1], active[1]),
        ),
        vorrq_u32(
            vandq_u32(i.run[2], active[2]),
            vandq_u32(i.run[3], active[3]),
        ),
    );
    if is_all_zero_u32(t, any_run) {
        let s = context_sum(t, i, i.xi);
        let idx = idx_all(t, i.cmapv, &i.x, &s);
        let e = gather_all::<TABLE>(t, i.dec, &idx);
        finish_masked4(t, i, active, &e, out);
    } else if all_in_run_active(t, &i.run, active) {
        step_slow(t, i, wid, lw, out);
    } else {
        let act = step_run_mask_active(t, &mut i.run, active);
        let s = context_sum(t, i, i.xi);
        let idx = idx_all(t, i.cmapv, &i.x, &s);
        let e = gather_all::<TABLE>(t, i.dec, &idx);
        finish_masked4(t, i, &act, &e, out);
    }
}

#[attune(neon, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row_masked_phase(
    t: NeonToken,
    a: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    active: &[uint32x4_t; 4],
    lw: usize,
    end_w: usize,
    row: usize,
    has_cross: bool,
    out_c: &mut [[u16; NL]],
) {
    if row > 0 && a.xi < end_w {
        if a.xi == 0 {
            step_inw_masked_one(t, a, wid, active, lw, out_c);
        }
        while a.xi < end_w {
            let any_run = vorrq_u32(
                vorrq_u32(
                    vandq_u32(a.run[0], active[0]),
                    vandq_u32(a.run[1], active[1]),
                ),
                vorrq_u32(
                    vandq_u32(a.run[2], active[2]),
                    vandq_u32(a.run[3], active[3]),
                ),
            );
            if is_all_zero_u32(t, any_run) {
                let s = if has_cross {
                    context_sum_inner::<true>(t, a, a.xi)
                } else {
                    context_sum_inner::<false>(t, a, a.xi)
                };
                let idx = idx_all(t, a.cmapv, &a.x, &s);
                let e = gather_all::<TABLE>(t, a.dec, &idx);
                finish_masked4(t, a, active, &e, out_c);
            } else {
                step_inw_masked_one(t, a, wid, active, lw, out_c);
            }
        }
    } else {
        while a.xi < end_w {
            step_inw_masked_one(t, a, wid, active, lw, out_c);
        }
    }
}

/// NEON row decoder; bit-identical to [`super::decode_row_scalar`].
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row(
    t: NeonToken,
    md: &DecModel,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[u16],
    cross: Option<&[u16]>,
    out: &mut [u16],
) {
    let wid = ld16_u32(t, widths);
    let zero = vdupq_n_u32(0);
    let all_active = widths.iter().all(|&w| w > 0);
    let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
    let is_two_tier = min_w > 0
        && min_w < lw
        && widths.contains(&(lw as u32))
        && widths
            .iter()
            .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
    let prev_c = if row > 0 {
        &prev.as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let cross_c = cross.map(|c| &c.as_chunks::<NL>().0[..lw]);
    let out_c = &mut out.as_chunks_mut::<NL>().0[..lw];
    let mut a = inst(t, md, words, st, prev_c, cross_c, row);
    if all_active {
        if row > 0 && a.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, out_c);
            if cross_c.is_some() {
                while a.xi < min_w {
                    let any_run =
                        vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
                    if is_all_zero_u32(t, any_run) {
                        let s = context_sum_inner::<true>(t, &a, a.xi);
                        let idx = idx_all(t, a.cmapv, &a.x, &s);
                        let e = gather_all::<TABLE>(t, a.dec, &idx);
                        finish_all4(t, &mut a, &e, out_c);
                    } else {
                        step_inw_run(t, &mut a, &wid, lw, out_c);
                    }
                }
            } else {
                while a.xi < min_w {
                    let any_run =
                        vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
                    if is_all_zero_u32(t, any_run) {
                        let s = context_sum_inner::<false>(t, &a, a.xi);
                        let idx = idx_all(t, a.cmapv, &a.x, &s);
                        let e = gather_all::<TABLE>(t, a.dec, &idx);
                        finish_all4(t, &mut a, &e, out_c);
                    } else {
                        step_inw_run(t, &mut a, &wid, lw, out_c);
                    }
                }
            }
        } else {
            while a.xi < min_w {
                step_inw_one(t, &mut a, &wid, lw, out_c);
            }
        }
    } else if min_w > 0 {
        let active: [uint32x4_t; 4] = core::array::from_fn(|g| vcgtq_u32(wid[g], zero));
        decode_row_masked_phase(
            t,
            &mut a,
            &wid,
            &active,
            lw,
            min_w,
            row,
            cross_c.is_some(),
            out_c,
        );
    }
    if is_two_tier {
        let lwv = vdupq_n_u32(lw as u32);
        let active_full: [uint32x4_t; 4] = core::array::from_fn(|g| vceqq_u32(wid[g], lwv));
        decode_row_masked_phase(
            t,
            &mut a,
            &wid,
            &active_full,
            lw,
            lw,
            row,
            cross_c.is_some(),
            out_c,
        );
    }
    while a.xi < lw {
        step_slow(t, &mut a, &wid, lw, out_c);
    }
    finish(t, &a, st);
}

#[attune(neon, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row2_masked_phase(
    t: NeonToken,
    a: &mut Inst<'_, '_>,
    b: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    active: &[uint32x4_t; 4],
    lw: usize,
    end_w: usize,
    rows: [usize; 2],
    ha: bool,
    hb: bool,
    oa_c: &mut [[u16; NL]],
    ob_c: &mut [[u16; NL]],
) {
    if rows[0] > 0 && rows[1] > 0 {
        if a.xi == 0 && a.xi < end_w {
            step_inw_masked_one(t, a, wid, active, lw, oa_c);
        }
        if b.xi == 0 && b.xi < end_w {
            step_inw_masked_one(t, b, wid, active, lw, ob_c);
        }
        while a.xi < end_w && b.xi < end_w {
            let or_a = vorrq_u32(
                vorrq_u32(
                    vandq_u32(a.run[0], active[0]),
                    vandq_u32(a.run[1], active[1]),
                ),
                vorrq_u32(
                    vandq_u32(a.run[2], active[2]),
                    vandq_u32(a.run[3], active[3]),
                ),
            );
            let or_b = vorrq_u32(
                vorrq_u32(
                    vandq_u32(b.run[0], active[0]),
                    vandq_u32(b.run[1], active[1]),
                ),
                vorrq_u32(
                    vandq_u32(b.run[2], active[2]),
                    vandq_u32(b.run[3], active[3]),
                ),
            );
            if is_all_zero_u32(t, vorrq_u32(or_a, or_b)) {
                let sa_s = if ha {
                    context_sum_inner::<true>(t, a, a.xi)
                } else {
                    context_sum_inner::<false>(t, a, a.xi)
                };
                let sb_s = if hb {
                    context_sum_inner::<true>(t, b, b.xi)
                } else {
                    context_sum_inner::<false>(t, b, b.xi)
                };
                let idx_a = idx_all(t, a.cmapv, &a.x, &sa_s);
                let idx_b = idx_all(t, b.cmapv, &b.x, &sb_s);
                let ea = gather_all::<TABLE>(t, a.dec, &idx_a);
                let eb = gather_all::<TABLE>(t, b.dec, &idx_b);
                finish_masked4(t, a, active, &ea, oa_c);
                finish_masked4(t, b, active, &eb, ob_c);
            } else {
                step_inw_masked_one(t, a, wid, active, lw, oa_c);
                step_inw_masked_one(t, b, wid, active, lw, ob_c);
            }
        }
    } else {
        while a.xi < end_w && b.xi < end_w {
            step_inw_masked_one(t, a, wid, active, lw, oa_c);
            step_inw_masked_one(t, b, wid, active, lw, ob_c);
        }
    }
    while a.xi < end_w {
        step_inw_masked_one(t, a, wid, active, lw, oa_c);
    }
    while b.xi < end_w {
        step_inw_masked_one(t, b, wid, active, lw, ob_c);
    }
}

/// Phase-interleaved 2-slot NEON row decoder: overlaps all 32 gathers across both slots.
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row2(
    t: NeonToken,
    md: [&DecModel; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 2],
    prev: [&[u16]; 2],
    cross: [Option<&[u16]>; 2],
    out: [&mut [u16]; 2],
) {
    let wid = ld16_u32(t, widths);
    let zero = vdupq_n_u32(0);
    let all_active = widths.iter().all(|&w| w > 0);
    let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
    let is_two_tier = min_w > 0
        && min_w < lw
        && widths.contains(&(lw as u32))
        && widths
            .iter()
            .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
    let [sa, sb] = st;
    let [oa, ob] = out;
    let pa_c = if rows[0] > 0 {
        &prev[0].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let pb_c = if rows[1] > 0 {
        &prev[1].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let ca_c = cross[0].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let cb_c = cross[1].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let oa_c = &mut oa.as_chunks_mut::<NL>().0[..lw];
    let ob_c = &mut ob.as_chunks_mut::<NL>().0[..lw];
    let mut a = inst(t, md[0], words[0], sa, pa_c, ca_c, rows[0]);
    let mut b = inst(t, md[1], words[1], sb, pb_c, cb_c, rows[1]);
    let ha = ca_c.is_some();
    let hb = cb_c.is_some();
    if all_active {
        if rows[0] > 0 && rows[1] > 0 {
            if a.xi < min_w {
                step_inw_one(t, &mut a, &wid, lw, oa_c);
            }
            if b.xi < min_w {
                step_inw_one(t, &mut b, &wid, lw, ob_c);
            }
            while a.xi < min_w && b.xi < min_w {
                let or_a = vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
                let or_b = vorrq_u32(vorrq_u32(b.run[0], b.run[1]), vorrq_u32(b.run[2], b.run[3]));
                if is_all_zero_u32(t, vorrq_u32(or_a, or_b)) {
                    let sa_s = if ha {
                        context_sum_inner::<true>(t, &a, a.xi)
                    } else {
                        context_sum_inner::<false>(t, &a, a.xi)
                    };
                    let sb_s = if hb {
                        context_sum_inner::<true>(t, &b, b.xi)
                    } else {
                        context_sum_inner::<false>(t, &b, b.xi)
                    };
                    let idx_a = idx_all(t, a.cmapv, &a.x, &sa_s);
                    let idx_b = idx_all(t, b.cmapv, &b.x, &sb_s);
                    let ea = gather_all::<TABLE>(t, a.dec, &idx_a);
                    let eb = gather_all::<TABLE>(t, b.dec, &idx_b);
                    finish_all4(t, &mut a, &ea, oa_c);
                    finish_all4(t, &mut b, &eb, ob_c);
                } else {
                    step_inw_one(t, &mut a, &wid, lw, oa_c);
                    step_inw_one(t, &mut b, &wid, lw, ob_c);
                }
            }
        } else {
            while a.xi < min_w && b.xi < min_w {
                step_inw_one(t, &mut a, &wid, lw, oa_c);
                step_inw_one(t, &mut b, &wid, lw, ob_c);
            }
        }
        while a.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, oa_c);
        }
        while b.xi < min_w {
            step_inw_one(t, &mut b, &wid, lw, ob_c);
        }
    } else if min_w > 0 {
        let active: [uint32x4_t; 4] = core::array::from_fn(|g| vcgtq_u32(wid[g], zero));
        decode_row2_masked_phase(
            t, &mut a, &mut b, &wid, &active, lw, min_w, rows, ha, hb, oa_c, ob_c,
        );
    }
    if is_two_tier {
        let lwv = vdupq_n_u32(lw as u32);
        let active_full: [uint32x4_t; 4] = core::array::from_fn(|g| vceqq_u32(wid[g], lwv));
        decode_row2_masked_phase(
            t,
            &mut a,
            &mut b,
            &wid,
            &active_full,
            lw,
            lw,
            rows,
            ha,
            hb,
            oa_c,
            ob_c,
        );
    }
    while a.xi < lw {
        step_slow(t, &mut a, &wid, lw, oa_c);
    }
    while b.xi < lw {
        step_slow(t, &mut b, &wid, lw, ob_c);
    }
    finish(t, &a, sa);
    finish(t, &b, sb);
}

#[attune(neon, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row3_masked_phase(
    t: NeonToken,
    a: &mut Inst<'_, '_>,
    b: &mut Inst<'_, '_>,
    c: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    active: &[uint32x4_t; 4],
    lw: usize,
    end_w: usize,
    rows: [usize; 3],
    ha: bool,
    hb: bool,
    hc: bool,
    oa_c: &mut [[u16; NL]],
    ob_c: &mut [[u16; NL]],
    oc_c: &mut [[u16; NL]],
) {
    if rows[0] > 0 && rows[1] > 0 && rows[2] > 0 {
        if a.xi == 0 && a.xi < end_w {
            step_inw_masked_one(t, a, wid, active, lw, oa_c);
        }
        if b.xi == 0 && b.xi < end_w {
            step_inw_masked_one(t, b, wid, active, lw, ob_c);
        }
        if c.xi == 0 && c.xi < end_w {
            step_inw_masked_one(t, c, wid, active, lw, oc_c);
        }
        while a.xi < end_w && b.xi < end_w && c.xi < end_w {
            let or_a = vorrq_u32(
                vorrq_u32(
                    vandq_u32(a.run[0], active[0]),
                    vandq_u32(a.run[1], active[1]),
                ),
                vorrq_u32(
                    vandq_u32(a.run[2], active[2]),
                    vandq_u32(a.run[3], active[3]),
                ),
            );
            let or_b = vorrq_u32(
                vorrq_u32(
                    vandq_u32(b.run[0], active[0]),
                    vandq_u32(b.run[1], active[1]),
                ),
                vorrq_u32(
                    vandq_u32(b.run[2], active[2]),
                    vandq_u32(b.run[3], active[3]),
                ),
            );
            let or_c = vorrq_u32(
                vorrq_u32(
                    vandq_u32(c.run[0], active[0]),
                    vandq_u32(c.run[1], active[1]),
                ),
                vorrq_u32(
                    vandq_u32(c.run[2], active[2]),
                    vandq_u32(c.run[3], active[3]),
                ),
            );
            if is_all_zero_u32(t, vorrq_u32(vorrq_u32(or_a, or_b), or_c)) {
                let sa_s = if ha {
                    context_sum_inner::<true>(t, a, a.xi)
                } else {
                    context_sum_inner::<false>(t, a, a.xi)
                };
                let sb_s = if hb {
                    context_sum_inner::<true>(t, b, b.xi)
                } else {
                    context_sum_inner::<false>(t, b, b.xi)
                };
                let sc_s = if hc {
                    context_sum_inner::<true>(t, c, c.xi)
                } else {
                    context_sum_inner::<false>(t, c, c.xi)
                };
                let idx_a = idx_all(t, a.cmapv, &a.x, &sa_s);
                let idx_b = idx_all(t, b.cmapv, &b.x, &sb_s);
                let idx_c = idx_all(t, c.cmapv, &c.x, &sc_s);
                let ea = gather_all::<TABLE>(t, a.dec, &idx_a);
                let eb = gather_all::<TABLE>(t, b.dec, &idx_b);
                let ec = gather_all::<TABLE>(t, c.dec, &idx_c);
                finish_masked4(t, a, active, &ea, oa_c);
                finish_masked4(t, b, active, &eb, ob_c);
                finish_masked4(t, c, active, &ec, oc_c);
            } else if !all_in_run_active(t, &a.run, active)
                && !all_in_run_active(t, &b.run, active)
                && !all_in_run_active(t, &c.run, active)
            {
                let act_a = step_run_mask_active(t, &mut a.run, active);
                let act_b = step_run_mask_active(t, &mut b.run, active);
                let act_c = step_run_mask_active(t, &mut c.run, active);
                let sa_s = if ha {
                    context_sum_inner::<true>(t, a, a.xi)
                } else {
                    context_sum_inner::<false>(t, a, a.xi)
                };
                let sb_s = if hb {
                    context_sum_inner::<true>(t, b, b.xi)
                } else {
                    context_sum_inner::<false>(t, b, b.xi)
                };
                let sc_s = if hc {
                    context_sum_inner::<true>(t, c, c.xi)
                } else {
                    context_sum_inner::<false>(t, c, c.xi)
                };
                let idx_a = idx_all(t, a.cmapv, &a.x, &sa_s);
                let idx_b = idx_all(t, b.cmapv, &b.x, &sb_s);
                let idx_c = idx_all(t, c.cmapv, &c.x, &sc_s);
                let ea = gather_all::<TABLE>(t, a.dec, &idx_a);
                let eb = gather_all::<TABLE>(t, b.dec, &idx_b);
                let ec = gather_all::<TABLE>(t, c.dec, &idx_c);
                finish_masked4(t, a, &act_a, &ea, oa_c);
                finish_masked4(t, b, &act_b, &eb, ob_c);
                finish_masked4(t, c, &act_c, &ec, oc_c);
            } else {
                step_inw_masked_one(t, a, wid, active, lw, oa_c);
                step_inw_masked_one(t, b, wid, active, lw, ob_c);
                step_inw_masked_one(t, c, wid, active, lw, oc_c);
            }
        }
    } else {
        while a.xi < end_w && b.xi < end_w && c.xi < end_w {
            step_inw_masked_one(t, a, wid, active, lw, oa_c);
            step_inw_masked_one(t, b, wid, active, lw, ob_c);
            step_inw_masked_one(t, c, wid, active, lw, oc_c);
        }
    }
    while a.xi < end_w {
        step_inw_masked_one(t, a, wid, active, lw, oa_c);
    }
    while b.xi < end_w {
        step_inw_masked_one(t, b, wid, active, lw, ob_c);
    }
    while c.xi < end_w {
        step_inw_masked_one(t, c, wid, active, lw, oc_c);
    }
}

/// Phase-interleaved 3-slot NEON row decoder: overlaps all 48 gathers across 3 channels.
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row3(
    t: NeonToken,
    md: [&DecModel; 3],
    words: [&Words<'_>; 3],
    st: [&mut LaneState; 3],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 3],
    prev: [&[u16]; 3],
    cross: [Option<&[u16]>; 3],
    out: [&mut [u16]; 3],
) {
    let wid = ld16_u32(t, widths);
    let zero = vdupq_n_u32(0);
    let all_active = widths.iter().all(|&w| w > 0);
    let min_w = widths.iter().copied().filter(|&w| w > 0).min().unwrap_or(0) as usize;
    let is_two_tier = min_w > 0
        && min_w < lw
        && widths.contains(&(lw as u32))
        && widths
            .iter()
            .all(|&w| w == 0 || w == min_w as u32 || w == lw as u32);
    let [sa, sb, sc] = st;
    let [oa, ob, oc] = out;
    let pa_c = if rows[0] > 0 {
        &prev[0].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let pb_c = if rows[1] > 0 {
        &prev[1].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let pc_c = if rows[2] > 0 {
        &prev[2].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let ca_c = cross[0].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let cb_c = cross[1].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let cc_c = cross[2].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let oa_c = &mut oa.as_chunks_mut::<NL>().0[..lw];
    let ob_c = &mut ob.as_chunks_mut::<NL>().0[..lw];
    let oc_c = &mut oc.as_chunks_mut::<NL>().0[..lw];
    let mut a = inst(t, md[0], words[0], sa, pa_c, ca_c, rows[0]);
    let mut b = inst(t, md[1], words[1], sb, pb_c, cb_c, rows[1]);
    let mut c = inst(t, md[2], words[2], sc, pc_c, cc_c, rows[2]);
    let ha = ca_c.is_some();
    let hb = cb_c.is_some();
    let hc = cc_c.is_some();

    if all_active {
        if rows[0] > 0 && rows[1] > 0 && rows[2] > 0 {
            if a.xi < min_w {
                step_inw_one(t, &mut a, &wid, lw, oa_c);
            }
            if b.xi < min_w {
                step_inw_one(t, &mut b, &wid, lw, ob_c);
            }
            if c.xi < min_w {
                step_inw_one(t, &mut c, &wid, lw, oc_c);
            }
            while a.xi < min_w && b.xi < min_w && c.xi < min_w {
                let or_a = vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
                let or_b = vorrq_u32(vorrq_u32(b.run[0], b.run[1]), vorrq_u32(b.run[2], b.run[3]));
                let or_c = vorrq_u32(vorrq_u32(c.run[0], c.run[1]), vorrq_u32(c.run[2], c.run[3]));
                if is_all_zero_u32(t, vorrq_u32(vorrq_u32(or_a, or_b), or_c)) {
                    let sa_s = if ha {
                        context_sum_inner::<true>(t, &a, a.xi)
                    } else {
                        context_sum_inner::<false>(t, &a, a.xi)
                    };
                    let sb_s = if hb {
                        context_sum_inner::<true>(t, &b, b.xi)
                    } else {
                        context_sum_inner::<false>(t, &b, b.xi)
                    };
                    let sc_s = if hc {
                        context_sum_inner::<true>(t, &c, c.xi)
                    } else {
                        context_sum_inner::<false>(t, &c, c.xi)
                    };
                    let idx_a = idx_all(t, a.cmapv, &a.x, &sa_s);
                    let idx_b = idx_all(t, b.cmapv, &b.x, &sb_s);
                    let idx_c = idx_all(t, c.cmapv, &c.x, &sc_s);
                    let ea = gather_all::<TABLE>(t, a.dec, &idx_a);
                    let eb = gather_all::<TABLE>(t, b.dec, &idx_b);
                    let ec = gather_all::<TABLE>(t, c.dec, &idx_c);
                    finish_all4(t, &mut a, &ea, oa_c);
                    finish_all4(t, &mut b, &eb, ob_c);
                    finish_all4(t, &mut c, &ec, oc_c);
                } else if !all_in_run_neon(t, &a.run)
                    && !all_in_run_neon(t, &b.run)
                    && !all_in_run_neon(t, &c.run)
                {
                    let act_a = step_run_mask_neon(t, &mut a.run);
                    let act_b = step_run_mask_neon(t, &mut b.run);
                    let act_c = step_run_mask_neon(t, &mut c.run);
                    let sa_s = if ha {
                        context_sum_inner::<true>(t, &a, a.xi)
                    } else {
                        context_sum_inner::<false>(t, &a, a.xi)
                    };
                    let sb_s = if hb {
                        context_sum_inner::<true>(t, &b, b.xi)
                    } else {
                        context_sum_inner::<false>(t, &b, b.xi)
                    };
                    let sc_s = if hc {
                        context_sum_inner::<true>(t, &c, c.xi)
                    } else {
                        context_sum_inner::<false>(t, &c, c.xi)
                    };
                    let idx_a = idx_all(t, a.cmapv, &a.x, &sa_s);
                    let idx_b = idx_all(t, b.cmapv, &b.x, &sb_s);
                    let idx_c = idx_all(t, c.cmapv, &c.x, &sc_s);
                    let ea = gather_all::<TABLE>(t, a.dec, &idx_a);
                    let eb = gather_all::<TABLE>(t, b.dec, &idx_b);
                    let ec = gather_all::<TABLE>(t, c.dec, &idx_c);
                    finish_masked4(t, &mut a, &act_a, &ea, oa_c);
                    finish_masked4(t, &mut b, &act_b, &eb, ob_c);
                    finish_masked4(t, &mut c, &act_c, &ec, oc_c);
                } else {
                    step_inw_one(t, &mut a, &wid, lw, oa_c);
                    step_inw_one(t, &mut b, &wid, lw, ob_c);
                    step_inw_one(t, &mut c, &wid, lw, oc_c);
                }
            }
        } else {
            while a.xi < min_w && b.xi < min_w && c.xi < min_w {
                step_inw_one(t, &mut a, &wid, lw, oa_c);
                step_inw_one(t, &mut b, &wid, lw, ob_c);
                step_inw_one(t, &mut c, &wid, lw, oc_c);
            }
        }
        while a.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, oa_c);
        }
        while b.xi < min_w {
            step_inw_one(t, &mut b, &wid, lw, ob_c);
        }
        while c.xi < min_w {
            step_inw_one(t, &mut c, &wid, lw, oc_c);
        }
    } else if min_w > 0 {
        let active: [uint32x4_t; 4] = core::array::from_fn(|g| vcgtq_u32(wid[g], zero));
        decode_row3_masked_phase(
            t, &mut a, &mut b, &mut c, &wid, &active, lw, min_w, rows, ha, hb, hc, oa_c, ob_c, oc_c,
        );
    }
    if is_two_tier {
        let lwv = vdupq_n_u32(lw as u32);
        let active_full: [uint32x4_t; 4] = core::array::from_fn(|g| vceqq_u32(wid[g], lwv));
        decode_row3_masked_phase(
            t,
            &mut a,
            &mut b,
            &mut c,
            &wid,
            &active_full,
            lw,
            lw,
            rows,
            ha,
            hb,
            hc,
            oa_c,
            ob_c,
            oc_c,
        );
    }
    while a.xi < lw {
        step_slow(t, &mut a, &wid, lw, oa_c);
    }
    while b.xi < lw {
        step_slow(t, &mut b, &wid, lw, ob_c);
    }
    while c.xi < lw {
        step_slow(t, &mut c, &wid, lw, oc_c);
    }
    finish(t, &a, sa);
    finish(t, &b, sb);
    finish(t, &c, sc);
}
