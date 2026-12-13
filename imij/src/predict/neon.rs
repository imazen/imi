//! Shared aarch64 NEON 8-bit predictor and row-output kernels (`#[attune]`).

use super::{
    P_AVG_WN, P_AVG_WNE, P_GRAD, P_MED, P_MOD_AVG_NNE, P_MOD_CLAMPED_GRAD, P_MOD_PLANAR3, P_N,
    P_PAETH, P_W,
};
use crate::adapt_color::AdaptWeights;
use crate::rans::NL;
use archmage::prelude::*;

#[attune(neon, import_intrinsics)]
fn unzigzag16_neon(_t: NeonToken, r: uint8x16_t) -> uint8x16_t {
    let z8 = vdupq_n_u8(0);
    let one8 = vdupq_n_u8(1);
    veorq_u8(vshrq_n_u8::<1>(r), vsubq_u8(z8, vandq_u8(r, one8)))
}

#[attune(neon, import_intrinsics)]
fn paeth8_half_neon(_t: NeonToken, w: uint8x8_t, n: uint8x8_t, nw: uint8x8_t) -> uint8x8_t {
    let w16 = vreinterpretq_s16_u16(vmovl_u8(w));
    let n16 = vreinterpretq_s16_u16(vmovl_u8(n));
    let nw16 = vreinterpretq_s16_u16(vmovl_u8(nw));
    let pa = vabdq_s16(n16, nw16);
    let pb = vabdq_s16(w16, nw16);
    let pc = vabdq_s16(vaddq_s16(w16, n16), vaddq_s16(nw16, nw16));
    let pick_w = vandq_u16(vcleq_s16(pa, pb), vcleq_s16(pa, pc));
    let pick_n = vcleq_s16(pb, pc);
    let nb_or_nw = vbslq_s16(pick_n, n16, nw16);
    let res = vbslq_s16(pick_w, w16, nb_or_nw);
    vmovn_u16(vreinterpretq_u16_s16(res))
}

/// Unified `K`-channel (`K = 1..=4`) lockstep NEON spatial reconstruction for all 10
/// modular-safe 8-bit predictors (`0..=9`).
#[attune(wrap, import_intrinsics)]
pub(super) fn unpredict_row_k_neon<const K: usize, const UNZIGZAG: bool>(
    t: NeonToken,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u8; NL]]; K],
    prev_pix: [&[[u8; NL]]; K],
    cur_pix: [&mut [[u8; NL]]; K],
) {
    if lw == 0 {
        return;
    }
    if row == 0 {
        let mut w = [vdupq_n_u8(0); K];
        for x in 0..lw {
            for c in 0..K {
                let rv = vld1q_u8(&res[c][x]);
                let dz = if UNZIGZAG { unzigzag16_neon(t, rv) } else { rv };
                w[c] = vaddq_u8(w[c], dz);
                vst1q_u8(&mut cur_pix[c][x], w[c]);
            }
        }
        return;
    }

    let mut w: [uint8x16_t; K] = core::array::from_fn(|c| vld1q_u8(&prev_pix[c][0]));
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let [w0, w1, w2, w3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(widths);
    let wid = [vld1q_u32(w0), vld1q_u32(w1), vld1q_u32(w2), vld1q_u32(w3)];

    macro_rules! ne_mask_edge {
        ($x:expr) => {{
            let next_col = vdupq_n_u32(($x + 1) as u32);
            let m0 = vcgtq_u32(wid[0], next_col);
            let m1 = vcgtq_u32(wid[1], next_col);
            let m2 = vcgtq_u32(wid[2], next_col);
            let m3 = vcgtq_u32(wid[3], next_col);
            let p01 = vcombine_u16(vmovn_u32(m0), vmovn_u32(m1));
            let p23 = vcombine_u16(vmovn_u32(m2), vmovn_u32(m3));
            vcombine_u8(vmovn_u16(p01), vmovn_u16(p23))
        }};
    }

    macro_rules! loop_no_ne_k {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                for c in 0..K {
                    let $n = vld1q_u8(&prev_pix[c][x]);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = vld1q_u8(&res[c][x]);
                    let dz = if UNZIGZAG { unzigzag16_neon(t, rv) } else { rv };
                    let cur = vaddq_u8(p, dz);
                    vst1q_u8(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                }
            }
        }};
    }

    macro_rules! loop_with_ne_k {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            for x in 0..inner_w {
                for c in 0..K {
                    let $n = vld1q_u8(&prev_pix[c][x]);
                    let $ne = vld1q_u8(&prev_pix[c][x + 1]);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = vld1q_u8(&res[c][x]);
                    let dz = if UNZIGZAG { unzigzag16_neon(t, rv) } else { rv };
                    let cur = vaddq_u8(p, dz);
                    vst1q_u8(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                }
            }
            for x in inner_w..lw {
                let x_next = (x + 1).min(lw - 1);
                let m8 = ne_mask_edge!(x);
                for c in 0..K {
                    let $n = vld1q_u8(&prev_pix[c][x]);
                    let ne_raw = vld1q_u8(&prev_pix[c][x_next]);
                    let $ne = vbslq_u8(m8, ne_raw, $n);
                    let $w = w[c];
                    let $nw = nw[c];
                    let p = $pred;
                    let rv = vld1q_u8(&res[c][x]);
                    let dz = if UNZIGZAG { unzigzag16_neon(t, rv) } else { rv };
                    let cur = vaddq_u8(p, dz);
                    vst1q_u8(&mut cur_pix[c][x], cur);
                    w[c] = cur;
                    nw[c] = $n;
                }
            }
        }};
    }

    match pred_id {
        P_W => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
        P_N => loop_no_ne_k!(|w, n, nw| {
            let _ = (w, nw);
            n
        }),
        P_AVG_WN => loop_no_ne_k!(|w, n, nw| {
            let _ = nw;
            vhaddq_u8(w, n)
        }),
        P_MED => loop_no_ne_k!(|w, n, nw| {
            let lo = vminq_u8(w, n);
            let hi = vmaxq_u8(w, n);
            vsubq_u8(vaddq_u8(w, n), vminq_u8(hi, vmaxq_u8(lo, nw)))
        }),
        P_GRAD => loop_no_ne_k!(|w, n, nw| vsubq_u8(vaddq_u8(w, n), nw)),
        P_PAETH => loop_no_ne_k!(|w, n, nw| {
            let lo = paeth8_half_neon(t, vget_low_u8(w), vget_low_u8(n), vget_low_u8(nw));
            let hi = paeth8_half_neon(t, vget_high_u8(w), vget_high_u8(n), vget_high_u8(nw));
            vcombine_u8(lo, hi)
        }),
        P_AVG_WNE => loop_with_ne_k!(|w, n, nw, ne| {
            let _ = (n, nw);
            vhaddq_u8(w, ne)
        }),
        P_MOD_CLAMPED_GRAD => {
            let zs8 = vdupq_n_s8(0);
            loop_with_ne_k!(|w, n, nw, ne| {
                let dn = vreinterpretq_s8_u8(vsubq_u8(n, w));
                let dnw = vreinterpretq_s8_u8(vsubq_u8(nw, w));
                let dne = vreinterpretq_s8_u8(vsubq_u8(ne, w));
                let dg = vqsubq_s8(dn, dnw);
                let lo = vminq_s8(vminq_s8(zs8, dn), dne);
                let hi = vmaxq_s8(vmaxq_s8(zs8, dn), dne);
                let cl = vminq_s8(vmaxq_s8(dg, lo), hi);
                vaddq_u8(w, vreinterpretq_u8_s8(cl))
            });
        }
        P_MOD_AVG_NNE => loop_with_ne_k!(|w, n, nw, ne| {
            let _ = (w, nw);
            let d = vreinterpretq_s8_u8(vsubq_u8(ne, n));
            let h = vshrq_n_s8::<1>(d);
            vaddq_u8(n, vreinterpretq_u8_s8(h))
        }),
        P_MOD_PLANAR3 => {
            let c2 = vdupq_n_s16(2);
            loop_no_ne_k!(|w, n, nw| {
                let dn = vreinterpretq_s8_u8(vsubq_u8(n, w));
                let dnw = vreinterpretq_s8_u8(vsubq_u8(nw, w));
                let dn_lo = vmovl_s8(vget_low_s8(dn));
                let dn_hi = vmovl_high_s8(dn);
                let dnw_lo = vmovl_s8(vget_low_s8(dnw));
                let dnw_hi = vmovl_high_s8(dnw);
                let q_lo = vshrq_n_s16::<2>(vaddq_s16(
                    vaddq_s16(dn_lo, vshlq_n_s16::<1>(vsubq_s16(dn_lo, dnw_lo))),
                    c2,
                ));
                let q_hi = vshrq_n_s16::<2>(vaddq_s16(
                    vaddq_s16(dn_hi, vshlq_n_s16::<1>(vsubq_s16(dn_hi, dnw_hi))),
                    c2,
                ));
                let q = vcombine_s8(vmovn_s16(q_lo), vmovn_s16(q_hi));
                vaddq_u8(w, vreinterpretq_u8_s8(q))
            });
        }
        _ => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}

#[attune(neon, import_intrinsics)]
fn unzigzag16_u16_neon(_t: NeonToken, r: uint16x8_t) -> uint16x8_t {
    veorq_u16(
        vshrq_n_u16::<1>(r),
        vsubq_u16(vdupq_n_u16(0), vandq_u16(r, vdupq_n_u16(1))),
    )
}

#[attune(neon, import_intrinsics)]
fn ld16_u16(_t: NeonToken, a: &[u16; NL]) -> [uint16x8_t; 2] {
    let [lo, hi] = bytemuck::cast_ref::<[u16; NL], [[u16; 8]; 2]>(a);
    [vld1q_u16(lo), vld1q_u16(hi)]
}

#[attune(neon, import_intrinsics)]
fn st16_u16(_t: NeonToken, a: &mut [u16; NL], v: [uint16x8_t; 2]) {
    let [lo, hi] = bytemuck::cast_mut::<[u16; NL], [[u16; 8]; 2]>(a);
    vst1q_u16(lo, v[0]);
    vst1q_u16(hi, v[1]);
}

/// Unified `K`-channel (`K = 1..=3`) lockstep 16-lane NEON modular spatial
/// reconstruction for 16-bit samples (`U16`/`F16`).
#[attune(wrap, import_intrinsics)]
pub(super) fn unpredict_row_k_u16_neon<const K: usize, const UNZIGZAG: bool>(
    t: NeonToken,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u16; NL]]; K],
    prev_pix: [&[[u16; NL]]; K],
    cur_pix: [&mut [[u16; NL]]; K],
) {
    if lw == 0 {
        return;
    }
    let res: [&[[u16; NL]]; K] = res.map(|r| &r[..lw]);
    let cur_pix: [&mut [[u16; NL]]; K] = cur_pix.map(|c| &mut c[..lw]);
    if row == 0 {
        let mut w = [[vdupq_n_u16(0); 2]; K];
        for x in 0..lw {
            for c in 0..K {
                let rv = ld16_u16(t, &res[c][x]);
                for h in 0..2 {
                    let d = if UNZIGZAG {
                        unzigzag16_u16_neon(t, rv[h])
                    } else {
                        rv[h]
                    };
                    w[c][h] = vaddq_u16(w[c][h], d);
                }
                st16_u16(t, &mut cur_pix[c][x], w[c]);
            }
        }
        return;
    }

    let prev_pix: [&[[u16; NL]]; K] = prev_pix.map(|p| &p[..lw]);
    let mut w: [[uint16x8_t; 2]; K] = core::array::from_fn(|c| ld16_u16(t, &prev_pix[c][0]));
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    assert!(inner_w < lw);
    let [w0, w1, w2, w3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(widths);
    let wid = [vld1q_u32(w0), vld1q_u32(w1), vld1q_u32(w2), vld1q_u32(w3)];

    macro_rules! loop_no_ne_k {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                for c in 0..K {
                    let n = ld16_u16(t, &prev_pix[c][x]);
                    let rv = ld16_u16(t, &res[c][x]);
                    for h in 0..2 {
                        let ($w, $n, $nw) = (w[c][h], n[h], nw[c][h]);
                        let p = $pred;
                        let dz = if UNZIGZAG {
                            unzigzag16_u16_neon(t, rv[h])
                        } else {
                            rv[h]
                        };
                        w[c][h] = vaddq_u16(p, dz);
                    }
                    st16_u16(t, &mut cur_pix[c][x], w[c]);
                    nw[c] = n;
                }
            }
        }};
    }

    macro_rules! loop_with_ne_k {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            let mut n_cur = w;
            for x in 0..inner_w {
                for c in 0..K {
                    let ne = ld16_u16(t, &prev_pix[c][x + 1]);
                    let rv = ld16_u16(t, &res[c][x]);
                    let n = n_cur[c];
                    for h in 0..2 {
                        let ($w, $n, $nw, $ne) = (w[c][h], n[h], nw[c][h], ne[h]);
                        let p = $pred;
                        let dz = if UNZIGZAG {
                            unzigzag16_u16_neon(t, rv[h])
                        } else {
                            rv[h]
                        };
                        w[c][h] = vaddq_u16(p, dz);
                    }
                    st16_u16(t, &mut cur_pix[c][x], w[c]);
                    nw[c] = n;
                    n_cur[c] = ne;
                }
            }
            for x in inner_w..lw {
                let x_next = (x + 1).min(lw - 1);
                let next_col = vdupq_n_u32((x + 1) as u32);
                let m = [
                    vmovn_high_u32(
                        vmovn_u32(vcgtq_u32(wid[0], next_col)),
                        vcgtq_u32(wid[1], next_col),
                    ),
                    vmovn_high_u32(
                        vmovn_u32(vcgtq_u32(wid[2], next_col)),
                        vcgtq_u32(wid[3], next_col),
                    ),
                ];
                for c in 0..K {
                    let n = n_cur[c];
                    let ne_raw = ld16_u16(t, &prev_pix[c][x_next]);
                    let rv = ld16_u16(t, &res[c][x]);
                    for h in 0..2 {
                        let $ne = vbslq_u16(m[h], ne_raw[h], n[h]);
                        let ($w, $n, $nw) = (w[c][h], n[h], nw[c][h]);
                        let p = $pred;
                        let dz = if UNZIGZAG {
                            unzigzag16_u16_neon(t, rv[h])
                        } else {
                            rv[h]
                        };
                        w[c][h] = vaddq_u16(p, dz);
                    }
                    st16_u16(t, &mut cur_pix[c][x], w[c]);
                    nw[c] = n;
                    n_cur[c] = ne_raw;
                }
            }
        }};
    }

    match pred_id {
        P_W => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
        P_N => loop_no_ne_k!(|w, n, nw| {
            let _ = (w, nw);
            n
        }),
        P_AVG_WN => loop_no_ne_k!(|w, n, nw| {
            let _ = nw;
            vhaddq_u16(w, n)
        }),
        P_MED => loop_no_ne_k!(|w, n, nw| {
            let lo = vminq_u16(w, n);
            let hi = vmaxq_u16(w, n);
            vsubq_u16(vaddq_u16(w, n), vminq_u16(hi, vmaxq_u16(lo, nw)))
        }),
        P_GRAD => loop_no_ne_k!(|w, n, nw| vsubq_u16(vaddq_u16(w, n), nw)),
        P_PAETH => loop_no_ne_k!(|w, n, nw| {
            let a_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w)));
            let a_hi = vreinterpretq_s32_u32(vmovl_high_u16(w));
            let b_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(n)));
            let b_hi = vreinterpretq_s32_u32(vmovl_high_u16(n));
            let c_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(nw)));
            let c_hi = vreinterpretq_s32_u32(vmovl_high_u16(nw));
            let pa_lo = vabdq_s32(b_lo, c_lo);
            let pb_lo = vabdq_s32(a_lo, c_lo);
            let pc_lo = vabdq_s32(vaddq_s32(a_lo, b_lo), vaddq_s32(c_lo, c_lo));
            let a_ok_lo = vandq_u32(vcleq_s32(pa_lo, pb_lo), vcleq_s32(pa_lo, pc_lo));
            let b_ok_lo = vcleq_s32(pb_lo, pc_lo);
            let r_lo = vbslq_u32(
                a_ok_lo,
                vreinterpretq_u32_s32(a_lo),
                vbslq_u32(
                    b_ok_lo,
                    vreinterpretq_u32_s32(b_lo),
                    vreinterpretq_u32_s32(c_lo),
                ),
            );
            let pa_hi = vabdq_s32(b_hi, c_hi);
            let pb_hi = vabdq_s32(a_hi, c_hi);
            let pc_hi = vabdq_s32(vaddq_s32(a_hi, b_hi), vaddq_s32(c_hi, c_hi));
            let a_ok_hi = vandq_u32(vcleq_s32(pa_hi, pb_hi), vcleq_s32(pa_hi, pc_hi));
            let b_ok_hi = vcleq_s32(pb_hi, pc_hi);
            let r_hi = vbslq_u32(
                a_ok_hi,
                vreinterpretq_u32_s32(a_hi),
                vbslq_u32(
                    b_ok_hi,
                    vreinterpretq_u32_s32(b_hi),
                    vreinterpretq_u32_s32(c_hi),
                ),
            );
            vcombine_u16(vmovn_u32(r_lo), vmovn_u32(r_hi))
        }),
        P_AVG_WNE => loop_with_ne_k!(|w, n, nw, ne| {
            let _ = (n, nw);
            vhaddq_u16(w, ne)
        }),
        P_MOD_CLAMPED_GRAD => {
            let zs16 = vdupq_n_s16(0);
            loop_with_ne_k!(|w, n, nw, ne| {
                let dn = vreinterpretq_s16_u16(vsubq_u16(n, w));
                let dnw = vreinterpretq_s16_u16(vsubq_u16(nw, w));
                let dne = vreinterpretq_s16_u16(vsubq_u16(ne, w));
                let dg = vqsubq_s16(dn, dnw);
                let lo = vminq_s16(vminq_s16(zs16, dn), dne);
                let hi = vmaxq_s16(vmaxq_s16(zs16, dn), dne);
                let cl = vminq_s16(vmaxq_s16(dg, lo), hi);
                vaddq_u16(w, vreinterpretq_u16_s16(cl))
            });
        }
        P_MOD_AVG_NNE => loop_with_ne_k!(|w, n, nw, ne| {
            let _ = (w, nw);
            let d = vreinterpretq_s16_u16(vsubq_u16(ne, n));
            vaddq_u16(n, vreinterpretq_u16_s16(vshrq_n_s16::<1>(d)))
        }),
        P_MOD_PLANAR3 => {
            let two32 = vdupq_n_s32(2);
            loop_no_ne_k!(|w, n, nw| {
                let dn16 = vreinterpretq_s16_u16(vsubq_u16(n, w));
                let dnw16 = vreinterpretq_s16_u16(vsubq_u16(nw, w));
                let dn_lo = vmovl_s16(vget_low_s16(dn16));
                let dn_hi = vmovl_high_s16(dn16);
                let dnw_lo = vmovl_s16(vget_low_s16(dnw16));
                let dnw_hi = vmovl_high_s16(dnw16);
                let q_lo = vshrq_n_s32::<2>(vaddq_s32(
                    vaddq_s32(dn_lo, vshlq_n_s32::<1>(vsubq_s32(dn_lo, dnw_lo))),
                    two32,
                ));
                let q_hi = vshrq_n_s32::<2>(vaddq_s32(
                    vaddq_s32(dn_hi, vshlq_n_s32::<1>(vsubq_s32(dn_hi, dnw_hi))),
                    two32,
                ));
                let d16 = vcombine_u16(
                    vmovn_u32(vreinterpretq_u32_s32(q_lo)),
                    vmovn_u32(vreinterpretq_u32_s32(q_hi)),
                );
                vaddq_u16(w, d16)
            });
        }
        _ => loop_no_ne_k!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}

#[attune(neon, import_intrinsics)]
fn adapt_lift_neon(
    _t: NeonToken,
    g8: uint8x16_t,
    r8: uint8x16_t,
    b8: uint8x16_t,
    gr: [int16x8_t; 2],
    gb: [int16x8_t; 2],
    rb: [int16x8_t; 2],
) -> (uint8x16_t, uint8x16_t) {
    let c128 = vdupq_n_s16(128);
    let mff = vdupq_n_s16(0x00FF);
    let g_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(g8)));
    let g_hi = vreinterpretq_s16_u16(vmovl_high_u8(g8));
    let r_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r8)));
    let r_hi = vreinterpretq_s16_u16(vmovl_high_u8(r8));
    let b_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(b8)));
    let b_hi = vreinterpretq_s16_u16(vmovl_high_u8(b8));

    let gs_lo = vsubq_s16(g_lo, c128);
    let gs_hi = vsubq_s16(g_hi, c128);
    let rv_lo = vandq_s16(
        vaddq_s16(r_lo, vshrq_n_s16::<5>(vmulq_s16(gr[0], gs_lo))),
        mff,
    );
    let rv_hi = vandq_s16(
        vaddq_s16(r_hi, vshrq_n_s16::<5>(vmulq_s16(gr[1], gs_hi))),
        mff,
    );
    let rs_lo = vsubq_s16(rv_lo, c128);
    let rs_hi = vsubq_s16(rv_hi, c128);
    let pb_lo = vshrq_n_s16::<5>(vaddq_s16(vmulq_s16(gb[0], gs_lo), vmulq_s16(rb[0], rs_lo)));
    let pb_hi = vshrq_n_s16::<5>(vaddq_s16(vmulq_s16(gb[1], gs_hi), vmulq_s16(rb[1], rs_hi)));
    let bv_lo = vandq_s16(vaddq_s16(b_lo, pb_lo), mff);
    let bv_hi = vandq_s16(vaddq_s16(b_hi, pb_hi), mff);

    let r_out = vcombine_u8(
        vmovn_u16(vreinterpretq_u16_s16(rv_lo)),
        vmovn_u16(vreinterpretq_u16_s16(rv_hi)),
    );
    let b_out = vcombine_u8(
        vmovn_u16(vreinterpretq_u16_s16(bv_lo)),
        vmovn_u16(vreinterpretq_u16_s16(bv_hi)),
    );
    (r_out, b_out)
}

#[attune(neon, import_intrinsics)]
fn store_rgb16_neon(
    _t: NeonToken,
    r: uint8x16_t,
    g: uint8x16_t,
    b: uint8x16_t,
    shuf: &[[uint8x16_t; 3]; 3],
    dst: &mut [u8],
) {
    let dst: &mut [u8; 48] = (&mut dst[..48]).try_into().unwrap();
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &shuf[part];
        let v = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(r, tb[0]), vqtbl1q_u8(g, tb[1])),
            vqtbl1q_u8(b, tb[2]),
        );
        let d: &mut [u8; 16] = d.try_into().unwrap();
        vst1q_u8(d, v);
    }
}

#[attune(neon, import_intrinsics)]
fn store_rgba16_neon(
    _t: NeonToken,
    r: uint8x16_t,
    g: uint8x16_t,
    b: uint8x16_t,
    a: uint8x16_t,
    dst: &mut [u8],
) {
    let rg0 = vreinterpretq_u16_u8(vzip1q_u8(r, g));
    let rg1 = vreinterpretq_u16_u8(vzip2q_u8(r, g));
    let ba0 = vreinterpretq_u16_u8(vzip1q_u8(b, a));
    let ba1 = vreinterpretq_u16_u8(vzip2q_u8(b, a));
    vst1q_u8(
        (&mut dst[0..16]).try_into().unwrap(),
        vreinterpretq_u8_u16(vzip1q_u16(rg0, ba0)),
    );
    vst1q_u8(
        (&mut dst[16..32]).try_into().unwrap(),
        vreinterpretq_u8_u16(vzip2q_u16(rg0, ba0)),
    );
    vst1q_u8(
        (&mut dst[32..48]).try_into().unwrap(),
        vreinterpretq_u8_u16(vzip1q_u16(rg1, ba1)),
    );
    vst1q_u8(
        (&mut dst[48..64]).try_into().unwrap(),
        vreinterpretq_u8_u16(vzip2q_u16(rg1, ba1)),
    );
}

/// Fused native 8-bit NEON inverse color transform + 16×16 byte transpose + row writer.
#[attune(wrap, import_intrinsics)]
pub(super) fn write_row_neon<const NCH: usize>(
    t: NeonToken,
    pix_cur: [&[[u8; NL]]; 4],
    decor: u8,
    adapt: Option<&AdaptWeights>,
    widths: &[u32; NL],
    lw: usize,
    out_row: &mut [u8],
) {
    use magetypes::simd::u8x16;
    let z = u8x16::zero_t(t);
    let z16 = vdupq_n_s16(0);
    let (gr, gb, rb) = if let Some(aw) = adapt {
        (
            [
                vld1q_s16(<&[i16; 8]>::try_from(&aw.gr[..8]).unwrap()),
                vld1q_s16(<&[i16; 8]>::try_from(&aw.gr[8..]).unwrap()),
            ],
            [
                vld1q_s16(<&[i16; 8]>::try_from(&aw.gb[..8]).unwrap()),
                vld1q_s16(<&[i16; 8]>::try_from(&aw.gb[8..]).unwrap()),
            ],
            [
                vld1q_s16(<&[i16; 8]>::try_from(&aw.rb[..8]).unwrap()),
                vld1q_s16(<&[i16; 8]>::try_from(&aw.rb[8..]).unwrap()),
            ],
        )
    } else {
        ([z16; 2], [z16; 2], [z16; 2])
    };
    let shuf: [[uint8x16_t; 3]; 3] = core::array::from_fn(|part| {
        core::array::from_fn(|ch| {
            let bytes: [u8; 16] = crate::recon::RGB8_SHUF[part][ch].map(|b| b as u8);
            vld1q_u8(&bytes)
        })
    });
    let g_all = &pix_cur[0][..lw];
    let r_all = if NCH >= 3 { &pix_cur[1][..lw] } else { g_all };
    let b_all = if NCH >= 3 { &pix_cur[2][..lw] } else { g_all };
    let a_all = if NCH == 4 { &pix_cur[3][..lw] } else { g_all };
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let blocks = lw.div_ceil(16);
    let full_blocks = lw / 16;
    let mut tmp = [0u8; 64];

    for bk in 0..blocks {
        let x0 = bk * 16;
        let n = 16.min(lw - x0);
        if NCH == 1 {
            let g_sl = &g_all[x0..x0 + n];
            let g_rows: [u8x16; 16] = if bk < full_blocks {
                core::array::from_fn(|i| u8x16::from_raw_t(t, vld1q_u8(&g_sl[i])))
            } else {
                let mut rows = [z; 16];
                for i in 0..n {
                    rows[i] = u8x16::from_raw_t(t, vld1q_u8(&g_sl[i]));
                }
                rows
            };
            let lg = crate::recon::out_neon::transpose16_u8(t, &g_rows);
            if x0 + 16 <= min_w {
                for l in 0..NL {
                    let px = l * lw + x0;
                    let d: &mut [u8; 16] = (&mut out_row[px..px + 16]).try_into().unwrap();
                    vst1q_u8(d, lg[l].raw());
                }
            } else {
                for l in 0..NL {
                    let wl = widths[l] as usize;
                    if wl <= x0 {
                        continue;
                    }
                    let cnt = 16.min(wl - x0);
                    let px = l * lw + x0;
                    if cnt == 16 {
                        let d: &mut [u8; 16] = (&mut out_row[px..px + 16]).try_into().unwrap();
                        vst1q_u8(d, lg[l].raw());
                    } else {
                        let t16: &mut [u8; 16] = (&mut tmp[..16]).try_into().unwrap();
                        vst1q_u8(t16, lg[l].raw());
                        out_row[px..px + cnt].copy_from_slice(&tmp[..cnt]);
                    }
                }
            }
            continue;
        }

        let g_sl = &g_all[x0..x0 + n];
        let r_sl = &r_all[x0..x0 + n];
        let b_sl = &b_all[x0..x0 + n];
        let a_sl = &a_all[x0..x0 + n];

        let (r_rows, g_rows, b_rows, a_rows) = if bk < full_blocks && adapt.is_none() {
            let g_r: [u8x16; 16] =
                core::array::from_fn(|i| u8x16::from_raw_t(t, vld1q_u8(&g_sl[i])));
            let (r_r, b_r) = if decor == 1 {
                (
                    core::array::from_fn(|i| {
                        u8x16::from_raw_t(t, vaddq_u8(vld1q_u8(&r_sl[i]), g_r[i].raw()))
                    }),
                    core::array::from_fn(|i| {
                        u8x16::from_raw_t(t, vaddq_u8(vld1q_u8(&b_sl[i]), g_r[i].raw()))
                    }),
                )
            } else {
                (
                    core::array::from_fn(|i| u8x16::from_raw_t(t, vld1q_u8(&r_sl[i]))),
                    core::array::from_fn(|i| u8x16::from_raw_t(t, vld1q_u8(&b_sl[i]))),
                )
            };
            let a_r: [u8x16; 16] = if NCH == 4 {
                core::array::from_fn(|i| u8x16::from_raw_t(t, vld1q_u8(&a_sl[i])))
            } else {
                [z; 16]
            };
            (r_r, g_r, b_r, a_r)
        } else {
            let mut r_rows = [z; 16];
            let mut g_rows = [z; 16];
            let mut b_rows = [z; 16];
            let mut a_rows = [z; 16];
            if adapt.is_some() {
                for i in 0..n {
                    let g8 = vld1q_u8(&g_sl[i]);
                    let ri = vld1q_u8(&r_sl[i]);
                    let bi = vld1q_u8(&b_sl[i]);
                    let (r8, b8) = adapt_lift_neon(t, g8, ri, bi, gr, gb, rb);
                    r_rows[i] = u8x16::from_raw_t(t, r8);
                    g_rows[i] = u8x16::from_raw_t(t, g8);
                    b_rows[i] = u8x16::from_raw_t(t, b8);
                    if NCH == 4 {
                        a_rows[i] = u8x16::from_raw_t(t, vld1q_u8(&a_sl[i]));
                    }
                }
            } else if decor == 1 {
                for i in 0..n {
                    let g8 = vld1q_u8(&g_sl[i]);
                    let r8 = vaddq_u8(vld1q_u8(&r_sl[i]), g8);
                    let b8 = vaddq_u8(vld1q_u8(&b_sl[i]), g8);
                    r_rows[i] = u8x16::from_raw_t(t, r8);
                    g_rows[i] = u8x16::from_raw_t(t, g8);
                    b_rows[i] = u8x16::from_raw_t(t, b8);
                    if NCH == 4 {
                        a_rows[i] = u8x16::from_raw_t(t, vld1q_u8(&a_sl[i]));
                    }
                }
            } else {
                for i in 0..n {
                    g_rows[i] = u8x16::from_raw_t(t, vld1q_u8(&g_sl[i]));
                    r_rows[i] = u8x16::from_raw_t(t, vld1q_u8(&r_sl[i]));
                    b_rows[i] = u8x16::from_raw_t(t, vld1q_u8(&b_sl[i]));
                    if NCH == 4 {
                        a_rows[i] = u8x16::from_raw_t(t, vld1q_u8(&a_sl[i]));
                    }
                }
            }
            (r_rows, g_rows, b_rows, a_rows)
        };

        let lr = crate::recon::out_neon::transpose16_u8(t, &r_rows);
        let lg = crate::recon::out_neon::transpose16_u8(t, &g_rows);
        let lb = crate::recon::out_neon::transpose16_u8(t, &b_rows);
        let la = if NCH == 4 {
            crate::recon::out_neon::transpose16_u8(t, &a_rows)
        } else {
            [z; 16]
        };
        if x0 + 16 <= min_w {
            for l in 0..NL {
                let px = l * lw + x0;
                if NCH == 4 {
                    store_rgba16_neon(
                        t,
                        lr[l].raw(),
                        lg[l].raw(),
                        lb[l].raw(),
                        la[l].raw(),
                        &mut out_row[px * 4..],
                    );
                } else {
                    store_rgb16_neon(
                        t,
                        lr[l].raw(),
                        lg[l].raw(),
                        lb[l].raw(),
                        &shuf,
                        &mut out_row[px * 3..],
                    );
                }
            }
        } else {
            for l in 0..NL {
                let wl = widths[l] as usize;
                if wl <= x0 {
                    continue;
                }
                let cnt = 16.min(wl - x0);
                let px = l * lw + x0;
                if NCH == 4 {
                    if cnt == 16 {
                        store_rgba16_neon(
                            t,
                            lr[l].raw(),
                            lg[l].raw(),
                            lb[l].raw(),
                            la[l].raw(),
                            &mut out_row[px * 4..],
                        );
                    } else {
                        store_rgba16_neon(
                            t,
                            lr[l].raw(),
                            lg[l].raw(),
                            lb[l].raw(),
                            la[l].raw(),
                            &mut tmp,
                        );
                        out_row[px * 4..(px + cnt) * 4].copy_from_slice(&tmp[..cnt * 4]);
                    }
                } else if cnt == 16 {
                    store_rgb16_neon(
                        t,
                        lr[l].raw(),
                        lg[l].raw(),
                        lb[l].raw(),
                        &shuf,
                        &mut out_row[px * 3..],
                    );
                } else {
                    store_rgb16_neon(t, lr[l].raw(), lg[l].raw(), lb[l].raw(), &shuf, &mut tmp);
                    out_row[px * 3..(px + cnt) * 3].copy_from_slice(&tmp[..cnt * 3]);
                }
            }
        }
    }
}
