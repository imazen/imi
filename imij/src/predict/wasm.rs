//! Shared WASM128 8-bit predictor and row-output kernels (`#[attune]`).

use super::{
    P_AVG_WN, P_AVG_WNE, P_GRAD, P_MED, P_MOD_AVG_NNE, P_MOD_CLAMPED_GRAD, P_MOD_PLANAR3, P_N,
    P_PAETH, P_W,
};
use crate::adapt_color::AdaptWeights;
use crate::rans::NL;
use archmage::prelude::*;

#[attune(wrap, import_intrinsics)]
fn unzigzag16_wasm(_t: Wasm128Token, r: v128) -> v128 {
    let z8 = u8x16_splat(0);
    let one8 = u8x16_splat(1);
    v128_xor(u8x16_shr(r, 1), u8x16_sub(z8, v128_and(r, one8)))
}

#[attune(wrap, import_intrinsics)]
fn paeth8_half_wasm(_t: Wasm128Token, w16: v128, n16: v128, nw16: v128) -> v128 {
    let pa = i16x8_abs(i16x8_sub(n16, nw16));
    let pb = i16x8_abs(i16x8_sub(w16, nw16));
    let pc = i16x8_abs(i16x8_sub(i16x8_add(w16, n16), i16x8_add(nw16, nw16)));
    let pick_w = v128_and(i16x8_le(pa, pb), i16x8_le(pa, pc));
    let pick_n = i16x8_le(pb, pc);
    let nb_or_nw = v128_bitselect(n16, nw16, pick_n);
    v128_bitselect(w16, nb_or_nw, pick_w)
}

/// 16-lane WASM128 spatial reconstruction for all 10 modular-safe 8-bit predictors.
#[attune(wrap, import_intrinsics)]
pub(super) fn unpredict_row_wasm<const UNZIGZAG: bool>(
    t: Wasm128Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    if lw == 0 {
        return;
    }
    if row == 0 {
        let mut w = u8x16_splat(0);
        for x in 0..lw {
            let rv = v128_load(&res[x]);
            let dz = if UNZIGZAG { unzigzag16_wasm(t, rv) } else { rv };
            w = u8x16_add(w, dz);
            v128_store(&mut cur_pix[x], w);
        }
        return;
    }

    let mut w = v128_load(&prev_pix[0]);
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);

    macro_rules! loop_no_ne {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                let $n = v128_load(&prev_pix[x]);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let rv = v128_load(&res[x]);
                let dz = if UNZIGZAG { unzigzag16_wasm(t, rv) } else { rv };
                let cur = u8x16_add(p, dz);
                v128_store(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
        }};
    }

    macro_rules! loop_with_ne {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            for x in 0..inner_w {
                let $n = v128_load(&prev_pix[x]);
                let $ne = v128_load(&prev_pix[x + 1]);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let rv = v128_load(&res[x]);
                let dz = if UNZIGZAG { unzigzag16_wasm(t, rv) } else { rv };
                let cur = u8x16_add(p, dz);
                v128_store(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
            for x in inner_w..lw {
                let $n = v128_load(&prev_pix[x]);
                let x_next = (x + 1).min(lw - 1);
                let mut ne_arr = prev_pix[x_next];
                for l in 0..NL {
                    if (x + 1) >= widths[l] as usize {
                        ne_arr[l] = prev_pix[x][l];
                    }
                }
                let $ne = v128_load(&ne_arr);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let rv = v128_load(&res[x]);
                let dz = if UNZIGZAG { unzigzag16_wasm(t, rv) } else { rv };
                let cur = u8x16_add(p, dz);
                v128_store(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
        }};
    }

    match pred_id {
        P_W => loop_no_ne!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
        P_N => loop_no_ne!(|w, n, nw| {
            let _ = (w, nw);
            n
        }),
        P_AVG_WN => {
            let one8 = u8x16_splat(1);
            loop_no_ne!(|w, n, nw| {
                let _ = nw;
                let a = u8x16_avgr(w, n);
                let odd = v128_and(v128_xor(w, n), one8);
                u8x16_sub(a, odd)
            });
        }
        P_MED => loop_no_ne!(|w, n, nw| {
            let lo = u8x16_min(w, n);
            let hi = u8x16_max(w, n);
            u8x16_sub(u8x16_add(w, n), u8x16_min(hi, u8x16_max(lo, nw)))
        }),
        P_GRAD => loop_no_ne!(|w, n, nw| u8x16_sub(u8x16_add(w, n), nw)),
        P_PAETH => loop_no_ne!(|w, n, nw| {
            let lo = paeth8_half_wasm(
                t,
                u16x8_extend_low_u8x16(w),
                u16x8_extend_low_u8x16(n),
                u16x8_extend_low_u8x16(nw),
            );
            let hi = paeth8_half_wasm(
                t,
                u16x8_extend_high_u8x16(w),
                u16x8_extend_high_u8x16(n),
                u16x8_extend_high_u8x16(nw),
            );
            u8x16_narrow_i16x8(lo, hi)
        }),
        P_AVG_WNE => {
            let one8 = u8x16_splat(1);
            loop_with_ne!(|w, n, nw, ne| {
                let _ = (n, nw);
                let a = u8x16_avgr(w, ne);
                let odd = v128_and(v128_xor(w, ne), one8);
                u8x16_sub(a, odd)
            });
        }
        P_MOD_CLAMPED_GRAD => {
            let z8 = u8x16_splat(0);
            loop_with_ne!(|w, n, nw, ne| {
                let dn = u8x16_sub(n, w);
                let dnw = u8x16_sub(nw, w);
                let dne = u8x16_sub(ne, w);
                let dg = i8x16_sub_sat(dn, dnw);
                let lo = i8x16_min(i8x16_min(z8, dn), dne);
                let hi = i8x16_max(i8x16_max(z8, dn), dne);
                u8x16_add(w, i8x16_min(i8x16_max(dg, lo), hi))
            });
        }
        P_MOD_AVG_NNE => loop_with_ne!(|w, n, nw, ne| {
            let _ = (w, nw);
            let d = u8x16_sub(ne, n);
            u8x16_add(n, i8x16_shr(d, 1))
        }),
        P_MOD_PLANAR3 => {
            let c2 = i16x8_splat(2);
            let mff = i16x8_splat(0x00FF);
            loop_no_ne!(|w, n, nw| {
                let dn = u8x16_sub(n, w);
                let dnw = u8x16_sub(nw, w);
                let dn_lo = i16x8_extend_low_i8x16(dn);
                let dn_hi = i16x8_extend_high_i8x16(dn);
                let dnw_lo = i16x8_extend_low_i8x16(dnw);
                let dnw_hi = i16x8_extend_high_i8x16(dnw);
                let q_lo = v128_and(
                    i16x8_shr(
                        i16x8_add(i16x8_add(dn_lo, i16x8_shl(i16x8_sub(dn_lo, dnw_lo), 1)), c2),
                        2,
                    ),
                    mff,
                );
                let q_hi = v128_and(
                    i16x8_shr(
                        i16x8_add(i16x8_add(dn_hi, i16x8_shl(i16x8_sub(dn_hi, dnw_hi), 1)), c2),
                        2,
                    ),
                    mff,
                );
                u8x16_add(w, u8x16_narrow_i16x8(q_lo, q_hi))
            });
        }
        _ => loop_no_ne!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}

#[attune(wrap, import_intrinsics)]
fn unzigzag16_u16_wasm(_t: Wasm128Token, r: v128) -> v128 {
    v128_xor(
        u16x8_shr(r, 1),
        u16x8_sub(u16x8_splat(0), v128_and(r, u16x8_splat(1))),
    )
}

#[attune(wrap, import_intrinsics)]
fn ld16_u16_wasm(_t: Wasm128Token, a: &[u16; NL]) -> [v128; 2] {
    let [lo, hi] = bytemuck::cast_ref::<[u16; NL], [[u8; 16]; 2]>(a);
    [v128_load(lo), v128_load(hi)]
}

#[attune(wrap, import_intrinsics)]
fn st16_u16_wasm(_t: Wasm128Token, a: &mut [u16; NL], v: [v128; 2]) {
    let [lo, hi] = bytemuck::cast_mut::<[u16; NL], [[u8; 16]; 2]>(a);
    v128_store(lo, v[0]);
    v128_store(hi, v[1]);
}

/// 16-lane WASM128 modular spatial reconstruction for 16-bit samples (`U16`/`F16`).
#[attune(wrap, import_intrinsics)]
pub(super) fn unpredict_row_u16_wasm<const UNZIGZAG: bool>(
    t: Wasm128Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u16; NL]],
    prev_pix: &[[u16; NL]],
    cur_pix: &mut [[u16; NL]],
) {
    if lw == 0 {
        return;
    }
    if row == 0 {
        let mut w = [u16x8_splat(0); 2];
        for x in 0..lw {
            let rv = ld16_u16_wasm(t, &res[x]);
            for h in 0..2 {
                let d = if UNZIGZAG {
                    unzigzag16_u16_wasm(t, rv[h])
                } else {
                    rv[h]
                };
                w[h] = u16x8_add(w[h], d);
            }
            st16_u16_wasm(t, &mut cur_pix[x], w);
        }
        return;
    }

    let mut w = ld16_u16_wasm(t, &prev_pix[0]);
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);

    macro_rules! loop_no_ne {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                let n = ld16_u16_wasm(t, &prev_pix[x]);
                let rv = ld16_u16_wasm(t, &res[x]);
                for h in 0..2 {
                    let ($w, $n, $nw) = (w[h], n[h], nw[h]);
                    let p = $pred;
                    let dz = if UNZIGZAG {
                        unzigzag16_u16_wasm(t, rv[h])
                    } else {
                        rv[h]
                    };
                    w[h] = u16x8_add(p, dz);
                }
                st16_u16_wasm(t, &mut cur_pix[x], w);
                nw = n;
            }
        }};
    }

    macro_rules! loop_with_ne {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            for x in 0..inner_w {
                let n = ld16_u16_wasm(t, &prev_pix[x]);
                let ne = ld16_u16_wasm(t, &prev_pix[x + 1]);
                let rv = ld16_u16_wasm(t, &res[x]);
                for h in 0..2 {
                    let ($w, $n, $nw, $ne) = (w[h], n[h], nw[h], ne[h]);
                    let p = $pred;
                    let dz = if UNZIGZAG {
                        unzigzag16_u16_wasm(t, rv[h])
                    } else {
                        rv[h]
                    };
                    w[h] = u16x8_add(p, dz);
                }
                st16_u16_wasm(t, &mut cur_pix[x], w);
                nw = n;
            }
            for x in inner_w..lw {
                let n = ld16_u16_wasm(t, &prev_pix[x]);
                let x_next = (x + 1).min(lw - 1);
                let mut ne_arr = prev_pix[x_next];
                for l in 0..NL {
                    if (x + 1) >= widths[l] as usize {
                        ne_arr[l] = prev_pix[x][l];
                    }
                }
                let ne = ld16_u16_wasm(t, &ne_arr);
                let rv = ld16_u16_wasm(t, &res[x]);
                for h in 0..2 {
                    let ($w, $n, $nw, $ne) = (w[h], n[h], nw[h], ne[h]);
                    let p = $pred;
                    let dz = if UNZIGZAG {
                        unzigzag16_u16_wasm(t, rv[h])
                    } else {
                        rv[h]
                    };
                    w[h] = u16x8_add(p, dz);
                }
                st16_u16_wasm(t, &mut cur_pix[x], w);
                nw = n;
            }
        }};
    }

    match pred_id {
        P_W => loop_no_ne!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
        P_N => loop_no_ne!(|w, n, nw| {
            let _ = (w, nw);
            n
        }),
        P_AVG_WN => {
            let one16 = u16x8_splat(1);
            loop_no_ne!(|w, n, nw| {
                let _ = nw;
                let a = u16x8_avgr(w, n);
                let odd = v128_and(v128_xor(w, n), one16);
                u16x8_sub(a, odd)
            });
        }
        P_MED => loop_no_ne!(|w, n, nw| {
            let lo = u16x8_min(w, n);
            let hi = u16x8_max(w, n);
            u16x8_sub(u16x8_add(w, n), u16x8_min(hi, u16x8_max(lo, nw)))
        }),
        P_GRAD => loop_no_ne!(|w, n, nw| u16x8_sub(u16x8_add(w, n), nw)),
        P_PAETH => loop_no_ne!(|w, n, nw| {
            let a_lo = u32x4_extend_low_u16x8(w);
            let a_hi = u32x4_extend_high_u16x8(w);
            let b_lo = u32x4_extend_low_u16x8(n);
            let b_hi = u32x4_extend_high_u16x8(n);
            let c_lo = u32x4_extend_low_u16x8(nw);
            let c_hi = u32x4_extend_high_u16x8(nw);
            let pa_lo = i32x4_abs(i32x4_sub(b_lo, c_lo));
            let pb_lo = i32x4_abs(i32x4_sub(a_lo, c_lo));
            let pc_lo = i32x4_abs(i32x4_sub(i32x4_add(a_lo, b_lo), i32x4_add(c_lo, c_lo)));
            let a_ok_lo = v128_and(i32x4_le(pa_lo, pb_lo), i32x4_le(pa_lo, pc_lo));
            let b_ok_lo = i32x4_le(pb_lo, pc_lo);
            let r_lo = v128_bitselect(a_lo, v128_bitselect(b_lo, c_lo, b_ok_lo), a_ok_lo);
            let pa_hi = i32x4_abs(i32x4_sub(b_hi, c_hi));
            let pb_hi = i32x4_abs(i32x4_sub(a_hi, c_hi));
            let pc_hi = i32x4_abs(i32x4_sub(i32x4_add(a_hi, b_hi), i32x4_add(c_hi, c_hi)));
            let a_ok_hi = v128_and(i32x4_le(pa_hi, pb_hi), i32x4_le(pa_hi, pc_hi));
            let b_ok_hi = i32x4_le(pb_hi, pc_hi);
            let r_hi = v128_bitselect(a_hi, v128_bitselect(b_hi, c_hi, b_ok_hi), a_ok_hi);
            u16x8_narrow_i32x4(r_lo, r_hi)
        }),
        P_AVG_WNE => {
            let one16 = u16x8_splat(1);
            loop_with_ne!(|w, n, nw, ne| {
                let _ = (n, nw);
                let a = u16x8_avgr(w, ne);
                let odd = v128_and(v128_xor(w, ne), one16);
                u16x8_sub(a, odd)
            });
        }
        P_MOD_CLAMPED_GRAD => {
            let z16 = u16x8_splat(0);
            loop_with_ne!(|w, n, nw, ne| {
                let dn = u16x8_sub(n, w);
                let dnw = u16x8_sub(nw, w);
                let dne = u16x8_sub(ne, w);
                let dg = i16x8_sub_sat(dn, dnw);
                let lo = i16x8_min(i16x8_min(z16, dn), dne);
                let hi = i16x8_max(i16x8_max(z16, dn), dne);
                u16x8_add(w, i16x8_min(i16x8_max(dg, lo), hi))
            });
        }
        P_MOD_AVG_NNE => loop_with_ne!(|w, n, nw, ne| {
            let _ = (w, nw);
            u16x8_add(n, i16x8_shr(u16x8_sub(ne, n), 1))
        }),
        P_MOD_PLANAR3 => {
            let two32 = i32x4_splat(2);
            loop_no_ne!(|w, n, nw| {
                let dn16 = u16x8_sub(n, w);
                let dnw16 = u16x8_sub(nw, w);
                let dn_lo = i32x4_extend_low_i16x8(dn16);
                let dn_hi = i32x4_extend_high_i16x8(dn16);
                let dnw_lo = i32x4_extend_low_i16x8(dnw16);
                let dnw_hi = i32x4_extend_high_i16x8(dnw16);
                let q_lo = i32x4_shr(
                    i32x4_add(
                        i32x4_add(dn_lo, i32x4_shl(i32x4_sub(dn_lo, dnw_lo), 1)),
                        two32,
                    ),
                    2,
                );
                let q_hi = i32x4_shr(
                    i32x4_add(
                        i32x4_add(dn_hi, i32x4_shl(i32x4_sub(dn_hi, dnw_hi), 1)),
                        two32,
                    ),
                    2,
                );
                let w_lo = i32x4_shr(i32x4_shl(q_lo, 16), 16);
                let w_hi = i32x4_shr(i32x4_shl(q_hi, 16), 16);
                u16x8_add(w, i16x8_narrow_i32x4(w_lo, w_hi))
            });
        }
        _ => loop_no_ne!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}

#[attune(wrap, import_intrinsics)]
fn adapt_lift_wasm(
    _t: Wasm128Token,
    g8: v128,
    r8: v128,
    b8: v128,
    gr: [v128; 2],
    gb: [v128; 2],
    rb: [v128; 2],
) -> (v128, v128) {
    let c128 = i16x8_splat(128);
    let mff = i16x8_splat(0x00FF);
    let g_lo = u16x8_extend_low_u8x16(g8);
    let g_hi = u16x8_extend_high_u8x16(g8);
    let r_lo = u16x8_extend_low_u8x16(r8);
    let r_hi = u16x8_extend_high_u8x16(r8);
    let b_lo = u16x8_extend_low_u8x16(b8);
    let b_hi = u16x8_extend_high_u8x16(b8);

    let gs_lo = i16x8_sub(g_lo, c128);
    let gs_hi = i16x8_sub(g_hi, c128);
    let rv_lo = v128_and(i16x8_add(r_lo, i16x8_shr(i16x8_mul(gr[0], gs_lo), 5)), mff);
    let rv_hi = v128_and(i16x8_add(r_hi, i16x8_shr(i16x8_mul(gr[1], gs_hi), 5)), mff);
    let rs_lo = i16x8_sub(rv_lo, c128);
    let rs_hi = i16x8_sub(rv_hi, c128);
    let pb_lo = i16x8_shr(
        i16x8_add(i16x8_mul(gb[0], gs_lo), i16x8_mul(rb[0], rs_lo)),
        5,
    );
    let pb_hi = i16x8_shr(
        i16x8_add(i16x8_mul(gb[1], gs_hi), i16x8_mul(rb[1], rs_hi)),
        5,
    );
    let bv_lo = v128_and(i16x8_add(b_lo, pb_lo), mff);
    let bv_hi = v128_and(i16x8_add(b_hi, pb_hi), mff);
    (
        u8x16_narrow_i16x8(rv_lo, rv_hi),
        u8x16_narrow_i16x8(bv_lo, bv_hi),
    )
}

#[attune(wrap, import_intrinsics)]
fn store_rgb16_wasm(
    _t: Wasm128Token,
    r: v128,
    g: v128,
    b: v128,
    shuf: &[[v128; 3]; 3],
    dst: &mut [u8],
) {
    let dst: &mut [u8; 48] = (&mut dst[..48]).try_into().unwrap();
    let (d0, rest) = dst.split_at_mut(16);
    let (d1, d2) = rest.split_at_mut(16);
    for (part, d) in [d0, d1, d2].into_iter().enumerate() {
        let tb = &shuf[part];
        let v = v128_or(
            v128_or(i8x16_swizzle(r, tb[0]), i8x16_swizzle(g, tb[1])),
            i8x16_swizzle(b, tb[2]),
        );
        let d: &mut [u8; 16] = d.try_into().unwrap();
        v128_store(d, v);
    }
}

#[attune(wrap, import_intrinsics)]
fn store_rgba16_wasm(_t: Wasm128Token, r: v128, g: v128, b: v128, a: v128, dst: &mut [u8]) {
    let rg0 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r, g);
    let rg1 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(r, g);
    let ba0 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b, a);
    let ba1 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(b, a);
    v128_store(
        <&mut [u8; 16]>::try_from(&mut dst[0..16]).unwrap(),
        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg0, ba0),
    );
    v128_store(
        <&mut [u8; 16]>::try_from(&mut dst[16..32]).unwrap(),
        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg0, ba0),
    );
    v128_store(
        <&mut [u8; 16]>::try_from(&mut dst[32..48]).unwrap(),
        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg1, ba1),
    );
    v128_store(
        <&mut [u8; 16]>::try_from(&mut dst[48..64]).unwrap(),
        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg1, ba1),
    );
}

/// Fused native 8-bit WASM128 inverse color transform + 16×16 byte transpose + row writer.
#[attune(wrap, import_intrinsics)]
pub(super) fn write_row_wasm<const NCH: usize>(
    t: Wasm128Token,
    pix_cur: [&[[u8; NL]]; 4],
    decor: u8,
    adapt: Option<&AdaptWeights>,
    widths: &[u32; NL],
    lw: usize,
    out_row: &mut [u8],
) {
    use magetypes::simd::u8x16;
    let z = u8x16::zero_t(t);
    let z16 = i16x8_splat(0);
    let (gr, gb, rb) = if let Some(aw) = adapt {
        (
            [
                v128_load(<&[i16; 8]>::try_from(&aw.gr[..8]).unwrap()),
                v128_load(<&[i16; 8]>::try_from(&aw.gr[8..]).unwrap()),
            ],
            [
                v128_load(<&[i16; 8]>::try_from(&aw.gb[..8]).unwrap()),
                v128_load(<&[i16; 8]>::try_from(&aw.gb[8..]).unwrap()),
            ],
            [
                v128_load(<&[i16; 8]>::try_from(&aw.rb[..8]).unwrap()),
                v128_load(<&[i16; 8]>::try_from(&aw.rb[8..]).unwrap()),
            ],
        )
    } else {
        ([z16; 2], [z16; 2], [z16; 2])
    };
    let shuf: [[v128; 3]; 3] = core::array::from_fn(|part| {
        core::array::from_fn(|ch| v128_load(&crate::recon::RGB8_SHUF[part][ch]))
    });
    let blocks = lw.div_ceil(16);
    let mut tmp = [0u8; 64];
    for bk in 0..blocks {
        let x0 = bk * 16;
        let n = 16.min(lw - x0);
        if NCH == 1 {
            let mut g_rows = [z; 16];
            for i in 0..n {
                g_rows[i] = u8x16::from_raw_t(t, v128_load(&pix_cur[0][x0 + i]));
            }
            let lg = crate::recon::out_wasm128::transpose16_u8(t, &g_rows);
            for l in 0..NL {
                let wl = widths[l] as usize;
                if wl <= x0 {
                    continue;
                }
                let cnt = 16.min(wl - x0);
                let px = l * lw + x0;
                if cnt == 16 {
                    let d: &mut [u8; 16] = (&mut out_row[px..px + 16]).try_into().unwrap();
                    v128_store(d, lg[l].raw());
                } else {
                    let t16: &mut [u8; 16] = (&mut tmp[..16]).try_into().unwrap();
                    v128_store(t16, lg[l].raw());
                    out_row[px..px + cnt].copy_from_slice(&tmp[..cnt]);
                }
            }
            continue;
        }
        let mut r_rows = [z; 16];
        let mut g_rows = [z; 16];
        let mut b_rows = [z; 16];
        let mut a_rows = [z; 16];
        if adapt.is_some() {
            for i in 0..n {
                let x = x0 + i;
                let g8 = v128_load(&pix_cur[0][x]);
                let ri = v128_load(&pix_cur[1][x]);
                let bi = v128_load(&pix_cur[2][x]);
                let (r8, b8) = adapt_lift_wasm(t, g8, ri, bi, gr, gb, rb);
                r_rows[i] = u8x16::from_raw_t(t, r8);
                g_rows[i] = u8x16::from_raw_t(t, g8);
                b_rows[i] = u8x16::from_raw_t(t, b8);
                if NCH == 4 {
                    a_rows[i] = u8x16::from_raw_t(t, v128_load(&pix_cur[3][x]));
                }
            }
        } else if decor == 1 {
            for i in 0..n {
                let x = x0 + i;
                let g8 = v128_load(&pix_cur[0][x]);
                let r8 = u8x16_add(v128_load(&pix_cur[1][x]), g8);
                let b8 = u8x16_add(v128_load(&pix_cur[2][x]), g8);
                r_rows[i] = u8x16::from_raw_t(t, r8);
                g_rows[i] = u8x16::from_raw_t(t, g8);
                b_rows[i] = u8x16::from_raw_t(t, b8);
                if NCH == 4 {
                    a_rows[i] = u8x16::from_raw_t(t, v128_load(&pix_cur[3][x]));
                }
            }
        } else {
            for i in 0..n {
                let x = x0 + i;
                g_rows[i] = u8x16::from_raw_t(t, v128_load(&pix_cur[0][x]));
                r_rows[i] = u8x16::from_raw_t(t, v128_load(&pix_cur[1][x]));
                b_rows[i] = u8x16::from_raw_t(t, v128_load(&pix_cur[2][x]));
                if NCH == 4 {
                    a_rows[i] = u8x16::from_raw_t(t, v128_load(&pix_cur[3][x]));
                }
            }
        }
        let lr = crate::recon::out_wasm128::transpose16_u8(t, &r_rows);
        let lg = crate::recon::out_wasm128::transpose16_u8(t, &g_rows);
        let lb = crate::recon::out_wasm128::transpose16_u8(t, &b_rows);
        let la = if NCH == 4 {
            crate::recon::out_wasm128::transpose16_u8(t, &a_rows)
        } else {
            [z; 16]
        };
        for l in 0..NL {
            let wl = widths[l] as usize;
            if wl <= x0 {
                continue;
            }
            let cnt = 16.min(wl - x0);
            let px = l * lw + x0;
            if NCH == 4 {
                if cnt == 16 {
                    store_rgba16_wasm(
                        t,
                        lr[l].raw(),
                        lg[l].raw(),
                        lb[l].raw(),
                        la[l].raw(),
                        &mut out_row[px * 4..],
                    );
                } else {
                    store_rgba16_wasm(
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
                store_rgb16_wasm(
                    t,
                    lr[l].raw(),
                    lg[l].raw(),
                    lb[l].raw(),
                    &shuf,
                    &mut out_row[px * 3..],
                );
            } else {
                store_rgb16_wasm(t, lr[l].raw(), lg[l].raw(), lb[l].raw(), &shuf, &mut tmp);
                out_row[px * 3..(px + cnt) * 3].copy_from_slice(&tmp[..cnt * 3]);
            }
        }
    }
}
