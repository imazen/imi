use super::*;
use archmage::prelude::*;

#[rite(import_intrinsics)]
#[inline(always)]
fn unzigzag16_wasm(_t: Wasm128Token, r: v128) -> v128 {
    let z8 = u8x16_splat(0);
    let one8 = u8x16_splat(1);
    v128_xor(u8x16_shr(r, 1), u8x16_sub(z8, v128_and(r, one8)))
}

#[rite(import_intrinsics)]
#[inline(always)]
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
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_wasm(
    t: Wasm128Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    if row == 0 {
        let mut w = u8x16_splat(0);
        for x in 0..lw {
            let dz = unzigzag16_wasm(t, v128_load(&res[x]));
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
                let dz = unzigzag16_wasm(t, v128_load(&res[x]));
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
                let dz = unzigzag16_wasm(t, v128_load(&res[x]));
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
                let dz = unzigzag16_wasm(t, v128_load(&res[x]));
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
            let grad = u8x16_sub(u8x16_add(w, n), nw);
            let ge_hi = u8x16_ge(nw, hi);
            let le_lo = u8x16_le(nw, lo);
            v128_bitselect(lo, v128_bitselect(hi, grad, le_lo), ge_hi)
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
        P_CLAMPED_GRAD => {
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
        P_AVG_NNE => loop_with_ne!(|w, n, nw, ne| {
            let _ = (w, nw);
            let d = u8x16_sub(ne, n);
            u8x16_add(n, i8x16_shr(d, 1))
        }),
        P_PLANAR3 => {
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
