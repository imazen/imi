use super::*;
use archmage::prelude::*;

#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_wasm(
    _t: Wasm128Token,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    let z8 = u8x16_splat(0);
    let one8 = u8x16_splat(1);
    if row == 0 {
        let mut w = z8;
        for x in 0..lw {
            let r = v128_load(&res[x]);
            let dz = v128_xor(u8x16_shr(r, 1), u8x16_sub(z8, v128_and(r, one8)));
            w = u8x16_add(w, dz);
            v128_store(&mut cur_pix[x], w);
        }
        return;
    }
    let mut w = v128_load(&prev_pix[0]);
    let mut nw = w;
    for x in 0..lw {
        let n = v128_load(&prev_pix[x]);
        let x_next = (x + 1).min(lw - 1);
        let mut ne_arr = prev_pix[x_next];
        for l in 0..NL {
            if (x + 1) >= widths[l] as usize {
                ne_arr[l] = prev_pix[x][l];
            }
        }
        let ne = v128_load(&ne_arr);
        let p = match pred_id {
            P_W => w,
            P_N => n,
            P_AVG_WN => {
                let a = u8x16_avgr(w, n);
                let odd = v128_and(v128_xor(w, n), one8);
                u8x16_sub(a, odd)
            }
            P_MED => {
                let lo = u8x16_min(w, n);
                let hi = u8x16_max(w, n);
                let grad = u8x16_sub(u8x16_add(w, n), nw);
                let ge_hi = u8x16_ge(nw, hi);
                let le_lo = u8x16_le(nw, lo);
                v128_bitselect(lo, v128_bitselect(hi, grad, le_lo), ge_hi)
            }
            P_GRAD => u8x16_sub(u8x16_add(w, n), nw),
            P_AVG_WNE => {
                let a = u8x16_avgr(w, ne);
                let odd = v128_and(v128_xor(w, ne), one8);
                u8x16_sub(a, odd)
            }
            P_CLAMPED_GRAD => {
                let dn = u8x16_sub(n, w);
                let dnw = u8x16_sub(nw, w);
                let dne = u8x16_sub(ne, w);
                let dg = i8x16_sub_sat(dn, dnw);
                let lo = i8x16_min(i8x16_min(z8, dn), dne);
                let hi = i8x16_max(i8x16_max(z8, dn), dne);
                u8x16_add(w, i8x16_min(i8x16_max(dg, lo), hi))
            }
            P_AVG_NNE => {
                let d = u8x16_sub(ne, n);
                u8x16_add(n, i8x16_shr(d, 1))
            }
            _ => {
                let mut wa = [0u8; NL];
                let mut na = [0u8; NL];
                let mut nwa = [0u8; NL];
                v128_store(&mut wa, w);
                v128_store(&mut na, n);
                v128_store(&mut nwa, nw);
                let mut pa = [0u8; NL];
                for l in 0..NL {
                    pa[l] = predict8(pred_id, wa[l], na[l], nwa[l], ne_arr[l]);
                }
                v128_load(&pa)
            }
        };
        let r = v128_load(&res[x]);
        let dz = v128_xor(u8x16_shr(r, 1), u8x16_sub(z8, v128_and(r, one8)));
        let cur = u8x16_add(p, dz);
        v128_store(&mut cur_pix[x], cur);
        w = cur;
        nw = n;
    }
}
