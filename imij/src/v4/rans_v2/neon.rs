use super::*;
use archmage::prelude::*;

/// 16-lane NEON spatial reconstruction for all 10 modular-safe 8-bit predictors!
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_neon(
    _t: NeonToken,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    let one8 = vdupq_n_u8(1);
    let z8 = vdupq_n_u8(0);
    if row == 0 {
        let mut w = z8;
        for x in 0..lw {
            let r = vld1q_u8(&res[x]);
            let dz = veorq_u8(vshrq_n_u8::<1>(r), vsubq_u8(z8, vandq_u8(r, one8)));
            w = vaddq_u8(w, dz);
            vst1q_u8(&mut cur_pix[x], w);
        }
        return;
    }

    let mut w = vld1q_u8(&prev_pix[0]);
    let mut nw = w;
    let zs8 = vdupq_n_s8(0);
    for x in 0..lw {
        let n = vld1q_u8(&prev_pix[x]);
        let x_next = (x + 1).min(lw - 1);
        let mut ne_arr = prev_pix[x_next];
        for l in 0..NL {
            if (x + 1) >= widths[l] as usize {
                ne_arr[l] = prev_pix[x][l];
            }
        }
        let ne = vld1q_u8(&ne_arr);

        let p = match pred_id {
            P_W => w,
            P_N => n,
            P_AVG_WN => vhaddq_u8(w, n),
            P_MED => {
                let lo = vminq_u8(w, n);
                let hi = vmaxq_u8(w, n);
                let grad = vsubq_u8(vaddq_u8(w, n), nw);
                let ge_hi = vcgeq_u8(nw, hi);
                let le_lo = vcleq_u8(nw, lo);
                vbslq_u8(ge_hi, lo, vbslq_u8(le_lo, hi, grad))
            }
            P_GRAD => vsubq_u8(vaddq_u8(w, n), nw),
            P_AVG_WNE => vhaddq_u8(w, ne),
            P_CLAMPED_GRAD => {
                // Pure 8-bit saturating signed subtract + clamp (exact for all u8x4!).
                let dn = vreinterpretq_s8_u8(vsubq_u8(n, w));
                let dnw = vreinterpretq_s8_u8(vsubq_u8(nw, w));
                let dne = vreinterpretq_s8_u8(vsubq_u8(ne, w));
                let dg = vqsubq_s8(dn, dnw);
                let lo = vminq_s8(vminq_s8(zs8, dn), dne);
                let hi = vmaxq_s8(vmaxq_s8(zs8, dn), dne);
                let cl = vminq_s8(vmaxq_s8(dg, lo), hi);
                vaddq_u8(w, vreinterpretq_u8_s8(cl))
            }
            P_AVG_NNE => {
                let d = vreinterpretq_s8_u8(vsubq_u8(ne, n));
                let h = vshrq_n_s8::<1>(d);
                vaddq_u8(n, vreinterpretq_u8_s8(h))
            }
            P_PLANAR3 => {
                let dn = vreinterpretq_s8_u8(vsubq_u8(n, w));
                let dnw = vreinterpretq_s8_u8(vsubq_u8(nw, w));
                let dn_lo = vmovl_s8(vget_low_s8(dn));
                let dn_hi = vmovl_high_s8(dn);
                let dnw_lo = vmovl_s8(vget_low_s8(dnw));
                let dnw_hi = vmovl_high_s8(dnw);
                let c2 = vdupq_n_s16(2);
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
            }
            _ => {
                let mut wa = [0u8; NL];
                let mut na = [0u8; NL];
                let mut nwa = [0u8; NL];
                vst1q_u8(&mut wa, w);
                vst1q_u8(&mut na, n);
                vst1q_u8(&mut nwa, nw);
                let mut pa = [0u8; NL];
                for l in 0..NL {
                    pa[l] =
                        predict::paeth(u32::from(wa[l]), u32::from(na[l]), u32::from(nwa[l])) as u8;
                }
                vld1q_u8(&pa)
            }
        };

        let r = vld1q_u8(&res[x]);
        let dz = veorq_u8(vshrq_n_u8::<1>(r), vsubq_u8(z8, vandq_u8(r, one8)));
        let cur = vaddq_u8(p, dz);
        vst1q_u8(&mut cur_pix[x], cur);
        w = cur;
        nw = n;
    }
}
