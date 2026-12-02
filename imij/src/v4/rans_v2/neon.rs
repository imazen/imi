use super::*;
use archmage::prelude::*;

#[rite(import_intrinsics)]
#[inline(always)]
fn unzigzag16_neon(_t: NeonToken, r: uint8x16_t) -> uint8x16_t {
    let z8 = vdupq_n_u8(0);
    let one8 = vdupq_n_u8(1);
    veorq_u8(vshrq_n_u8::<1>(r), vsubq_u8(z8, vandq_u8(r, one8)))
}

#[rite(import_intrinsics)]
#[inline(always)]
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

/// 16-lane NEON spatial reconstruction for all 10 modular-safe 8-bit predictors.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unpredict_row_neon(
    t: NeonToken,
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    if row == 0 {
        let mut w = vdupq_n_u8(0);
        for x in 0..lw {
            let dz = unzigzag16_neon(t, vld1q_u8(&res[x]));
            w = vaddq_u8(w, dz);
            vst1q_u8(&mut cur_pix[x], w);
        }
        return;
    }

    let mut w = vld1q_u8(&prev_pix[0]);
    let mut nw = w;
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);

    macro_rules! loop_no_ne {
        (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
            for x in 0..lw {
                let $n = vld1q_u8(&prev_pix[x]);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let dz = unzigzag16_neon(t, vld1q_u8(&res[x]));
                let cur = vaddq_u8(p, dz);
                vst1q_u8(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
        }};
    }

    macro_rules! loop_with_ne {
        (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
            for x in 0..inner_w {
                let $n = vld1q_u8(&prev_pix[x]);
                let $ne = vld1q_u8(&prev_pix[x + 1]);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let dz = unzigzag16_neon(t, vld1q_u8(&res[x]));
                let cur = vaddq_u8(p, dz);
                vst1q_u8(&mut cur_pix[x], cur);
                w = cur;
                nw = $n;
            }
            for x in inner_w..lw {
                let $n = vld1q_u8(&prev_pix[x]);
                let x_next = (x + 1).min(lw - 1);
                let mut ne_arr = prev_pix[x_next];
                for l in 0..NL {
                    if (x + 1) >= widths[l] as usize {
                        ne_arr[l] = prev_pix[x][l];
                    }
                }
                let $ne = vld1q_u8(&ne_arr);
                let $w = w;
                let $nw = nw;
                let p = $pred;
                let dz = unzigzag16_neon(t, vld1q_u8(&res[x]));
                let cur = vaddq_u8(p, dz);
                vst1q_u8(&mut cur_pix[x], cur);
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
        P_AVG_WN => loop_no_ne!(|w, n, nw| {
            let _ = nw;
            vhaddq_u8(w, n)
        }),
        P_MED => loop_no_ne!(|w, n, nw| {
            let lo = vminq_u8(w, n);
            let hi = vmaxq_u8(w, n);
            let grad = vsubq_u8(vaddq_u8(w, n), nw);
            let ge_hi = vcgeq_u8(nw, hi);
            let le_lo = vcleq_u8(nw, lo);
            vbslq_u8(ge_hi, lo, vbslq_u8(le_lo, hi, grad))
        }),
        P_GRAD => loop_no_ne!(|w, n, nw| vsubq_u8(vaddq_u8(w, n), nw)),
        P_PAETH => loop_no_ne!(|w, n, nw| {
            let lo = paeth8_half_neon(t, vget_low_u8(w), vget_low_u8(n), vget_low_u8(nw));
            let hi = paeth8_half_neon(t, vget_high_u8(w), vget_high_u8(n), vget_high_u8(nw));
            vcombine_u8(lo, hi)
        }),
        P_AVG_WNE => loop_with_ne!(|w, n, nw, ne| {
            let _ = (n, nw);
            vhaddq_u8(w, ne)
        }),
        P_CLAMPED_GRAD => {
            let zs8 = vdupq_n_s8(0);
            loop_with_ne!(|w, n, nw, ne| {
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
        P_AVG_NNE => loop_with_ne!(|w, n, nw, ne| {
            let _ = (w, nw);
            let d = vreinterpretq_s8_u8(vsubq_u8(ne, n));
            let h = vshrq_n_s8::<1>(d);
            vaddq_u8(n, vreinterpretq_u8_s8(h))
        }),
        P_PLANAR3 => {
            let c2 = vdupq_n_s16(2);
            loop_no_ne!(|w, n, nw| {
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
        _ => loop_no_ne!(|w, n, nw| {
            let _ = (n, nw);
            w
        }),
    }
}
