//! ARM64 NEON unpack of the split-Huffman mode's plain bit streams, one group
//! per step in one 128-bit vector: the group's field (<= 32 bits) broadcast
//! and variable-shifted right by `[0, w, 2w, 3w]` via `vshlq_u32` with
//! negative shift counts gives its four magnitudes, a horizontal weighted add
//! gives its 4-bit nonzero mask, `DEP4` deposits sign bits, and a masked
//! negate applies them.
//! Bit-identical to the scalar `split_group`, which handles wider groups.

use super::coef::PK_GROUPS;
use super::rawbits;
use super::split_tables::{DEP4, NEGM, ZZG, split_width1};
use archmage::prelude::*;

/// Unpacks every block-channel; returns the final (magnitude, sign) bit
/// offsets for the overrun check. Requires `q[..nbc * 64]` to be zeroed.
#[arcane(import_intrinsics)]
pub(crate) fn unpack(
    _t: NeonToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
) -> (u64, u64) {
    let jmul_neg = vld1q_s32(&[0, -1, -2, -3]);
    let zero = vdupq_n_u32(0);
    let bitweights = vld1q_u32(&[1, 2, 4, 8]);
    let len3_mask = vld1q_u32(&[u32::MAX, u32::MAX, u32::MAX, 0]);
    let (mut om, mut os) = (0u64, 0u64);
    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let ws: &[u8; PK_GROUPS] = wid[bc * PK_GROUPS..][..PK_GROUPS].try_into().unwrap();
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        for gi in 0..n {
            let w = ws[gi] as u32;
            if w == 0 {
                continue;
            }
            if w == 1 {
                (om, os) = split_width1(mag, sgn, gi, qb, om, os);
                continue;
            }
            let len = 4 - (gi == PK_GROUPS - 1) as u32;
            let field = len * w;
            if field > 32 {
                (om, os) = super::split_group(mag, sgn, gi, w, qb, om, os);
                continue;
            }
            let win = (rawbits::window(mag, (om >> 3) as usize) >> (om & 7)) as u32;
            om += field as u64;
            let v = vdupq_n_u32(win);
            // Negative lane shift amounts perform unsigned right shift in NEON.
            let sh = vmulq_s32(vdupq_n_s32(w as i32), jmul_neg);
            let mask = vdupq_n_u32(((1u64 << w) - 1) as u32);
            let mut m = vandq_u32(vshlq_u32(v, sh), mask);
            if len == 3 {
                m = vandq_u32(m, len3_mask);
            }
            let nz_lanes = vcgtq_u32(m, zero);
            let nzm = vaddvq_u32(vandq_u32(nz_lanes, bitweights)) as usize;
            let nz = nzm.count_ones();
            let s = (rawbits::window(sgn, (os >> 3) as usize) >> (os & 7)) as usize & 15;
            os += nz as u64;
            let nm = vld1q_s32(&NEGM[DEP4[(nzm << 4) | s] as usize]);
            let r = vsubq_s32(veorq_s32(vreinterpretq_s32_u32(m), nm), nm);
            let mut a = [0i32; 4];
            vst1q_s32(&mut a, r);
            let zz = &ZZG[gi];
            for j in 0..len as usize {
                qb[zz[j] as usize & 63] = a[j];
            }
        }
    }
    (om, os)
}
