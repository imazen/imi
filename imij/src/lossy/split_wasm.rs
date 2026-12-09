//! Wasm SIMD128 unpack of the split-Huffman mode's plain bit streams, one
//! group per step: extracts the group's magnitudes (field <= 32 bits), computes
//! its 4-bit nonzero mask with `i32x4.bitmask`, deposits signs through `DEP4`,
//! and applies masked negation in one 128-bit vector.
//! Bit-identical to the scalar `split_group`, which handles wider groups.

use super::coef::PK_GROUPS;
use super::rawbits;
use super::split_tables::{DEP4, NEGM, ZZG, split_width1};
use archmage::prelude::*;
use core::arch::wasm32::{
    i32x4, i32x4_bitmask, i32x4_extract_lane, i32x4_gt, i32x4_splat, i32x4_sub, v128_xor,
};
use magetypes::simd::i32x4 as MtI32x4;

/// Unpacks a range of block-channels starting at `(om, os)`; returns updated
/// `(magnitude, sign)` bit offsets for the overrun check. Requires `q[..nbc * 64]` to be zeroed.
#[arcane]
pub(crate) fn unpack_range(
    t: Wasm128Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64) {
    let zero = i32x4_splat(0);
    let (mut om, mut os) = (om, os);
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
            let mask = ((1u64 << w) - 1) as u32;
            let w2 = w + w;
            let m0 = (win & mask) as i32;
            let m1 = ((win >> w) & mask) as i32;
            let m2 = ((win >> w2) & mask) as i32;
            let m3 = if len == 4 {
                ((win >> (w2 + w)) & mask) as i32
            } else {
                0
            };
            let m = i32x4(m0, m1, m2, m3);
            let nzm = i32x4_bitmask(i32x4_gt(m, zero)) as usize;
            let nz = nzm.count_ones();
            let s = (rawbits::window(sgn, (os >> 3) as usize) >> (os & 7)) as usize & 15;
            os += nz as u64;
            let nm = MtI32x4::load_t(t, &NEGM[DEP4[(nzm << 4) | s] as usize]).raw();
            let r = i32x4_sub(v128_xor(m, nm), nm);
            let zz = &ZZG[gi];
            qb[zz[0] as usize & 63] = i32x4_extract_lane::<0>(r);
            qb[zz[1] as usize & 63] = i32x4_extract_lane::<1>(r);
            qb[zz[2] as usize & 63] = i32x4_extract_lane::<2>(r);
            if len == 4 {
                qb[zz[3] as usize & 63] = i32x4_extract_lane::<3>(r);
            }
        }
    }
    (om, os)
}

/// Unpacks every block-channel; returns the final (magnitude, sign) bit
/// offsets for the overrun check. Requires `q[..nbc * 64]` to be zeroed.
#[cfg(test)]
pub(crate) fn unpack(
    t: Wasm128Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
) -> (u64, u64) {
    unpack_range(t, mag, sgn, nbc, counts, wid, q, 0, 0)
}
