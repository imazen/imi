//! AVX2 unpack of the split-Huffman mode's plain bit streams, one group
//! per step in one xmm: the group's field (<= 32 bits) broadcast and
//! shifted by `[0, w, 2w, 3w]` gives its four magnitudes, a movemask its
//! nonzeros, a 4-bit table deposits its sign bits, and a masked negate
//! applies them.
//! Bit-identical to the scalar `split_group`, which handles wider groups.

use super::coef::PK_GROUPS;
use super::rawbits;
use super::split_tables::{DEP4, NEGM, ZZG, split_width1};
use archmage::prelude::*;

/// Unpacks a range of block-channels starting at `(om, os)`; returns updated
/// `(magnitude, sign)` bit offsets for the overrun check. Requires `q[..nbc * 64]` to be zeroed.
#[arcane(import_intrinsics)]
pub(crate) fn unpack_range(
    _t: X64V3Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64) {
    let jmul = _mm_set_epi32(3, 2, 1, 0);
    let zero = _mm_setzero_si128();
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
            let v = _mm_set1_epi32(win as i32);
            let sh = _mm_mullo_epi32(_mm_set1_epi32(w as i32), jmul);
            let mask = _mm_set1_epi32(((1u64 << w) - 1) as i32);
            let mut m = _mm_and_si128(_mm_srlv_epi32(v, sh), mask);
            if len == 3 {
                m = _mm_blend_epi32::<0b1000>(m, zero);
            }
            let nzm = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(m, zero))) as usize;
            let nz = nzm.count_ones();
            let s = (rawbits::window(sgn, (os >> 3) as usize) >> (os & 7)) as usize & 15;
            os += nz as u64;
            let nm = _mm_loadu_si128(&NEGM[DEP4[(nzm << 4) | s] as usize]);
            let r = _mm_sub_epi32(_mm_xor_si128(m, nm), nm);
            let mut a = [0i32; 4];
            _mm_storeu_si128(&mut a, r);
            let zz = &ZZG[gi];
            for j in 0..len as usize {
                qb[zz[j] as usize & 63] = a[j];
            }
        }
    }
    (om, os)
}

/// Unpacks every block-channel; returns the final (magnitude, sign) bit
/// offsets for the overrun check. Requires `q[..nbc * 64]` to be zeroed.
#[cfg(test)]
pub(crate) fn unpack(
    t: X64V3Token,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
) -> (u64, u64) {
    unpack_range(t, mag, sgn, nbc, counts, wid, q, 0, 0)
}
