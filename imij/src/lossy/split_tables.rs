//! Shared lookup tables and width-1 fast path for split-Huffman unpacking.

use super::coef::{PK_GROUPS, ZIGZAG};
use super::rawbits;

/// `DEP4[nzm << 4 | s]`: sign bits `s` deposited on the set bits of the
/// 4-bit nonzero mask `nzm` (bit i of `s` -> i-th set bit).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) static DEP4: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let (m, sb) = (i >> 4, i & 15);
        let (mut out, mut k, mut j) = (0u8, 0, 0);
        while j < 4 {
            if m & (1 << j) != 0 {
                out |= (((sb >> k) & 1) << j) as u8;
                k += 1;
            }
            j += 1;
        }
        t[i] = out;
        i += 1;
    }
    t
};

/// All-ones lanes for the set bits of a 4-bit mask.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) static NEGM: [[i32; 4]; 16] = {
    let mut t = [[0i32; 4]; 16];
    let mut m = 0;
    while m < 16 {
        let mut j = 0;
        while j < 4 {
            t[m][j] = if m & (1 << j) != 0 { -1 } else { 0 };
            j += 1;
        }
        m += 1;
    }
    t
};

/// Signed coefficients in `{-1, 0, +1}` for a width-1 group:
/// `VAL1[(nzm << 4) | s]` maps a 4-bit nonzero mask `nzm` and sign window `s`
/// directly to the four signed values.
pub(super) static VAL1: [[i8; 4]; 256] = {
    let mut t = [[0i8; 4]; 256];
    let mut i = 0;
    while i < 256 {
        let (m, sb) = (i >> 4, i & 15);
        let (mut k, mut j) = (0, 0);
        while j < 4 {
            if m & (1 << j) != 0 {
                t[i][j] = if (sb >> k) & 1 != 0 { -1 } else { 1 };
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    t
};

/// Raster positions of group `gi`'s coefficients (zigzag `1 + 4 * gi + j`).
pub(super) static ZZG: [[u8; 4]; PK_GROUPS] = {
    let mut t = [[0u8; 4]; PK_GROUPS];
    let mut g = 0;
    while g < PK_GROUPS {
        let mut j = 0;
        while j < 4 {
            let z = 1 + 4 * g + j;
            t[g][j] = if z < 64 { ZIGZAG[z] } else { 0 };
            j += 1;
        }
        g += 1;
    }
    t
};

/// Unpacks a width-1 group directly through [`VAL1`], assuming `qb` starts
/// zeroed. Group 15 has three coefficients; groups 0..15 have four.
#[inline(always)]
pub(super) fn split_width1(
    mag: &[u8],
    sgn: &[u8],
    gi: usize,
    qb: &mut [i32; 64],
    om: u64,
    os: u64,
) -> (u64, u64) {
    let win = (rawbits::window(mag, (om >> 3) as usize) >> (om & 7)) as usize;
    if gi < PK_GROUPS - 1 {
        let nzm = win & 15;
        let om = om + 4;
        if nzm == 0 {
            return (om, os);
        }
        let nz = nzm.count_ones();
        let s = (rawbits::window(sgn, (os >> 3) as usize) >> (os & 7)) as usize & 15;
        let v = VAL1[(nzm << 4) | s];
        let zz = ZZG[gi];
        qb[zz[0] as usize & 63] = v[0] as i32;
        qb[zz[1] as usize & 63] = v[1] as i32;
        qb[zz[2] as usize & 63] = v[2] as i32;
        qb[zz[3] as usize & 63] = v[3] as i32;
        (om, os + nz as u64)
    } else {
        let nzm = win & 7;
        let om = om + 3;
        if nzm == 0 {
            return (om, os);
        }
        let nz = nzm.count_ones();
        let s = (rawbits::window(sgn, (os >> 3) as usize) >> (os & 7)) as usize & 15;
        let v = VAL1[(nzm << 4) | s];
        let zz = ZZG[gi];
        qb[zz[0] as usize & 63] = v[0] as i32;
        qb[zz[1] as usize & 63] = v[1] as i32;
        qb[zz[2] as usize & 63] = v[2] as i32;
        (om, os + nz as u64)
    }
}
