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

/// Fast hoisted-window unpack for one block-channel when `mag` has at least
/// 128 bytes of headroom from `om >> 3` (`om < mag.len().saturating_sub(128) * 8`)
/// and `sgn` has at least 16 bytes of headroom from `os >> 3`
/// (`os < sgn.len().saturating_sub(16) * 8`).
///
/// With `HAS_LAST = false`, callers guarantee `n < PK_GROUPS` (eliminating the
/// group-15 3-coefficient check in the hot sparse path).
/// Requires `qb` to start zeroed. Bit-identical to `split_unpack_bc`.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(super) fn unpack_bc_fast<const HAS_LAST: bool>(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    ws: &[u8; PK_GROUPS],
    qb: &mut [i32; 64],
    mut om: u64,
    os: u64,
) -> (u64, u64) {
    let sb = (os >> 3) as usize;
    let mut sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let mut nz_total = 0u64;

    for gi in 0..n {
        let w = ws[gi] as u32;
        if w == 0 {
            continue;
        }
        let last = HAS_LAST && gi == PK_GROUPS - 1;
        let len = if last { 3u32 } else { 4u32 };
        let field = len * w;
        if field > 57 {
            return super::decode::recon::split_unpack_bc_from(
                mag,
                sgn,
                gi,
                n,
                ws,
                qb,
                om,
                os + nz_total,
            );
        }

        let mb = (om >> 3) as usize;
        let win = u64::from_le_bytes(mag[mb..mb + 8].try_into().unwrap()) >> (om & 7);
        om += field as u64;

        let zz = ZZG[gi];
        if w == 1 {
            let nzm = (win as usize) & if last { 7 } else { 15 };
            if nzm != 0 {
                let nz = nzm.count_ones() as u64;
                let s = (sbits as usize) & 15;
                sbits >>= nz;
                nz_total += nz;
                let v = VAL1[(nzm << 4) | s];
                qb[zz[0] as usize & 63] = v[0] as i32;
                qb[zz[1] as usize & 63] = v[1] as i32;
                qb[zz[2] as usize & 63] = v[2] as i32;
                if !last {
                    qb[zz[3] as usize & 63] = v[3] as i32;
                }
            }
            continue;
        }

        let mask = (1u64 << w) - 1;
        let m0 = (win & mask) as u32;
        let m1 = ((win >> w) & mask) as u32;
        let m2 = ((win >> (2 * w)) & mask) as u32;
        let m3 = if last {
            0
        } else {
            ((win >> (3 * w)) & mask) as u32
        };
        let nzm = (usize::from(m0 != 0))
            | (usize::from(m1 != 0) << 1)
            | (usize::from(m2 != 0) << 2)
            | (usize::from(m3 != 0) << 3);
        let nz = nzm.count_ones() as u64;
        let dep = DEP4[(nzm << 4) | ((sbits as usize) & 15)];
        sbits >>= nz;
        nz_total += nz;

        qb[zz[0] as usize & 63] = if (dep & 1) != 0 {
            -(m0 as i32)
        } else {
            m0 as i32
        };
        qb[zz[1] as usize & 63] = if (dep & 2) != 0 {
            -(m1 as i32)
        } else {
            m1 as i32
        };
        qb[zz[2] as usize & 63] = if (dep & 4) != 0 {
            -(m2 as i32)
        } else {
            m2 as i32
        };
        if !last {
            qb[zz[3] as usize & 63] = if (dep & 8) != 0 {
                -(m3 as i32)
            } else {
                m3 as i32
            };
        }
    }
    (om, os + nz_total)
}

/// Tail unpack for one block-channel near the end of `mag` or `sgn` (uses
/// safe zero-padded `rawbits::window` loads with a hoisted sign window).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cold]
#[inline(never)]
pub(super) fn unpack_bc_tail(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    ws: &[u8; PK_GROUPS],
    qb: &mut [i32; 64],
    mut om: u64,
    os: u64,
) -> (u64, u64) {
    let sb = (os >> 3) as usize;
    let sh = (os & 7) as u32;
    let mut sbits = {
        let lo = rawbits::window(sgn, sb) >> sh;
        let hi = if sh == 0 {
            0
        } else {
            rawbits::window(sgn, sb + 8) << (64 - sh)
        };
        lo | hi
    };
    let mut nz_total = 0u64;
    for gi in 0..n {
        let w = ws[gi] as u32;
        if w == 0 {
            continue;
        }
        let last = gi == PK_GROUPS - 1;
        let len = if last { 3u32 } else { 4u32 };
        let field = len * w;
        if field > 57 {
            return super::decode::recon::split_unpack_bc_from(
                mag,
                sgn,
                gi,
                n,
                ws,
                qb,
                om,
                os + nz_total,
            );
        }
        let win = rawbits::window(mag, (om >> 3) as usize) >> (om & 7);
        om += field as u64;
        let zz = ZZG[gi];
        if w == 1 {
            let nzm = (win as usize) & if last { 7 } else { 15 };
            if nzm != 0 {
                let nz = nzm.count_ones() as u64;
                let s = (sbits as usize) & 15;
                sbits >>= nz;
                nz_total += nz;
                let v = VAL1[(nzm << 4) | s];
                qb[zz[0] as usize & 63] = v[0] as i32;
                qb[zz[1] as usize & 63] = v[1] as i32;
                qb[zz[2] as usize & 63] = v[2] as i32;
                if !last {
                    qb[zz[3] as usize & 63] = v[3] as i32;
                }
            }
            continue;
        }
        let mask = (1u64 << w) - 1;
        let m0 = (win & mask) as u32;
        let m1 = ((win >> w) & mask) as u32;
        let m2 = ((win >> (2 * w)) & mask) as u32;
        let m3 = if last {
            0
        } else {
            ((win >> (3 * w)) & mask) as u32
        };
        let nzm = (usize::from(m0 != 0))
            | (usize::from(m1 != 0) << 1)
            | (usize::from(m2 != 0) << 2)
            | (usize::from(m3 != 0) << 3);
        let nz = nzm.count_ones() as u64;
        let dep = DEP4[(nzm << 4) | ((sbits as usize) & 15)];
        sbits >>= nz;
        nz_total += nz;
        qb[zz[0] as usize & 63] = if (dep & 1) != 0 {
            -(m0 as i32)
        } else {
            m0 as i32
        };
        qb[zz[1] as usize & 63] = if (dep & 2) != 0 {
            -(m1 as i32)
        } else {
            m1 as i32
        };
        qb[zz[2] as usize & 63] = if (dep & 4) != 0 {
            -(m2 as i32)
        } else {
            m2 as i32
        };
        if !last {
            qb[zz[3] as usize & 63] = if (dep & 8) != 0 {
                -(m3 as i32)
            } else {
                m3 as i32
            };
        }
    }
    (om, os + nz_total)
}
