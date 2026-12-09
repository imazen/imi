//! ARM64 NEON whole-block (`vqtbl4q_u8`) + sparse-block unpack of the
//! split-Huffman mode's plain bit streams.
//!
//! - Sparse blocks (`n <= 3`): hoisted 64-bit scalar loop with single `u128`
//!   sign load and branchless `DEP4`.
//! - Medium blocks (`4 <= n <= 8`): half-block NEON (8 groups, 4 `vqtbl4q_u8`
//!   window gathers, pure-NEON sign deposit via `vqtbl1q_u8`, 7 raster rows).
//! - Dense blocks (`9 <= n <= 16`): full-block NEON (16 groups, 64B single-table
//!   or 128B dual-table `vqtbl4q_u8`, pure-NEON sign deposit, 16 vector stores).
//!
//! Bit-identical to scalar `split_unpack`.

use super::coef::{PK_GROUPS, ZIGZAG};
use super::rawbits;
use super::split_tables::{DEP4, VAL1, ZZG};
use archmage::prelude::*;

const LANE_U8: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const MASK_LANE15: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF];
const RAMP_PAIR: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];
const POW2_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];

const PAIR_SPREAD: [[u8; 16]; 8] = {
    let mut t = [[0u8; 16]; 8];
    let mut k = 0;
    while k < 8 {
        let mut j = 0;
        while j < 8 {
            t[k][j] = (2 * k) as u8;
            t[k][8 + j] = (2 * k + 1) as u8;
            j += 1;
        }
        k += 1;
    }
    t
};

struct RasterPerm {
    lo: [[u8; 16]; 8],
    hi: [[u8; 16]; 8],
    uses_lo: [bool; 8],
    uses_hi: [bool; 8],
}

const RASTER: RasterPerm = {
    let mut lo = [[0xFFu8; 16]; 8];
    let mut hi = [[0xFFu8; 16]; 8];
    let mut uses_lo = [false; 8];
    let mut uses_hi = [false; 8];
    let mut z = 1usize;
    while z < 64 {
        let r = ZIGZAG[z] as usize;
        let row = r / 8;
        let col = r % 8;
        let b = ((z - 1) * 2) as u8;
        lo[row][col * 2] = b;
        lo[row][col * 2 + 1] = b + 1;
        hi[row][col * 2] = b.wrapping_sub(64);
        hi[row][col * 2 + 1] = (b + 1).wrapping_sub(64);
        if b < 64 {
            uses_lo[row] = true;
        } else {
            uses_hi[row] = true;
        }
        z += 1;
    }
    RasterPerm {
        lo,
        hi,
        uses_lo,
        uses_hi,
    }
};

/// Fast hoisted-64bit unpack for sparse block-channels (`1 <= n <= 3`) when
/// `mag` and `sgn` have full headroom.
#[inline(always)]
fn unpack_bc_sparse(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    ws: &[u8; PK_GROUPS],
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
) -> (u64, u64) {
    let sb = (os >> 3) as usize;
    let mut sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let s0 = os;
    let mut nz_total = 0u64;

    for gi in 0..n {
        let w = ws[gi] as u32;
        if w == 0 {
            continue;
        }
        let field = 4 * w;
        if field > 57 {
            let (m2, s2) = super::split_group(mag, sgn, gi, w, qb, om, s0 + nz_total);
            om = m2;
            os = s2;
            let sb2 = (os >> 3) as usize;
            if let Some(b) = sgn.get(sb2..sb2 + 16) {
                sbits = (u128::from_le_bytes(b.try_into().unwrap()) >> (os & 7)) as u64;
                nz_total = os - s0;
            } else {
                return super::decode::recon::split_unpack_bc_from(
                    mag,
                    sgn,
                    gi + 1,
                    n,
                    ws,
                    qb,
                    om,
                    os,
                );
            }
            continue;
        }

        let mb = (om >> 3) as usize;
        let win = u64::from_le_bytes(mag[mb..mb + 8].try_into().unwrap()) >> (om & 7);
        om += field as u64;

        let zz = ZZG[gi];
        if w == 1 {
            let nzm = (win as usize) & 15;
            if nzm != 0 {
                let nz = nzm.count_ones() as u64;
                let s = (sbits as usize) & 15;
                sbits >>= nz;
                nz_total += nz;
                let v = VAL1[(nzm << 4) | s];
                qb[zz[0] as usize & 63] = v[0] as i32;
                qb[zz[1] as usize & 63] = v[1] as i32;
                qb[zz[2] as usize & 63] = v[2] as i32;
                qb[zz[3] as usize & 63] = v[3] as i32;
            }
            continue;
        }

        let mask = (1u64 << w) - 1;
        let m0 = (win & mask) as u32;
        let m1 = ((win >> w) & mask) as u32;
        let m2 = ((win >> (2 * w)) & mask) as u32;
        let m3 = ((win >> (3 * w)) & mask) as u32;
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
        qb[zz[3] as usize & 63] = if (dep & 8) != 0 {
            -(m3 as i32)
        } else {
            m3 as i32
        };
    }
    (om, s0 + nz_total)
}

#[rite(import_intrinsics)]
fn load_tbl64(_t: NeonToken, src: &[u8]) -> uint8x16x4_t {
    let b: &[u8; 64] = src[..64].try_into().unwrap();
    uint8x16x4_t(
        vld1q_u8(b[0..16].try_into().unwrap()),
        vld1q_u8(b[16..32].try_into().unwrap()),
        vld1q_u8(b[32..48].try_into().unwrap()),
        vld1q_u8(b[48..64].try_into().unwrap()),
    )
}

#[rite(import_intrinsics)]
fn extract_pair(
    _t: NeonToken,
    win: uint64x2_t,
    w_u64: uint64x2_t,
    one64: uint64x2_t,
    mask_last: bool,
) -> uint16x8_t {
    let ws = vreinterpretq_s64_u64(w_u64);
    let mask = vsubq_u64(vshlq_u64(one64, ws), one64);
    let neg_w = vnegq_s64(ws);
    let c0 = vandq_u64(win, mask);
    let w1 = vshlq_u64(win, neg_w);
    let c1 = vandq_u64(w1, mask);
    let w2 = vshlq_u64(w1, neg_w);
    let c2 = vandq_u64(w2, mask);
    let mut c3 = vandq_u64(vshlq_u64(w2, neg_w), mask);
    if mask_last {
        c3 = vsetq_lane_u64::<1>(0, c3);
    }
    let p01 = vorrq_u64(c0, vshlq_n_u64::<16>(c1));
    let p23 = vorrq_u64(c2, vshlq_n_u64::<16>(c3));
    vreinterpretq_u16_u64(vorrq_u64(p01, vshlq_n_u64::<32>(p23)))
}

#[rite(import_intrinsics)]
fn apply_signs_16(
    _t: NeonToken,
    m_lo: uint16x8_t,
    m_hi: uint16x8_t,
    bit_idx: uint8x16_t,
    s_vec: uint8x16_t,
    pow2_lut: uint8x16_t,
    seven8: uint8x16_t,
) -> (int16x8_t, int16x8_t) {
    let b_val = vqtbl1q_u8(s_vec, vshrq_n_u8::<3>(bit_idx));
    let b_msk = vqtbl1q_u8(pow2_lut, vandq_u8(bit_idx, seven8));
    let neg8 = vreinterpretq_s8_u8(vtstq_u8(b_val, b_msk));
    let neg_lo = vmovl_s8(vget_low_s8(neg8));
    let neg_hi = vmovl_high_s8(neg8);
    let s_lo = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(m_lo), neg_lo), neg_lo);
    let s_hi = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(m_hi), neg_hi), neg_hi);
    (s_lo, s_hi)
}

#[rite(import_intrinsics)]
fn prefix16_u8(_t: NeonToken, nz01: uint8x16_t, zero8: uint8x16_t) -> (uint8x16_t, u8) {
    let mut inc = nz01;
    inc = vaddq_u8(inc, vextq_u8::<15>(zero8, inc));
    inc = vaddq_u8(inc, vextq_u8::<14>(zero8, inc));
    inc = vaddq_u8(inc, vextq_u8::<12>(zero8, inc));
    inc = vaddq_u8(inc, vextq_u8::<8>(zero8, inc));
    (vsubq_u8(inc, nz01), vgetq_lane_u8::<15>(inc))
}

#[rite(import_intrinsics)]
fn store_row_s16(_t: NeonToken, row_bytes: uint8x16_t, qb: &mut [i32; 64], row: usize) {
    let r_s16 = vreinterpretq_s16_u8(row_bytes);
    let lo32 = vmovl_s16(vget_low_s16(r_s16));
    let hi32 = vmovl_high_s16(r_s16);
    vst1q_s32((&mut qb[row * 8..row * 8 + 4]).try_into().unwrap(), lo32);
    vst1q_s32(
        (&mut qb[row * 8 + 4..row * 8 + 8]).try_into().unwrap(),
        hi32,
    );
}

/// Whole-block (`n > 8`) and half-block (`4 <= n <= 8`) NEON unpack.
/// Requires `om < mag_safe && os < sgn_safe` (full 128B mag / 16B sgn headroom).
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn unpack_bc_neon(
    t: NeonToken,
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    wb: &[u8; PK_GROUPS],
    qb: &mut [i32; 64],
    om: u64,
    os: u64,
    lane_u8: uint8x16_t,
    mask15: uint8x16_t,
    ramp_pair: uint8x16_t,
    pow2_lut: uint8x16_t,
    pair_spread: &[uint8x16_t; 8],
    r_lo: &[uint8x16_t; 8],
    r_hi: &[uint8x16_t; 8],
) -> (u64, u64) {
    let valid = vcltq_u8(lane_u8, vdupq_n_u8(n as u8));
    let wv = vandq_u8(vld1q_u8(wb), valid);
    // Max width > 14 implies field > 56 (or |coef| > 16383 out of i16 range): defer to scalar.
    if vmaxvq_u8(wv) > 14 {
        return super::split_unpack_bc(mag, sgn, n, wb, qb, om, os);
    }
    let zero8 = vdupq_n_u8(0);
    let zero16 = vdupq_n_u16(0);
    let one64 = vdupq_n_u64(1);
    let seven8 = vdupq_n_u8(7);
    let seven16 = vdupq_n_u16(7);
    let bit0 = vdupq_n_u16((om & 7) as u16);

    let field_u8 = vsubq_u8(vshlq_n_u8::<2>(wv), vandq_u8(wv, mask15));

    if n <= 8 {
        // Half-block path: only groups 0..8 (coeffs 0..31 -> z_lo only, rows 0..7).
        let f_lo = vmovl_u8(vget_low_u8(field_u8));
        let mut p_lo = f_lo;
        p_lo = vaddq_u16(p_lo, vextq_u16::<7>(zero16, p_lo));
        p_lo = vaddq_u16(p_lo, vextq_u16::<6>(zero16, p_lo));
        p_lo = vaddq_u16(p_lo, vextq_u16::<4>(zero16, p_lo));
        let total = vgetq_lane_u16::<7>(p_lo) as u64;
        let span = (om & 7) + total;
        let base = (om >> 3) as usize;

        let rel_lo = vaddq_u16(vsubq_u16(p_lo, f_lo), bit0);
        let boff = vcombine_u8(vshrn_n_u16::<3>(rel_lo), vdup_n_u8(0));
        let bsh_lo = vandq_u16(rel_lo, seven16);

        let bsh_0123 = vmovl_u16(vget_low_u16(bsh_lo));
        let bsh_4567 = vmovl_high_u16(bsh_lo);
        let neg_bsh = [
            vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(bsh_0123)))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(bsh_0123))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(bsh_4567)))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(bsh_4567))),
        ];

        let tbl0 = load_tbl64(t, &mag[base..]);
        let wins: [uint64x2_t; 4] = if span <= 448 {
            core::array::from_fn(|k| {
                let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
                vshlq_u64(vreinterpretq_u64_u8(vqtbl4q_u8(tbl0, idx)), neg_bsh[k])
            })
        } else {
            let tbl1 = load_tbl64(t, &mag[base + 64..]);
            let c64 = vdupq_n_u8(64);
            core::array::from_fn(|k| {
                let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
                let raw = vorrq_u8(vqtbl4q_u8(tbl0, idx), vqtbl4q_u8(tbl1, vsubq_u8(idx, c64)));
                vshlq_u64(vreinterpretq_u64_u8(raw), neg_bsh[k])
            })
        };

        let w_lo16 = vmovl_u8(vget_low_u8(wv));
        let w_0123 = vmovl_u16(vget_low_u16(w_lo16));
        let w_4567 = vmovl_high_u16(w_lo16);
        let ws = [
            vmovl_u32(vget_low_u32(w_0123)),
            vmovl_high_u32(w_0123),
            vmovl_u32(vget_low_u32(w_4567)),
            vmovl_high_u32(w_4567),
        ];
        let m0 = extract_pair(t, wins[0], ws[0], one64, false);
        let m1 = extract_pair(t, wins[1], ws[1], one64, false);
        let m2 = extract_pair(t, wins[2], ws[2], one64, false);
        let m3 = extract_pair(t, wins[3], ws[3], one64, false);

        let nz01 = vshrq_n_u8::<7>(vuzp1q_u8(
            vreinterpretq_u8_u16(vtstq_u16(m0, m0)),
            vreinterpretq_u8_u16(vtstq_u16(m1, m1)),
        ));
        let nz23 = vshrq_n_u8::<7>(vuzp1q_u8(
            vreinterpretq_u8_u16(vtstq_u16(m2, m2)),
            vreinterpretq_u8_u16(vtstq_u16(m3, m3)),
        ));
        let (ex0, tot0) = prefix16_u8(t, nz01, zero8);
        let (ex1, tot1) = prefix16_u8(t, nz23, zero8);
        let nz_total = (tot0 + tot1) as u64;

        let sb = (os >> 3) as usize;
        let sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
        let s_vec = vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(sbits)), vdup_n_u8(0));

        let (s0, s1) = apply_signs_16(t, m0, m1, ex0, s_vec, pow2_lut, seven8);
        let (s2, s3) = apply_signs_16(
            t,
            m2,
            m3,
            vaddq_u8(ex1, vdupq_n_u8(tot0)),
            s_vec,
            pow2_lut,
            seven8,
        );

        let z_lo = uint8x16x4_t(
            vreinterpretq_u8_s16(s0),
            vreinterpretq_u8_s16(s1),
            vreinterpretq_u8_s16(s2),
            vreinterpretq_u8_s16(s3),
        );
        // Row 7 only contains zigzag >= 32 (all zero when n <= 8), so store rows 0..7 only.
        for row in 0..7 {
            store_row_s16(t, vqtbl4q_u8(z_lo, r_lo[row]), qb, row);
        }
        return (om + total, os + nz_total);
    }

    // Full-block path: 9 <= n <= 16 (all 16 groups, 63 AC coefficients).
    let f_lo = vmovl_u8(vget_low_u8(field_u8));
    let f_hi = vmovl_high_u8(field_u8);
    let mut p_lo = f_lo;
    p_lo = vaddq_u16(p_lo, vextq_u16::<7>(zero16, p_lo));
    p_lo = vaddq_u16(p_lo, vextq_u16::<6>(zero16, p_lo));
    p_lo = vaddq_u16(p_lo, vextq_u16::<4>(zero16, p_lo));
    let mut p_hi = f_hi;
    p_hi = vaddq_u16(p_hi, vextq_u16::<7>(zero16, p_hi));
    p_hi = vaddq_u16(p_hi, vextq_u16::<6>(zero16, p_hi));
    p_hi = vaddq_u16(p_hi, vextq_u16::<4>(zero16, p_hi));
    p_hi = vaddq_u16(p_hi, vdupq_laneq_u16::<7>(p_lo));

    let total = vgetq_lane_u16::<7>(p_hi) as u64;
    let span = (om & 7) + total;
    if span > 960 {
        return super::split_unpack_bc(mag, sgn, n, wb, qb, om, os);
    }
    let base = (om >> 3) as usize;

    let rel_lo = vaddq_u16(vsubq_u16(p_lo, f_lo), bit0);
    let rel_hi = vaddq_u16(vsubq_u16(p_hi, f_hi), bit0);
    let boff = vcombine_u8(vshrn_n_u16::<3>(rel_lo), vshrn_n_u16::<3>(rel_hi));
    let bsh_lo = vandq_u16(rel_lo, seven16);
    let bsh_hi = vandq_u16(rel_hi, seven16);

    let b0 = vmovl_u16(vget_low_u16(bsh_lo));
    let b1 = vmovl_high_u16(bsh_lo);
    let b2 = vmovl_u16(vget_low_u16(bsh_hi));
    let b3 = vmovl_high_u16(bsh_hi);
    let neg_bsh = [
        vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(b0)))),
        vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(b0))),
        vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(b1)))),
        vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(b1))),
        vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(b2)))),
        vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(b2))),
        vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(b3)))),
        vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(b3))),
    ];

    let tbl0 = load_tbl64(t, &mag[base..]);
    let wins: [uint64x2_t; 8] = if span <= 448 {
        core::array::from_fn(|k| {
            let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
            vshlq_u64(vreinterpretq_u64_u8(vqtbl4q_u8(tbl0, idx)), neg_bsh[k])
        })
    } else {
        let tbl1 = load_tbl64(t, &mag[base + 64..]);
        let c64 = vdupq_n_u8(64);
        core::array::from_fn(|k| {
            let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
            let raw = vorrq_u8(vqtbl4q_u8(tbl0, idx), vqtbl4q_u8(tbl1, vsubq_u8(idx, c64)));
            vshlq_u64(vreinterpretq_u64_u8(raw), neg_bsh[k])
        })
    };

    let w_lo16 = vmovl_u8(vget_low_u8(wv));
    let w_hi16 = vmovl_high_u8(wv);
    let w0 = vmovl_u16(vget_low_u16(w_lo16));
    let w1 = vmovl_high_u16(w_lo16);
    let w2 = vmovl_u16(vget_low_u16(w_hi16));
    let w3 = vmovl_high_u16(w_hi16);
    let ws = [
        vmovl_u32(vget_low_u32(w0)),
        vmovl_high_u32(w0),
        vmovl_u32(vget_low_u32(w1)),
        vmovl_high_u32(w1),
        vmovl_u32(vget_low_u32(w2)),
        vmovl_high_u32(w2),
        vmovl_u32(vget_low_u32(w3)),
        vmovl_high_u32(w3),
    ];

    let m0 = extract_pair(t, wins[0], ws[0], one64, false);
    let m1 = extract_pair(t, wins[1], ws[1], one64, false);
    let m2 = extract_pair(t, wins[2], ws[2], one64, false);
    let m3 = extract_pair(t, wins[3], ws[3], one64, false);
    let m4 = extract_pair(t, wins[4], ws[4], one64, false);
    let m5 = extract_pair(t, wins[5], ws[5], one64, false);
    let m6 = extract_pair(t, wins[6], ws[6], one64, false);
    let m7 = extract_pair(t, wins[7], ws[7], one64, true);

    let nz01 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m0, m0)),
        vreinterpretq_u8_u16(vtstq_u16(m1, m1)),
    ));
    let nz23 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m2, m2)),
        vreinterpretq_u8_u16(vtstq_u16(m3, m3)),
    ));
    let nz45 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m4, m4)),
        vreinterpretq_u8_u16(vtstq_u16(m5, m5)),
    ));
    let nz67 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m6, m6)),
        vreinterpretq_u8_u16(vtstq_u16(m7, m7)),
    ));

    let (ex0, tot0) = prefix16_u8(t, nz01, zero8);
    let (ex1, tot1) = prefix16_u8(t, nz23, zero8);
    let (ex2, tot2) = prefix16_u8(t, nz45, zero8);
    let (ex3, tot3) = prefix16_u8(t, nz67, zero8);
    let o1 = tot0;
    let o2 = o1 + tot1;
    let o3 = o2 + tot2;
    let nz_total = (o3 + tot3) as u64;

    let sb = (os >> 3) as usize;
    let sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let s_vec = vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(sbits)), vdup_n_u8(0));

    let (s0, s1) = apply_signs_16(t, m0, m1, ex0, s_vec, pow2_lut, seven8);
    let (s2, s3) = apply_signs_16(
        t,
        m2,
        m3,
        vaddq_u8(ex1, vdupq_n_u8(o1)),
        s_vec,
        pow2_lut,
        seven8,
    );
    let (s4, s5) = apply_signs_16(
        t,
        m4,
        m5,
        vaddq_u8(ex2, vdupq_n_u8(o2)),
        s_vec,
        pow2_lut,
        seven8,
    );
    let (s6, s7) = apply_signs_16(
        t,
        m6,
        m7,
        vaddq_u8(ex3, vdupq_n_u8(o3)),
        s_vec,
        pow2_lut,
        seven8,
    );

    let z_lo = uint8x16x4_t(
        vreinterpretq_u8_s16(s0),
        vreinterpretq_u8_s16(s1),
        vreinterpretq_u8_s16(s2),
        vreinterpretq_u8_s16(s3),
    );
    let z_hi = uint8x16x4_t(
        vreinterpretq_u8_s16(s4),
        vreinterpretq_u8_s16(s5),
        vreinterpretq_u8_s16(s6),
        vreinterpretq_u8_s16(s7),
    );

    // Row 0 only uses z_lo; Row 7 only uses z_hi; Rows 1..6 combine z_lo | z_hi.
    for row in 0..8 {
        let bytes = match (RASTER.uses_lo[row], RASTER.uses_hi[row]) {
            (true, false) => vqtbl4q_u8(z_lo, r_lo[row]),
            (false, true) => vqtbl4q_u8(z_hi, r_hi[row]),
            _ => vorrq_u8(vqtbl4q_u8(z_lo, r_lo[row]), vqtbl4q_u8(z_hi, r_hi[row])),
        };
        store_row_s16(t, bytes, qb, row);
    }

    (om + total, os + nz_total)
}

/// Unpacks a range of block-channels starting at `(om, os)`; returns updated
/// `(magnitude, sign)` bit offsets for the overrun check.
#[arcane(import_intrinsics)]
pub(crate) fn unpack_range(
    t: NeonToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64) {
    let (mut om, mut os) = (om, os);
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;

    let lane_u8 = vld1q_u8(&LANE_U8);
    let mask15 = vld1q_u8(&MASK_LANE15);
    let ramp_pair = vld1q_u8(&RAMP_PAIR);
    let pow2_lut = vld1q_u8(&POW2_LUT);
    let pair_spread = PAIR_SPREAD.map(|a| vld1q_u8(&a));
    let r_lo = RASTER.lo.map(|a| vld1q_u8(&a));
    let r_hi = RASTER.hi.map(|a| vld1q_u8(&a));

    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let ws: &[u8; PK_GROUPS] = wid[bc * PK_GROUPS..][..PK_GROUPS].try_into().unwrap();
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        if om < mag_safe && os < sgn_safe {
            if n <= 3 {
                (om, os) = unpack_bc_sparse(mag, sgn, n, ws, qb, om, os);
            } else {
                (om, os) = unpack_bc_neon(
                    t,
                    mag,
                    sgn,
                    n,
                    ws,
                    qb,
                    om,
                    os,
                    lane_u8,
                    mask15,
                    ramp_pair,
                    pow2_lut,
                    &pair_spread,
                    &r_lo,
                    &r_hi,
                );
            }
        } else {
            let mut cur_os = os;
            let sb = (cur_os >> 3) as usize;
            let sh = (cur_os & 7) as u32;
            let mut sbits = {
                let lo = rawbits::window(sgn, sb) >> sh;
                let hi = if sh == 0 {
                    0
                } else {
                    rawbits::window(sgn, sb + 8) << (64 - sh)
                };
                lo | hi
            };
            let mut nz_tot = 0u64;
            for gi in 0..n {
                let w = ws[gi] as u32;
                if w == 0 {
                    continue;
                }
                let len = if gi == PK_GROUPS - 1 { 3u32 } else { 4u32 };
                let field = len * w;
                if field > 57 {
                    let (m2, s2) = super::split_group(mag, sgn, gi, w, qb, om, cur_os + nz_tot);
                    om = m2;
                    cur_os = s2;
                    nz_tot = 0;
                    let sb2 = (cur_os >> 3) as usize;
                    let sh2 = (cur_os & 7) as u32;
                    let lo = rawbits::window(sgn, sb2) >> sh2;
                    let hi = if sh2 == 0 {
                        0
                    } else {
                        rawbits::window(sgn, sb2 + 8) << (64 - sh2)
                    };
                    sbits = lo | hi;
                    continue;
                }
                let win = rawbits::window(mag, (om >> 3) as usize) >> (om & 7);
                om += field as u64;
                let zz = ZZG[gi];
                let mask = (1u64 << w) - 1;
                let m0 = (win & mask) as u32;
                let m1 = ((win >> w) & mask) as u32;
                let m2 = ((win >> (2 * w)) & mask) as u32;
                let m3 = if gi == PK_GROUPS - 1 {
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
                nz_tot += nz;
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
                if gi < PK_GROUPS - 1 {
                    qb[zz[3] as usize & 63] = if (dep & 8) != 0 {
                        -(m3 as i32)
                    } else {
                        m3 as i32
                    };
                }
            }
            os = cur_os + nz_tot;
        }
    }
    (om, os)
}

/// Unpacks every block-channel; returns the final (magnitude, sign) bit
/// offsets for the overrun check. Requires `q[..nbc * 64]` to be zeroed.
#[cfg(test)]
pub(crate) fn unpack(
    t: NeonToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
) -> (u64, u64) {
    unpack_range(t, mag, sgn, nbc, counts, wid, q, 0, 0)
}
