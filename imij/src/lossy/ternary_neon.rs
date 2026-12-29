//! ARM64 NEON whole-block (`vqtbl4q_u8`) + half-block + sparse-block unpack of
//! [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf) (`QSH-144`).
//!
//! Because every symbol `0..144` has a statically known bit length in `mag`,
//! 100% of blocks (`4 <= n <= 16`, `w <= 14`) stay in full NEON SIMD (quinary +
//! dense + sparse-1 + sparse-2) with zero scalar fallback.
//! Bit-identical to scalar [`super::ternary::unpack_bc`].

use super::coef::{PK_GROUPS, ZIGZAG};
use super::ternary::{
    LUT_QPACK, NZ2_J0, NZ2_J1, SYM_ALPHA, sanitize_sym, unpack_bc, unpack_bc_fast,
};
use archmage::prelude::*;

const LANE_U8: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const MASK_LANE15: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF];
const NOT_MASK_LANE15: [u8; 16] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0,
];
const LEN_U8: [u8; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3];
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
fn extract_pair_dense(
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

/// Extract one pair of groups `(2*k, 2*k+1)` when either group is sparse-1 or sparse-2.
#[rite(import_intrinsics)]
#[inline(always)]
fn extract_pair_mixed(
    t: NeonToken,
    win: uint64x2_t,
    w_dense_u64: uint64x2_t,
    one64: uint64x2_t,
    s0: u8,
    s1: u8,
    qm: uint16x8_t,
    mask_last: bool,
) -> uint16x8_t {
    let mut out = vorrq_u16(
        extract_pair_dense(t, win, w_dense_u64, one64, mask_last),
        qm,
    );
    if s0 >= 102 || s1 >= 102 {
        let mut lanes = [0u16; 8];
        vst1q_u16(&mut lanes, out);
        if s0 >= 102 {
            let w0 = vgetq_lane_u64::<0>(win);
            if s0 < 123 {
                let w = (s0 - 100) as u32;
                let j = (w0 & 3) as usize;
                let v = (((w0 >> 2) & ((1u64 << w) - 1)) as u16) + 1;
                lanes[j] = v;
            } else {
                let w = (s0 - 121) as u32;
                let nz4 = (w0 as usize) & 15;
                let j0 = NZ2_J0[nz4] as usize;
                let j1 = NZ2_J1[nz4] as usize;
                if j0 < 4 {
                    let mask = (1u64 << w) - 1;
                    let cur = w0 >> 4;
                    lanes[j0] = ((cur & mask) as u16) + 1;
                    lanes[j1] = (((cur >> w) & mask) as u16) + 1;
                }
            }
        }
        if s1 >= 102 {
            let w1 = vgetq_lane_u64::<1>(win);
            let len = if mask_last { 3usize } else { 4usize };
            if s1 < 123 {
                let w = (s1 - 100) as u32;
                let j = (w1 & 3) as usize;
                if j < len {
                    let v = (((w1 >> 2) & ((1u64 << w) - 1)) as u16) + 1;
                    lanes[4 + j] = v;
                }
            } else {
                let w = (s1 - 121) as u32;
                let nz4 = (w1 as usize) & if mask_last { 7 } else { 15 };
                let j0 = NZ2_J0[nz4] as usize;
                let j1 = NZ2_J1[nz4] as usize;
                if j0 < len && j1 < len {
                    let mask = (1u64 << w) - 1;
                    let cur = w1 >> len;
                    lanes[4 + j0] = ((cur & mask) as u16) + 1;
                    lanes[4 + j1] = (((cur >> w) & mask) as u16) + 1;
                }
            }
        }
        out = vld1q_u16(&lanes);
    }
    out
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

#[rite(import_intrinsics)]
#[inline(always)]
fn unpack_qpack_lo(_t: NeonToken, qp: uint8x16_t) -> [uint16x8_t; 4] {
    let three = vdupq_n_u8(3);
    let d0 = vandq_u8(qp, three);
    let d1 = vandq_u8(vshrq_n_u8::<2>(qp), three);
    let d2 = vandq_u8(vshrq_n_u8::<4>(qp), three);
    let d3 = vshrq_n_u8::<6>(qp);
    let d01_lo = vreinterpretq_u16_u8(vzip1q_u8(d0, d1));
    let d23_lo = vreinterpretq_u16_u8(vzip1q_u8(d2, d3));
    let g0123 = vreinterpretq_u8_u16(vzip1q_u16(d01_lo, d23_lo));
    let g4567 = vreinterpretq_u8_u16(vzip2q_u16(d01_lo, d23_lo));
    [
        vmovl_u8(vget_low_u8(g0123)),
        vmovl_high_u8(g0123),
        vmovl_u8(vget_low_u8(g4567)),
        vmovl_high_u8(g4567),
    ]
}

#[rite(import_intrinsics)]
#[inline(always)]
fn unpack_qpack_full(_t: NeonToken, qp: uint8x16_t, not_mask15: uint8x16_t) -> [uint16x8_t; 8] {
    let three = vdupq_n_u8(3);
    let d0 = vandq_u8(qp, three);
    let d1 = vandq_u8(vshrq_n_u8::<2>(qp), three);
    let d2 = vandq_u8(vshrq_n_u8::<4>(qp), three);
    let d3 = vandq_u8(vshrq_n_u8::<6>(qp), not_mask15);
    let d01_lo = vreinterpretq_u16_u8(vzip1q_u8(d0, d1));
    let d23_lo = vreinterpretq_u16_u8(vzip1q_u8(d2, d3));
    let d01_hi = vreinterpretq_u16_u8(vzip2q_u8(d0, d1));
    let d23_hi = vreinterpretq_u16_u8(vzip2q_u8(d2, d3));
    let g0123 = vreinterpretq_u8_u16(vzip1q_u16(d01_lo, d23_lo));
    let g4567 = vreinterpretq_u8_u16(vzip2q_u16(d01_lo, d23_lo));
    let g89ab = vreinterpretq_u8_u16(vzip1q_u16(d01_hi, d23_hi));
    let gcdef = vreinterpretq_u8_u16(vzip2q_u16(d01_hi, d23_hi));
    [
        vmovl_u8(vget_low_u8(g0123)),
        vmovl_high_u8(g0123),
        vmovl_u8(vget_low_u8(g4567)),
        vmovl_high_u8(g4567),
        vmovl_u8(vget_low_u8(g89ab)),
        vmovl_high_u8(g89ab),
        vmovl_u8(vget_low_u8(gcdef)),
        vmovl_high_u8(gcdef),
    ]
}

#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn finish_half_neon(
    t: NeonToken,
    sgn: &[u8],
    os: u64,
    m: [uint16x8_t; 4],
    zero8: uint8x16_t,
    seven8: uint8x16_t,
    pow2_lut: uint8x16_t,
    r_lo: &[uint8x16_t; 8],
    qb: &mut [i32; 64],
) -> u64 {
    let nz01 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m[0], m[0])),
        vreinterpretq_u8_u16(vtstq_u16(m[1], m[1])),
    ));
    let nz23 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m[2], m[2])),
        vreinterpretq_u8_u16(vtstq_u16(m[3], m[3])),
    ));
    let (ex0, tot0) = prefix16_u8(t, nz01, zero8);
    let (ex1, tot1) = prefix16_u8(t, nz23, zero8);
    let nz_total = (tot0 + tot1) as u64;

    let sb = (os >> 3) as usize;
    let sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let s_vec = vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(sbits)), vdup_n_u8(0));

    let (s0, s1) = apply_signs_16(t, m[0], m[1], ex0, s_vec, pow2_lut, seven8);
    let (s2, s3) = apply_signs_16(
        t,
        m[2],
        m[3],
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
    for row in 0..7 {
        store_row_s16(t, vqtbl4q_u8(z_lo, r_lo[row]), qb, row);
    }
    os + nz_total
}

#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn finish_full_neon(
    t: NeonToken,
    sgn: &[u8],
    os: u64,
    m: [uint16x8_t; 8],
    zero8: uint8x16_t,
    seven8: uint8x16_t,
    pow2_lut: uint8x16_t,
    r_lo: &[uint8x16_t; 8],
    r_hi: &[uint8x16_t; 8],
    qb: &mut [i32; 64],
) -> u64 {
    let nz01 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m[0], m[0])),
        vreinterpretq_u8_u16(vtstq_u16(m[1], m[1])),
    ));
    let nz23 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m[2], m[2])),
        vreinterpretq_u8_u16(vtstq_u16(m[3], m[3])),
    ));
    let nz45 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m[4], m[4])),
        vreinterpretq_u8_u16(vtstq_u16(m[5], m[5])),
    ));
    let nz67 = vshrq_n_u8::<7>(vuzp1q_u8(
        vreinterpretq_u8_u16(vtstq_u16(m[6], m[6])),
        vreinterpretq_u8_u16(vtstq_u16(m[7], m[7])),
    ));
    let (ex0, tot0) = prefix16_u8(t, nz01, zero8);
    let (ex1, tot1) = prefix16_u8(t, nz23, zero8);
    let (ex2, tot2) = prefix16_u8(t, nz45, zero8);
    let (ex3, tot3) = prefix16_u8(t, nz67, zero8);
    let off1 = tot0;
    let off2 = off1 + tot1;
    let off3 = off2 + tot2;
    let nz_total = (off3 + tot3) as u64;

    let sb = (os >> 3) as usize;
    let sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let s_vec = vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(sbits)), vdup_n_u8(0));

    let (s0, s1) = apply_signs_16(t, m[0], m[1], ex0, s_vec, pow2_lut, seven8);
    let (s2, s3) = apply_signs_16(
        t,
        m[2],
        m[3],
        vaddq_u8(ex1, vdupq_n_u8(off1)),
        s_vec,
        pow2_lut,
        seven8,
    );
    let (s4, s5) = apply_signs_16(
        t,
        m[4],
        m[5],
        vaddq_u8(ex2, vdupq_n_u8(off2)),
        s_vec,
        pow2_lut,
        seven8,
    );
    let (s6, s7) = apply_signs_16(
        t,
        m[6],
        m[7],
        vaddq_u8(ex3, vdupq_n_u8(off3)),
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
    for row in 0..8 {
        let rb = match (RASTER.uses_lo[row], RASTER.uses_hi[row]) {
            (true, false) => vqtbl4q_u8(z_lo, r_lo[row]),
            (false, true) => vqtbl4q_u8(z_hi, r_hi[row]),
            _ => vorrq_u8(vqtbl4q_u8(z_lo, r_lo[row]), vqtbl4q_u8(z_hi, r_hi[row])),
        };
        store_row_s16(t, rb, qb, row);
    }
    os + nz_total
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat packed `syms`
/// into zeroed `q[..nbc * 64]`. Returns `(om, os, si_used)`.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    t: NeonToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    syms: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize) {
    let (mut om, mut os) = (om, os);
    let mut si = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;

    let lane_u8 = vld1q_u8(&LANE_U8);
    let mask15 = vld1q_u8(&MASK_LANE15);
    let not_mask15 = vld1q_u8(&NOT_MASK_LANE15);
    let len_u8 = vld1q_u8(&LEN_U8);
    let ramp_pair = vld1q_u8(&RAMP_PAIR);
    let pow2_lut = vld1q_u8(&POW2_LUT);
    let pair_spread = PAIR_SPREAD.map(|p| vld1q_u8(&p));
    let r_lo = RASTER.lo.map(|r| vld1q_u8(&r));
    let r_hi = RASTER.hi.map(|r| vld1q_u8(&r));
    let lq0 = load_tbl64(t, &LUT_QPACK[..64]);
    let lq1 = load_tbl64(t, &LUT_QPACK[64..128]);

    let zero8 = vdupq_n_u8(0);
    let two8 = vdupq_n_u8(2);
    let zero16 = vdupq_n_u16(0);
    let one64 = vdupq_n_u64(1);
    let seven8 = vdupq_n_u8(7);
    let seven16 = vdupq_n_u16(7);
    let c64 = vdupq_n_u8(64);
    let c79 = vdupq_n_u8(79);
    let c81 = vdupq_n_u8(81);
    let c100 = vdupq_n_u8(100);
    let c102 = vdupq_n_u8(102);
    let c121 = vdupq_n_u8(121);
    let c123 = vdupq_n_u8(123);
    let cmax = vdupq_n_u8((SYM_ALPHA - 1) as u8);

    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        if om >= mag_safe || os >= sgn_safe {
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
            si += n;
            continue;
        }
        if n <= 3 {
            (om, os) = unpack_bc_fast::<false>(mag, sgn, n, &syms[si..], qb, om, os);
            si += n;
            continue;
        }

        let mut sb_local: [u8; PK_GROUPS] = syms[si..si + PK_GROUPS].try_into().unwrap();
        if n == PK_GROUPS {
            let v = sb_local[PK_GROUPS - 1];
            if (27..81).contains(&(v as usize)) {
                sb_local[PK_GROUPS - 1] = sanitize_sym(v, PK_GROUPS - 1) as u8;
            }
        }
        let valid = vcltq_u8(lane_u8, vdupq_n_u8(n as u8));
        let sv = vandq_u8(vminq_u8(vld1q_u8(&sb_local), cmax), valid);
        let vmax = vmaxvq_u8(sv);

        let is_q = vcltq_u8(sv, c81);
        let sv_q = vandq_u8(sv, is_q);
        let qp = vandq_u8(
            vorrq_u8(vqtbl4q_u8(lq0, sv_q), vqtbl4q_u8(lq1, vsubq_u8(sv_q, c64))),
            vandq_u8(valid, is_q),
        );

        // Pure-quinary fast path: zero mag loads!
        if vmax < 81 {
            si += n;
            if n <= 8 {
                let qm = unpack_qpack_lo(t, qp);
                os = finish_half_neon(t, sgn, os, qm, zero8, seven8, pow2_lut, &r_lo, qb);
            } else {
                let qm = unpack_qpack_full(t, qp, not_mask15);
                os = finish_full_neon(t, sgn, os, qm, zero8, seven8, pow2_lut, &r_lo, &r_hi, qb);
            }
            continue;
        }

        // Compute per-group width w and bit field across dense, sparse-1, sparse-2.
        let ge81 = vcgeq_u8(sv, c81);
        let ge102 = vcgeq_u8(sv, c102);
        let ge123 = vcgeq_u8(sv, c123);
        let is_d = vbicq_u8(ge81, ge102);
        let is_s1 = vbicq_u8(ge102, ge123);
        let is_s2 = ge123;

        let w_d = vandq_u8(vsubq_u8(sv, c79), is_d);
        let w_s1 = vandq_u8(vsubq_u8(sv, c100), is_s1);
        let w_s2 = vandq_u8(vsubq_u8(sv, c121), is_s2);
        let w_all = vorrq_u8(w_d, vorrq_u8(w_s1, w_s2));
        // Any width > 14 implies |coef| > 16384 or dense field > 56: defer to scalar.
        if vmaxvq_u8(w_all) > 14 {
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
            si += n;
            continue;
        }

        let f_d = vsubq_u8(vshlq_n_u8::<2>(w_d), vandq_u8(w_d, mask15));
        let f_s1 = vandq_u8(vaddq_u8(w_s1, two8), is_s1);
        let f_s2 = vandq_u8(vaddq_u8(vshlq_n_u8::<1>(w_s2), len_u8), is_s2);
        let field_u8 = vorrq_u8(f_d, vorrq_u8(f_s1, f_s2));
        let bit0 = vdupq_n_u16((om & 7) as u16);
        let has_sparse = vmax >= 102;
        let mut s_clamped = [0u8; 16];
        if has_sparse {
            vst1q_u8(&mut s_clamped, sv);
        }

        if n <= 8 {
            let f_lo = vmovl_u8(vget_low_u8(field_u8));
            let mut p_lo = f_lo;
            p_lo = vaddq_u16(p_lo, vextq_u16::<7>(zero16, p_lo));
            p_lo = vaddq_u16(p_lo, vextq_u16::<6>(zero16, p_lo));
            p_lo = vaddq_u16(p_lo, vextq_u16::<4>(zero16, p_lo));
            let total = vgetq_lane_u16::<7>(p_lo) as u64;
            let span = (om & 7) + total;
            let base = (om >> 3) as usize;
            si += n;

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
                core::array::from_fn(|k| {
                    let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
                    let raw = vorrq_u8(vqtbl4q_u8(tbl0, idx), vqtbl4q_u8(tbl1, vsubq_u8(idx, c64)));
                    vshlq_u64(vreinterpretq_u64_u8(raw), neg_bsh[k])
                })
            };
            om += total;

            let w_lo16 = vmovl_u8(vget_low_u8(w_d));
            let w_0123 = vmovl_u16(vget_low_u16(w_lo16));
            let w_4567 = vmovl_high_u16(w_lo16);
            let ws = [
                vmovl_u32(vget_low_u32(w_0123)),
                vmovl_high_u32(w_0123),
                vmovl_u32(vget_low_u32(w_4567)),
                vmovl_high_u32(w_4567),
            ];
            let qm = unpack_qpack_lo(t, qp);
            let m = if !has_sparse {
                [
                    vorrq_u16(extract_pair_dense(t, wins[0], ws[0], one64, false), qm[0]),
                    vorrq_u16(extract_pair_dense(t, wins[1], ws[1], one64, false), qm[1]),
                    vorrq_u16(extract_pair_dense(t, wins[2], ws[2], one64, false), qm[2]),
                    vorrq_u16(extract_pair_dense(t, wins[3], ws[3], one64, false), qm[3]),
                ]
            } else {
                [
                    extract_pair_mixed(
                        t,
                        wins[0],
                        ws[0],
                        one64,
                        s_clamped[0],
                        s_clamped[1],
                        qm[0],
                        false,
                    ),
                    extract_pair_mixed(
                        t,
                        wins[1],
                        ws[1],
                        one64,
                        s_clamped[2],
                        s_clamped[3],
                        qm[1],
                        false,
                    ),
                    extract_pair_mixed(
                        t,
                        wins[2],
                        ws[2],
                        one64,
                        s_clamped[4],
                        s_clamped[5],
                        qm[2],
                        false,
                    ),
                    extract_pair_mixed(
                        t,
                        wins[3],
                        ws[3],
                        one64,
                        s_clamped[6],
                        s_clamped[7],
                        qm[3],
                        false,
                    ),
                ]
            };
            os = finish_half_neon(t, sgn, os, m, zero8, seven8, pow2_lut, &r_lo, qb);
            continue;
        }

        // Full-block (`9 <= n <= 16`).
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
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
            si += n;
            continue;
        }
        si += n;
        let base = (om >> 3) as usize;

        let rel_lo = vaddq_u16(vsubq_u16(p_lo, f_lo), bit0);
        let rel_hi = vaddq_u16(vsubq_u16(p_hi, f_hi), bit0);
        let boff = vcombine_u8(vshrn_n_u16::<3>(rel_lo), vshrn_n_u16::<3>(rel_hi));
        let bsh_lo = vandq_u16(rel_lo, seven16);
        let bsh_hi = vandq_u16(rel_hi, seven16);

        let bsh_0123 = vmovl_u16(vget_low_u16(bsh_lo));
        let bsh_4567 = vmovl_high_u16(bsh_lo);
        let bsh_89ab = vmovl_u16(vget_low_u16(bsh_hi));
        let bsh_cdef = vmovl_high_u16(bsh_hi);
        let neg_bsh = [
            vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(bsh_0123)))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(bsh_0123))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(bsh_4567)))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(bsh_4567))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(bsh_89ab)))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(bsh_89ab))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(bsh_cdef)))),
            vnegq_s64(vreinterpretq_s64_u64(vmovl_high_u32(bsh_cdef))),
        ];

        let tbl0 = load_tbl64(t, &mag[base..]);
        let wins: [uint64x2_t; 8] = if span <= 448 {
            core::array::from_fn(|k| {
                let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
                vshlq_u64(vreinterpretq_u64_u8(vqtbl4q_u8(tbl0, idx)), neg_bsh[k])
            })
        } else {
            let tbl1 = load_tbl64(t, &mag[base + 64..]);
            core::array::from_fn(|k| {
                let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
                let raw = vorrq_u8(vqtbl4q_u8(tbl0, idx), vqtbl4q_u8(tbl1, vsubq_u8(idx, c64)));
                vshlq_u64(vreinterpretq_u64_u8(raw), neg_bsh[k])
            })
        };
        om += total;

        let w_lo16 = vmovl_u8(vget_low_u8(w_d));
        let w_hi16 = vmovl_high_u8(w_d);
        let w_0123 = vmovl_u16(vget_low_u16(w_lo16));
        let w_4567 = vmovl_high_u16(w_lo16);
        let w_89ab = vmovl_u16(vget_low_u16(w_hi16));
        let w_cdef = vmovl_high_u16(w_hi16);
        let ws = [
            vmovl_u32(vget_low_u32(w_0123)),
            vmovl_high_u32(w_0123),
            vmovl_u32(vget_low_u32(w_4567)),
            vmovl_high_u32(w_4567),
            vmovl_u32(vget_low_u32(w_89ab)),
            vmovl_high_u32(w_89ab),
            vmovl_u32(vget_low_u32(w_cdef)),
            vmovl_high_u32(w_cdef),
        ];
        let qm = unpack_qpack_full(t, qp, not_mask15);
        let m = if !has_sparse {
            [
                vorrq_u16(extract_pair_dense(t, wins[0], ws[0], one64, false), qm[0]),
                vorrq_u16(extract_pair_dense(t, wins[1], ws[1], one64, false), qm[1]),
                vorrq_u16(extract_pair_dense(t, wins[2], ws[2], one64, false), qm[2]),
                vorrq_u16(extract_pair_dense(t, wins[3], ws[3], one64, false), qm[3]),
                vorrq_u16(extract_pair_dense(t, wins[4], ws[4], one64, false), qm[4]),
                vorrq_u16(extract_pair_dense(t, wins[5], ws[5], one64, false), qm[5]),
                vorrq_u16(extract_pair_dense(t, wins[6], ws[6], one64, false), qm[6]),
                vorrq_u16(extract_pair_dense(t, wins[7], ws[7], one64, true), qm[7]),
            ]
        } else {
            [
                extract_pair_mixed(
                    t,
                    wins[0],
                    ws[0],
                    one64,
                    s_clamped[0],
                    s_clamped[1],
                    qm[0],
                    false,
                ),
                extract_pair_mixed(
                    t,
                    wins[1],
                    ws[1],
                    one64,
                    s_clamped[2],
                    s_clamped[3],
                    qm[1],
                    false,
                ),
                extract_pair_mixed(
                    t,
                    wins[2],
                    ws[2],
                    one64,
                    s_clamped[4],
                    s_clamped[5],
                    qm[2],
                    false,
                ),
                extract_pair_mixed(
                    t,
                    wins[3],
                    ws[3],
                    one64,
                    s_clamped[6],
                    s_clamped[7],
                    qm[3],
                    false,
                ),
                extract_pair_mixed(
                    t,
                    wins[4],
                    ws[4],
                    one64,
                    s_clamped[8],
                    s_clamped[9],
                    qm[4],
                    false,
                ),
                extract_pair_mixed(
                    t,
                    wins[5],
                    ws[5],
                    one64,
                    s_clamped[10],
                    s_clamped[11],
                    qm[5],
                    false,
                ),
                extract_pair_mixed(
                    t,
                    wins[6],
                    ws[6],
                    one64,
                    s_clamped[12],
                    s_clamped[13],
                    qm[6],
                    false,
                ),
                extract_pair_mixed(
                    t,
                    wins[7],
                    ws[7],
                    one64,
                    s_clamped[14],
                    s_clamped[15],
                    qm[7],
                    true,
                ),
            ]
        };
        os = finish_full_neon(t, sgn, os, m, zero8, seven8, pow2_lut, &r_lo, &r_hi, qb);
    }
    (om, os, si)
}
