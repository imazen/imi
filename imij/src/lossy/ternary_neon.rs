//! ARM64 NEON whole-block (`vqtbl4q_u8`) + half-block + sparse-block unpack of
//! [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf) bit
//! streams, plus NEON `build_wid_tids` for `decode_side`.
//!
//! - Sparse blocks (`n <= 3`): hoisted 64-bit mag + 128-bit sign window with
//!   branchless `ONE_ONLY_VALS` lookup.
//! - Pure-ternary blocks (`gt1_any == 0`, `4 <= n <= 16`): zero `w2`/`mag`
//!   loads — direct `vqtbl1q_u8` + `vtstq_u8` `{0, ±1}` unpack + raster store.
//! - Half blocks (`4 <= n <= 8`) and dense blocks (`9 <= n <= 16`): pure-NEON
//!   `vqtbl4q_u8` LUT + 64B/128B window gather + `vqtbl1q_u8` sign deposit +
//!   `vqtbl4q_u8` raster permute.
//!
//! Bit-identical to scalar [`super::ternary::unpack_bc`].

use super::coef::{NCH, PK_GROUPS, ZIGZAG};
use super::ternary::{LUT_CNT, LUT_MASK, LUT_SH, sanitize_tri, unpack_bc, unpack_bc_fast};
use archmage::prelude::*;

const LANE_U8: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const RAMP_PAIR: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];
const POW2_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
const BIT1248: [u8; 16] = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];

const REP4: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7],
    [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11],
    [
        12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
    ],
];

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

/// Extracts 2 groups × 4 raw `w`-bit residual magnitudes from `win` (`uint64x2_t`)
/// using the packed 2-bit shift ranks in `sh_u64` (`0..=3` × `w`).
#[rite(import_intrinsics)]
fn extract_pair_ternary(
    _t: NeonToken,
    win: uint64x2_t,
    w_u64: uint64x2_t,
    sh_u64: uint64x2_t,
    one64: uint64x2_t,
    two64: uint64x2_t,
    three64: uint64x2_t,
) -> uint16x8_t {
    let ws = vreinterpretq_s64_u64(w_u64);
    let mask = vsubq_u64(vshlq_u64(one64, ws), one64);
    let w2 = vaddq_u64(w_u64, w_u64);

    let sh0 = vandq_u64(sh_u64, three64);
    let s0 = vaddq_u64(
        vandq_u64(vtstq_u64(sh0, one64), w_u64),
        vandq_u64(vtstq_u64(sh0, two64), w2),
    );
    let c0 = vandq_u64(vshlq_u64(win, vnegq_s64(vreinterpretq_s64_u64(s0))), mask);

    let sh1 = vandq_u64(vshrq_n_u64::<2>(sh_u64), three64);
    let s1 = vaddq_u64(
        vandq_u64(vtstq_u64(sh1, one64), w_u64),
        vandq_u64(vtstq_u64(sh1, two64), w2),
    );
    let c1 = vandq_u64(vshlq_u64(win, vnegq_s64(vreinterpretq_s64_u64(s1))), mask);

    let sh2 = vandq_u64(vshrq_n_u64::<4>(sh_u64), three64);
    let s2 = vaddq_u64(
        vandq_u64(vtstq_u64(sh2, one64), w_u64),
        vandq_u64(vtstq_u64(sh2, two64), w2),
    );
    let c2 = vandq_u64(vshlq_u64(win, vnegq_s64(vreinterpretq_s64_u64(s2))), mask);

    let sh3 = vshrq_n_u64::<6>(sh_u64);
    let s3 = vaddq_u64(
        vandq_u64(vtstq_u64(sh3, one64), w_u64),
        vandq_u64(vtstq_u64(sh3, two64), w2),
    );
    let c3 = vandq_u64(vshlq_u64(win, vnegq_s64(vreinterpretq_s64_u64(s3))), mask);

    let p01 = vorrq_u64(c0, vshlq_n_u64::<16>(c1));
    let p23 = vorrq_u64(c2, vshlq_n_u64::<16>(c3));
    vreinterpretq_u16_u64(vorrq_u64(p01, vshlq_n_u64::<32>(p23)))
}

#[rite(import_intrinsics)]
fn combine_pair_mag(
    _t: NeonToken,
    raw: uint16x8_t,
    gt1_8: uint8x8_t,
    one_8: uint8x8_t,
    one16: uint16x8_t,
    two16: uint16x8_t,
) -> uint16x8_t {
    let g16 = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(gt1_8)));
    let o16 = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(one_8)));
    vbslq_u16(o16, one16, vandq_u16(vaddq_u16(raw, two16), g16))
}

/// Vectorized NEON builder for `decode_side` step 4: sanitizes group-15 lane 3
/// in place and compacts `rows.wid[c][gi]` for every group with `gt1 != 0`.
/// Returns the number of residual-width symbols (`n_w2`).
#[arcane(import_intrinsics)]
pub(crate) fn build_wid_tids(
    t: NeonToken,
    counts: &[u8],
    nblocks: usize,
    tris: &mut [u8],
    wid_rows: &[[u8; PK_GROUPS]; NCH],
    tids_out: &mut [u8],
) -> usize {
    let lm0 = load_tbl64(t, &LUT_MASK[..64]);
    let lm1 = load_tbl64(t, &LUT_MASK[64..128]);
    let lane_u8 = vld1q_u8(&LANE_U8);
    let c64 = vdupq_n_u8(64);
    let c80 = vdupq_n_u8(80);
    let c15 = vdupq_n_u8(15);
    let mut ti = 0usize;
    let mut wi = 0usize;
    let nbc = nblocks * NCH;
    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        if n == PK_GROUPS {
            let idx = ti + PK_GROUPS - 1;
            let v = tris[idx];
            if v >= 27 {
                tris[idx] = sanitize_tri(v, PK_GROUPS - 1) as u8;
            }
        }
        let valid = vcltq_u8(lane_u8, vdupq_n_u8(n as u8));
        let tv_raw: &[u8; PK_GROUPS] = (&tris[ti..ti + PK_GROUPS]).try_into().unwrap();
        let tv = vandq_u8(vminq_u8(vld1q_u8(tv_raw), c80), valid);
        let mask_b = vorrq_u8(vqtbl4q_u8(lm0, tv), vqtbl4q_u8(lm1, vsubq_u8(tv, c64)));
        let has_gt1 = vcgtq_u8(mask_b, c15);
        if vmaxvq_u8(has_gt1) != 0 {
            let c = bc % NCH;
            let wrow = &wid_rows[c];
            let mut m = [0u8; 16];
            vst1q_u8(&mut m, has_gt1);
            for gi in 0..n {
                if m[gi] != 0 {
                    tids_out[wi] = wrow[gi];
                    wi += 1;
                }
            }
        }
        ti += n;
    }
    wi
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat packed `tris`
/// and `w2` (both padded with at least `PK_GROUPS` trailing zeros) into zeroed
/// `q[..nbc * 64]`. Returns `(om, os, ti_used, wi_used)`.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    t: NeonToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    tris: &[u8],
    w2: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize, usize) {
    let (mut om, mut os) = (om, os);
    let mut ti = 0usize;
    let mut wi = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;

    let lane_u8 = vld1q_u8(&LANE_U8);
    let ramp_pair = vld1q_u8(&RAMP_PAIR);
    let pow2_lut = vld1q_u8(&POW2_LUT);
    let bit1248 = vld1q_u8(&BIT1248);
    let rep4 = REP4.map(|r| vld1q_u8(&r));
    let pair_spread = PAIR_SPREAD.map(|p| vld1q_u8(&p));
    let r_lo = RASTER.lo.map(|r| vld1q_u8(&r));
    let r_hi = RASTER.hi.map(|r| vld1q_u8(&r));

    let lm0 = load_tbl64(t, &LUT_MASK[..64]);
    let lm1 = load_tbl64(t, &LUT_MASK[64..128]);
    let ls0 = load_tbl64(t, &LUT_SH[..64]);
    let ls1 = load_tbl64(t, &LUT_SH[64..128]);
    let lc0 = load_tbl64(t, &LUT_CNT[..64]);
    let lc1 = load_tbl64(t, &LUT_CNT[64..128]);

    let zero8 = vdupq_n_u8(0);
    let zero16 = vdupq_n_u16(0);
    let one16 = vdupq_n_u16(1);
    let two16 = vdupq_n_u16(2);
    let one64 = vdupq_n_u64(1);
    let two64 = vdupq_n_u64(2);
    let three64 = vdupq_n_u64(3);
    let seven8 = vdupq_n_u8(7);
    let seven16 = vdupq_n_u16(7);
    let c15 = vdupq_n_u8(15);
    let c64 = vdupq_n_u8(64);
    let c80 = vdupq_n_u8(80);

    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        if om >= mag_safe || os >= sgn_safe {
            let wi_used;
            (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            ti += n;
            wi += wi_used;
            continue;
        }
        if n <= 3 {
            let wi_used;
            (om, os, wi_used) =
                unpack_bc_fast::<false>(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            ti += n;
            wi += wi_used;
            continue;
        }

        let mut tb_local: [u8; PK_GROUPS] = tris[ti..ti + PK_GROUPS].try_into().unwrap();
        if n == PK_GROUPS && tb_local[PK_GROUPS - 1] >= 27 {
            tb_local[PK_GROUPS - 1] = sanitize_tri(tb_local[PK_GROUPS - 1], PK_GROUPS - 1) as u8;
        }
        let valid = vcltq_u8(lane_u8, vdupq_n_u8(n as u8));
        let tv = vandq_u8(vminq_u8(vld1q_u8(&tb_local), c80), valid);
        let tv_hi = vsubq_u8(tv, c64);
        let mask_b = vorrq_u8(vqtbl4q_u8(lm0, tv), vqtbl4q_u8(lm1, tv_hi));
        let one_b = vandq_u8(mask_b, c15);
        let gt1_b = vshrq_n_u8::<4>(mask_b);
        let has_gt1 = vcgtq_u8(gt1_b, zero8);

        // Pure-ternary fast path: no |coef| >= 2 in this block (zero w2/mag work).
        if vmaxvq_u8(has_gt1) == 0 {
            ti += n;
            let nz01 = vshrq_n_u8::<7>(vtstq_u8(vqtbl1q_u8(one_b, rep4[0]), bit1248));
            let nz23 = vshrq_n_u8::<7>(vtstq_u8(vqtbl1q_u8(one_b, rep4[1]), bit1248));
            let (ex0, tot0) = prefix16_u8(t, nz01, zero8);
            let (ex1, tot1) = prefix16_u8(t, nz23, zero8);

            let sb = (os >> 3) as usize;
            let sbits =
                (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
            let s_vec = vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(sbits)), vdup_n_u8(0));

            let (s0, s1) = apply_signs_16(
                t,
                vmovl_u8(vget_low_u8(nz01)),
                vmovl_high_u8(nz01),
                ex0,
                s_vec,
                pow2_lut,
                seven8,
            );
            let (s2, s3) = apply_signs_16(
                t,
                vmovl_u8(vget_low_u8(nz23)),
                vmovl_high_u8(nz23),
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
            if n <= 8 {
                os += (tot0 + tot1) as u64;
                for row in 0..7 {
                    store_row_s16(t, vqtbl4q_u8(z_lo, r_lo[row]), qb, row);
                }
            } else {
                let nz45 = vshrq_n_u8::<7>(vtstq_u8(vqtbl1q_u8(one_b, rep4[2]), bit1248));
                let nz67 = vshrq_n_u8::<7>(vtstq_u8(vqtbl1q_u8(one_b, rep4[3]), bit1248));
                let (ex2, tot2) = prefix16_u8(t, nz45, zero8);
                let (ex3, tot3) = prefix16_u8(t, nz67, zero8);
                let o1 = tot0 + tot1;
                let o2 = o1 + tot2;
                os += (o2 + tot3) as u64;
                let (s4, s5) = apply_signs_16(
                    t,
                    vmovl_u8(vget_low_u8(nz45)),
                    vmovl_high_u8(nz45),
                    vaddq_u8(ex2, vdupq_n_u8(o1)),
                    s_vec,
                    pow2_lut,
                    seven8,
                );
                let (s6, s7) = apply_signs_16(
                    t,
                    vmovl_u8(vget_low_u8(nz67)),
                    vmovl_high_u8(nz67),
                    vaddq_u8(ex3, vdupq_n_u8(o2)),
                    s_vec,
                    pow2_lut,
                    seven8,
                );
                let z_hi = uint8x16x4_t(
                    vreinterpretq_u8_s16(s4),
                    vreinterpretq_u8_s16(s5),
                    vreinterpretq_u8_s16(s6),
                    vreinterpretq_u8_s16(s7),
                );
                for row in 0..8 {
                    let v = match (RASTER.uses_lo[row], RASTER.uses_hi[row]) {
                        (true, false) => vqtbl4q_u8(z_lo, r_lo[row]),
                        (false, true) => vqtbl4q_u8(z_hi, r_hi[row]),
                        _ => vorrq_u8(vqtbl4q_u8(z_lo, r_lo[row]), vqtbl4q_u8(z_hi, r_hi[row])),
                    };
                    store_row_s16(t, v, qb, row);
                }
            }
            continue;
        }

        // General path: expand w2 into active gt1 lanes.
        let has_gt1_01 = vshrq_n_u8::<7>(has_gt1);
        let (w_idx, wi_step_u8) = prefix16_u8(t, has_gt1_01, zero8);
        let wb_slice: &[u8; PK_GROUPS] = w2[wi..wi + PK_GROUPS].try_into().unwrap();
        let wv = vandq_u8(vqtbl1q_u8(vld1q_u8(wb_slice), w_idx), has_gt1);
        // Max residual width > 14 implies |coef| > 16385 (or field > 56): defer to scalar.
        if vmaxvq_u8(wv) > 14 {
            let wi_used;
            (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            ti += n;
            wi += wi_used;
            continue;
        }
        let sh_b = vorrq_u8(vqtbl4q_u8(ls0, tv), vqtbl4q_u8(ls1, tv_hi));
        let cnt_b = vorrq_u8(vqtbl4q_u8(lc0, tv), vqtbl4q_u8(lc1, tv_hi));
        let field_u8 = vmulq_u8(wv, cnt_b);
        let bit0 = vdupq_n_u16((om & 7) as u16);

        if n <= 8 {
            let f_lo = vmovl_u8(vget_low_u8(field_u8));
            let mut p_lo = f_lo;
            p_lo = vaddq_u16(p_lo, vextq_u16::<7>(zero16, p_lo));
            p_lo = vaddq_u16(p_lo, vextq_u16::<6>(zero16, p_lo));
            p_lo = vaddq_u16(p_lo, vextq_u16::<4>(zero16, p_lo));
            let total = vgetq_lane_u16::<7>(p_lo) as u64;
            let span = (om & 7) + total;
            let base = (om >> 3) as usize;
            ti += n;
            wi += wi_step_u8 as usize;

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

            let w_lo16 = vmovl_u8(vget_low_u8(wv));
            let w_0123 = vmovl_u16(vget_low_u16(w_lo16));
            let w_4567 = vmovl_high_u16(w_lo16);
            let ws = [
                vmovl_u32(vget_low_u32(w_0123)),
                vmovl_high_u32(w_0123),
                vmovl_u32(vget_low_u32(w_4567)),
                vmovl_high_u32(w_4567),
            ];
            let sh_lo16 = vmovl_u8(vget_low_u8(sh_b));
            let sh_0123 = vmovl_u16(vget_low_u16(sh_lo16));
            let sh_4567 = vmovl_high_u16(sh_lo16);
            let shs = [
                vmovl_u32(vget_low_u32(sh_0123)),
                vmovl_high_u32(sh_0123),
                vmovl_u32(vget_low_u32(sh_4567)),
                vmovl_high_u32(sh_4567),
            ];

            let g01 = vtstq_u8(vqtbl1q_u8(gt1_b, rep4[0]), bit1248);
            let o01 = vtstq_u8(vqtbl1q_u8(one_b, rep4[0]), bit1248);
            let g23 = vtstq_u8(vqtbl1q_u8(gt1_b, rep4[1]), bit1248);
            let o23 = vtstq_u8(vqtbl1q_u8(one_b, rep4[1]), bit1248);

            let m0 = combine_pair_mag(
                t,
                extract_pair_ternary(t, wins[0], ws[0], shs[0], one64, two64, three64),
                vget_low_u8(g01),
                vget_low_u8(o01),
                one16,
                two16,
            );
            let m1 = combine_pair_mag(
                t,
                extract_pair_ternary(t, wins[1], ws[1], shs[1], one64, two64, three64),
                vget_high_u8(g01),
                vget_high_u8(o01),
                one16,
                two16,
            );
            let m2 = combine_pair_mag(
                t,
                extract_pair_ternary(t, wins[2], ws[2], shs[2], one64, two64, three64),
                vget_low_u8(g23),
                vget_low_u8(o23),
                one16,
                two16,
            );
            let m3 = combine_pair_mag(
                t,
                extract_pair_ternary(t, wins[3], ws[3], shs[3], one64, two64, three64),
                vget_high_u8(g23),
                vget_high_u8(o23),
                one16,
                two16,
            );

            let nz01 = vshrq_n_u8::<7>(vorrq_u8(g01, o01));
            let nz23 = vshrq_n_u8::<7>(vorrq_u8(g23, o23));
            let (ex0, tot0) = prefix16_u8(t, nz01, zero8);
            let (ex1, tot1) = prefix16_u8(t, nz23, zero8);
            let sb = (os >> 3) as usize;
            let sbits =
                (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
            let s_vec = vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(sbits)), vdup_n_u8(0));
            os += (tot0 + tot1) as u64;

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
            for row in 0..7 {
                store_row_s16(t, vqtbl4q_u8(z_lo, r_lo[row]), qb, row);
            }
            continue;
        }

        // Full-block path (9 <= n <= 16).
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
            let wi_used;
            (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            ti += n;
            wi += wi_used;
            continue;
        }
        let base = (om >> 3) as usize;
        ti += n;
        wi += wi_step_u8 as usize;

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
            core::array::from_fn(|k| {
                let idx = vaddq_u8(vqtbl1q_u8(boff, pair_spread[k]), ramp_pair);
                let raw = vorrq_u8(vqtbl4q_u8(tbl0, idx), vqtbl4q_u8(tbl1, vsubq_u8(idx, c64)));
                vshlq_u64(vreinterpretq_u64_u8(raw), neg_bsh[k])
            })
        };
        om += total;

        let w_lo16 = vmovl_u8(vget_low_u8(wv));
        let w_hi16 = vmovl_high_u8(wv);
        let w0 = vmovl_u16(vget_low_u16(w_lo16));
        let w1 = vmovl_high_u16(w_lo16);
        let w2_v = vmovl_u16(vget_low_u16(w_hi16));
        let w3 = vmovl_high_u16(w_hi16);
        let ws = [
            vmovl_u32(vget_low_u32(w0)),
            vmovl_high_u32(w0),
            vmovl_u32(vget_low_u32(w1)),
            vmovl_high_u32(w1),
            vmovl_u32(vget_low_u32(w2_v)),
            vmovl_high_u32(w2_v),
            vmovl_u32(vget_low_u32(w3)),
            vmovl_high_u32(w3),
        ];
        let sh_lo16 = vmovl_u8(vget_low_u8(sh_b));
        let sh_hi16 = vmovl_high_u8(sh_b);
        let s0_32 = vmovl_u16(vget_low_u16(sh_lo16));
        let s1_32 = vmovl_high_u16(sh_lo16);
        let s2_32 = vmovl_u16(vget_low_u16(sh_hi16));
        let s3_32 = vmovl_high_u16(sh_hi16);
        let shs = [
            vmovl_u32(vget_low_u32(s0_32)),
            vmovl_high_u32(s0_32),
            vmovl_u32(vget_low_u32(s1_32)),
            vmovl_high_u32(s1_32),
            vmovl_u32(vget_low_u32(s2_32)),
            vmovl_high_u32(s2_32),
            vmovl_u32(vget_low_u32(s3_32)),
            vmovl_high_u32(s3_32),
        ];

        let g01 = vtstq_u8(vqtbl1q_u8(gt1_b, rep4[0]), bit1248);
        let o01 = vtstq_u8(vqtbl1q_u8(one_b, rep4[0]), bit1248);
        let g23 = vtstq_u8(vqtbl1q_u8(gt1_b, rep4[1]), bit1248);
        let o23 = vtstq_u8(vqtbl1q_u8(one_b, rep4[1]), bit1248);
        let g45 = vtstq_u8(vqtbl1q_u8(gt1_b, rep4[2]), bit1248);
        let o45 = vtstq_u8(vqtbl1q_u8(one_b, rep4[2]), bit1248);
        let g67 = vtstq_u8(vqtbl1q_u8(gt1_b, rep4[3]), bit1248);
        let o67 = vtstq_u8(vqtbl1q_u8(one_b, rep4[3]), bit1248);

        let m0 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[0], ws[0], shs[0], one64, two64, three64),
            vget_low_u8(g01),
            vget_low_u8(o01),
            one16,
            two16,
        );
        let m1 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[1], ws[1], shs[1], one64, two64, three64),
            vget_high_u8(g01),
            vget_high_u8(o01),
            one16,
            two16,
        );
        let m2 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[2], ws[2], shs[2], one64, two64, three64),
            vget_low_u8(g23),
            vget_low_u8(o23),
            one16,
            two16,
        );
        let m3 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[3], ws[3], shs[3], one64, two64, three64),
            vget_high_u8(g23),
            vget_high_u8(o23),
            one16,
            two16,
        );
        let m4 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[4], ws[4], shs[4], one64, two64, three64),
            vget_low_u8(g45),
            vget_low_u8(o45),
            one16,
            two16,
        );
        let m5 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[5], ws[5], shs[5], one64, two64, three64),
            vget_high_u8(g45),
            vget_high_u8(o45),
            one16,
            two16,
        );
        let m6 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[6], ws[6], shs[6], one64, two64, three64),
            vget_low_u8(g67),
            vget_low_u8(o67),
            one16,
            two16,
        );
        let m7 = combine_pair_mag(
            t,
            extract_pair_ternary(t, wins[7], ws[7], shs[7], one64, two64, three64),
            vget_high_u8(g67),
            vget_high_u8(o67),
            one16,
            two16,
        );

        let nz01 = vshrq_n_u8::<7>(vorrq_u8(g01, o01));
        let nz23 = vshrq_n_u8::<7>(vorrq_u8(g23, o23));
        let nz45 = vshrq_n_u8::<7>(vorrq_u8(g45, o45));
        let nz67 = vshrq_n_u8::<7>(vorrq_u8(g67, o67));
        let (ex0, tot0) = prefix16_u8(t, nz01, zero8);
        let (ex1, tot1) = prefix16_u8(t, nz23, zero8);
        let (ex2, tot2) = prefix16_u8(t, nz45, zero8);
        let (ex3, tot3) = prefix16_u8(t, nz67, zero8);
        let o1 = tot0 + tot1;
        let o2 = o1 + tot2;
        let sb = (os >> 3) as usize;
        let sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
        let s_vec = vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(sbits)), vdup_n_u8(0));
        os += (o2 + tot3) as u64;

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
        let (s4, s5) = apply_signs_16(
            t,
            m4,
            m5,
            vaddq_u8(ex2, vdupq_n_u8(o1)),
            s_vec,
            pow2_lut,
            seven8,
        );
        let (s6, s7) = apply_signs_16(
            t,
            m6,
            m7,
            vaddq_u8(ex3, vdupq_n_u8(o2)),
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
            let v = match (RASTER.uses_lo[row], RASTER.uses_hi[row]) {
                (true, false) => vqtbl4q_u8(z_lo, r_lo[row]),
                (false, true) => vqtbl4q_u8(z_hi, r_hi[row]),
                _ => vorrq_u8(vqtbl4q_u8(z_lo, r_lo[row]), vqtbl4q_u8(z_hi, r_hi[row])),
            };
            store_row_s16(t, v, qb, row);
        }
    }
    (om, os, ti, wi)
}
