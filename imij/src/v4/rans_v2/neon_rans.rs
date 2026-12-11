//! Safe AArch64 NEON 16-lane rANS V2 row decoder (`#![forbid(unsafe_code)]`).
//!
//! Bit-identical to `decode::decode_row_scalar`. Carries the 16 interleaved
//! lanes in four `uint32x4_t` quarters, computes the 64-class `Grid3Res`
//! context directly in 128-bit `u8x16` (`vclzq_u8` bitlen + single-instruction
//! `vqtbl4q_u8` 64-byte context map), gathers decode entries via 64-bit pair
//! lane extracts (half the cross-domain moves, zero stack traffic), refills
//! all four quarters from a single 32-byte `Words::chunk` via `vqtbl2q_u8` +
//! `vsliq_n_u32` with zero `ADDV`/`UMAXV` reductions, and phase-interleaves
//! 2-slot (`[R', B']`) and 3-slot (`[R', B', next-G]`) rows to hide loop-carried
//! latency across all channels.

use super::*;
use archmage::prelude::*;

/// Refill permutation per 4-lane need mask: maps 16-bit LE words inside a
/// single 32-byte `Words::chunk` directly into zero-extended `u32` lanes
/// (`0x80` outputs zero in `vqtbl2q_u8`). Adding `off_b` (`0..=24`, even)
/// shifts valid byte indices `0..=7` into `0..=31` while keeping zero bytes
/// in `0x80..=0x98 >= 32`.
static PERM4_W: [[u8; 16]; 16] = {
    let mut t = [[0x80u8; 16]; 16];
    let mut m = 0;
    while m < 16 {
        let mut r = 0;
        let mut i = 0;
        while i < 4 {
            if m & (1 << i) != 0 {
                t[m][i * 4] = (2 * r) as u8;
                t[m][i * 4 + 1] = (2 * r + 1) as u8;
                r += 1;
            }
            i += 1;
        }
        m += 1;
    }
    t
};

const M1248_BYTES: [u8; 16] = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];

#[derive(Clone, Copy)]
struct KNeon {
    cmap: uint8x16x4_t,
    vt: uint32x4_t,
    dlim: uint32x4_t,
    mpow: uint32x4_t,
    mmask: uint32x4_t,
    m1248_8: uint8x16_t,
    rans_l: uint32x4_t,
}

struct InstNeon<'a, 'w, const TBL_LEN: usize> {
    k: KNeon,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    x: [uint32x4_t; 4],
    r: [uint32x4_t; 4],
    w8: uint8x16_t,
    wp: usize,
    xi: usize,
    row: usize,
}

#[attune(neon, import_intrinsics)]
fn ld4_arr(_t: NeonToken, a: &[u32; NL]) -> [uint32x4_t; 4] {
    let [a0, a1, a2, a3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(a);
    [vld1q_u32(a0), vld1q_u32(a1), vld1q_u32(a2), vld1q_u32(a3)]
}

#[attune(neon, import_intrinsics)]
fn st4_arr(_t: NeonToken, dst: &mut [u32; NL], v: [uint32x4_t; 4]) {
    let [d0, d1, d2, d3] = bytemuck::cast_mut::<[u32; NL], [[u32; 4]; 4]>(dst);
    vst1q_u32(d0, v[0]);
    vst1q_u32(d1, v[1]);
    vst1q_u32(d2, v[2]);
    vst1q_u32(d3, v[3]);
}

#[attune(neon, import_intrinsics)]
fn pack16_u8(_t: NeonToken, v: [uint32x4_t; 4]) -> uint8x16_t {
    let p01 = vcombine_u16(vmovn_u32(v[0]), vmovn_u32(v[1]));
    let p23 = vcombine_u16(vmovn_u32(v[2]), vmovn_u32(v[3]));
    vcombine_u8(vmovn_u16(p01), vmovn_u16(p23))
}

/// Fast zero check for a `uint32x4_t` without `UMAXV` latency: 1 `ORR` + 1 `UMOV`.
#[attune(neon, import_intrinsics)]
fn is_all_zero_u32(_t: NeonToken, v: uint32x4_t) -> bool {
    let r = vorr_u32(vget_low_u32(v), vget_high_u32(v));
    vget_lane_u64::<0>(vreinterpret_u64_u32(r)) == 0
}

/// Fast check that no lane in `hi` has extra-bits count (`bits 28..31`) set,
/// without `UMAXV` latency: 1 `ORR` + 1 `UMOV` + 1 `TST`.
#[attune(neon, import_intrinsics)]
fn no_extra_bits(_t: NeonToken, hi: uint32x4_t) -> bool {
    let r = vorr_u32(vget_low_u32(hi), vget_high_u32(hi));
    (vget_lane_u64::<0>(vreinterpret_u64_u32(r)) & 0xF000_0000_F000_0000) == 0
}

#[attune(neon, import_intrinsics)]
fn inst_neon<'a, 'w, const TBL_LEN: usize>(
    t: NeonToken,
    md: &'a DecModelV2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    st: &LaneStateV2,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    row: usize,
) -> InstNeon<'a, 'w, TBL_LEN> {
    let [c0, c1, c2, c3] = bytemuck::cast_ref::<[u8; RAW_CLASSES], [[u8; 16]; 4]>(&md.ctx_map);
    let cmap = uint8x16x4_t(vld1q_u8(c0), vld1q_u8(c1), vld1q_u8(c2), vld1q_u8(c3));
    InstNeon {
        k: KNeon {
            cmap,
            vt: vdupq_n_u32(md.vt),
            dlim: vdupq_n_u32(1u32 << md.k_low),
            mpow: vdupq_n_u32(4),
            mmask: vdupq_n_u32(3),
            m1248_8: vld1q_u8(&M1248_BYTES),
            rans_l: vdupq_n_u32(RANS_L),
        },
        dec,
        w,
        prev,
        cross,
        x: ld4_arr(t, &st.x),
        r: ld4_arr(t, &st.run),
        w8: vdupq_n_u8(0),
        wp: st.wp,
        xi: 0,
        row,
    }
}

#[attune(neon, import_intrinsics)]
fn finish_neon<const TBL_LEN: usize>(
    t: NeonToken,
    i: &InstNeon<'_, '_, TBL_LEN>,
    st: &mut LaneStateV2,
) {
    st4_arr(t, &mut st.x, i.x);
    st4_arr(t, &mut st.run, i.r);
    st.wp = i.wp;
}

/// 16-lane `bitlen(act_sat).min(7) << 3` directly in 4 NEON instructions via `vclzq_u8`.
#[attune(neon, import_intrinsics)]
fn bitlen_clamped7_sh3_u8(_t: NeonToken, act_sat: uint8x16_t) -> uint8x16_t {
    let clz = vclzq_u8(act_sat);
    let act8 = vsubq_u8(vdupq_n_u8(8), vmaxq_u8(clz, vdupq_n_u8(1)));
    vshlq_n_u8::<3>(act8)
}

/// Interior `Grid3Res` raw class (`0..=63` per byte in `uint8x16_t`) for `row > 0`
/// (`x >= 1` and `x + 1 < widths[l]` for all 16 lanes).
#[attune(neon, import_intrinsics)]
fn grid3res_inner_row_gt0_const<const HAS_CROSS: bool>(
    t: NeonToken,
    x: usize,
    w8: uint8x16_t,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> uint8x16_t {
    let c1_8 = vdupq_n_u8(1);
    let c2_8 = vdupq_n_u8(2);
    let c4_8 = vdupq_n_u8(4);

    let un8 = vld1q_u8(&prev[x]);
    let unw8 = vld1q_u8(&prev[x - 1]);
    let une8 = vld1q_u8(&prev[x + 1]);
    let bs_sat = vqaddq_u8(w8, un8);
    let diag_sat = vqaddq_u8(unw8, une8);
    let act_sat = vqaddq_u8(vqaddq_u8(bs_sat, bs_sat), diag_sat);
    let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);
    let cr4 = if HAS_CROSS {
        let cr = cross.unwrap();
        vandq_u8(vcgtq_u8(vld1q_u8(&cr[x]), c2_8), c4_8)
    } else {
        let c2_16 = vdupq_n_u16(2);
        let d_lo = vaddl_u8(vget_low_u8(unw8), vget_low_u8(une8));
        let d_hi = vaddl_high_u8(unw8, une8);
        let b_lo = vaddq_u16(vaddl_u8(vget_low_u8(w8), vget_low_u8(un8)), c2_16);
        let b_hi = vaddq_u16(vaddl_high_u8(w8, un8), c2_16);
        let gt8 = vcombine_u8(
            vmovn_u16(vcgtq_u16(d_lo, b_lo)),
            vmovn_u16(vcgtq_u16(d_hi, b_hi)),
        );
        vandq_u8(gt8, c4_8)
    };
    let sw2 = vandq_u8(vshlq_n_u8::<1>(w8), c2_8);
    let sn1 = vandq_u8(un8, c1_8);
    vorrq_u8(vorrq_u8(act_sh3, cr4), vorrq_u8(sw2, sn1))
}

#[attune(neon, import_intrinsics)]
fn grid3res_inner_row_gt0_dyn(
    t: NeonToken,
    x: usize,
    w8: uint8x16_t,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> uint8x16_t {
    if cross.is_some() {
        grid3res_inner_row_gt0_const::<true>(t, x, w8, prev, cross)
    } else {
        grid3res_inner_row_gt0_const::<false>(t, x, w8, prev, None)
    }
}

/// Computes all 16 table indices via single-instruction `vqtbl4q_u8` 64-byte context lookup.
#[attune(neon, import_intrinsics)]
fn idx_all<const LOG_M: i32>(
    _t: NeonToken,
    cmap: uint8x16x4_t,
    raw8: uint8x16_t,
    x: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let ctx8 = vqtbl4q_u8(cmap, raw8);
    let lo16 = vmovl_u8(vget_low_u8(ctx8));
    let hi16 = vmovl_high_u8(ctx8);
    let c = [
        vmovl_u16(vget_low_u16(lo16)),
        vmovl_high_u16(lo16),
        vmovl_u16(vget_low_u16(hi16)),
        vmovl_high_u16(hi16),
    ];
    let m_mask = vdupq_n_u32((1u32 << LOG_M) - 1);
    [
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[0]), vandq_u32(x[0], m_mask)),
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[1]), vandq_u32(x[1], m_mask)),
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[2]), vandq_u32(x[2], m_mask)),
        vorrq_u32(vshlq_n_u32::<LOG_M>(c[3]), vandq_u32(x[3], m_mask)),
    ]
}

/// Gathers 4 decode entries for one quarter via 64-bit pair lane extracts
/// (halves cross-domain `UMOV`/`FMOV` moves with zero stack traffic).
#[attune(neon, import_intrinsics)]
fn gather_quarter<const TBL_LEN: usize>(
    _t: NeonToken,
    dec: &[u32; TBL_LEN],
    idx: uint32x4_t,
) -> uint32x4_t {
    let mask = TBL_LEN - 1;
    if cfg!(target_endian = "little") {
        let idx64 = vreinterpretq_u64_u32(idx);
        let p0 = vgetq_lane_u64::<0>(idx64);
        let p1 = vgetq_lane_u64::<1>(idx64);
        let e0 = dec[(p0 as usize) & mask] as u64;
        let e1 = dec[((p0 >> 32) as usize) & mask] as u64;
        let e2 = dec[(p1 as usize) & mask] as u64;
        let e3 = dec[((p1 >> 32) as usize) & mask] as u64;
        vreinterpretq_u32_u64(vcombine_u64(
            vcreate_u64(e0 | (e1 << 32)),
            vcreate_u64(e2 | (e3 << 32)),
        ))
    } else {
        vld1q_u32(&[
            dec[vgetq_lane_u32::<0>(idx) as usize & mask],
            dec[vgetq_lane_u32::<1>(idx) as usize & mask],
            dec[vgetq_lane_u32::<2>(idx) as usize & mask],
            dec[vgetq_lane_u32::<3>(idx) as usize & mask],
        ])
    }
}

#[attune(neon, import_intrinsics)]
fn gather_all<const TBL_LEN: usize>(
    t: NeonToken,
    dec: &[u32; TBL_LEN],
    idx: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    [
        gather_quarter::<TBL_LEN>(t, dec, idx[0]),
        gather_quarter::<TBL_LEN>(t, dec, idx[1]),
        gather_quarter::<TBL_LEN>(t, dec, idx[2]),
        gather_quarter::<TBL_LEN>(t, dec, idx[3]),
    ]
}

/// Branchless single-chunk refill of all 4 quarters:
/// - Computes all four 4-bit refill masks in ONE `UMOV` via `vpaddq_u8`×2 (zero `ADDV`).
/// - Calls `Words::chunk(*wp)` ONCE (32 bytes >= 16 max refill words).
/// - Permutes + zero-extends 16-bit LE words via `vqtbl2q_u8` and fuses `(xx << 16) | w`
///   via `vsliq_n_u32::<16>`.
#[attune(neon, import_intrinsics)]
fn refill4(
    _t: NeonToken,
    xx: &[uint32x4_t; 4],
    need: &[uint32x4_t; 4],
    m1248_8: uint8x16_t,
    w: &Words<'_>,
    wp: &mut usize,
    x_out: &mut [uint32x4_t; 4],
) {
    let n01 = vcombine_u16(vmovn_u32(need[0]), vmovn_u32(need[1]));
    let n23 = vcombine_u16(vmovn_u32(need[2]), vmovn_u32(need[3]));
    let n8 = vcombine_u8(vmovn_u16(n01), vmovn_u16(n23));
    let bits = vandq_u8(n8, m1248_8);
    let p1 = vpaddq_u8(bits, bits);
    let p2 = vpaddq_u8(p1, p1);
    let m4 = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(p2));

    let (m0, m1, m2, m3) = if cfg!(target_endian = "little") {
        (
            (m4 & 0xF) as usize,
            ((m4 >> 8) & 0xF) as usize,
            ((m4 >> 16) & 0xF) as usize,
            ((m4 >> 24) & 0xF) as usize,
        )
    } else {
        (
            ((m4 >> 24) & 0xF) as usize,
            ((m4 >> 16) & 0xF) as usize,
            ((m4 >> 8) & 0xF) as usize,
            (m4 & 0xF) as usize,
        )
    };

    let b1 = (m0.count_ones() * 2) as u8;
    let b2 = b1 + (m1.count_ones() * 2) as u8;
    let b3 = b2 + (m2.count_ones() * 2) as u8;
    let total_words = ((b3 as usize) >> 1) + m3.count_ones() as usize;

    let chunk = w.chunk(*wp);
    *wp += total_words;

    let [lo16, hi16] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(chunk);
    let chunk2 = uint8x16x2_t(vld1q_u8(lo16), vld1q_u8(hi16));

    let w0 = vreinterpretq_u32_u8(vqtbl2q_u8(chunk2, vld1q_u8(&PERM4_W[m0])));
    let w1 = vreinterpretq_u32_u8(vqtbl2q_u8(
        chunk2,
        vaddq_u8(vld1q_u8(&PERM4_W[m1]), vdupq_n_u8(b1)),
    ));
    let w2 = vreinterpretq_u32_u8(vqtbl2q_u8(
        chunk2,
        vaddq_u8(vld1q_u8(&PERM4_W[m2]), vdupq_n_u8(b2)),
    ));
    let w3 = vreinterpretq_u32_u8(vqtbl2q_u8(
        chunk2,
        vaddq_u8(vld1q_u8(&PERM4_W[m3]), vdupq_n_u8(b3)),
    ));

    x_out[0] = vbslq_u32(need[0], vsliq_n_u32::<16>(w0, xx[0]), xx[0]);
    x_out[1] = vbslq_u32(need[1], vsliq_n_u32::<16>(w1, xx[1]), xx[1]);
    x_out[2] = vbslq_u32(need[2], vsliq_n_u32::<16>(w2, xx[2]), xx[2]);
    x_out[3] = vbslq_u32(need[3], vsliq_n_u32::<16>(w3, xx[3]), xx[3]);
}

#[attune(neon, import_intrinsics)]
fn token_update_all4<const LOG_M: i32>(
    t: NeonToken,
    k: &KNeon,
    e: &[uint32x4_t; 4],
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [uint32x4_t; 4],
) {
    let c1023 = vdupq_n_u32(1023);
    let one = vdupq_n_u32(1);
    let mut nx = [x[0]; 4];
    let mut need = [x[0]; 4];
    for g in 0..4 {
        let f = vaddq_u32(vandq_u32(e[g], c1023), one);
        let bias = vandq_u32(vshrq_n_u32::<10>(e[g]), c1023);
        nx[g] = vmlaq_u32(bias, f, vshrq_n_u32::<LOG_M>(x[g]));
        need[g] = vcltq_u32(nx[g], k.rans_l);
    }
    refill4(t, &nx, &need, k.m1248_8, w, wp, x);
}

#[attune(neon, import_intrinsics)]
fn token_update_masked4<const LOG_M: i32>(
    t: NeonToken,
    k: &KNeon,
    e: &[uint32x4_t; 4],
    act: &[uint32x4_t; 4],
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [uint32x4_t; 4],
) {
    let c1023 = vdupq_n_u32(1023);
    let one = vdupq_n_u32(1);
    let mut xx = [x[0]; 4];
    let mut need = [x[0]; 4];
    for g in 0..4 {
        let f = vaddq_u32(vandq_u32(e[g], c1023), one);
        let bias = vandq_u32(vshrq_n_u32::<10>(e[g]), c1023);
        let nx = vmlaq_u32(bias, f, vshrq_n_u32::<LOG_M>(x[g]));
        xx[g] = vbslq_u32(act[g], nx, x[g]);
        need[g] = vandq_u32(act[g], vcltq_u32(xx[g], k.rans_l));
    }
    refill4(t, &xx, &need, k.m1248_8, w, wp, x);
}

#[attune(neon, import_intrinsics)]
fn no_extra_all4(
    _t: NeonToken,
    k: &KNeon,
    run: &mut [uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let mut out = [e[0]; 4];
    for g in 0..4 {
        let sym = vshrq_n_u32::<20>(e[g]);
        let is_run = vcgeq_u32(sym, k.vt);
        let u = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        run[g] = vandq_u32(is_run, u);
        out[g] = vbicq_u32(u, is_run);
    }
    out
}

#[attune(neon, import_intrinsics)]
fn no_extra_masked4(
    _t: NeonToken,
    k: &KNeon,
    run: &mut [uint32x4_t; 4],
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let c255 = vdupq_n_u32(255);
    let mut out = [e[0]; 4];
    for g in 0..4 {
        let sym = vandq_u32(vshrq_n_u32::<20>(e[g]), c255);
        let is_run = vcgeq_u32(sym, k.vt);
        let u = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let run_now = vandq_u32(act[g], is_run);
        run[g] = vbslq_u32(run_now, u, run[g]);
        out[g] = vbicq_u32(vandq_u32(act[g], u), run_now);
    }
    out
}

#[attune(neon, import_intrinsics)]
fn extra_phase_all4(
    t: NeonToken,
    k: &KNeon,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [uint32x4_t; 4],
    run: &mut [uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let one = vdupq_n_u32(1);
    let c255 = vdupq_n_u32(255);
    let mut nb = [one; 4];
    let mut ebits = [one; 4];
    let mut xx = [one; 4];
    let mut need = [one; 4];
    for g in 0..4 {
        let nbg = vshrq_n_u32::<28>(e[g]);
        let s_nb = vreinterpretq_s32_u32(nbg);
        nb[g] = nbg;
        ebits[g] = vandq_u32(x[g], vsubq_u32(vshlq_u32(one, s_nb), one));
        xx[g] = vshlq_u32(x[g], vnegq_s32(s_nb));
        need[g] = vcltq_u32(xx[g], k.rans_l);
    }
    refill4(t, &xx, &need, k.m1248_8, w, wp, x);
    let mut out = [one; 4];
    for g in 0..4 {
        let sym = vandq_u32(vshrq_n_u32::<20>(e[g]), c255);
        let is_run = vcgeq_u32(sym, k.vt);
        let tt = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let direct = vcltq_u32(tt, k.dlim);
        let hb = vshlq_u32(
            vorrq_u32(k.mpow, vandq_u32(tt, k.mmask)),
            vreinterpretq_s32_u32(nb[g]),
        );
        let base = vbslq_u32(direct, tt, hb);
        let u = vaddq_u32(base, ebits[g]);
        run[g] = vandq_u32(is_run, u);
        out[g] = vbicq_u32(u, is_run);
    }
    out
}

#[attune(neon, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn extra_phase_masked4(
    t: NeonToken,
    k: &KNeon,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [uint32x4_t; 4],
    run: &mut [uint32x4_t; 4],
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let one = vdupq_n_u32(1);
    let c255 = vdupq_n_u32(255);
    let mut nb = [one; 4];
    let mut ebits = [one; 4];
    let mut xx = [one; 4];
    let mut need = [one; 4];
    for g in 0..4 {
        let nbg = vshrq_n_u32::<28>(e[g]);
        let s_nb = vreinterpretq_s32_u32(nbg);
        nb[g] = nbg;
        ebits[g] = vandq_u32(x[g], vsubq_u32(vshlq_u32(one, s_nb), one));
        let shifted = vshlq_u32(x[g], vnegq_s32(s_nb));
        xx[g] = vbslq_u32(act[g], shifted, x[g]);
        need[g] = vandq_u32(act[g], vcltq_u32(xx[g], k.rans_l));
    }
    refill4(t, &xx, &need, k.m1248_8, w, wp, x);
    let mut out = [one; 4];
    for g in 0..4 {
        let sym = vandq_u32(vshrq_n_u32::<20>(e[g]), c255);
        let is_run = vcgeq_u32(sym, k.vt);
        let tt = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let direct = vcltq_u32(tt, k.dlim);
        let hb = vshlq_u32(
            vorrq_u32(k.mpow, vandq_u32(tt, k.mmask)),
            vreinterpretq_s32_u32(nb[g]),
        );
        let base = vbslq_u32(direct, tt, hb);
        let u = vaddq_u32(base, ebits[g]);
        let run_now = vandq_u32(act[g], is_run);
        run[g] = vbslq_u32(run_now, u, run[g]);
        out[g] = vbicq_u32(vandq_u32(act[g], u), run_now);
    }
    out
}

/// Finish an all-active interior step given gathered `e[0..4]`.
#[attune(neon, import_intrinsics)]
fn finish_all4<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    inst: &mut InstNeon<'_, '_, TBL_LEN>,
    e: &[uint32x4_t; 4],
    out: &mut [[u8; NL]],
) {
    let x = inst.xi;
    token_update_all4::<LOG_M>(t, &inst.k, e, inst.w, &mut inst.wp, &mut inst.x);
    let hi = vorrq_u32(vorrq_u32(e[0], e[1]), vorrq_u32(e[2], e[3]));
    let w = if no_extra_bits(t, hi) {
        no_extra_all4(t, &inst.k, &mut inst.r, e)
    } else {
        extra_phase_all4(
            t,
            &inst.k,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.r,
            e,
        )
    };
    let w8 = pack16_u8(t, w);
    vst1q_u8(&mut out[x], w8);
    inst.w8 = w8;
    inst.xi = x + 1;
}

/// General step for edge columns (`x == 0`, `x >= min_w - 1`), `row == 0`, or all-run skip.
#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_slow<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    i: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u8; NL]],
) {
    let zero = vdupq_n_u32(0);
    let zero8 = vdupq_n_u8(0);
    let (row, x) = (i.row, i.xi);
    let colv = vdupq_n_u32(x as u32);
    let inw = [
        vcgtq_u32(wid[0], colv),
        vcgtq_u32(wid[1], colv),
        vcgtq_u32(wid[2], colv),
        vcgtq_u32(wid[3], colv),
    ];
    let inr = [
        vandq_u32(vcgtq_u32(i.r[0], zero), inw[0]),
        vandq_u32(vcgtq_u32(i.r[1], zero), inw[1]),
        vandq_u32(vcgtq_u32(i.r[2], zero), inw[2]),
        vandq_u32(vcgtq_u32(i.r[3], zero), inw[3]),
    ];
    let idle = [
        vorrq_u32(inr[0], vmvnq_u32(inw[0])),
        vorrq_u32(inr[1], vmvnq_u32(inw[1])),
        vorrq_u32(inr[2], vmvnq_u32(inw[2])),
        vorrq_u32(inr[3], vmvnq_u32(inw[3])),
    ];
    let all_idle = vandq_u32(vandq_u32(idle[0], idle[1]), vandq_u32(idle[2], idle[3]));
    if vminvq_u32(all_idle) != 0 {
        let big = vdupq_n_u32(u32::MAX);
        let m0 = vbslq_u32(inw[0], vminq_u32(i.r[0], vsubq_u32(wid[0], colv)), big);
        let m1 = vbslq_u32(inw[1], vminq_u32(i.r[1], vsubq_u32(wid[1], colv)), big);
        let m2 = vbslq_u32(inw[2], vminq_u32(i.r[2], vsubq_u32(wid[2], colv)), big);
        let m3 = vbslq_u32(inw[3], vminq_u32(i.r[3], vsubq_u32(wid[3], colv)), big);
        let min_all = vminvq_u32(vminq_u32(vminq_u32(m0, m1), vminq_u32(m2, m3)));
        let kk = (min_all as usize).min(lw - x);
        if kk > 0 {
            let kv = vdupq_n_u32(kk as u32);
            for g in 0..4 {
                i.r[g] = vsubq_u32(i.r[g], vandq_u32(kv, inw[g]));
            }
            for step_row in &mut out[x..x + kk] {
                *step_row = [0u8; NL];
            }
            i.w8 = zero8;
            i.xi += kk;
            return;
        }
    }

    let mut act = [zero; 4];
    for g in 0..4 {
        i.r[g] = vaddq_u32(i.r[g], inr[g]);
        act[g] = vbicq_u32(inw[g], inr[g]);
    }

    let (un8, unw8, une8) = if row > 0 {
        let n8 = vld1q_u8(&i.prev[x]);
        let nw8 = if x > 0 { vld1q_u8(&i.prev[x - 1]) } else { n8 };
        let x_next = (x + 1).min(lw - 1);
        let ne_raw = vld1q_u8(&i.prev[x_next]);
        let next_col = vdupq_n_u32((x + 1) as u32);
        let hm = [
            vcgtq_u32(wid[0], next_col),
            vcgtq_u32(wid[1], next_col),
            vcgtq_u32(wid[2], next_col),
            vcgtq_u32(wid[3], next_col),
        ];
        let hm8 = pack16_u8(t, hm);
        (n8, nw8, vbslq_u8(hm8, ne_raw, n8))
    } else {
        (zero8, zero8, zero8)
    };

    let uw8 = if x > 0 { i.w8 } else { zero8 };
    let bs_sat = match (x > 0, row > 0) {
        (true, true) => vqaddq_u8(uw8, un8),
        (true, false) => vqaddq_u8(uw8, uw8),
        (false, true) => vqaddq_u8(un8, un8),
        (false, false) => zero8,
    };
    let diag_sat = vqaddq_u8(unw8, une8);
    let act_sat = vqaddq_u8(vqaddq_u8(bs_sat, bs_sat), diag_sat);
    let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);

    let c1_8 = vdupq_n_u8(1);
    let c2_8 = vdupq_n_u8(2);
    let c4_8 = vdupq_n_u8(4);
    let cr4 = if let Some(cr) = i.cross {
        vandq_u8(vcgtq_u8(vld1q_u8(&cr[x]), c2_8), c4_8)
    } else {
        let c2_16 = vdupq_n_u16(2);
        let d_lo = vaddl_u8(vget_low_u8(unw8), vget_low_u8(une8));
        let d_hi = vaddl_high_u8(unw8, une8);
        let b_lo = vaddq_u16(vaddl_u8(vget_low_u8(uw8), vget_low_u8(un8)), c2_16);
        let b_hi = vaddq_u16(vaddl_high_u8(uw8, un8), c2_16);
        let gt8 = vcombine_u8(
            vmovn_u16(vcgtq_u16(d_lo, b_lo)),
            vmovn_u16(vcgtq_u16(d_hi, b_hi)),
        );
        vandq_u8(gt8, c4_8)
    };
    let sw2 = vandq_u8(vshlq_n_u8::<1>(uw8), c2_8);
    let sn1 = vandq_u8(un8, c1_8);
    let raw8 = vorrq_u8(vorrq_u8(act_sh3, cr4), vorrq_u8(sw2, sn1));

    let idx = idx_all::<LOG_M>(t, i.k.cmap, raw8, &i.x);
    let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
    token_update_masked4::<LOG_M>(t, &i.k, &e, &act, i.w, &mut i.wp, &mut i.x);
    let hi = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let w = if no_extra_bits(t, hi) {
        no_extra_masked4(t, &i.k, &mut i.r, &act, &e)
    } else {
        extra_phase_masked4(t, &i.k, i.w, &mut i.wp, &mut i.x, &mut i.r, &act, &e)
    };
    let w8 = pack16_u8(t, w);
    vst1q_u8(&mut out[x], w8);
    i.w8 = w8;
    i.xi = x + 1;
}

/// Out-of-line interior step when at least one lane is inside a zero run (`or_r != 0`).
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn step_inner_run<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    i: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u8; NL]],
) {
    let zero = vdupq_n_u32(0);
    let in_r = [
        vcgtq_u32(i.r[0], zero),
        vcgtq_u32(i.r[1], zero),
        vcgtq_u32(i.r[2], zero),
        vcgtq_u32(i.r[3], zero),
    ];
    let all_in_r = vandq_u32(vandq_u32(in_r[0], in_r[1]), vandq_u32(in_r[2], in_r[3]));
    if vminvq_u32(all_in_r) != 0 {
        step_slow::<LOG_M, TBL_LEN>(t, i, wid, lw, out);
        return;
    }
    let mut act = [zero; 4];
    for g in 0..4 {
        i.r[g] = vaddq_u32(i.r[g], in_r[g]);
        act[g] = vmvnq_u32(in_r[g]);
    }
    let x = i.xi;
    let raw8 = grid3res_inner_row_gt0_dyn(t, x, i.w8, i.prev, i.cross);
    let idx = idx_all::<LOG_M>(t, i.k.cmap, raw8, &i.x);
    let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
    token_update_masked4::<LOG_M>(t, &i.k, &e, &act, i.w, &mut i.wp, &mut i.x);
    let hi = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let w = if no_extra_bits(t, hi) {
        no_extra_masked4(t, &i.k, &mut i.r, &act, &e)
    } else {
        extra_phase_masked4(t, &i.k, i.w, &mut i.wp, &mut i.x, &mut i.r, &act, &e)
    };
    let w8 = pack16_u8(t, w);
    vst1q_u8(&mut out[x], w8);
    i.w8 = w8;
    i.xi = x + 1;
}

/// Out-of-line single-slot interior step (handles both all-active and run lanes).
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn step_inner_one_neon<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    i: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u8; NL]],
) {
    let or_r = vorrq_u32(vorrq_u32(i.r[0], i.r[1]), vorrq_u32(i.r[2], i.r[3]));
    if is_all_zero_u32(t, or_r) {
        let raw8 = grid3res_inner_row_gt0_dyn(t, i.xi, i.w8, i.prev, i.cross);
        let idx = idx_all::<LOG_M>(t, i.k.cmap, raw8, &i.x);
        let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
        finish_all4::<LOG_M, TBL_LEN>(t, i, &e, out);
    } else {
        step_inner_run::<LOG_M, TBL_LEN>(t, i, wid, lw, out);
    }
}

#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_inner_neon<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    a: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    inner_w: usize,
    out: &mut [[u8; NL]],
) {
    while a.xi < inner_w {
        let or_r = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
        if is_all_zero_u32(t, or_r) {
            let raw8 = grid3res_inner_row_gt0_dyn(t, a.xi, a.w8, a.prev, a.cross);
            let idx = idx_all::<LOG_M>(t, a.k.cmap, raw8, &a.x);
            let e = gather_all::<TBL_LEN>(t, a.dec, &idx);
            finish_all4::<LOG_M, TBL_LEN>(t, a, &e, out);
        } else {
            step_inner_run::<LOG_M, TBL_LEN>(t, a, wid, lw, out);
        }
    }
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row_neon<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    md: &DecModelV2,
    dec: &[u32; TBL_LEN],
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    let wid = ld4_arr(t, widths);
    let mut a = inst_neon(t, md, dec, words, st, prev, cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, out);
        }
        finish_neon(t, &a, st);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, out);
    }
    if cross.is_none() {
        while a.xi < inner_w {
            let or_r = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
            if is_all_zero_u32(t, or_r) {
                let raw8 = grid3res_inner_row_gt0_const::<false>(t, a.xi, a.w8, a.prev, None);
                let idx = idx_all::<LOG_M>(t, a.k.cmap, raw8, &a.x);
                let e = gather_all::<TBL_LEN>(t, a.dec, &idx);
                finish_all4::<LOG_M, TBL_LEN>(t, &mut a, &e, out);
            } else {
                step_inner_run::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, out);
            }
        }
    } else if a.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, inner_w, out);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, out);
    }
    finish_neon(t, &a, st);
}

/// Phase-interleaved 2-slot NEON row decoder (R' and B' sharing `cross = Some(G)`, or G and A).
/// Overlaps context computation and 32 table gathers across both slots under one zero-run branch.
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row2_neon<const LOG_M: i32, const TBL_LEN: usize, const HAS_CROSS: bool>(
    t: NeonToken,
    md: [&DecModelV2; 2],
    dec: [&[u32; TBL_LEN]; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneStateV2; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut [[u8; NL]]; 2],
) {
    let wid = ld4_arr(t, widths);
    let [sa, sb] = st;
    let [oa, ob] = out;
    let mut a = inst_neon(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
    let mut b = inst_neon(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, ob);
        }
        finish_neon(t, &a, sa);
        finish_neon(t, &b, sb);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, ob);
    }
    if a.xi < inner_w && b.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, HAS_CROSS, HAS_CROSS>(
            t, &mut a, &mut b, &wid, lw, inner_w, oa, ob,
        );
    }
    if a.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, inner_w, ob);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, ob);
    }
    finish_neon(t, &a, sa);
    finish_neon(t, &b, sb);
}

/// Finish a masked interior step given gathered `e[0..4]` and active mask `act[0..4]`.
#[attune(neon, import_intrinsics)]
fn finish_masked4<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    inst: &mut InstNeon<'_, '_, TBL_LEN>,
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
    out: &mut [[u8; NL]],
) {
    let x = inst.xi;
    token_update_masked4::<LOG_M>(t, &inst.k, e, act, inst.w, &mut inst.wp, &mut inst.x);
    let hi = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let w = if no_extra_bits(t, hi) {
        no_extra_masked4(t, &inst.k, &mut inst.r, act, e)
    } else {
        extra_phase_masked4(
            t,
            &inst.k,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.r,
            act,
            e,
        )
    };
    let w8 = pack16_u8(t, w);
    vst1q_u8(&mut out[x], w8);
    inst.w8 = w8;
    inst.xi = x + 1;
}

/// Returns true iff all 16 lanes of `r` are strictly positive (`> 0`).
#[attune(neon, import_intrinsics)]
fn all_in_run_v2(_t: NeonToken, r: &[uint32x4_t; 4]) -> bool {
    let zero = vdupq_n_u32(0);
    let a = vandq_u32(
        vandq_u32(vcgtq_u32(r[0], zero), vcgtq_u32(r[1], zero)),
        vandq_u32(vcgtq_u32(r[2], zero), vcgtq_u32(r[3], zero)),
    );
    vminvq_u32(a) != 0
}

/// Decrements active run counters and returns `act[0..4]` (`!in_run`).
#[attune(neon, import_intrinsics)]
fn step_run_mask_v2(_t: NeonToken, r: &mut [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    let zero = vdupq_n_u32(0);
    let mut act = [zero; 4];
    for g in 0..4 {
        let in_r = vcgtq_u32(r[g], zero);
        r[g] = vaddq_u32(r[g], in_r);
        act[g] = vmvnq_u32(in_r);
    }
    act
}

/// 2-way lockstep interior drain (`row > 0`, `xi < inner_w`) preserving overlapped
/// 32-lane gathers when 1 of 3 channels finishes early via all-lane run skips.
#[attune(neon, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_pair_neon<const LOG_M: i32, const TBL_LEN: usize, const CA: bool, const CB: bool>(
    t: NeonToken,
    a: &mut InstNeon<'_, '_, TBL_LEN>,
    b: &mut InstNeon<'_, '_, TBL_LEN>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    inner_w: usize,
    oa: &mut [[u8; NL]],
    ob: &mut [[u8; NL]],
) {
    while a.xi < inner_w && b.xi < inner_w {
        let or_a = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
        let or_b = vorrq_u32(vorrq_u32(b.r[0], b.r[1]), vorrq_u32(b.r[2], b.r[3]));
        if is_all_zero_u32(t, vorrq_u32(or_a, or_b)) {
            let raw_a = grid3res_inner_row_gt0_const::<CA>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<CB>(t, b.xi, b.w8, b.prev, b.cross);
            let idx_a = idx_all::<LOG_M>(t, a.k.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.k.cmap, raw_b, &b.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            finish_all4::<LOG_M, TBL_LEN>(t, a, &ea, oa);
            finish_all4::<LOG_M, TBL_LEN>(t, b, &eb, ob);
        } else if !all_in_run_v2(t, &a.r) && !all_in_run_v2(t, &b.r) {
            let act_a = step_run_mask_v2(t, &mut a.r);
            let act_b = step_run_mask_v2(t, &mut b.r);
            let raw_a = grid3res_inner_row_gt0_const::<CA>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<CB>(t, b.xi, b.w8, b.prev, b.cross);
            let idx_a = idx_all::<LOG_M>(t, a.k.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.k.cmap, raw_b, &b.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            finish_masked4::<LOG_M, TBL_LEN>(t, a, &act_a, &ea, oa);
            finish_masked4::<LOG_M, TBL_LEN>(t, b, &act_b, &eb, ob);
        } else {
            step_inner_one_neon::<LOG_M, TBL_LEN>(t, a, wid, lw, oa);
            step_inner_one_neon::<LOG_M, TBL_LEN>(t, b, wid, lw, ob);
        }
    }
}

/// Phase-interleaved 3-slot NEON row decoder: decodes `[R'(dy), B'(dy), G(dy+1)]`
/// (with `cross = [Some(G(dy)), Some(G(dy)), None]`) simultaneously so Green never
/// runs solo on interior rows `1..rows-1`.
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row3_neon<const LOG_M: i32, const TBL_LEN: usize>(
    t: NeonToken,
    md: [&DecModelV2; 3],
    dec: [&[u32; TBL_LEN]; 3],
    words: [&Words<'_>; 3],
    st: [&mut LaneStateV2; 3],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 3],
    prev: [&[[u8; NL]]; 3],
    cross: [Option<&[[u8; NL]]>; 3],
    out: [&mut [[u8; NL]]; 3],
) {
    let wid = ld4_arr(t, widths);
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    let [sa, sb, sc] = st;
    let [oa, ob, oc] = out;
    let mut a = inst_neon(t, md[0], dec[0], words[0], sa, prev[0], cross[0], rows[0]);
    let mut b = inst_neon(t, md[1], dec[1], words[1], sb, prev[1], cross[1], rows[1]);
    let mut c = inst_neon(t, md[2], dec[2], words[2], sc, prev[2], cross[2], rows[2]);

    if rows[0] == 0 || rows[1] == 0 || rows[2] == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, ob);
        }
        if rows[2] == 0 {
            while c.xi < lw {
                step_slow::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, oc);
            }
        } else {
            if c.xi < lw {
                step_slow::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, oc);
            }
            if c.xi < inner_w {
                drain_inner_neon::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, inner_w, oc);
            }
            while c.xi < lw {
                step_slow::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, oc);
            }
        }
        finish_neon(t, &a, sa);
        finish_neon(t, &b, sb);
        finish_neon(t, &c, sc);
        return;
    }

    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, ob);
    }
    if c.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, oc);
    }
    while a.xi < inner_w && b.xi < inner_w && c.xi < inner_w {
        let or_a = vorrq_u32(vorrq_u32(a.r[0], a.r[1]), vorrq_u32(a.r[2], a.r[3]));
        let or_b = vorrq_u32(vorrq_u32(b.r[0], b.r[1]), vorrq_u32(b.r[2], b.r[3]));
        let or_c = vorrq_u32(vorrq_u32(c.r[0], c.r[1]), vorrq_u32(c.r[2], c.r[3]));
        if is_all_zero_u32(t, vorrq_u32(vorrq_u32(or_a, or_b), or_c)) {
            let raw_a = grid3res_inner_row_gt0_const::<true>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<true>(t, b.xi, b.w8, b.prev, b.cross);
            let raw_c = grid3res_inner_row_gt0_const::<false>(t, c.xi, c.w8, c.prev, None);
            let idx_a = idx_all::<LOG_M>(t, a.k.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.k.cmap, raw_b, &b.x);
            let idx_c = idx_all::<LOG_M>(t, c.k.cmap, raw_c, &c.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            let ec = gather_all::<TBL_LEN>(t, c.dec, &idx_c);
            finish_all4::<LOG_M, TBL_LEN>(t, &mut a, &ea, oa);
            finish_all4::<LOG_M, TBL_LEN>(t, &mut b, &eb, ob);
            finish_all4::<LOG_M, TBL_LEN>(t, &mut c, &ec, oc);
        } else if !all_in_run_v2(t, &a.r) && !all_in_run_v2(t, &b.r) && !all_in_run_v2(t, &c.r) {
            // Keep 3-way overlapped gathers when only a subset of lanes are in runs.
            let act_a = step_run_mask_v2(t, &mut a.r);
            let act_b = step_run_mask_v2(t, &mut b.r);
            let act_c = step_run_mask_v2(t, &mut c.r);
            let raw_a = grid3res_inner_row_gt0_const::<true>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<true>(t, b.xi, b.w8, b.prev, b.cross);
            let raw_c = grid3res_inner_row_gt0_const::<false>(t, c.xi, c.w8, c.prev, None);
            let idx_a = idx_all::<LOG_M>(t, a.k.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, b.k.cmap, raw_b, &b.x);
            let idx_c = idx_all::<LOG_M>(t, c.k.cmap, raw_c, &c.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            let ec = gather_all::<TBL_LEN>(t, c.dec, &idx_c);
            finish_masked4::<LOG_M, TBL_LEN>(t, &mut a, &act_a, &ea, oa);
            finish_masked4::<LOG_M, TBL_LEN>(t, &mut b, &act_b, &eb, ob);
            finish_masked4::<LOG_M, TBL_LEN>(t, &mut c, &act_c, &ec, oc);
        } else {
            step_inner_one_neon::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, oa);
            step_inner_one_neon::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, ob);
            step_inner_one_neon::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, oc);
        }
    }
    if a.xi < inner_w && b.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, true, true>(t, &mut a, &mut b, &wid, lw, inner_w, oa, ob);
    }
    if a.xi < inner_w && c.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, true, false>(
            t, &mut a, &mut c, &wid, lw, inner_w, oa, oc,
        );
    }
    if b.xi < inner_w && c.xi < inner_w {
        drain_pair_neon::<LOG_M, TBL_LEN, true, false>(
            t, &mut b, &mut c, &wid, lw, inner_w, ob, oc,
        );
    }
    if a.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, inner_w, ob);
    }
    if c.xi < inner_w {
        drain_inner_neon::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, inner_w, oc);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut a, &wid, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut b, &wid, lw, ob);
    }
    while c.xi < lw {
        step_slow::<LOG_M, TBL_LEN>(t, &mut c, &wid, lw, oc);
    }
    finish_neon(t, &a, sa);
    finish_neon(t, &b, sb);
    finish_neon(t, &c, sc);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_row_neon_dispatch(
    t: NeonToken,
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    match &md.dec {
        DecTableV2::M8(dec) => decode_row_neon::<8, TBL_LEN_M8>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
        DecTableV2::M9(dec) => decode_row_neon::<9, TBL_LEN_M9>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_row2_neon_dispatch(
    t: NeonToken,
    md: [&DecModelV2; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneStateV2; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut [[u8; NL]]; 2],
) {
    macro_rules! go2 {
        ($lm:expr, $len:expr, $d0:expr, $d1:expr) => {{
            if cross.is_some() {
                decode_row2_neon::<$lm, $len, true>(
                    t,
                    md,
                    [$d0, $d1],
                    words,
                    st,
                    widths,
                    lw,
                    row,
                    prev,
                    cross,
                    out,
                );
            } else {
                decode_row2_neon::<$lm, $len, false>(
                    t,
                    md,
                    [$d0, $d1],
                    words,
                    st,
                    widths,
                    lw,
                    row,
                    prev,
                    None,
                    out,
                );
            }
        }};
    }
    match &md[0].dec {
        DecTableV2::M8(d0) => go2!(8, TBL_LEN_M8, d0, md[1].dec.as_m8()),
        DecTableV2::M9(d0) => go2!(9, TBL_LEN_M9, d0, md[1].dec.as_m9()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_row3_neon_dispatch(
    t: NeonToken,
    md: [&DecModelV2; 3],
    words: [&Words<'_>; 3],
    st: [&mut LaneStateV2; 3],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 3],
    prev: [&[[u8; NL]]; 3],
    cross: [Option<&[[u8; NL]]>; 3],
    out: [&mut [[u8; NL]]; 3],
) {
    match &md[0].dec {
        DecTableV2::M8(d0) => decode_row3_neon::<8, TBL_LEN_M8>(
            t,
            md,
            [d0, md[1].dec.as_m8(), md[2].dec.as_m8()],
            words,
            st,
            widths,
            lw,
            rows,
            prev,
            cross,
            out,
        ),
        DecTableV2::M9(d0) => decode_row3_neon::<9, TBL_LEN_M9>(
            t,
            md,
            [d0, md[1].dec.as_m9(), md[2].dec.as_m9()],
            words,
            st,
            widths,
            lw,
            rows,
            prev,
            cross,
            out,
        ),
    }
}
