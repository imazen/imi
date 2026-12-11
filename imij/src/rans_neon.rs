//! aarch64 NEON row decoder for v1 rANS (`#![forbid(unsafe_code)]`), bit-identical
//! to [`crate::rans::decode_row_scalar`].
//!
//! Carries the 16 interleaved lanes in four `uint32x4_t` quarters, computes
//! `class_of(sum)` directly via integer `vclzq_u32` (no float conversion),
//! gathers decode entries via 64-bit pair lane extracts (half the cross-domain
//! `UMOV`/`FMOV` moves, zero stack traffic), refills all four quarters from a
//! single 32-byte `Words::chunk` via `vqtbl2q_u8` + `vsliq_n_u32` with zero
//! `ADDV`/`UMAXV` reductions, and phase-interleaves 2-slot and 3-slot rows so
//! all 32 or 48 table gathers overlap in the out-of-order core.

use crate::rans::{DecModel, LaneState, NL, RANS_L, TABLE, Words};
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

/// Per-row model constants, in registers.
#[derive(Clone, Copy)]
struct K {
    cmapv: uint8x16_t,
    vt: uint32x4_t,
    vtm1: uint32x4_t,
    dlim_v: uint32x4_t,
    dlim_r: uint32x4_t,
    mpow: uint32x4_t,
    mmask: uint32x4_t,
    m1248_8: uint8x16_t,
    rans_l: uint32x4_t,
}

/// One row decode in flight: lane state and west terms as four quarters.
struct Inst<'a, 'w> {
    k: K,
    dec: &'a [u32; TABLE],
    w: &'a Words<'w>,
    prev: &'a [[u16; NL]],
    cross: Option<&'a [[u16; NL]]>,
    x: [uint32x4_t; 4],
    run: [uint32x4_t; 4],
    west: [uint32x4_t; 4],
    wp: usize,
    xi: usize,
    row: usize,
}

#[attune(neon, import_intrinsics)]
fn st4(_t: NeonToken, a: &mut [u32; 4], v: uint32x4_t) {
    vst1q_u32(a, v);
}

/// Loads all 16 u16 values of a step into four widened `uint32x4_t` quarters.
#[attune(neon, import_intrinsics)]
fn ld16_all(_t: NeonToken, p: &[u16; NL]) -> [uint32x4_t; 4] {
    let [lo_a, hi_a] = bytemuck::cast_ref::<[u16; NL], [[u16; 8]; 2]>(p);
    let lo = vld1q_u16(lo_a);
    let hi = vld1q_u16(hi_a);
    [
        vmovl_u16(vget_low_u16(lo)),
        vmovl_high_u16(lo),
        vmovl_u16(vget_low_u16(hi)),
        vmovl_high_u16(hi),
    ]
}

/// Stores four `uint32x4_t` quarters (values <= u16::MAX) into one 16-lane step.
#[attune(neon, import_intrinsics)]
fn st16_all(_t: NeonToken, dst: &mut [u16; NL], v: [uint32x4_t; 4]) {
    let [lo_d, hi_d] = bytemuck::cast_mut::<[u16; NL], [[u16; 8]; 2]>(dst);
    let lo = vcombine_u16(vmovn_u32(v[0]), vmovn_u32(v[1]));
    let hi = vcombine_u16(vmovn_u32(v[2]), vmovn_u32(v[3]));
    vst1q_u16(lo_d, lo);
    vst1q_u16(hi_d, hi);
}

/// Fast zero check without `UMAXV` latency: 1 `ORR` + 1 `UMOV`.
#[attune(neon, import_intrinsics)]
fn is_all_zero_u32(_t: NeonToken, v: uint32x4_t) -> bool {
    let r = vorr_u32(vget_low_u32(v), vget_high_u32(v));
    vget_lane_u64::<0>(vreinterpret_u64_u32(r)) == 0
}

/// Fast check that no lane in `hi` has extra-bits count (`bits 28..31`) set.
#[attune(neon, import_intrinsics)]
fn no_extra_bits(_t: NeonToken, hi: uint32x4_t) -> bool {
    let r = vorr_u32(vget_low_u32(hi), vget_high_u32(hi));
    (vget_lane_u64::<0>(vreinterpret_u64_u32(r)) & 0xF000_0000_F000_0000) == 0
}

/// Branchless single-chunk refill of all 4 quarters (zero `ADDV`, 1 `Words::chunk`).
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

/// Computes all 16 lanes' table indices via integer `vclzq_u32` + `vqtbl1q_u8`.
#[attune(neon, import_intrinsics)]
fn idx_all(
    _t: NeonToken,
    cmapv: uint8x16_t,
    x: &[uint32x4_t; 4],
    sum: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let c32 = vdupq_n_u32(32);
    let c17 = vdupq_n_u32(17);
    let cls: [uint32x4_t; 4] = [
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[0]), c17)),
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[1]), c17)),
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[2]), c17)),
        vsubq_u32(c32, vmaxq_u32(vclzq_u32(sum[3]), c17)),
    ];
    let c01 = vcombine_u16(vmovn_u32(cls[0]), vmovn_u32(cls[1]));
    let c23 = vcombine_u16(vmovn_u32(cls[2]), vmovn_u32(cls[3]));
    let c_all = vcombine_u8(vmovn_u16(c01), vmovn_u16(c23));
    let ctx_all = vandq_u8(vqtbl1q_u8(cmapv, c_all), vdupq_n_u8(3));
    let lo16 = vmovl_u8(vget_low_u8(ctx_all));
    let hi16 = vmovl_high_u8(ctx_all);
    let c1023 = vdupq_n_u32(1023);
    [
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_u16(vget_low_u16(lo16))),
            vandq_u32(x[0], c1023),
        ),
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_high_u16(lo16)),
            vandq_u32(x[1], c1023),
        ),
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_u16(vget_low_u16(hi16))),
            vandq_u32(x[2], c1023),
        ),
        vorrq_u32(
            vshlq_n_u32::<10>(vmovl_high_u16(hi16)),
            vandq_u32(x[3], c1023),
        ),
    ]
}

/// Gathers 4 decode entries for one quarter via 64-bit pair lane extracts
/// (halves cross-domain `UMOV`/`FMOV` moves, zero stack traffic).
#[attune(neon, import_intrinsics)]
fn gather_quarter(_t: NeonToken, dec: &[u32; TABLE], idx: uint32x4_t) -> uint32x4_t {
    const MASK: usize = TABLE - 1;
    if cfg!(target_endian = "little") {
        let idx64 = vreinterpretq_u64_u32(idx);
        let p0 = vgetq_lane_u64::<0>(idx64);
        let p1 = vgetq_lane_u64::<1>(idx64);
        let e0 = dec[(p0 as usize) & MASK] as u64;
        let e1 = dec[((p0 >> 32) as usize) & MASK] as u64;
        let e2 = dec[(p1 as usize) & MASK] as u64;
        let e3 = dec[((p1 >> 32) as usize) & MASK] as u64;
        vreinterpretq_u32_u64(vcombine_u64(
            vcreate_u64(e0 | (e1 << 32)),
            vcreate_u64(e2 | (e3 << 32)),
        ))
    } else {
        vld1q_u32(&[
            dec[vgetq_lane_u32::<0>(idx) as usize & MASK],
            dec[vgetq_lane_u32::<1>(idx) as usize & MASK],
            dec[vgetq_lane_u32::<2>(idx) as usize & MASK],
            dec[vgetq_lane_u32::<3>(idx) as usize & MASK],
        ])
    }
}

/// Gathers 16 decode entries across four quarters.
#[attune(neon, import_intrinsics)]
fn gather_all(t: NeonToken, dec: &[u32; TABLE], idx: &[uint32x4_t; 4]) -> [uint32x4_t; 4] {
    [
        gather_quarter(t, dec, idx[0]),
        gather_quarter(t, dec, idx[1]),
        gather_quarter(t, dec, idx[2]),
        gather_quarter(t, dec, idx[3]),
    ]
}

/// rANS state advance across all four quarters (masked).
#[attune(neon, import_intrinsics)]
fn token_update4(
    t: NeonToken,
    k: &K,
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
        let nx = vmlaq_u32(bias, f, vshrq_n_u32::<10>(x[g]));
        xx[g] = vbslq_u32(act[g], nx, x[g]);
        need[g] = vandq_u32(act[g], vcltq_u32(xx[g], k.rans_l));
    }
    refill4(t, &xx, &need, k.m1248_8, w, wp, x);
}

/// rANS state advance across all four quarters when all 16 lanes are active.
#[attune(neon, import_intrinsics)]
fn token_update_all4(
    t: NeonToken,
    k: &K,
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
        nx[g] = vmlaq_u32(bias, f, vshrq_n_u32::<10>(x[g]));
        need[g] = vcltq_u32(nx[g], k.rans_l);
    }
    refill4(t, &nx, &need, k.m1248_8, w, wp, x);
}

/// Extra-bits phase + emit across all four quarters (masked).
#[attune(neon, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn extra_phase4(
    t: NeonToken,
    k: &K,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [uint32x4_t; 4],
    run: &mut [uint32x4_t; 4],
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let one = vdupq_n_u32(1);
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
    let m255 = vdupq_n_u32(255);
    let mut out = [one; 4];
    for g in 0..4 {
        let sym = vandq_u32(vshrq_n_u32::<20>(e[g]), m255);
        let is_run = vcgtq_s32(vreinterpretq_s32_u32(sym), vreinterpretq_s32_u32(k.vtm1));
        let tt = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let dlim = vbslq_u32(is_run, k.dlim_r, k.dlim_v);
        let direct = vcgtq_s32(vreinterpretq_s32_u32(dlim), vreinterpretq_s32_u32(tt));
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

/// Extra-bits phase + emit across all four quarters when all 16 lanes are active.
#[attune(neon, import_intrinsics)]
fn extra_phase_all4(
    t: NeonToken,
    k: &K,
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [uint32x4_t; 4],
    run: &mut [uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let one = vdupq_n_u32(1);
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
    let m255 = vdupq_n_u32(255);
    let mut out = [one; 4];
    for g in 0..4 {
        let sym = vandq_u32(vshrq_n_u32::<20>(e[g]), m255);
        let is_run = vcgtq_s32(vreinterpretq_s32_u32(sym), vreinterpretq_s32_u32(k.vtm1));
        let tt = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let dlim = vbslq_u32(is_run, k.dlim_r, k.dlim_v);
        let direct = vcgtq_s32(vreinterpretq_s32_u32(dlim), vreinterpretq_s32_u32(tt));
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

/// Emit when no active lane has extra bits (masked).
#[attune(neon, import_intrinsics)]
fn no_extra4(
    _t: NeonToken,
    k: &K,
    run: &mut [uint32x4_t; 4],
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let m255 = vdupq_n_u32(255);
    let mut out = [e[0]; 4];
    for g in 0..4 {
        let sym = vandq_u32(vshrq_n_u32::<20>(e[g]), m255);
        let is_run = vcgtq_s32(vreinterpretq_s32_u32(sym), vreinterpretq_s32_u32(k.vtm1));
        let u = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let run_now = vandq_u32(act[g], is_run);
        run[g] = vbslq_u32(run_now, u, run[g]);
        out[g] = vbicq_u32(vandq_u32(act[g], u), run_now);
    }
    out
}

/// Emit when all 16 lanes are active and have `nb == 0`.
#[attune(neon, import_intrinsics)]
fn no_extra_all4(
    _t: NeonToken,
    k: &K,
    run: &mut [uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let mut out = [e[0]; 4];
    for g in 0..4 {
        let sym = vshrq_n_u32::<20>(e[g]);
        let is_run = vcgtq_s32(vreinterpretq_s32_u32(sym), vreinterpretq_s32_u32(k.vtm1));
        let u = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        run[g] = vandq_u32(is_run, u);
        out[g] = vbicq_u32(u, is_run);
    }
    out
}

#[attune(neon, import_intrinsics)]
fn context_sum(t: NeonToken, i: &Inst<'_, '_>, x: usize) -> [uint32x4_t; 4] {
    let zero = vdupq_n_u32(0);
    let mut s = if i.row > 0 {
        let n = ld16_all(t, &i.prev[x]);
        if x > 0 {
            [
                vaddq_u32(i.west[0], n[0]),
                vaddq_u32(i.west[1], n[1]),
                vaddq_u32(i.west[2], n[2]),
                vaddq_u32(i.west[3], n[3]),
            ]
        } else {
            [
                vaddq_u32(n[0], n[0]),
                vaddq_u32(n[1], n[1]),
                vaddq_u32(n[2], n[2]),
                vaddq_u32(n[3], n[3]),
            ]
        }
    } else if x > 0 {
        [
            vaddq_u32(i.west[0], i.west[0]),
            vaddq_u32(i.west[1], i.west[1]),
            vaddq_u32(i.west[2], i.west[2]),
            vaddq_u32(i.west[3], i.west[3]),
        ]
    } else {
        [zero; 4]
    };
    if let Some(cr) = i.cross {
        let c = ld16_all(t, &cr[x]);
        for g in 0..4 {
            s[g] = vaddq_u32(s[g], c[g]);
        }
    }
    s
}

/// Fast interior (`row > 0`, `x > 0`) context sum with zero runtime `row`/`x` branches.
#[attune(neon, import_intrinsics)]
fn context_sum_inner<const HAS_CROSS: bool>(
    t: NeonToken,
    i: &Inst<'_, '_>,
    x: usize,
) -> [uint32x4_t; 4] {
    let n = ld16_all(t, &i.prev[x]);
    if HAS_CROSS {
        let c = ld16_all(t, &i.cross.unwrap()[x]);
        [
            vaddq_u32(vaddq_u32(i.west[0], n[0]), c[0]),
            vaddq_u32(vaddq_u32(i.west[1], n[1]), c[1]),
            vaddq_u32(vaddq_u32(i.west[2], n[2]), c[2]),
            vaddq_u32(vaddq_u32(i.west[3], n[3]), c[3]),
        ]
    } else {
        [
            vaddq_u32(i.west[0], n[0]),
            vaddq_u32(i.west[1], n[1]),
            vaddq_u32(i.west[2], n[2]),
            vaddq_u32(i.west[3], n[3]),
        ]
    }
}

/// Finish an all-active step given gathered `e[0..4]`.
#[attune(neon, import_intrinsics)]
fn finish_all4(t: NeonToken, inst: &mut Inst<'_, '_>, e: &[uint32x4_t; 4], out: &mut [[u16; NL]]) {
    let x = inst.xi;
    token_update_all4(t, &inst.k, e, inst.w, &mut inst.wp, &mut inst.x);
    let hi = vorrq_u32(vorrq_u32(e[0], e[1]), vorrq_u32(e[2], e[3]));
    let u = if no_extra_bits(t, hi) {
        no_extra_all4(t, &inst.k, &mut inst.run, e)
    } else {
        extra_phase_all4(
            t,
            &inst.k,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.run,
            e,
        )
    };
    st16_all(t, &mut out[x], u);
    inst.west = u;
    inst.xi = x + 1;
}

/// General step when some lane is past its width or all 16 lanes are in runs.
#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_slow(
    t: NeonToken,
    i: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u16; NL]],
) {
    let zero = vdupq_n_u32(0);
    let x = i.xi;
    let colv = vdupq_n_u32(x as u32);
    let inw: [uint32x4_t; 4] = core::array::from_fn(|g| {
        vcgtq_s32(vreinterpretq_s32_u32(wid[g]), vreinterpretq_s32_u32(colv))
    });
    let busy: [uint32x4_t; 4] = core::array::from_fn(|g| {
        vorrq_u32(
            vcgtq_s32(vreinterpretq_s32_u32(i.run[g]), vdupq_n_s32(0)),
            vmvnq_u32(inw[g]),
        )
    });
    let all_busy = vandq_u32(vandq_u32(busy[0], busy[1]), vandq_u32(busy[2], busy[3]));
    if vminvq_u32(all_busy) != 0 {
        let big = vdupq_n_u32(i32::MAX as u32);
        let mut m = big;
        for g in 0..4 {
            m = vminq_u32(
                m,
                vbslq_u32(inw[g], vminq_u32(i.run[g], vsubq_u32(wid[g], colv)), big),
            );
        }
        let kk = (vminvq_u32(m) as usize).min(lw - x);
        if kk > 0 {
            let kv = vdupq_n_u32(kk as u32);
            for g in 0..4 {
                i.run[g] = vsubq_u32(i.run[g], vandq_u32(kv, inw[g]));
                i.west[g] = zero;
            }
            for step_row in &mut out[x..x + kk] {
                *step_row = [0u16; NL];
            }
            i.xi += kk;
            return;
        }
    }
    let s = context_sum(t, i, x);
    let mut act = [zero; 4];
    for g in 0..4 {
        let in_run = vandq_u32(
            vcgtq_s32(vreinterpretq_s32_u32(i.run[g]), vdupq_n_s32(0)),
            inw[g],
        );
        i.run[g] = vaddq_u32(i.run[g], in_run);
        act[g] = vbicq_u32(inw[g], in_run);
    }
    let idx = idx_all(t, i.k.cmapv, &i.x, &s);
    let e = gather_all(t, i.dec, &idx);
    token_update4(t, &i.k, &e, &act, i.w, &mut i.wp, &mut i.x);
    let any_nb = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let u = if no_extra_bits(t, any_nb) {
        no_extra4(t, &i.k, &mut i.run, &act, &e)
    } else {
        extra_phase4(t, &i.k, i.w, &mut i.wp, &mut i.x, &mut i.run, &act, &e)
    };
    st16_all(t, &mut out[x], u);
    i.west = u;
    i.xi = x + 1;
}

/// Out-of-line single-slot step when at least one lane is in a zero run.
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn step_inw_run(
    t: NeonToken,
    i: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u16; NL]],
) {
    let in_r: [uint32x4_t; 4] = [
        vcgtq_s32(vreinterpretq_s32_u32(i.run[0]), vdupq_n_s32(0)),
        vcgtq_s32(vreinterpretq_s32_u32(i.run[1]), vdupq_n_s32(0)),
        vcgtq_s32(vreinterpretq_s32_u32(i.run[2]), vdupq_n_s32(0)),
        vcgtq_s32(vreinterpretq_s32_u32(i.run[3]), vdupq_n_s32(0)),
    ];
    let all_r = vandq_u32(vandq_u32(in_r[0], in_r[1]), vandq_u32(in_r[2], in_r[3]));
    if vminvq_u32(all_r) != 0 {
        step_slow(t, i, wid, lw, out);
        return;
    }
    let x = i.xi;
    let s = context_sum(t, i, x);
    let mut act = [vdupq_n_u32(0); 4];
    for g in 0..4 {
        i.run[g] = vaddq_u32(i.run[g], in_r[g]);
        act[g] = vmvnq_u32(in_r[g]);
    }
    let idx = idx_all(t, i.k.cmapv, &i.x, &s);
    let e = gather_all(t, i.dec, &idx);
    token_update4(t, &i.k, &e, &act, i.w, &mut i.wp, &mut i.x);
    let any_nb = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let u = if no_extra_bits(t, any_nb) {
        no_extra4(t, &i.k, &mut i.run, &act, &e)
    } else {
        extra_phase4(t, &i.k, i.w, &mut i.wp, &mut i.x, &mut i.run, &act, &e)
    };
    st16_all(t, &mut out[x], u);
    i.west = u;
    i.xi = x + 1;
}

#[attune(neon, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_inw_one(
    t: NeonToken,
    i: &mut Inst<'_, '_>,
    wid: &[uint32x4_t; 4],
    lw: usize,
    out: &mut [[u16; NL]],
) {
    let any_run = vorrq_u32(vorrq_u32(i.run[0], i.run[1]), vorrq_u32(i.run[2], i.run[3]));
    if is_all_zero_u32(t, any_run) {
        let s = context_sum(t, i, i.xi);
        let idx = idx_all(t, i.k.cmapv, &i.x, &s);
        let e = gather_all(t, i.dec, &idx);
        finish_all4(t, i, &e, out);
    } else {
        step_inw_run(t, i, wid, lw, out);
    }
}

/// Loads `st` into an `Inst`.
#[attune(neon, import_intrinsics)]
fn inst<'a, 'w>(
    _t: NeonToken,
    md: &'a DecModel,
    w: &'a Words<'w>,
    st: &LaneState,
    prev: &'a [[u16; NL]],
    cross: Option<&'a [[u16; NL]]>,
    row: usize,
) -> Inst<'a, 'w> {
    let [x0, x1, x2, x3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(&st.x);
    let [r0, r1, r2, r3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(&st.run);
    Inst {
        k: K {
            cmapv: vld1q_u8(&md.ctx_map),
            vt: vdupq_n_u32(md.vt),
            vtm1: vdupq_n_u32(md.vt.wrapping_sub(1)),
            dlim_v: vdupq_n_u32(1 << md.k),
            dlim_r: vdupq_n_u32(1 << md.kr),
            mpow: vdupq_n_u32(1 << md.m),
            mmask: vdupq_n_u32((1 << md.m) - 1),
            m1248_8: vld1q_u8(&M1248_BYTES),
            rans_l: vdupq_n_u32(RANS_L),
        },
        dec: &md.dec,
        w,
        prev,
        cross,
        x: [vld1q_u32(x0), vld1q_u32(x1), vld1q_u32(x2), vld1q_u32(x3)],
        run: [vld1q_u32(r0), vld1q_u32(r1), vld1q_u32(r2), vld1q_u32(r3)],
        west: [vdupq_n_u32(0); 4],
        wp: st.wp,
        xi: 0,
        row,
    }
}

/// Writes `st` back from an `Inst`.
#[attune(neon, import_intrinsics)]
fn finish(t: NeonToken, i: &Inst<'_, '_>, st: &mut LaneState) {
    let [x0, x1, x2, x3] = bytemuck::cast_mut::<[u32; NL], [[u32; 4]; 4]>(&mut st.x);
    let [r0, r1, r2, r3] = bytemuck::cast_mut::<[u32; NL], [[u32; 4]; 4]>(&mut st.run);
    st4(t, x0, i.x[0]);
    st4(t, x1, i.x[1]);
    st4(t, x2, i.x[2]);
    st4(t, x3, i.x[3]);
    st4(t, r0, i.run[0]);
    st4(t, r1, i.run[1]);
    st4(t, r2, i.run[2]);
    st4(t, r3, i.run[3]);
    st.wp = i.wp;
}

/// NEON row decoder; bit-identical to [`crate::rans::decode_row_scalar`].
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row(
    t: NeonToken,
    md: &DecModel,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[u16],
    cross: Option<&[u16]>,
    out: &mut [u16],
) {
    let [w0, w1, w2, w3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(widths);
    let wid = [vld1q_u32(w0), vld1q_u32(w1), vld1q_u32(w2), vld1q_u32(w3)];
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let prev_c = if row > 0 {
        &prev.as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let cross_c = cross.map(|c| &c.as_chunks::<NL>().0[..lw]);
    let out_c = &mut out.as_chunks_mut::<NL>().0[..lw];
    let mut a = inst(t, md, words, st, prev_c, cross_c, row);
    if row > 0 && a.xi < min_w {
        step_inw_one(t, &mut a, &wid, lw, out_c);
        if cross_c.is_some() {
            while a.xi < min_w {
                let any_run =
                    vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
                if is_all_zero_u32(t, any_run) {
                    let s = context_sum_inner::<true>(t, &a, a.xi);
                    let idx = idx_all(t, a.k.cmapv, &a.x, &s);
                    let e = gather_all(t, a.dec, &idx);
                    finish_all4(t, &mut a, &e, out_c);
                } else {
                    step_inw_run(t, &mut a, &wid, lw, out_c);
                }
            }
        } else {
            while a.xi < min_w {
                let any_run =
                    vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
                if is_all_zero_u32(t, any_run) {
                    let s = context_sum_inner::<false>(t, &a, a.xi);
                    let idx = idx_all(t, a.k.cmapv, &a.x, &s);
                    let e = gather_all(t, a.dec, &idx);
                    finish_all4(t, &mut a, &e, out_c);
                } else {
                    step_inw_run(t, &mut a, &wid, lw, out_c);
                }
            }
        }
    } else {
        while a.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, out_c);
        }
    }
    while a.xi < lw {
        step_slow(t, &mut a, &wid, lw, out_c);
    }
    finish(t, &a, st);
}

/// Phase-interleaved 2-slot NEON row decoder: overlaps all 32 gathers across both slots.
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row2(
    t: NeonToken,
    md: [&DecModel; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 2],
    prev: [&[u16]; 2],
    cross: [Option<&[u16]>; 2],
    out: [&mut [u16]; 2],
) {
    let [w0, w1, w2, w3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(widths);
    let wid = [vld1q_u32(w0), vld1q_u32(w1), vld1q_u32(w2), vld1q_u32(w3)];
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let [sa, sb] = st;
    let [oa, ob] = out;
    let pa_c = if rows[0] > 0 {
        &prev[0].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let pb_c = if rows[1] > 0 {
        &prev[1].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let ca_c = cross[0].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let cb_c = cross[1].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let oa_c = &mut oa.as_chunks_mut::<NL>().0[..lw];
    let ob_c = &mut ob.as_chunks_mut::<NL>().0[..lw];
    let mut a = inst(t, md[0], words[0], sa, pa_c, ca_c, rows[0]);
    let mut b = inst(t, md[1], words[1], sb, pb_c, cb_c, rows[1]);
    if rows[0] > 0 && rows[1] > 0 {
        if a.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, oa_c);
        }
        if b.xi < min_w {
            step_inw_one(t, &mut b, &wid, lw, ob_c);
        }
        let ha = ca_c.is_some();
        let hb = cb_c.is_some();
        while a.xi < min_w && b.xi < min_w {
            let or_a = vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
            let or_b = vorrq_u32(vorrq_u32(b.run[0], b.run[1]), vorrq_u32(b.run[2], b.run[3]));
            if is_all_zero_u32(t, vorrq_u32(or_a, or_b)) {
                let sa_s = if ha {
                    context_sum_inner::<true>(t, &a, a.xi)
                } else {
                    context_sum_inner::<false>(t, &a, a.xi)
                };
                let sb_s = if hb {
                    context_sum_inner::<true>(t, &b, b.xi)
                } else {
                    context_sum_inner::<false>(t, &b, b.xi)
                };
                let idx_a = idx_all(t, a.k.cmapv, &a.x, &sa_s);
                let idx_b = idx_all(t, b.k.cmapv, &b.x, &sb_s);
                let ea = gather_all(t, a.dec, &idx_a);
                let eb = gather_all(t, b.dec, &idx_b);
                finish_all4(t, &mut a, &ea, oa_c);
                finish_all4(t, &mut b, &eb, ob_c);
            } else {
                step_inw_one(t, &mut a, &wid, lw, oa_c);
                step_inw_one(t, &mut b, &wid, lw, ob_c);
            }
        }
    } else {
        while a.xi < min_w && b.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, oa_c);
            step_inw_one(t, &mut b, &wid, lw, ob_c);
        }
    }
    while a.xi < min_w {
        step_inw_one(t, &mut a, &wid, lw, oa_c);
    }
    while b.xi < min_w {
        step_inw_one(t, &mut b, &wid, lw, ob_c);
    }
    while a.xi < lw {
        step_slow(t, &mut a, &wid, lw, oa_c);
    }
    while b.xi < lw {
        step_slow(t, &mut b, &wid, lw, ob_c);
    }
    finish(t, &a, sa);
    finish(t, &b, sb);
}

/// Finish one masked interior step given gathered `e[0..4]` and active mask `act[0..4]`.
#[attune(neon, import_intrinsics)]
fn finish_masked4(
    t: NeonToken,
    inst: &mut Inst<'_, '_>,
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
    out: &mut [[u16; NL]],
) {
    let x = inst.xi;
    token_update4(t, &inst.k, e, act, inst.w, &mut inst.wp, &mut inst.x);
    let any_nb = vorrq_u32(
        vorrq_u32(vandq_u32(e[0], act[0]), vandq_u32(e[1], act[1])),
        vorrq_u32(vandq_u32(e[2], act[2]), vandq_u32(e[3], act[3])),
    );
    let u = if no_extra_bits(t, any_nb) {
        no_extra4(t, &inst.k, &mut inst.run, act, e)
    } else {
        extra_phase4(
            t,
            &inst.k,
            inst.w,
            &mut inst.wp,
            &mut inst.x,
            &mut inst.run,
            act,
            e,
        )
    };
    st16_all(t, &mut out[x], u);
    inst.west = u;
    inst.xi = x + 1;
}

/// Checks if all 16 lanes of `run` are strictly positive (`> 0`).
#[attune(neon, import_intrinsics)]
fn all_in_run(_t: NeonToken, run: &[uint32x4_t; 4]) -> bool {
    let z = vdupq_n_s32(0);
    let a = vandq_u32(
        vandq_u32(
            vcgtq_s32(vreinterpretq_s32_u32(run[0]), z),
            vcgtq_s32(vreinterpretq_s32_u32(run[1]), z),
        ),
        vandq_u32(
            vcgtq_s32(vreinterpretq_s32_u32(run[2]), z),
            vcgtq_s32(vreinterpretq_s32_u32(run[3]), z),
        ),
    );
    vminvq_u32(a) != 0
}

/// Decrements active run counters and returns `act[0..4]` (`!in_run`).
#[attune(neon, import_intrinsics)]
fn step_run_mask(_t: NeonToken, run: &mut [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    let z = vdupq_n_s32(0);
    let mut act = [vdupq_n_u32(0); 4];
    for g in 0..4 {
        let in_r = vcgtq_s32(vreinterpretq_s32_u32(run[g]), z);
        run[g] = vaddq_u32(run[g], in_r);
        act[g] = vmvnq_u32(in_r);
    }
    act
}

/// Phase-interleaved 3-slot NEON row decoder: overlaps all 48 gathers across
/// 3 channels simultaneously with single-chunk branchless refills and zero `ADDV`/`UMAXV`.
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_row3(
    t: NeonToken,
    md: [&DecModel; 3],
    words: [&Words<'_>; 3],
    st: [&mut LaneState; 3],
    widths: &[u32; NL],
    lw: usize,
    rows: [usize; 3],
    prev: [&[u16]; 3],
    cross: [Option<&[u16]>; 3],
    out: [&mut [u16]; 3],
) {
    let [w0, w1, w2, w3] = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(widths);
    let wid = [vld1q_u32(w0), vld1q_u32(w1), vld1q_u32(w2), vld1q_u32(w3)];
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let [sa, sb, sc] = st;
    let [oa, ob, oc] = out;
    let pa_c = if rows[0] > 0 {
        &prev[0].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let pb_c = if rows[1] > 0 {
        &prev[1].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let pc_c = if rows[2] > 0 {
        &prev[2].as_chunks::<NL>().0[..lw]
    } else {
        &[]
    };
    let ca_c = cross[0].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let cb_c = cross[1].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let cc_c = cross[2].map(|c| &c.as_chunks::<NL>().0[..lw]);
    let oa_c = &mut oa.as_chunks_mut::<NL>().0[..lw];
    let ob_c = &mut ob.as_chunks_mut::<NL>().0[..lw];
    let oc_c = &mut oc.as_chunks_mut::<NL>().0[..lw];
    let mut a = inst(t, md[0], words[0], sa, pa_c, ca_c, rows[0]);
    let mut b = inst(t, md[1], words[1], sb, pb_c, cb_c, rows[1]);
    let mut c = inst(t, md[2], words[2], sc, pc_c, cc_c, rows[2]);

    if rows[0] > 0 && rows[1] > 0 && rows[2] > 0 {
        if a.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, oa_c);
        }
        if b.xi < min_w {
            step_inw_one(t, &mut b, &wid, lw, ob_c);
        }
        if c.xi < min_w {
            step_inw_one(t, &mut c, &wid, lw, oc_c);
        }
        let ha = ca_c.is_some();
        let hb = cb_c.is_some();
        let hc = cc_c.is_some();
        while a.xi < min_w && b.xi < min_w && c.xi < min_w {
            let or_a = vorrq_u32(vorrq_u32(a.run[0], a.run[1]), vorrq_u32(a.run[2], a.run[3]));
            let or_b = vorrq_u32(vorrq_u32(b.run[0], b.run[1]), vorrq_u32(b.run[2], b.run[3]));
            let or_c = vorrq_u32(vorrq_u32(c.run[0], c.run[1]), vorrq_u32(c.run[2], c.run[3]));
            if is_all_zero_u32(t, vorrq_u32(vorrq_u32(or_a, or_b), or_c)) {
                let sa_s = if ha {
                    context_sum_inner::<true>(t, &a, a.xi)
                } else {
                    context_sum_inner::<false>(t, &a, a.xi)
                };
                let sb_s = if hb {
                    context_sum_inner::<true>(t, &b, b.xi)
                } else {
                    context_sum_inner::<false>(t, &b, b.xi)
                };
                let sc_s = if hc {
                    context_sum_inner::<true>(t, &c, c.xi)
                } else {
                    context_sum_inner::<false>(t, &c, c.xi)
                };
                let idx_a = idx_all(t, a.k.cmapv, &a.x, &sa_s);
                let idx_b = idx_all(t, b.k.cmapv, &b.x, &sb_s);
                let idx_c = idx_all(t, c.k.cmapv, &c.x, &sc_s);
                let ea = gather_all(t, a.dec, &idx_a);
                let eb = gather_all(t, b.dec, &idx_b);
                let ec = gather_all(t, c.dec, &idx_c);
                finish_all4(t, &mut a, &ea, oa_c);
                finish_all4(t, &mut b, &eb, ob_c);
                finish_all4(t, &mut c, &ec, oc_c);
            } else if !all_in_run(t, &a.run) && !all_in_run(t, &b.run) && !all_in_run(t, &c.run) {
                // Keep 3-way overlapped gathers when only a subset of lanes are in runs.
                let act_a = step_run_mask(t, &mut a.run);
                let act_b = step_run_mask(t, &mut b.run);
                let act_c = step_run_mask(t, &mut c.run);
                let sa_s = if ha {
                    context_sum_inner::<true>(t, &a, a.xi)
                } else {
                    context_sum_inner::<false>(t, &a, a.xi)
                };
                let sb_s = if hb {
                    context_sum_inner::<true>(t, &b, b.xi)
                } else {
                    context_sum_inner::<false>(t, &b, b.xi)
                };
                let sc_s = if hc {
                    context_sum_inner::<true>(t, &c, c.xi)
                } else {
                    context_sum_inner::<false>(t, &c, c.xi)
                };
                let idx_a = idx_all(t, a.k.cmapv, &a.x, &sa_s);
                let idx_b = idx_all(t, b.k.cmapv, &b.x, &sb_s);
                let idx_c = idx_all(t, c.k.cmapv, &c.x, &sc_s);
                let ea = gather_all(t, a.dec, &idx_a);
                let eb = gather_all(t, b.dec, &idx_b);
                let ec = gather_all(t, c.dec, &idx_c);
                finish_masked4(t, &mut a, &act_a, &ea, oa_c);
                finish_masked4(t, &mut b, &act_b, &eb, ob_c);
                finish_masked4(t, &mut c, &act_c, &ec, oc_c);
            } else {
                step_inw_one(t, &mut a, &wid, lw, oa_c);
                step_inw_one(t, &mut b, &wid, lw, ob_c);
                step_inw_one(t, &mut c, &wid, lw, oc_c);
            }
        }
    } else {
        while a.xi < min_w && b.xi < min_w && c.xi < min_w {
            step_inw_one(t, &mut a, &wid, lw, oa_c);
            step_inw_one(t, &mut b, &wid, lw, ob_c);
            step_inw_one(t, &mut c, &wid, lw, oc_c);
        }
    }
    while a.xi < min_w {
        step_inw_one(t, &mut a, &wid, lw, oa_c);
    }
    while b.xi < min_w {
        step_inw_one(t, &mut b, &wid, lw, ob_c);
    }
    while c.xi < min_w {
        step_inw_one(t, &mut c, &wid, lw, oc_c);
    }
    while a.xi < lw {
        step_slow(t, &mut a, &wid, lw, oa_c);
    }
    while b.xi < lw {
        step_slow(t, &mut b, &wid, lw, ob_c);
    }
    while c.xi < lw {
        step_slow(t, &mut c, &wid, lw, oc_c);
    }
    finish(t, &a, sa);
    finish(t, &b, sb);
    finish(t, &c, sc);
}
