//! Shared aarch64 NEON 16-lane rANS core primitives (`#![forbid(unsafe_code)]`).
//!
//! Used by Tag 0 adaptive, Tag 1 rANS V2, and Tag 4 North-context rANS.
//! Carries 16 interleaved lanes as four `uint32x4_t` quarters, gathers via
//! 64-bit pair lane extracts, and refills all 4 quarters from a single 32-byte
//! [`Words::chunk`] via `vqtbl2q_u8` + `vsliq_n_u32` (256-byte `PERM4_W`).

use super::core::{HybridUintSpec, NL, RANS_L, Words};
use archmage::prelude::*;

/// 256-byte refill permutation table per 4-lane need mask: maps 16-bit LE words
/// inside a single 32-byte `Words::chunk` directly into zero-extended `u32` lanes.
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

pub(crate) const M1248_BYTES: [u8; 16] = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];

/// Hybrid-uint decode constants broadcast into NEON registers.
#[derive(Clone, Copy)]
pub(crate) struct HybridKNeon {
    pub vt: uint32x4_t,
    pub dlim_v: uint32x4_t,
    pub dlim_r: uint32x4_t,
    pub mpow: uint32x4_t,
    pub mmask: uint32x4_t,
    pub m1248_8: uint8x16_t,
    pub rans_l: uint32x4_t,
}

impl HybridKNeon {
    #[attune(neon, import_intrinsics)]
    pub(crate) fn from_spec(_t: NeonToken, s: HybridUintSpec) -> Self {
        Self {
            vt: vdupq_n_u32(s.vt),
            dlim_v: vdupq_n_u32(s.dlim_v),
            dlim_r: vdupq_n_u32(s.dlim_r),
            mpow: vdupq_n_u32(s.mpow),
            mmask: vdupq_n_u32(s.mmask),
            m1248_8: vld1q_u8(&M1248_BYTES),
            rans_l: vdupq_n_u32(RANS_L),
        }
    }
}

#[attune(neon, import_intrinsics)]
pub(crate) fn ld4(_t: NeonToken, a: &[u32; 4]) -> uint32x4_t {
    vld1q_u32(a)
}

#[attune(neon, import_intrinsics)]
pub(crate) fn st4(_t: NeonToken, a: &mut [u32; 4], v: uint32x4_t) {
    vst1q_u32(a, v);
}

#[attune(neon, import_intrinsics)]
pub(crate) fn ld16_u32(t: NeonToken, a: &[u32; NL]) -> [uint32x4_t; 4] {
    let q = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(a);
    [ld4(t, &q[0]), ld4(t, &q[1]), ld4(t, &q[2]), ld4(t, &q[3])]
}

#[attune(neon, import_intrinsics)]
pub(crate) fn st16_u32(t: NeonToken, dst: &mut [u32; NL], v: &[uint32x4_t; 4]) {
    let q = bytemuck::cast_mut::<[u32; NL], [[u32; 4]; 4]>(dst);
    st4(t, &mut q[0], v[0]);
    st4(t, &mut q[1], v[1]);
    st4(t, &mut q[2], v[2]);
    st4(t, &mut q[3], v[3]);
}

/// Fast zero check without `UMAXV` latency: 1 `ORR` + 1 `UMOV`.
#[attune(neon, import_intrinsics)]
pub(crate) fn is_all_zero_u32(_t: NeonToken, v: uint32x4_t) -> bool {
    let r = vorr_u32(vget_low_u32(v), vget_high_u32(v));
    vget_lane_u64::<0>(vreinterpret_u64_u32(r)) == 0
}

/// Fast check that no lane in `hi` has extra-bits count (`bits 28..31`) set.
#[attune(neon, import_intrinsics)]
pub(crate) fn no_extra_bits(_t: NeonToken, hi: uint32x4_t) -> bool {
    let r = vorr_u32(vget_low_u32(hi), vget_high_u32(hi));
    (vget_lane_u64::<0>(vreinterpret_u64_u32(r)) & 0xF000_0000_F000_0000) == 0
}

/// Branchless single-chunk refill of all 4 quarters (zero `ADDV`, 1 `Words::chunk`).
#[attune(neon, import_intrinsics)]
pub(crate) fn refill4(
    _t: NeonToken,
    xx: &[uint32x4_t; 4],
    need: &[uint32x4_t; 4],
    m1248_8: uint8x16_t,
    w: &Words<'_>,
    wp: &mut usize,
    x_out: &mut [uint32x4_t; 4],
) {
    let n01 = vmovn_high_u32(vmovn_u32(need[0]), need[1]);
    let n23 = vmovn_high_u32(vmovn_u32(need[2]), need[3]);
    let n8 = vmovn_high_u16(vmovn_u16(n01), n23);
    let bits = vandq_u8(n8, m1248_8);
    let p1 = vpaddq_u8(bits, bits);
    let p2 = vpaddq_u8(p1, p1);
    let m4 = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(p2));

    let (m0, m1, m2, m3, b1, b2, b3, total_words) = if cfg!(target_endian = "little") {
        // Each byte of `m4` holds one 4-bit quarter need mask (`0..=15`).
        // Compute all four byte offsets and total word count via 4-op SWAR
        // (avoids 4x scalar `count_ones()` -> `FMOV/CNT/ADDV/UMOV` roundtrips).
        let pairs = m4 - ((m4 >> 1) & 0x5555_5555);
        let counts = (pairs & 0x3333_3333) + ((pairs >> 2) & 0x3333_3333);
        let running = (counts * 2).wrapping_mul(0x0101_0101).to_le_bytes();
        let masks = m4.to_le_bytes();
        (
            usize::from(masks[0] & 0xF),
            usize::from(masks[1] & 0xF),
            usize::from(masks[2] & 0xF),
            usize::from(masks[3] & 0xF),
            running[0],
            running[1],
            running[2],
            usize::from(running[3]) >> 1,
        )
    } else {
        let (m0, m1, m2, m3) = (
            ((m4 >> 24) & 0xF) as usize,
            ((m4 >> 16) & 0xF) as usize,
            ((m4 >> 8) & 0xF) as usize,
            (m4 & 0xF) as usize,
        );
        let b1 = (m0.count_ones() * 2) as u8;
        let b2 = b1 + (m1.count_ones() * 2) as u8;
        let b3 = b2 + (m2.count_ones() * 2) as u8;
        let total = ((b3 as usize) >> 1) + m3.count_ones() as usize;
        (m0, m1, m2, m3, b1, b2, b3, total)
    };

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

/// Gathers 4 decode entries for one quarter via 64-bit pair lane extracts
/// (`TBL_LEN` is a compile-time power of 2, zero bounds checks).
#[attune(neon, import_intrinsics)]
pub(crate) fn gather_quarter<const TBL_LEN: usize>(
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

/// Gathers 4 decode entries for one quarter from `(state & SCALE_MASK) | ctx[lane]`
/// without widening `ctx` into NEON vectors first.
#[attune(neon, import_intrinsics)]
pub(crate) fn gather_quarter_ctx<const SCALE_MASK: usize, const TBL_LEN: usize>(
    _t: NeonToken,
    dec: &[u32; TBL_LEN],
    state: uint32x4_t,
    ctx: &[u16; 4],
) -> uint32x4_t {
    let mask = TBL_LEN - 1;
    if cfg!(target_endian = "little") {
        let raw = vreinterpretq_u64_u32(state);
        let p0 = vgetq_lane_u64::<0>(raw);
        let p1 = vgetq_lane_u64::<1>(raw);
        let e0 = dec[(usize::from(ctx[0]) | (p0 as usize & SCALE_MASK)) & mask] as u64;
        let e1 = dec[(usize::from(ctx[1]) | ((p0 >> 32) as usize & SCALE_MASK)) & mask] as u64;
        let e2 = dec[(usize::from(ctx[2]) | (p1 as usize & SCALE_MASK)) & mask] as u64;
        let e3 = dec[(usize::from(ctx[3]) | ((p1 >> 32) as usize & SCALE_MASK)) & mask] as u64;
        vreinterpretq_u32_u64(vcombine_u64(
            vcreate_u64(e0 | (e1 << 32)),
            vcreate_u64(e2 | (e3 << 32)),
        ))
    } else {
        vld1q_u32(&[
            dec[(usize::from(ctx[0]) | (vgetq_lane_u32::<0>(state) as usize & SCALE_MASK)) & mask],
            dec[(usize::from(ctx[1]) | (vgetq_lane_u32::<1>(state) as usize & SCALE_MASK)) & mask],
            dec[(usize::from(ctx[2]) | (vgetq_lane_u32::<2>(state) as usize & SCALE_MASK)) & mask],
            dec[(usize::from(ctx[3]) | (vgetq_lane_u32::<3>(state) as usize & SCALE_MASK)) & mask],
        ])
    }
}

/// Gathers 16 decode entries across four quarters.
#[attune(neon, import_intrinsics)]
pub(crate) fn gather_all<const TBL_LEN: usize>(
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

/// Masked 16-lane rANS state advance + refill at compile-time scale `1 << LOG_M`.
#[attune(neon, import_intrinsics)]
pub(crate) fn token_update4<const LOG_M: i32>(
    t: NeonToken,
    k: &HybridKNeon,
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

/// All-active 16-lane rANS state advance + refill at compile-time scale `1 << LOG_M`.
#[attune(neon, import_intrinsics)]
pub(crate) fn token_update_all4<const LOG_M: i32>(
    t: NeonToken,
    m1248_8: uint8x16_t,
    rans_l: uint32x4_t,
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
        need[g] = vcltq_u32(nx[g], rans_l);
    }
    refill4(t, &nx, &need, m1248_8, w, wp, x);
}

/// Masked 16-lane extra-bits pull + hybrid-uint value/run decode.
/// Set `UNIFORM_DLIM = true` when value and run direct limits match (Tag 1).
#[attune(neon, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn extra_phase4<const UNIFORM_DLIM: bool>(
    t: NeonToken,
    k: &HybridKNeon,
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
        let is_run = vcgeq_u32(sym, k.vt);
        let tt = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let dlim = if UNIFORM_DLIM {
            k.dlim_v
        } else {
            vbslq_u32(is_run, k.dlim_r, k.dlim_v)
        };
        let direct = vcltq_u32(tt, dlim);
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

/// All-active 16-lane extra-bits pull + hybrid-uint value/run decode.
/// Set `UNIFORM_DLIM = true` when value and run direct limits match (Tag 1).
#[attune(neon, import_intrinsics)]
pub(crate) fn extra_phase_all4<const UNIFORM_DLIM: bool>(
    t: NeonToken,
    k: &HybridKNeon,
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
        let is_run = vcgeq_u32(sym, k.vt);
        let tt = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let dlim = if UNIFORM_DLIM {
            k.dlim_v
        } else {
            vbslq_u32(is_run, k.dlim_r, k.dlim_v)
        };
        let direct = vcltq_u32(tt, dlim);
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

/// Masked 16-lane hybrid-uint decode when no active lane has extra bits.
#[attune(neon, import_intrinsics)]
pub(crate) fn no_extra4(
    _t: NeonToken,
    k: &HybridKNeon,
    run: &mut [uint32x4_t; 4],
    act: &[uint32x4_t; 4],
    e: &[uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let m255 = vdupq_n_u32(255);
    let mut out = [m255; 4];
    for g in 0..4 {
        let sym = vandq_u32(vshrq_n_u32::<20>(e[g]), m255);
        let is_run = vcgeq_u32(sym, k.vt);
        let u = vsubq_u32(sym, vandq_u32(is_run, k.vt));
        let run_now = vandq_u32(act[g], is_run);
        run[g] = vbslq_u32(run_now, u, run[g]);
        out[g] = vbicq_u32(vandq_u32(act[g], u), run_now);
    }
    out
}

/// All-active 16-lane hybrid-uint decode when all lanes have `nb == 0`.
#[attune(neon, import_intrinsics)]
pub(crate) fn no_extra_all4(
    _t: NeonToken,
    k: &HybridKNeon,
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

/// Bulk all-run skip on NEON: computes minimum remaining run/width across
/// in-width lanes and decrements `run` by `kk`.
#[attune(neon, import_intrinsics)]
pub(crate) fn all_run_skip_neon(
    _t: NeonToken,
    run: &mut [uint32x4_t; 4],
    wid: &[uint32x4_t; 4],
    colv: uint32x4_t,
    inw: &[uint32x4_t; 4],
    rem_steps: usize,
) -> usize {
    let big = vdupq_n_u32(u32::MAX);
    let mut m = big;
    for g in 0..4 {
        let rem = vminq_u32(run[g], vsubq_u32(wid[g], colv));
        m = vminq_u32(m, vbslq_u32(inw[g], rem, big));
    }
    let kk = (vminvq_u32(m) as usize).min(rem_steps);
    if kk > 0 {
        let kv = vdupq_n_u32(kk as u32);
        for g in 0..4 {
            run[g] = vsubq_u32(run[g], vandq_u32(kv, inw[g]));
        }
    }
    kk
}

/// Checks if all 16 lanes of `run` are strictly positive (`> 0`).
#[attune(neon, import_intrinsics)]
pub(crate) fn all_in_run_neon(_t: NeonToken, run: &[uint32x4_t; 4]) -> bool {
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
pub(crate) fn step_run_mask_neon(_t: NeonToken, run: &mut [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    let z = vdupq_n_s32(0);
    let mut act = [vdupq_n_u32(0); 4];
    for g in 0..4 {
        let in_r = vcgtq_s32(vreinterpretq_s32_u32(run[g]), z);
        run[g] = vaddq_u32(run[g], in_r);
        act[g] = vmvnq_u32(in_r);
    }
    act
}
