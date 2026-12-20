//! Safe WASM128 16-lane Tag 1 (`rans_v2`) row decoder built on
//! [`crate::rans::core_wasm::REFILL_SHUFFLES`] (`#![forbid(unsafe_code)]`, `#[attune]` only).
//!
//! Kept intentionally single-slot and low-monomorphization so the hot inner loop
//! stays within 16 XMM registers in V8 TurboFan with minimal `.wasm` footprint.

use super::*;
use crate::rans::core_wasm::{
    REFILL_SHUFFLES, laneselect_wasm, refill4_wasm128, refill8_wasm128, swizzle_wasm,
};
use archmage::prelude::*;

const HI_BITLEN_SH3: [u8; 16] = [
    0, 40, 48, 48, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56,
];
const LO_BITLEN_SH3: [u8; 16] = [0, 8, 16, 16, 24, 24, 24, 24, 32, 32, 32, 32, 32, 32, 32, 32];

struct InstWasm<'a, 'w> {
    cmap: [v128; 4],
    vt: u32,
    dlim_v: u32,
    mpow: u32,
    mmask: u32,
    vt_v: v128,
    ctx_shift: u32,
    log_m: u32,
    is_u16: bool,
    dec: &'a [u32],
    w: &'a Words<'w>,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    x: [v128; 4],
    r: [v128; 4],
    w8: v128,
    wp: usize,
    xi: usize,
    row: usize,
}

#[attune(wasm128, import_intrinsics)]
fn ld16_u32(_t: Wasm128Token, a: &[u32; NL]) -> [v128; 4] {
    let q = bytemuck::cast_ref::<[u32; NL], [[u8; 16]; 4]>(a);
    [
        v128_load(&q[0]),
        v128_load(&q[1]),
        v128_load(&q[2]),
        v128_load(&q[3]),
    ]
}

#[attune(wasm128, import_intrinsics)]
fn st16_u32(_t: Wasm128Token, dst: &mut [u32; NL], v: &[v128; 4]) {
    let q = bytemuck::cast_mut::<[u32; NL], [[u8; 16]; 4]>(dst);
    v128_store(&mut q[0], v[0]);
    v128_store(&mut q[1], v[1]);
    v128_store(&mut q[2], v[2]);
    v128_store(&mut q[3], v[3]);
}

#[attune(wasm128, import_intrinsics)]
fn pack16_mask8(_t: Wasm128Token, v: [v128; 4]) -> v128 {
    let p01 = i16x8_narrow_i32x4(v[0], v[1]);
    let p23 = i16x8_narrow_i32x4(v[2], v[3]);
    i8x16_narrow_i16x8(p01, p23)
}

#[attune(wasm128, import_intrinsics)]
fn store_row_wasm(
    _t: Wasm128Token,
    v: [v128; 4],
    is_u16: bool,
    ctx_shift: u32,
    x: usize,
    out: &mut OutRow<'_>,
) -> v128 {
    let p01 = u16x8_narrow_i32x4(v[0], v[1]);
    let p23 = u16x8_narrow_i32x4(v[2], v[3]);
    let w8 = if is_u16 {
        let q16 = bytemuck::cast_mut::<[u16; NL], [[u8; 16]; 2]>(&mut out.raw16[x]);
        v128_store(&mut q16[0], p01);
        v128_store(&mut q16[1], p23);
        let max255 = u16x8_splat(255);
        let s01 = u16x8_min(u16x8_shr(p01, ctx_shift), max255);
        let s23 = u16x8_min(u16x8_shr(p23, ctx_shift), max255);
        u8x16_narrow_i16x8(s01, s23)
    } else {
        u8x16_narrow_i16x8(p01, p23)
    };
    v128_store(&mut out.ctx8[x], w8);
    w8
}

#[attune(wasm128, import_intrinsics)]
fn bitlen_clamped7_sh3_u8(_t: Wasm128Token, act_sat: v128) -> v128 {
    let hi = swizzle_wasm(v128_load(&HI_BITLEN_SH3), u8x16_shr(act_sat, 4));
    let lo = swizzle_wasm(
        v128_load(&LO_BITLEN_SH3),
        v128_and(act_sat, u8x16_splat(0x0f)),
    );
    u8x16_max(hi, lo)
}

#[attune(wasm128, import_intrinsics)]
fn grid3res_inner_row_gt0(
    t: Wasm128Token,
    x: usize,
    w8: v128,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> v128 {
    let c1_8 = u8x16_splat(1);
    let c2_8 = u8x16_splat(2);
    let c4_8 = u8x16_splat(4);

    let un8 = v128_load(&prev[x]);
    let unw8 = v128_load(&prev[x - 1]);
    let une8 = v128_load(&prev[x + 1]);
    let bs_sat = u8x16_add_sat(w8, un8);
    let diag_sat = u8x16_add_sat(unw8, une8);
    let act_sat = u8x16_add_sat(u8x16_add_sat(bs_sat, bs_sat), diag_sat);
    let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);
    let cr4 = if let Some(cr) = cross {
        v128_and(u8x16_gt(v128_load(&cr[x]), c2_8), c4_8)
    } else {
        let c2_16 = u16x8_splat(2);
        let d_lo = i16x8_add(u16x8_extend_low_u8x16(unw8), u16x8_extend_low_u8x16(une8));
        let d_hi = i16x8_add(u16x8_extend_high_u8x16(unw8), u16x8_extend_high_u8x16(une8));
        let b_lo = i16x8_add(
            i16x8_add(u16x8_extend_low_u8x16(w8), u16x8_extend_low_u8x16(un8)),
            c2_16,
        );
        let b_hi = i16x8_add(
            i16x8_add(u16x8_extend_high_u8x16(w8), u16x8_extend_high_u8x16(un8)),
            c2_16,
        );
        let gt8 = i8x16_narrow_i16x8(u16x8_gt(d_lo, b_lo), u16x8_gt(d_hi, b_hi));
        v128_and(gt8, c4_8)
    };
    let sw2 = v128_and(i8x16_shl(w8, 1), c2_8);
    let sn1 = v128_and(un8, c1_8);
    v128_or(v128_or(act_sh3, cr4), v128_or(sw2, sn1))
}

#[attune(wasm128, import_intrinsics)]
fn idx_all(_t: Wasm128Token, cmap: &[v128; 4], raw8: v128, x: &[v128; 4], log_m: u32) -> [v128; 4] {
    let k0 = u8x16_swizzle(cmap[0], raw8);
    let k1 = u8x16_swizzle(cmap[1], i8x16_sub(raw8, u8x16_splat(16)));
    let k2 = u8x16_swizzle(cmap[2], i8x16_sub(raw8, u8x16_splat(32)));
    let k3 = u8x16_swizzle(cmap[3], i8x16_sub(raw8, u8x16_splat(48)));
    let ctx8 = v128_or(v128_or(k0, k1), v128_or(k2, k3));

    let lo16 = u16x8_extend_low_u8x16(ctx8);
    let hi16 = u16x8_extend_high_u8x16(ctx8);
    let c = [
        u32x4_extend_low_u16x8(lo16),
        u32x4_extend_high_u16x8(lo16),
        u32x4_extend_low_u16x8(hi16),
        u32x4_extend_high_u16x8(hi16),
    ];
    let m_mask = u32x4_splat((1u32 << log_m) - 1);
    [
        v128_or(i32x4_shl(c[0], log_m), v128_and(x[0], m_mask)),
        v128_or(i32x4_shl(c[1], log_m), v128_and(x[1], m_mask)),
        v128_or(i32x4_shl(c[2], log_m), v128_and(x[2], m_mask)),
        v128_or(i32x4_shl(c[3], log_m), v128_and(x[3], m_mask)),
    ]
}

#[attune(wasm128, import_intrinsics)]
fn gather_all_slice(_t: Wasm128Token, dec: &[u32], idx: &[v128; 4]) -> [v128; 4] {
    let mask = dec.len() - 1;
    core::array::from_fn(|g| {
        let p0 = u64x2_extract_lane::<0>(idx[g]);
        let p1 = u64x2_extract_lane::<1>(idx[g]);
        let e0 = dec[(p0 as usize) & mask] as u64;
        let e1 = dec[((p0 >> 32) as usize) & mask] as u64;
        let e2 = dec[(p1 as usize) & mask] as u64;
        let e3 = dec[((p1 >> 32) as usize) & mask] as u64;
        u64x2(e0 | (e1 << 32), e2 | (e3 << 32))
    })
}

#[attune(wasm128, import_intrinsics)]
fn refill_masked_quarter(
    _t: Wasm128Token,
    state: v128,
    need: v128,
    words: &Words<'_>,
    wp: &mut usize,
) -> v128 {
    let mask = i32x4_bitmask(need) as usize;
    if mask == 0 {
        return state;
    }
    let chunk: &[u8; 16] = words.chunk(*wp)[..16].try_into().unwrap();
    let input = v128_load(chunk);
    let indices = v128_load(&REFILL_SHUFFLES[mask & 15]);
    let w = u32x4_extend_low_u16x8(swizzle_wasm(input, indices));
    *wp += mask.count_ones() as usize;
    laneselect_wasm(v128_or(i32x4_shl(state, 16), w), state, need)
}

#[attune(wasm128, import_intrinsics)]
fn token_update_all4(
    t: Wasm128Token,
    log_m: u32,
    e: &[v128; 4],
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [v128; 4],
) {
    let c1023 = u32x4_splat(1023);
    let one = u32x4_splat(1);
    let mut nx = [one; 4];
    for g in 0..4 {
        let f = i32x4_add(v128_and(e[g], c1023), one);
        let bias = v128_and(u32x4_shr(e[g], 10), c1023);
        nx[g] = i32x4_add(bias, i32x4_mul(f, u32x4_shr(x[g], log_m)));
    }
    let (r0, r1) = refill8_wasm128(t, nx[0], nx[1], w, wp);
    let (r2, r3) = refill8_wasm128(t, nx[2], nx[3], w, wp);
    *x = [r0, r1, r2, r3];
}

#[attune(wasm128, import_intrinsics)]
fn token_update4(
    t: Wasm128Token,
    log_m: u32,
    e: &[v128; 4],
    act: &[v128; 4],
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [v128; 4],
) {
    let c1023 = u32x4_splat(1023);
    let one = u32x4_splat(1);
    let rans_l = u32x4_splat(RANS_L);
    for g in 0..4 {
        let f = i32x4_add(v128_and(e[g], c1023), one);
        let bias = v128_and(u32x4_shr(e[g], 10), c1023);
        let nx = i32x4_add(bias, i32x4_mul(f, u32x4_shr(x[g], log_m)));
        let xx = v128_bitselect(nx, x[g], act[g]);
        let need = v128_and(act[g], u32x4_lt(xx, rans_l));
        x[g] = refill_masked_quarter(t, xx, need, w, wp);
    }
}

#[attune(wasm128, import_intrinsics)]
fn no_extra_all4(_t: Wasm128Token, vt_v: v128, run: &mut [v128; 4], e: &[v128; 4]) -> [v128; 4] {
    let mut out = [e[0]; 4];
    for g in 0..4 {
        let sym = u32x4_shr(e[g], 20);
        let is_run = u32x4_ge(sym, vt_v);
        let u = i32x4_sub(sym, v128_and(is_run, vt_v));
        run[g] = v128_and(is_run, u);
        out[g] = v128_andnot(u, is_run);
    }
    out
}

#[attune(wasm128, import_intrinsics)]
fn no_extra4(
    _t: Wasm128Token,
    vt_v: v128,
    run: &mut [v128; 4],
    act: &[v128; 4],
    e: &[v128; 4],
) -> [v128; 4] {
    let m255 = u32x4_splat(255);
    let mut out = [m255; 4];
    for g in 0..4 {
        let sym = v128_and(u32x4_shr(e[g], 20), m255);
        let is_run = u32x4_ge(sym, vt_v);
        let u = i32x4_sub(sym, v128_and(is_run, vt_v));
        let run_now = v128_and(act[g], is_run);
        run[g] = v128_bitselect(u, run[g], run_now);
        out[g] = v128_andnot(v128_and(act[g], u), run_now);
    }
    out
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn extra_phase_all4(t: Wasm128Token, inst: &mut InstWasm<'_, '_>, e: &[v128; 4]) -> [v128; 4] {
    let mut out = [u32x4_splat(0); 4];
    let (vt, dlim, mpow, mmask) = (inst.vt, inst.dlim_v, inst.mpow, inst.mmask);
    for g in 0..4 {
        let mut xs: [u32; 4] = bytemuck::cast([
            u64x2_extract_lane::<0>(inst.x[g]),
            u64x2_extract_lane::<1>(inst.x[g]),
        ]);
        let es: [u32; 4] =
            bytemuck::cast([u64x2_extract_lane::<0>(e[g]), u64x2_extract_lane::<1>(e[g])]);
        let mut runs = [0u32; 4];
        let mut vals = [0u32; 4];
        for lane in 0..4 {
            let eg = es[lane];
            let nb = eg >> 28;
            let ebits = xs[lane] & ((1u32 << nb) - 1);
            xs[lane] >>= nb;
            let sym = (eg >> 20) & 255;
            let is_run = sym >= vt;
            let tt = if is_run { sym - vt } else { sym };
            let base = if tt < dlim {
                tt
            } else {
                (mpow | (tt & mmask)) << nb
            };
            let u = base.wrapping_add(ebits);
            if is_run {
                runs[lane] = u;
            } else {
                vals[lane] = u;
            }
        }
        let [xlo, xhi] = bytemuck::cast::<[u32; 4], [u64; 2]>(xs);
        inst.x[g] = refill4_wasm128(t, u64x2(xlo, xhi), inst.w, &mut inst.wp);
        let [rlo, rhi] = bytemuck::cast::<[u32; 4], [u64; 2]>(runs);
        inst.r[g] = u64x2(rlo, rhi);
        let [vlo, vhi] = bytemuck::cast::<[u32; 4], [u64; 2]>(vals);
        out[g] = u64x2(vlo, vhi);
    }
    out
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn extra_phase4(
    t: Wasm128Token,
    inst: &mut InstWasm<'_, '_>,
    act: &[v128; 4],
    e: &[v128; 4],
) -> [v128; 4] {
    let mut out = [u32x4_splat(0); 4];
    let rans_l = u32x4_splat(RANS_L);
    let (vt, dlim, mpow, mmask) = (inst.vt, inst.dlim_v, inst.mpow, inst.mmask);
    for g in 0..4 {
        let mut xs: [u32; 4] = bytemuck::cast([
            u64x2_extract_lane::<0>(inst.x[g]),
            u64x2_extract_lane::<1>(inst.x[g]),
        ]);
        let mut runs: [u32; 4] = bytemuck::cast([
            u64x2_extract_lane::<0>(inst.r[g]),
            u64x2_extract_lane::<1>(inst.r[g]),
        ]);
        let acts: [u32; 4] = bytemuck::cast([
            u64x2_extract_lane::<0>(act[g]),
            u64x2_extract_lane::<1>(act[g]),
        ]);
        let es: [u32; 4] =
            bytemuck::cast([u64x2_extract_lane::<0>(e[g]), u64x2_extract_lane::<1>(e[g])]);
        let mut vals = [0u32; 4];
        for lane in 0..4 {
            if acts[lane] == 0 {
                continue;
            }
            let eg = es[lane];
            let nb = eg >> 28;
            let ebits = xs[lane] & ((1u32 << nb) - 1);
            xs[lane] >>= nb;
            let sym = (eg >> 20) & 255;
            let is_run = sym >= vt;
            let tt = if is_run { sym - vt } else { sym };
            let base = if tt < dlim {
                tt
            } else {
                (mpow | (tt & mmask)) << nb
            };
            let u = base.wrapping_add(ebits);
            if is_run {
                runs[lane] = u;
            } else {
                vals[lane] = u;
            }
        }
        let [xlo, xhi] = bytemuck::cast::<[u32; 4], [u64; 2]>(xs);
        let xx = u64x2(xlo, xhi);
        let need = v128_and(act[g], u32x4_lt(xx, rans_l));
        inst.x[g] = refill_masked_quarter(t, xx, need, inst.w, &mut inst.wp);
        let [rlo, rhi] = bytemuck::cast::<[u32; 4], [u64; 2]>(runs);
        inst.r[g] = u64x2(rlo, rhi);
        let [vlo, vhi] = bytemuck::cast::<[u32; 4], [u64; 2]>(vals);
        out[g] = u64x2(vlo, vhi);
    }
    out
}

#[attune(wasm128, import_intrinsics)]
fn finish_all4(t: Wasm128Token, inst: &mut InstWasm<'_, '_>, e: &[v128; 4], out: &mut OutRow<'_>) {
    let x = inst.xi;
    token_update_all4(t, inst.log_m, e, inst.w, &mut inst.wp, &mut inst.x);
    let hi = v128_or(v128_or(e[0], e[1]), v128_or(e[2], e[3]));
    let w = if !v128_any_true(v128_and(hi, u32x4_splat(0xF000_0000))) {
        no_extra_all4(t, inst.vt_v, &mut inst.r, e)
    } else {
        extra_phase_all4(t, inst, e)
    };
    inst.w8 = store_row_wasm(t, w, inst.is_u16, inst.ctx_shift, x, out);
    inst.xi = x + 1;
}

#[attune(wasm128, import_intrinsics)]
fn finish_masked4(
    t: Wasm128Token,
    inst: &mut InstWasm<'_, '_>,
    act: &[v128; 4],
    e: &[v128; 4],
    out: &mut OutRow<'_>,
) {
    let x = inst.xi;
    token_update4(t, inst.log_m, e, act, inst.w, &mut inst.wp, &mut inst.x);
    let hi = v128_or(
        v128_or(v128_and(e[0], act[0]), v128_and(e[1], act[1])),
        v128_or(v128_and(e[2], act[2]), v128_and(e[3], act[3])),
    );
    let w = if !v128_any_true(v128_and(hi, u32x4_splat(0xF000_0000))) {
        no_extra4(t, inst.vt_v, &mut inst.r, act, e)
    } else {
        extra_phase4(t, inst, act, e)
    };
    inst.w8 = store_row_wasm(t, w, inst.is_u16, inst.ctx_shift, x, out);
    inst.xi = x + 1;
}

#[attune(wasm128, import_intrinsics)]
fn all_in_run_wasm(_t: Wasm128Token, run: &[v128; 4]) -> bool {
    let z = u32x4_splat(0);
    let a = v128_and(
        v128_and(u32x4_gt(run[0], z), u32x4_gt(run[1], z)),
        v128_and(u32x4_gt(run[2], z), u32x4_gt(run[3], z)),
    );
    i32x4_all_true(a)
}

#[attune(wasm128, import_intrinsics)]
fn step_run_mask_wasm(_t: Wasm128Token, run: &mut [v128; 4]) -> [v128; 4] {
    let z = u32x4_splat(0);
    let mut act = [z; 4];
    for g in 0..4 {
        let in_r = u32x4_gt(run[g], z);
        run[g] = i32x4_add(run[g], in_r);
        act[g] = v128_not(in_r);
    }
    act
}

#[attune(wasm128, import_intrinsics)]
fn all_run_skip_wasm(
    _t: Wasm128Token,
    run: &mut [v128; 4],
    wid: &[v128; 4],
    colv: v128,
    inw: &[v128; 4],
    rem_steps: usize,
) -> usize {
    let big = u32x4_splat(u32::MAX);
    let mut m = big;
    for g in 0..4 {
        let rem = u32x4_min(run[g], i32x4_sub(wid[g], colv));
        m = u32x4_min(m, v128_bitselect(rem, big, inw[g]));
    }
    let m0 = u32x4_extract_lane::<0>(m);
    let m1 = u32x4_extract_lane::<1>(m);
    let m2 = u32x4_extract_lane::<2>(m);
    let m3 = u32x4_extract_lane::<3>(m);
    let kk = (m0.min(m1).min(m2.min(m3)) as usize).min(rem_steps);
    if kk > 0 {
        let kv = u32x4_splat(kk as u32);
        for g in 0..4 {
            run[g] = i32x4_sub(run[g], v128_and(kv, inw[g]));
        }
    }
    kk
}

#[attune(wasm128, import_intrinsics)]
#[cold]
#[inline(never)]
fn step_slow(
    t: Wasm128Token,
    i: &mut InstWasm<'_, '_>,
    wid: &[v128; 4],
    lw: usize,
    out: &mut OutRow<'_>,
) {
    let zero = u32x4_splat(0);
    let zero8 = u8x16_splat(0);
    let (row, x) = (i.row, i.xi);
    let colv = u32x4_splat(x as u32);
    let inw = [
        u32x4_gt(wid[0], colv),
        u32x4_gt(wid[1], colv),
        u32x4_gt(wid[2], colv),
        u32x4_gt(wid[3], colv),
    ];
    let inr = [
        v128_and(u32x4_gt(i.r[0], zero), inw[0]),
        v128_and(u32x4_gt(i.r[1], zero), inw[1]),
        v128_and(u32x4_gt(i.r[2], zero), inw[2]),
        v128_and(u32x4_gt(i.r[3], zero), inw[3]),
    ];
    let idle = [
        v128_or(inr[0], v128_not(inw[0])),
        v128_or(inr[1], v128_not(inw[1])),
        v128_or(inr[2], v128_not(inw[2])),
        v128_or(inr[3], v128_not(inw[3])),
    ];
    let all_idle = v128_and(v128_and(idle[0], idle[1]), v128_and(idle[2], idle[3]));
    if i32x4_all_true(all_idle) {
        let kk = all_run_skip_wasm(t, &mut i.r, wid, colv, &inw, lw - x);
        if kk > 0 {
            for step_row in &mut out.ctx8[x..x + kk] {
                *step_row = [0u8; NL];
            }
            if i.is_u16 {
                for step_row in &mut out.raw16[x..x + kk] {
                    *step_row = [0u16; NL];
                }
            }
            i.w8 = zero8;
            i.xi += kk;
            return;
        }
    }

    let mut act = [zero; 4];
    for g in 0..4 {
        i.r[g] = i32x4_add(i.r[g], inr[g]);
        act[g] = v128_andnot(inw[g], inr[g]);
    }

    let (un8, unw8, une8) = if row > 0 {
        let n8 = v128_load(&i.prev[x]);
        let nw8 = if x > 0 { v128_load(&i.prev[x - 1]) } else { n8 };
        let x_next = (x + 1).min(lw - 1);
        let ne_raw = v128_load(&i.prev[x_next]);
        let next_col = u32x4_splat((x + 1) as u32);
        let hm = [
            u32x4_gt(wid[0], next_col),
            u32x4_gt(wid[1], next_col),
            u32x4_gt(wid[2], next_col),
            u32x4_gt(wid[3], next_col),
        ];
        let hm8 = pack16_mask8(t, hm);
        (n8, nw8, v128_bitselect(ne_raw, n8, hm8))
    } else {
        (zero8, zero8, zero8)
    };

    let uw8 = if x > 0 { i.w8 } else { zero8 };
    let bs_sat = match (x > 0, row > 0) {
        (true, true) => u8x16_add_sat(uw8, un8),
        (true, false) => u8x16_add_sat(uw8, uw8),
        (false, true) => u8x16_add_sat(un8, un8),
        (false, false) => zero8,
    };
    let diag_sat = u8x16_add_sat(unw8, une8);
    let act_sat = u8x16_add_sat(u8x16_add_sat(bs_sat, bs_sat), diag_sat);
    let act_sh3 = bitlen_clamped7_sh3_u8(t, act_sat);

    let c1_8 = u8x16_splat(1);
    let c2_8 = u8x16_splat(2);
    let c4_8 = u8x16_splat(4);
    let cr4 = if let Some(cr) = i.cross {
        v128_and(u8x16_gt(v128_load(&cr[x]), c2_8), c4_8)
    } else {
        let c2_16 = u16x8_splat(2);
        let d_lo = i16x8_add(u16x8_extend_low_u8x16(unw8), u16x8_extend_low_u8x16(une8));
        let d_hi = i16x8_add(u16x8_extend_high_u8x16(unw8), u16x8_extend_high_u8x16(une8));
        let b_lo = i16x8_add(
            i16x8_add(u16x8_extend_low_u8x16(uw8), u16x8_extend_low_u8x16(un8)),
            c2_16,
        );
        let b_hi = i16x8_add(
            i16x8_add(u16x8_extend_high_u8x16(uw8), u16x8_extend_high_u8x16(un8)),
            c2_16,
        );
        let gt8 = i8x16_narrow_i16x8(u16x8_gt(d_lo, b_lo), u16x8_gt(d_hi, b_hi));
        v128_and(gt8, c4_8)
    };
    let sw2 = v128_and(i8x16_shl(uw8, 1), c2_8);
    let sn1 = v128_and(un8, c1_8);
    let raw8 = v128_or(v128_or(act_sh3, cr4), v128_or(sw2, sn1));

    let idx = idx_all(t, &i.cmap, raw8, &i.x, i.log_m);
    let e = gather_all_slice(t, i.dec, &idx);
    finish_masked4(t, i, &act, &e, out);
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn step_inner_run(
    t: Wasm128Token,
    i: &mut InstWasm<'_, '_>,
    wid: &[v128; 4],
    lw: usize,
    out: &mut OutRow<'_>,
) {
    if all_in_run_wasm(t, &i.r) {
        step_slow(t, i, wid, lw, out);
        return;
    }
    let act = step_run_mask_wasm(t, &mut i.r);
    let raw8 = grid3res_inner_row_gt0(t, i.xi, i.w8, i.prev, i.cross);
    let idx = idx_all(t, &i.cmap, raw8, &i.x, i.log_m);
    let e = gather_all_slice(t, i.dec, &idx);
    finish_masked4(t, i, &act, &e, out);
}

#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_row_wasm_dispatch(
    t: Wasm128Token,
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneState,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut OutRow<'_>,
) {
    let wid = ld16_u32(t, widths);
    let [c0, c1, c2, c3] = bytemuck::cast_ref::<[u8; RAW_CLASSES], [[u8; 16]; 4]>(&md.ctx_map);
    let cmap = [v128_load(c0), v128_load(c1), v128_load(c2), v128_load(c3)];
    let spec = HybridUintSpec::new(md.vt, u32::from(md.k_low), u32::from(md.k_low), 2);
    let log_m = if md.dec.is_m8() { 8u32 } else { 9u32 };
    let mut a = InstWasm {
        cmap,
        vt: spec.vt,
        dlim_v: spec.dlim_v,
        mpow: spec.mpow,
        mmask: spec.mmask,
        vt_v: u32x4_splat(spec.vt),
        ctx_shift: u32::from(md.ctx_shift),
        log_m,
        is_u16: md.depth > 8,
        dec: md.dec.as_slice(),
        w: words,
        prev,
        cross,
        x: ld16_u32(t, &st.x),
        r: ld16_u32(t, &st.run),
        w8: u8x16_splat(0),
        wp: st.wp,
        xi: 0,
        row,
    };
    if row == 0 {
        while a.xi < lw {
            step_slow(t, &mut a, &wid, lw, out);
        }
        st16_u32(t, &mut st.x, &a.x);
        st16_u32(t, &mut st.run, &a.r);
        st.wp = a.wp;
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow(t, &mut a, &wid, lw, out);
    }
    while a.xi < inner_w {
        let or_r = v128_or(v128_or(a.r[0], a.r[1]), v128_or(a.r[2], a.r[3]));
        if !v128_any_true(or_r) {
            let raw8 = grid3res_inner_row_gt0(t, a.xi, a.w8, a.prev, a.cross);
            let idx = idx_all(t, &a.cmap, raw8, &a.x, a.log_m);
            let e = gather_all_slice(t, a.dec, &idx);
            finish_all4(t, &mut a, &e, out);
        } else {
            step_inner_run(t, &mut a, &wid, lw, out);
        }
    }
    while a.xi < lw {
        step_slow(t, &mut a, &wid, lw, out);
    }
    st16_u32(t, &mut st.x, &a.x);
    st16_u32(t, &mut st.run, &a.r);
    st.wp = a.wp;
}
