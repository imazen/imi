//! Safe WASM128 16-lane Tag 1 (`rans_v2`) row decoder built on
//! [`crate::rans::core_wasm::REFILL_SHUFFLES`] (`#![forbid(unsafe_code)]`, `#[attune]` only).

use super::*;
use crate::rans::core_wasm::{REFILL_SHUFFLES, refill4_wasm128};
use archmage::prelude::*;

const HI_BITLEN_SH3: [u8; 16] = [
    0, 40, 48, 48, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56,
];
const LO_BITLEN_SH3: [u8; 16] = [0, 8, 16, 16, 24, 24, 24, 24, 32, 32, 32, 32, 32, 32, 32, 32];

struct InstWasm<'a, 'w, const TBL_LEN: usize> {
    cmap: [v128; 4],
    vt: u32,
    dlim_v: u32,
    mpow: u32,
    mmask: u32,
    vt_v: v128,
    ctx_shift: u32,
    dec: &'a [u32; TBL_LEN],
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
fn pack16_u8_unsigned(_t: Wasm128Token, v: [v128; 4]) -> v128 {
    let p01 = u16x8_narrow_i32x4(v[0], v[1]);
    let p23 = u16x8_narrow_i32x4(v[2], v[3]);
    u8x16_narrow_i16x8(p01, p23)
}

#[attune(wasm128, import_intrinsics)]
fn pack16_mask8(_t: Wasm128Token, v: [v128; 4]) -> v128 {
    let p01 = i16x8_narrow_i32x4(v[0], v[1]);
    let p23 = i16x8_narrow_i32x4(v[2], v[3]);
    i8x16_narrow_i16x8(p01, p23)
}

#[attune(wasm128, import_intrinsics)]
fn store_row_wasm<const IS_U16: bool>(
    t: Wasm128Token,
    v: [v128; 4],
    ctx_shift: u32,
    x: usize,
    out: &mut OutRow<'_>,
) -> v128 {
    let w8 = if IS_U16 {
        let p01 = u16x8_narrow_i32x4(v[0], v[1]);
        let p23 = u16x8_narrow_i32x4(v[2], v[3]);
        let q16 = bytemuck::cast_mut::<[u16; NL], [[u8; 16]; 2]>(&mut out.raw16[x]);
        v128_store(&mut q16[0], p01);
        v128_store(&mut q16[1], p23);
        let max255 = u16x8_splat(255);
        let s01 = u16x8_min(u16x8_shr(p01, ctx_shift), max255);
        let s23 = u16x8_min(u16x8_shr(p23, ctx_shift), max255);
        u8x16_narrow_i16x8(s01, s23)
    } else {
        pack16_u8_unsigned(t, v)
    };
    v128_store(&mut out.ctx8[x], w8);
    w8
}

#[attune(wasm128, import_intrinsics)]
fn inst_wasm<'a, 'w, const TBL_LEN: usize>(
    t: Wasm128Token,
    md: &'a DecModelV2,
    dec: &'a [u32; TBL_LEN],
    w: &'a Words<'w>,
    st: &LaneState,
    prev: &'a [[u8; NL]],
    cross: Option<&'a [[u8; NL]]>,
    row: usize,
) -> InstWasm<'a, 'w, TBL_LEN> {
    let [c0, c1, c2, c3] = bytemuck::cast_ref::<[u8; RAW_CLASSES], [[u8; 16]; 4]>(&md.ctx_map);
    let cmap = [v128_load(c0), v128_load(c1), v128_load(c2), v128_load(c3)];
    let spec = HybridUintSpec::new(md.vt, u32::from(md.k_low), u32::from(md.k_low), 2);
    InstWasm {
        cmap,
        vt: spec.vt,
        dlim_v: spec.dlim_v,
        mpow: spec.mpow,
        mmask: spec.mmask,
        vt_v: u32x4_splat(spec.vt),
        ctx_shift: u32::from(md.ctx_shift),
        dec,
        w,
        prev,
        cross,
        x: ld16_u32(t, &st.x),
        r: ld16_u32(t, &st.run),
        w8: u8x16_splat(0),
        wp: st.wp,
        xi: 0,
        row,
    }
}

#[attune(wasm128, import_intrinsics)]
fn finish_wasm<const TBL_LEN: usize>(
    t: Wasm128Token,
    i: &InstWasm<'_, '_, TBL_LEN>,
    st: &mut LaneState,
) {
    st16_u32(t, &mut st.x, &i.x);
    st16_u32(t, &mut st.run, &i.r);
    st.wp = i.wp;
}

/// 16-lane `bitlen(act_sat).min(7) << 3` in 4 WASM128 instructions via two nibble swizzles.
#[attune(wasm128, import_intrinsics)]
fn bitlen_clamped7_sh3_u8(_t: Wasm128Token, act_sat: v128) -> v128 {
    let hi = u8x16_swizzle(v128_load(&HI_BITLEN_SH3), u8x16_shr(act_sat, 4));
    let lo = u8x16_swizzle(
        v128_load(&LO_BITLEN_SH3),
        v128_and(act_sat, u8x16_splat(0x0f)),
    );
    u8x16_max(hi, lo)
}

/// Interior `Grid3Res` raw class (`0..=63` per byte in `v128`) for `row > 0`.
#[attune(wasm128, import_intrinsics)]
fn grid3res_inner_row_gt0_const<const HAS_CROSS: bool>(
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
    let cr4 = if HAS_CROSS {
        let cr = cross.unwrap();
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
fn grid3res_inner_row_gt0_dyn(
    t: Wasm128Token,
    x: usize,
    w8: v128,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
) -> v128 {
    if cross.is_some() {
        grid3res_inner_row_gt0_const::<true>(t, x, w8, prev, cross)
    } else {
        grid3res_inner_row_gt0_const::<false>(t, x, w8, prev, None)
    }
}

/// Computes all 16 table indices via 4× `u8x16_swizzle` 64-byte context lookup.
#[attune(wasm128, import_intrinsics)]
fn idx_all<const LOG_M: u32>(
    _t: Wasm128Token,
    cmap: &[v128; 4],
    raw8: v128,
    x: &[v128; 4],
) -> [v128; 4] {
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
    let m_mask = u32x4_splat((1u32 << LOG_M) - 1);
    [
        v128_or(i32x4_shl(c[0], LOG_M), v128_and(x[0], m_mask)),
        v128_or(i32x4_shl(c[1], LOG_M), v128_and(x[1], m_mask)),
        v128_or(i32x4_shl(c[2], LOG_M), v128_and(x[2], m_mask)),
        v128_or(i32x4_shl(c[3], LOG_M), v128_and(x[3], m_mask)),
    ]
}

#[attune(wasm128, import_intrinsics)]
fn gather_quarter<const TBL_LEN: usize>(_t: Wasm128Token, dec: &[u32; TBL_LEN], idx: v128) -> v128 {
    let mask = TBL_LEN - 1;
    let p0 = u64x2_extract_lane::<0>(idx);
    let p1 = u64x2_extract_lane::<1>(idx);
    let e0 = dec[(p0 as usize) & mask] as u64;
    let e1 = dec[((p0 >> 32) as usize) & mask] as u64;
    let e2 = dec[(p1 as usize) & mask] as u64;
    let e3 = dec[((p1 >> 32) as usize) & mask] as u64;
    u64x2(e0 | (e1 << 32), e2 | (e3 << 32))
}

#[attune(wasm128, import_intrinsics)]
fn gather_all<const TBL_LEN: usize>(
    t: Wasm128Token,
    dec: &[u32; TBL_LEN],
    idx: &[v128; 4],
) -> [v128; 4] {
    [
        gather_quarter::<TBL_LEN>(t, dec, idx[0]),
        gather_quarter::<TBL_LEN>(t, dec, idx[1]),
        gather_quarter::<TBL_LEN>(t, dec, idx[2]),
        gather_quarter::<TBL_LEN>(t, dec, idx[3]),
    ]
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
    let w = u32x4_extend_low_u16x8(u8x16_swizzle(input, indices));
    *wp += mask.count_ones() as usize;
    v128_bitselect(v128_or(i32x4_shl(state, 16), w), state, need)
}

#[attune(wasm128, import_intrinsics)]
fn token_update_all4<const LOG_M: u32>(
    t: Wasm128Token,
    e: &[v128; 4],
    w: &Words<'_>,
    wp: &mut usize,
    x: &mut [v128; 4],
) {
    let c1023 = u32x4_splat(1023);
    let one = u32x4_splat(1);
    for g in 0..4 {
        let f = i32x4_add(v128_and(e[g], c1023), one);
        let bias = v128_and(u32x4_shr(e[g], 10), c1023);
        let nx = i32x4_add(bias, i32x4_mul(f, u32x4_shr(x[g], LOG_M)));
        x[g] = refill4_wasm128(t, nx, w, wp);
    }
}

#[attune(wasm128, import_intrinsics)]
fn token_update4<const LOG_M: u32>(
    t: Wasm128Token,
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
        let nx = i32x4_add(bias, i32x4_mul(f, u32x4_shr(x[g], LOG_M)));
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
#[allow(clippy::too_many_arguments)]
fn extra_phase_all4<const TBL_LEN: usize>(
    t: Wasm128Token,
    inst: &mut InstWasm<'_, '_, TBL_LEN>,
    e: &[v128; 4],
) -> [v128; 4] {
    let mut out = [u32x4_splat(0); 4];
    let vt = inst.vt;
    let dlim = inst.dlim_v;
    let mpow = inst.mpow;
    let mmask = inst.mmask;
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
#[allow(clippy::too_many_arguments)]
fn extra_phase4<const TBL_LEN: usize>(
    t: Wasm128Token,
    inst: &mut InstWasm<'_, '_, TBL_LEN>,
    act: &[v128; 4],
    e: &[v128; 4],
) -> [v128; 4] {
    let mut out = [u32x4_splat(0); 4];
    let rans_l = u32x4_splat(RANS_L);
    let vt = inst.vt;
    let dlim = inst.dlim_v;
    let mpow = inst.mpow;
    let mmask = inst.mmask;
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
fn finish_all4<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: Wasm128Token,
    inst: &mut InstWasm<'_, '_, TBL_LEN>,
    e: &[v128; 4],
    out: &mut OutRow<'_>,
) {
    let x = inst.xi;
    token_update_all4::<LOG_M>(t, e, inst.w, &mut inst.wp, &mut inst.x);
    let hi = v128_or(v128_or(e[0], e[1]), v128_or(e[2], e[3]));
    let w = if !v128_any_true(v128_and(hi, u32x4_splat(0xF000_0000))) {
        no_extra_all4(t, inst.vt_v, &mut inst.r, e)
    } else {
        extra_phase_all4::<TBL_LEN>(t, inst, e)
    };
    inst.w8 = store_row_wasm::<IS_U16>(t, w, inst.ctx_shift, x, out);
    inst.xi = x + 1;
}

#[attune(wasm128, import_intrinsics)]
fn finish_masked4<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: Wasm128Token,
    inst: &mut InstWasm<'_, '_, TBL_LEN>,
    act: &[v128; 4],
    e: &[v128; 4],
    out: &mut OutRow<'_>,
) {
    let x = inst.xi;
    token_update4::<LOG_M>(t, e, act, inst.w, &mut inst.wp, &mut inst.x);
    let hi = v128_or(
        v128_or(v128_and(e[0], act[0]), v128_and(e[1], act[1])),
        v128_or(v128_and(e[2], act[2]), v128_and(e[3], act[3])),
    );
    let w = if !v128_any_true(v128_and(hi, u32x4_splat(0xF000_0000))) {
        no_extra4(t, inst.vt_v, &mut inst.r, act, e)
    } else {
        extra_phase4::<TBL_LEN>(t, inst, act, e)
    };
    inst.w8 = store_row_wasm::<IS_U16>(t, w, inst.ctx_shift, x, out);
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
fn step_slow<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: Wasm128Token,
    i: &mut InstWasm<'_, '_, TBL_LEN>,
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
            if IS_U16 {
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

    let idx = idx_all::<LOG_M>(t, &i.cmap, raw8, &i.x);
    let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
    finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, i, &act, &e, out);
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn step_inner_run<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: Wasm128Token,
    i: &mut InstWasm<'_, '_, TBL_LEN>,
    wid: &[v128; 4],
    lw: usize,
    out: &mut OutRow<'_>,
) {
    if all_in_run_wasm(t, &i.r) {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, i, wid, lw, out);
        return;
    }
    let act = step_run_mask_wasm(t, &mut i.r);
    let raw8 = grid3res_inner_row_gt0_dyn(t, i.xi, i.w8, i.prev, i.cross);
    let idx = idx_all::<LOG_M>(t, &i.cmap, raw8, &i.x);
    let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
    finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, i, &act, &e, out);
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn step_inner_one_wasm<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: Wasm128Token,
    i: &mut InstWasm<'_, '_, TBL_LEN>,
    wid: &[v128; 4],
    lw: usize,
    out: &mut OutRow<'_>,
) {
    let or_r = v128_or(v128_or(i.r[0], i.r[1]), v128_or(i.r[2], i.r[3]));
    if !v128_any_true(or_r) {
        let raw8 = grid3res_inner_row_gt0_dyn(t, i.xi, i.w8, i.prev, i.cross);
        let idx = idx_all::<LOG_M>(t, &i.cmap, raw8, &i.x);
        let e = gather_all::<TBL_LEN>(t, i.dec, &idx);
        finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, i, &e, out);
    } else {
        step_inner_run::<LOG_M, TBL_LEN, IS_U16>(t, i, wid, lw, out);
    }
}

#[attune(wasm128, import_intrinsics)]
#[cold]
#[inline(never)]
fn drain_inner_wasm<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: Wasm128Token,
    a: &mut InstWasm<'_, '_, TBL_LEN>,
    wid: &[v128; 4],
    lw: usize,
    inner_w: usize,
    out: &mut OutRow<'_>,
) {
    while a.xi < inner_w {
        let or_r = v128_or(v128_or(a.r[0], a.r[1]), v128_or(a.r[2], a.r[3]));
        if !v128_any_true(or_r) {
            let raw8 = grid3res_inner_row_gt0_dyn(t, a.xi, a.w8, a.prev, a.cross);
            let idx = idx_all::<LOG_M>(t, &a.cmap, raw8, &a.x);
            let e = gather_all::<TBL_LEN>(t, a.dec, &idx);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, a, &e, out);
        } else {
            step_inner_run::<LOG_M, TBL_LEN, IS_U16>(t, a, wid, lw, out);
        }
    }
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row_wasm<const LOG_M: u32, const TBL_LEN: usize, const IS_U16: bool>(
    t: Wasm128Token,
    md: &DecModelV2,
    dec: &[u32; TBL_LEN],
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
    let mut a = inst_wasm(t, md, dec, words, st, prev, cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
        }
        finish_wasm(t, &a, st);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
    }
    if cross.is_none() {
        while a.xi < inner_w {
            let or_r = v128_or(v128_or(a.r[0], a.r[1]), v128_or(a.r[2], a.r[3]));
            if !v128_any_true(or_r) {
                let raw8 = grid3res_inner_row_gt0_const::<false>(t, a.xi, a.w8, a.prev, None);
                let idx = idx_all::<LOG_M>(t, &a.cmap, raw8, &a.x);
                let e = gather_all::<TBL_LEN>(t, a.dec, &idx);
                finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &e, out);
            } else {
                step_inner_run::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
            }
        }
    } else if a.xi < inner_w {
        drain_inner_wasm::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, inner_w, out);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, out);
    }
    finish_wasm(t, &a, st);
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_pair_wasm<
    const LOG_M: u32,
    const TBL_LEN: usize,
    const CA: bool,
    const CB: bool,
    const IS_U16: bool,
>(
    t: Wasm128Token,
    a: &mut InstWasm<'_, '_, TBL_LEN>,
    b: &mut InstWasm<'_, '_, TBL_LEN>,
    wid: &[v128; 4],
    lw: usize,
    inner_w: usize,
    oa: &mut OutRow<'_>,
    ob: &mut OutRow<'_>,
) {
    while a.xi < inner_w && b.xi < inner_w {
        let or_a = v128_or(v128_or(a.r[0], a.r[1]), v128_or(a.r[2], a.r[3]));
        let or_b = v128_or(v128_or(b.r[0], b.r[1]), v128_or(b.r[2], b.r[3]));
        if !v128_any_true(v128_or(or_a, or_b)) {
            let raw_a = grid3res_inner_row_gt0_const::<CA>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<CB>(t, b.xi, b.w8, b.prev, b.cross);
            let idx_a = idx_all::<LOG_M>(t, &a.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, &b.cmap, raw_b, &b.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, a, &ea, oa);
            finish_all4::<LOG_M, TBL_LEN, IS_U16>(t, b, &eb, ob);
        } else if !all_in_run_wasm(t, &a.r) && !all_in_run_wasm(t, &b.r) {
            let act_a = step_run_mask_wasm(t, &mut a.r);
            let act_b = step_run_mask_wasm(t, &mut b.r);
            let raw_a = grid3res_inner_row_gt0_const::<CA>(t, a.xi, a.w8, a.prev, a.cross);
            let raw_b = grid3res_inner_row_gt0_const::<CB>(t, b.xi, b.w8, b.prev, b.cross);
            let idx_a = idx_all::<LOG_M>(t, &a.cmap, raw_a, &a.x);
            let idx_b = idx_all::<LOG_M>(t, &b.cmap, raw_b, &b.x);
            let ea = gather_all::<TBL_LEN>(t, a.dec, &idx_a);
            let eb = gather_all::<TBL_LEN>(t, b.dec, &idx_b);
            finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, a, &act_a, &ea, oa);
            finish_masked4::<LOG_M, TBL_LEN, IS_U16>(t, b, &act_b, &eb, ob);
        } else {
            step_inner_one_wasm::<LOG_M, TBL_LEN, IS_U16>(t, a, wid, lw, oa);
            step_inner_one_wasm::<LOG_M, TBL_LEN, IS_U16>(t, b, wid, lw, ob);
        }
    }
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn decode_row2_wasm<
    const LOG_M: u32,
    const TBL_LEN: usize,
    const HAS_CROSS: bool,
    const IS_U16: bool,
>(
    t: Wasm128Token,
    md: [&DecModelV2; 2],
    dec: [&[u32; TBL_LEN]; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut OutRow<'_>; 2],
) {
    let wid = ld16_u32(t, widths);
    let [sa, sb] = st;
    let [oa, ob] = out;
    let mut a = inst_wasm(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
    let mut b = inst_wasm(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
    if row == 0 {
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
        }
        finish_wasm(t, &a, sa);
        finish_wasm(t, &b, sb);
        return;
    }
    let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
    let inner_w = min_w.min(lw).saturating_sub(1);
    if a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
    }
    if b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
    }
    if a.xi < inner_w && b.xi < inner_w {
        drain_pair_wasm::<LOG_M, TBL_LEN, HAS_CROSS, HAS_CROSS, IS_U16>(
            t, &mut a, &mut b, &wid, lw, inner_w, oa, ob,
        );
    }
    if a.xi < inner_w {
        drain_inner_wasm::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, inner_w, oa);
    }
    if b.xi < inner_w {
        drain_inner_wasm::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, inner_w, ob);
    }
    while a.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut a, &wid, lw, oa);
    }
    while b.xi < lw {
        step_slow::<LOG_M, TBL_LEN, IS_U16>(t, &mut b, &wid, lw, ob);
    }
    finish_wasm(t, &a, sa);
    finish_wasm(t, &b, sb);
}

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
    match (&md.dec, md.depth > 8) {
        (DecTableV2::M8(dec), false) => decode_row_wasm::<8, TBL_LEN_M8, false>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
        (DecTableV2::M9(dec), false) => decode_row_wasm::<9, TBL_LEN_M9, false>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
        (DecTableV2::M9(dec), true) => decode_row_wasm::<9, TBL_LEN_M9, true>(
            t, md, dec, words, st, widths, lw, row, prev, cross, out,
        ),
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_row2_wasm_dispatch(
    t: Wasm128Token,
    md: [&DecModelV2; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneState; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut OutRow<'_>; 2],
) {
    macro_rules! go2 {
        ($lm:expr, $len:expr, $u16:expr, $d0:expr, $d1:expr) => {{
            if cross.is_some() {
                decode_row2_wasm::<$lm, $len, true, $u16>(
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
                decode_row2_wasm::<$lm, $len, false, $u16>(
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
    match (&md[0].dec, md[0].depth > 8) {
        (DecTableV2::M8(d0), false) => go2!(8, TBL_LEN_M8, false, d0, md[1].dec.as_m8()),
        (DecTableV2::M9(d0), false) => go2!(9, TBL_LEN_M9, false, d0, md[1].dec.as_m9()),
        (DecTableV2::M9(d0), true) => go2!(9, TBL_LEN_M9, true, d0, md[1].dec.as_m9()),
        _ => unreachable!("P_CRES_L8 is U8-only"),
    }
}
