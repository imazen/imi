//! Native 4-lane (`v128`) wasm128 superblock and 4x4 inverse transform kernels.
//!
//! Keeps flowgraph constants in 20 single-`v128` registers (`Kc4`) instead of
//! 46 `f32x8` halves, tracks per-4-column row extents (`er_lo`/`er_hi`/`vr4`)
//! to skip empty right halves, and reads `ac.dc` directly when `fill_dc` is
//! skipped on merged V4 units.

use super::*;

// ---- native 4-lane (`v128`) wasm128 superblock & 4x4 kernels ------------

/// Single-`v128` flowgraph constants for the 4-lane wasm128 superblock and
/// 4x4 kernels (20 `v128`s vs 46 `v128`s in `Kc<Wasm128Token>`).
pub(crate) struct Kc4 {
    sign: core::arch::wasm32::v128,
    r2: core::arch::wasm32::v128,
    c1: core::arch::wasm32::v128,
    c2: core::arch::wasm32::v128,
    c3: core::arch::wasm32::v128,
    k1c: [core::arch::wasm32::v128; 4],
    k1s: [core::arch::wasm32::v128; 4],
    k2c: [core::arch::wasm32::v128; 2],
    k2s: [core::arch::wasm32::v128; 2],
    ca: core::arch::wasm32::v128,
    sa: core::arch::wasm32::v128,
    t4: core::arch::wasm32::v128,
}

impl Kc4 {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        use core::arch::wasm32::f32x4_splat;
        Self {
            sign: f32x4_splat(-0.0),
            r2: f32x4_splat(AAN_R2),
            c1: f32x4_splat(AAN_C1),
            c2: f32x4_splat(AAN_C2),
            c3: f32x4_splat(AAN_C3),
            k1c: [
                f32x4_splat(C1[0]),
                f32x4_splat(C1[1]),
                f32x4_splat(C1[2]),
                f32x4_splat(C1[3]),
            ],
            k1s: [
                f32x4_splat(S1[0]),
                f32x4_splat(S1[1]),
                f32x4_splat(S1[2]),
                f32x4_splat(S1[3]),
            ],
            k2c: [f32x4_splat(C2[0]), f32x4_splat(C2[1])],
            k2s: [f32x4_splat(S2[0]), f32x4_splat(S2[1])],
            ca: f32x4_splat(CA),
            sa: f32x4_splat(SA),
            t4: f32x4_splat(crate::lossy::small::T4),
        }
    }
}

/// Per-channel merged-block descriptor with exact per-4-column row extents
/// (`er_lo`, `er_hi`, `vr4`) for the 4-lane wasm128 kernel.
#[derive(Clone, Copy, Default)]
struct Src4 {
    base: [usize; 4],
    er_lo: [u8; 4],
    er_hi: [u8; 4],
    llf: [[f32; 2]; 2],
    ori: [f32; 4],
    vr4: [u8; 4],
    cn: u8,
    flat: bool,
}

impl Src4 {
    #[inline(always)]
    fn from_src(s: &Src) -> Self {
        let vr4 = [
            s.vr[0],
            if s.cn > 4 { s.vr[0] } else { 0 },
            s.vr[1],
            if s.cn > 12 { s.vr[1] } else { 0 },
        ];
        Self {
            base: s.base,
            er_lo: s.er,
            er_hi: s.er,
            llf: s.llf,
            ori: s.ori,
            vr4,
            cn: s.cn,
            flat: s.flat,
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn make_src4_ch<const PW: usize, const PH: usize>(
    t: &Tables,
    mode: LossyEntropy,
    ch: usize,
    q: &[i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    (r, x0, bw): (usize, usize, usize),
    aq: f32,
) -> Src4 {
    let shape_idx = match (PW, PH) {
        (2, 2) => 0,
        (2, 1) => 1,
        _ => 2,
    };
    let shape = match shape_idx {
        0 => Shape::S16x16,
        1 => Shape::S16x8,
        _ => Shape::S8x16,
    };
    let dq = &t.dq[ch][shape_idx];
    let sc = &t.sc[shape_idx];
    let mut src = Src4::default();
    let mut dcs = [[0.0f32; 2]; 2];
    let (mut cn, mut vr4) = (PW, [PH, 0, 0, 0]);
    let mut ac = false;
    let base0 = (r * bw + x0) * NCH * 64 + ch * 64;
    let mut has_ori = false;
    for py in 0..PH {
        for px in 0..PW {
            let p = py * PW + px;
            let b = (r + py) * bw + x0 + px;
            let base = (b * NCH + ch) * 64;
            src.base[p] = base;
            let dcv = if let Some(dc) = dc {
                dc[b * NCH + ch]
            } else {
                q[base]
            };
            dcs[py][px] = dcv as f32 * t.dc_step[ch];
            let (er_lo, er_hi, ec) = unit_extent_halves(t, mode, eobs[b * NCH + ch]);
            src.er_lo[p] = er_lo;
            src.er_hi[p] = er_hi;
            if p == 0 {
                has_ori = er_lo > 0;
            }
            if er_lo > 0 {
                ac = true;
                vr4[px * 2] = vr4[px * 2].max(py * 8 + er_lo as usize);
            }
            if er_hi > 0 {
                ac = true;
                vr4[px * 2 + 1] = vr4[px * 2 + 1].max(py * 8 + er_hi as usize);
            }
            if er_lo > 0 || er_hi > 0 {
                cn = cn.max(px * 8 + ec as usize);
            }
            if p > 0 && has_ori {
                let o = q[base0 + py * 8 + px];
                if o != 0 {
                    src.ori[p] = o as f32 * (dq[py * 8 * 16 + px * 8] * aq);
                    vr4[px * 2] = vr4[px * 2].max(py * 8 + 1);
                    cn = cn.max(px * 8 + 1);
                }
            }
        }
    }
    let l = dcs_to_llf(shape, dcs);
    let mut llf_ac = false;
    for v in 0..PH {
        for u in 0..PW {
            src.llf[v][u] = l[v][u] * sc[v * 16 + u];
            llf_ac |= (v, u) != (0, 0) && src.llf[v][u] != 0.0;
        }
    }
    src.vr4 = [vr4[0] as u8, vr4[1] as u8, vr4[2] as u8, vr4[3] as u8];
    src.cn = cn as u8;
    src.flat = !ac && !llf_ac;
    src
}

#[inline(always)]
fn transpose4_v128(r: [core::arch::wasm32::v128; 4]) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::i32x4_shuffle;
    let t0 = i32x4_shuffle::<0, 1, 4, 5>(r[0], r[1]);
    let t1 = i32x4_shuffle::<2, 3, 6, 7>(r[0], r[1]);
    let t2 = i32x4_shuffle::<0, 1, 4, 5>(r[2], r[3]);
    let t3 = i32x4_shuffle::<2, 3, 6, 7>(r[2], r[3]);
    [
        i32x4_shuffle::<0, 2, 4, 6>(t0, t2),
        i32x4_shuffle::<1, 3, 5, 7>(t0, t2),
        i32x4_shuffle::<0, 2, 4, 6>(t1, t3),
        i32x4_shuffle::<1, 3, 5, 7>(t1, t3),
    ]
}

#[inline(always)]
fn pass8_full_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 8]) {
    use core::arch::wasm32::*;
    let tmp10 = f32x4_add(v[0], v[4]);
    let tmp11 = f32x4_sub(v[0], v[4]);
    let tmp13 = f32x4_add(v[2], v[6]);
    let tmp12 = f32x4_sub(f32x4_mul(f32x4_sub(v[2], v[6]), k.r2), tmp13);
    let e0 = f32x4_add(tmp10, tmp13);
    let e3 = f32x4_sub(tmp10, tmp13);
    let e1 = f32x4_add(tmp11, tmp12);
    let e2 = f32x4_sub(tmp11, tmp12);
    let z13 = f32x4_add(v[5], v[3]);
    let z10 = f32x4_sub(v[5], v[3]);
    let z11 = f32x4_add(v[1], v[7]);
    let z12 = f32x4_sub(v[1], v[7]);
    let t7 = f32x4_add(z11, z13);
    let t11 = f32x4_mul(f32x4_sub(z11, z13), k.r2);
    let z5 = f32x4_mul(f32x4_add(z10, z12), k.c1);
    let t10 = f32x4_sub(z5, f32x4_mul(z12, k.c2));
    let t12 = f32x4_sub(z5, f32x4_mul(z10, k.c3));
    let t6 = f32x4_sub(t12, t7);
    let t5 = f32x4_sub(t11, t6);
    let t4 = f32x4_sub(t10, t5);
    v[0] = f32x4_add(e0, t7);
    v[7] = f32x4_sub(e0, t7);
    v[1] = f32x4_add(e1, t6);
    v[6] = f32x4_sub(e1, t6);
    v[2] = f32x4_add(e2, t5);
    v[5] = f32x4_sub(e2, t5);
    v[3] = f32x4_add(e3, t4);
    v[4] = f32x4_sub(e3, t4);
}

#[inline(always)]
fn pass8_4_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 8]) {
    use core::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let (v0, v1, v2, v3) = (v[0], v[1], v[2], v[3]);
    let tmp12 = f32x4_sub(f32x4_mul(v2, k.r2), v2);
    let e0 = f32x4_add(v0, v2);
    let e3 = f32x4_sub(v0, v2);
    let e1 = f32x4_add(v0, tmp12);
    let e2 = f32x4_sub(v0, tmp12);
    let z13 = v3;
    let z10 = f32x4_sub(zero, v3);
    let z11 = v1;
    let z12 = v1;
    let t7 = f32x4_add(z11, z13);
    let t11 = f32x4_mul(f32x4_sub(z11, z13), k.r2);
    let z5 = f32x4_mul(f32x4_add(z10, z12), k.c1);
    let t10 = f32x4_sub(z5, f32x4_mul(z12, k.c2));
    let t12 = f32x4_sub(z5, f32x4_mul(z10, k.c3));
    let t6 = f32x4_sub(t12, t7);
    let t5 = f32x4_sub(t11, t6);
    let t4 = f32x4_sub(t10, t5);
    v[0] = f32x4_add(e0, t7);
    v[7] = f32x4_sub(e0, t7);
    v[1] = f32x4_add(e1, t6);
    v[6] = f32x4_sub(e1, t6);
    v[2] = f32x4_add(e2, t5);
    v[5] = f32x4_sub(e2, t5);
    v[3] = f32x4_add(e3, t4);
    v[4] = f32x4_sub(e3, t4);
}

#[inline(always)]
fn pass8_2_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 8]) {
    use core::arch::wasm32::*;
    let (v0, v1) = (v[0], v[1]);
    let t7 = v1;
    let t11 = f32x4_mul(v1, k.r2);
    let z5 = f32x4_mul(v1, k.c1);
    let t10 = f32x4_sub(z5, f32x4_mul(v1, k.c2));
    let t6 = f32x4_sub(z5, t7);
    let t5 = f32x4_sub(t11, t6);
    let t4 = f32x4_sub(t10, t5);
    v[0] = f32x4_add(v0, t7);
    v[7] = f32x4_sub(v0, t7);
    v[1] = f32x4_add(v0, t6);
    v[6] = f32x4_sub(v0, t6);
    v[2] = f32x4_add(v0, t5);
    v[5] = f32x4_sub(v0, t5);
    v[3] = f32x4_add(v0, t4);
    v[4] = f32x4_sub(v0, t4);
}

#[inline(always)]
fn pass8_nz_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 8], nz: usize) {
    match nz {
        0 => {}
        1 => *v = [v[0]; 8],
        2 => pass8_2_4lane(k, v),
        3 | 4 => pass8_4_4lane(k, v),
        _ => pass8_full_4lane(k, v),
    }
}

#[inline(always)]
fn iiv4_4lane(k: &Kc4, p: [core::arch::wasm32::v128; 4]) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::*;
    let a0 = f32x4_sub(f32x4_mul(p[0], k.k2c[0]), f32x4_mul(p[3], k.k2s[0]));
    let b0 = f32x4_add(f32x4_mul(p[0], k.k2s[0]), f32x4_mul(p[3], k.k2c[0]));
    let a1 = f32x4_sub(f32x4_mul(p[1], k.k2c[1]), f32x4_mul(p[2], k.k2s[1]));
    let b1 = f32x4_add(f32x4_mul(p[1], k.k2s[1]), f32x4_mul(p[2], k.k2c[1]));
    let c0 = f32x4_add(f32x4_mul(a0, k.ca), f32x4_mul(a1, k.sa));
    let c1 = f32x4_sub(f32x4_mul(a0, k.sa), f32x4_mul(a1, k.ca));
    let d0 = f32x4_sub(f32x4_mul(b0, k.ca), f32x4_mul(b1, k.sa));
    let d1 = f32x4_add(f32x4_mul(b0, k.sa), f32x4_mul(b1, k.ca));
    [
        f32x4_add(c0, d1),
        f32x4_sub(c0, d1),
        f32x4_add(c1, d0),
        f32x4_sub(c1, d0),
    ]
}

#[inline(always)]
fn iiv4_2_4lane(
    k: &Kc4,
    p0: core::arch::wasm32::v128,
    p1: core::arch::wasm32::v128,
) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::*;
    let a0 = f32x4_mul(p0, k.k2c[0]);
    let b0 = f32x4_mul(p0, k.k2s[0]);
    let a1 = f32x4_mul(p1, k.k2c[1]);
    let b1 = f32x4_mul(p1, k.k2s[1]);
    let c0 = f32x4_add(f32x4_mul(a0, k.ca), f32x4_mul(a1, k.sa));
    let c1 = f32x4_sub(f32x4_mul(a0, k.sa), f32x4_mul(a1, k.ca));
    let d0 = f32x4_sub(f32x4_mul(b0, k.ca), f32x4_mul(b1, k.sa));
    let d1 = f32x4_add(f32x4_mul(b0, k.sa), f32x4_mul(b1, k.ca));
    [
        f32x4_add(c0, d1),
        f32x4_sub(c0, d1),
        f32x4_add(c1, d0),
        f32x4_sub(c1, d0),
    ]
}

#[inline(always)]
fn iiv4_1_4lane(k: &Kc4, p0: core::arch::wasm32::v128) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::*;
    let a0 = f32x4_mul(p0, k.k2c[0]);
    let b0 = f32x4_mul(p0, k.k2s[0]);
    let (c0, c1) = (f32x4_mul(a0, k.ca), f32x4_mul(a0, k.sa));
    let (d0, d1) = (f32x4_mul(b0, k.ca), f32x4_mul(b0, k.sa));
    [
        f32x4_add(c0, d1),
        f32x4_sub(c0, d1),
        f32x4_add(c1, d0),
        f32x4_sub(c1, d0),
    ]
}

#[inline(always)]
fn pass16_2_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 16]) {
    use core::arch::wasm32::*;
    let (v0, g0) = (v[0], v[1]);
    let c = iiv4_1_4lane(k, f32x4_mul(g0, k.k1c[0]));
    let d = iiv4_1_4lane(k, f32x4_mul(g0, k.k1s[0]));
    for t in 0..4 {
        let o0 = f32x4_add(c[t], d[3 - t]);
        let o1 = f32x4_sub(c[t], d[3 - t]);
        v[2 * t] = f32x4_add(v0, o0);
        v[15 - 2 * t] = f32x4_sub(v0, o0);
        v[2 * t + 1] = f32x4_add(v0, o1);
        v[14 - 2 * t] = f32x4_sub(v0, o1);
    }
}

#[inline(always)]
fn pass16_4_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 16]) {
    use core::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let mut e = [v[0], v[2], zero, zero, zero, zero, zero, zero];
    pass8_2_4lane(k, &mut e);
    let (g0, g1) = (v[1], v[3]);
    let c = iiv4_2_4lane(k, f32x4_mul(g0, k.k1c[0]), f32x4_mul(g1, k.k1c[1]));
    let d = iiv4_2_4lane(
        k,
        f32x4_mul(g0, k.k1s[0]),
        v128_xor(f32x4_mul(g1, k.k1s[1]), k.sign),
    );
    for t in 0..4 {
        let o0 = f32x4_add(c[t], d[3 - t]);
        let o1 = f32x4_sub(c[t], d[3 - t]);
        v[2 * t] = f32x4_add(e[2 * t], o0);
        v[15 - 2 * t] = f32x4_sub(e[2 * t], o0);
        v[2 * t + 1] = f32x4_add(e[2 * t + 1], o1);
        v[14 - 2 * t] = f32x4_sub(e[2 * t + 1], o1);
    }
}

#[inline(never)]
fn pass16_wide_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 16], nz: usize) {
    use core::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let mut e = [zero; 8];
    let mut a = [zero; 4];
    let mut b = [zero; 4];
    if nz <= 8 {
        for m in 0..4 {
            e[m] = v[2 * m];
            let gm = v[2 * m + 1];
            a[m] = f32x4_mul(gm, k.k1c[m]);
            b[m] = f32x4_mul(gm, k.k1s[m]);
        }
        pass8_4_4lane(k, &mut e);
    } else {
        for m in 0..8 {
            e[m] = v[2 * m];
        }
        pass8_full_4lane(k, &mut e);
        for m in 0..4 {
            let gm = v[2 * m + 1];
            let g7 = v[2 * (7 - m) + 1];
            a[m] = f32x4_sub(f32x4_mul(gm, k.k1c[m]), f32x4_mul(g7, k.k1s[m]));
            b[m] = f32x4_add(f32x4_mul(gm, k.k1s[m]), f32x4_mul(g7, k.k1c[m]));
        }
    }
    let c = iiv4_4lane(k, a);
    let d = iiv4_4lane(
        k,
        [b[0], v128_xor(b[1], k.sign), b[2], v128_xor(b[3], k.sign)],
    );
    for t in 0..4 {
        let o0 = f32x4_add(c[t], d[3 - t]);
        let o1 = f32x4_sub(c[t], d[3 - t]);
        v[2 * t] = f32x4_add(e[2 * t], o0);
        v[15 - 2 * t] = f32x4_sub(e[2 * t], o0);
        v[2 * t + 1] = f32x4_add(e[2 * t + 1], o1);
        v[14 - 2 * t] = f32x4_sub(e[2 * t + 1], o1);
    }
}

#[inline(always)]
fn pass16_nz_4lane(k: &Kc4, v: &mut [core::arch::wasm32::v128; 16], nz: usize) {
    match nz {
        0 => {}
        1 => *v = [v[0]; 16],
        2 => pass16_2_4lane(k, v),
        3 | 4 => pass16_4_4lane(k, v),
        _ => pass16_wide_4lane(k, v, nz),
    }
}

#[inline(always)]
fn store_band4_16(
    token: Wasm128Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    y0: usize,
    off: usize,
    row16: &[core::arch::wasm32::v128; 16],
) {
    use magetypes::simd::generic::f32x4;
    let out0 = transpose4_v128([row16[0], row16[1], row16[2], row16[3]]);
    let out1 = transpose4_v128([row16[4], row16[5], row16[6], row16[7]]);
    let out2 = transpose4_v128([row16[8], row16[9], row16[10], row16[11]]);
    let out3 = transpose4_v128([row16[12], row16[13], row16[14], row16[15]]);
    let base = (ch * 8 + y0) * stride + off;
    for y in 0..4 {
        let r4 = band[base + y * stride..][..16].as_chunks_mut::<4>().0;
        f32x4::from_repr_t(token, out0[y]).store(&mut r4[0]);
        f32x4::from_repr_t(token, out1[y]).store(&mut r4[1]);
        f32x4::from_repr_t(token, out2[y]).store(&mut r4[2]);
        f32x4::from_repr_t(token, out3[y]).store(&mut r4[3]);
    }
}

#[inline(always)]
fn store_band4_16_const(
    token: Wasm128Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    y0: usize,
    off: usize,
    dc4: core::arch::wasm32::v128,
) {
    use core::arch::wasm32::i32x4_shuffle;
    use magetypes::simd::generic::f32x4;
    let rows = [
        i32x4_shuffle::<0, 0, 0, 0>(dc4, dc4),
        i32x4_shuffle::<1, 1, 1, 1>(dc4, dc4),
        i32x4_shuffle::<2, 2, 2, 2>(dc4, dc4),
        i32x4_shuffle::<3, 3, 3, 3>(dc4, dc4),
    ];
    let base = (ch * 8 + y0) * stride + off;
    for (y, &rv) in rows.iter().enumerate() {
        let v = f32x4::from_repr_t(token, rv);
        let r4 = band[base + y * stride..][..16].as_chunks_mut::<4>().0;
        v.store(&mut r4[0]);
        v.store(&mut r4[1]);
        v.store(&mut r4[2]);
        v.store(&mut r4[3]);
    }
}

#[inline(always)]
fn store_band4_8(
    token: Wasm128Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    y0: usize,
    off: usize,
    row8: &[core::arch::wasm32::v128; 8],
) {
    use magetypes::simd::generic::f32x4;
    let out0 = transpose4_v128([row8[0], row8[1], row8[2], row8[3]]);
    let out1 = transpose4_v128([row8[4], row8[5], row8[6], row8[7]]);
    let base = (ch * 8 + y0) * stride + off;
    for y in 0..4 {
        let r4 = band[base + y * stride..][..8].as_chunks_mut::<4>().0;
        f32x4::from_repr_t(token, out0[y]).store(&mut r4[0]);
        f32x4::from_repr_t(token, out1[y]).store(&mut r4[1]);
    }
}

#[inline(always)]
fn fill_tile8_4lane(
    token: Wasm128Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    off: usize,
    v: f32,
) {
    use magetypes::simd::generic::f32x4;
    let vv = f32x4::splat_t(token, v);
    let base = ch * 8 * stride + off;
    for y in 0..8 {
        let r4 = band[base + y * stride..][..8].as_chunks_mut::<4>().0;
        vv.store(&mut r4[0]);
        vv.store(&mut r4[1]);
    }
}

#[inline(always)]
fn fill_tile16_4lane(
    token: Wasm128Token,
    band: &mut [f32],
    ch: usize,
    stride: usize,
    off: usize,
    v: f32,
) {
    use magetypes::simd::generic::f32x4;
    let vv = f32x4::splat_t(token, v);
    let base = ch * 8 * stride + off;
    for y in 0..8 {
        let r4 = band[base + y * stride..][..16].as_chunks_mut::<4>().0;
        vv.store(&mut r4[0]);
        vv.store(&mut r4[1]);
        vv.store(&mut r4[2]);
        vv.store(&mut r4[3]);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn load_quad_unit(
    token: Wasm128Token,
    q: &mut [i32],
    base: usize,
    er: usize,
    dq4: &[[f32; 4]],
    row_base: usize,
    strip: usize,
    half: usize,
    aqv: core::arch::wasm32::v128,
    has_aq: bool,
    clear_q: bool,
    clear_dc: bool,
    dst: &mut [core::arch::wasm32::v128],
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{f32x4, i32x4};
    if er == 0 {
        if clear_dc && half == 0 {
            q[base] = 0;
        }
        return;
    }
    let unit = &mut q[base..base + 64];
    let q4 = unit.as_chunks_mut::<4>().0;
    let zero_q = i32x4::zero_t(token);
    for y in 0..er {
        let qi = i32x4::load_t(token, &q4[y * 2 + half]).into_repr();
        let d = f32x4::load_t(token, &dq4[(row_base + y) * 4 + strip]).into_repr();
        let dv = if has_aq { f32x4_mul(d, aqv) } else { d };
        dst[y] = f32x4_mul(f32x4_convert_i32x4(qi), dv);
        if clear_q {
            zero_q.store(&mut q4[y * 2 + half]);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn group_channel_16x16_4lane_wasm128(
    token: Wasm128Token,
    k: &Kc4,
    ch: usize,
    q: &mut [i32],
    s: &Src4,
    dq: &[f32; 256],
    aq: f32,
    top: &mut [f32],
    bot: &mut [f32],
    stride: usize,
    off: usize,
    clear_q: bool,
    clear_dc: bool,
) {
    use core::arch::wasm32::*;
    if s.flat {
        let v = s.llf[0][0];
        fill_tile16_4lane(token, top, ch, stride, off, v);
        fill_tile16_4lane(token, bot, ch, stride, off, v);
        if clear_dc {
            for &b in &s.base[..4] {
                q[b] = 0;
            }
        }
        return;
    }
    let zero = f32x4_splat(0.0);
    let has_aq = aq != 1.0;
    let aqv = f32x4_splat(aq);
    let dq4 = dq.as_chunks::<4>().0;
    let cn = s.cn as usize;

    // Strip 0 (columns 0..4): always populated (contains LLF).
    let mut col0 = [zero; 16];
    load_quad_unit(
        token,
        q,
        s.base[0],
        s.er_lo[0] as usize,
        dq4,
        0,
        0,
        0,
        aqv,
        has_aq,
        clear_q,
        clear_dc,
        &mut col0[0..8],
    );
    load_quad_unit(
        token,
        q,
        s.base[2],
        s.er_lo[2] as usize,
        dq4,
        8,
        0,
        0,
        aqv,
        has_aq,
        clear_q,
        clear_dc,
        &mut col0[8..16],
    );
    col0[0] = f32x4_replace_lane::<0>(col0[0], s.llf[0][0]);
    col0[0] = f32x4_replace_lane::<1>(col0[0], s.llf[0][1]);
    col0[1] = f32x4_replace_lane::<0>(col0[1], s.llf[1][0]);
    col0[1] = f32x4_replace_lane::<1>(col0[1], s.llf[1][1]);
    col0[8] = f32x4_replace_lane::<0>(col0[8], s.ori[2]);
    pass16_nz_4lane(k, &mut col0, s.vr4[0] as usize);

    // Fast path: all nonzero columns lie in u = 0..4 (skip strips 1..3 and `mid`).
    if cn <= 4 {
        if clear_dc {
            q[s.base[1]] = 0;
            q[s.base[3]] = 0;
        }
        for ty in 0..4 {
            let t = transpose4_v128([
                col0[ty * 4],
                col0[ty * 4 + 1],
                col0[ty * 4 + 2],
                col0[ty * 4 + 3],
            ]);
            let (band, y0) = if ty < 2 {
                (&mut *top, ty * 4)
            } else {
                (&mut *bot, (ty - 2) * 4)
            };
            if cn == 1 {
                store_band4_16_const(token, band, ch, stride, y0, off, t[0]);
            } else {
                let mut row16 = [zero; 16];
                row16[0] = t[0];
                row16[1] = t[1];
                row16[2] = t[2];
                row16[3] = t[3];
                pass16_nz_4lane(k, &mut row16, cn);
                store_band4_16(token, band, ch, stride, y0, off, &row16);
            }
        }
        return;
    }

    let mut mid = [[[zero; 4]; 4]; 4];
    for ty in 0..4 {
        mid[ty][0] = transpose4_v128([
            col0[ty * 4],
            col0[ty * 4 + 1],
            col0[ty * 4 + 2],
            col0[ty * 4 + 3],
        ]);
    }
    // Strip 1 (columns 4..8)
    if s.vr4[1] > 0 {
        let mut col = [zero; 16];
        load_quad_unit(
            token,
            q,
            s.base[0],
            s.er_hi[0] as usize,
            dq4,
            0,
            1,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col[0..8],
        );
        load_quad_unit(
            token,
            q,
            s.base[2],
            s.er_hi[2] as usize,
            dq4,
            8,
            1,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col[8..16],
        );
        pass16_nz_4lane(k, &mut col, s.vr4[1] as usize);
        for ty in 0..4 {
            mid[ty][1] = transpose4_v128([
                col[ty * 4],
                col[ty * 4 + 1],
                col[ty * 4 + 2],
                col[ty * 4 + 3],
            ]);
        }
    }
    // Strip 2 (columns 8..12)
    if s.vr4[2] > 0 {
        let mut col = [zero; 16];
        load_quad_unit(
            token,
            q,
            s.base[1],
            s.er_lo[1] as usize,
            dq4,
            0,
            2,
            0,
            aqv,
            has_aq,
            clear_q,
            clear_dc,
            &mut col[0..8],
        );
        load_quad_unit(
            token,
            q,
            s.base[3],
            s.er_lo[3] as usize,
            dq4,
            8,
            2,
            0,
            aqv,
            has_aq,
            clear_q,
            clear_dc,
            &mut col[8..16],
        );
        col[0] = f32x4_replace_lane::<0>(col[0], s.ori[1]);
        col[8] = f32x4_replace_lane::<0>(col[8], s.ori[3]);
        pass16_nz_4lane(k, &mut col, s.vr4[2] as usize);
        for ty in 0..4 {
            mid[ty][2] = transpose4_v128([
                col[ty * 4],
                col[ty * 4 + 1],
                col[ty * 4 + 2],
                col[ty * 4 + 3],
            ]);
        }
    } else if clear_dc {
        q[s.base[1]] = 0;
        q[s.base[3]] = 0;
    }
    // Strip 3 (columns 12..16)
    if s.vr4[3] > 0 {
        let mut col = [zero; 16];
        load_quad_unit(
            token,
            q,
            s.base[1],
            s.er_hi[1] as usize,
            dq4,
            0,
            3,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col[0..8],
        );
        load_quad_unit(
            token,
            q,
            s.base[3],
            s.er_hi[3] as usize,
            dq4,
            8,
            3,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col[8..16],
        );
        pass16_nz_4lane(k, &mut col, s.vr4[3] as usize);
        for ty in 0..4 {
            mid[ty][3] = transpose4_v128([
                col[ty * 4],
                col[ty * 4 + 1],
                col[ty * 4 + 2],
                col[ty * 4 + 3],
            ]);
        }
    }

    for ty in 0..4 {
        let mut row16 = [
            mid[ty][0][0],
            mid[ty][0][1],
            mid[ty][0][2],
            mid[ty][0][3],
            mid[ty][1][0],
            mid[ty][1][1],
            mid[ty][1][2],
            mid[ty][1][3],
            mid[ty][2][0],
            mid[ty][2][1],
            mid[ty][2][2],
            mid[ty][2][3],
            mid[ty][3][0],
            mid[ty][3][1],
            mid[ty][3][2],
            mid[ty][3][3],
        ];
        pass16_nz_4lane(k, &mut row16, cn);
        let (band, y0) = if ty < 2 {
            (&mut *top, ty * 4)
        } else {
            (&mut *bot, (ty - 2) * 4)
        };
        store_band4_16(token, band, ch, stride, y0, off, &row16);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn group_channel_16x8_4lane_wasm128(
    token: Wasm128Token,
    k: &Kc4,
    ch: usize,
    q: &mut [i32],
    s: &Src4,
    dq: &[f32; 256],
    aq: f32,
    top: &mut [f32],
    stride: usize,
    off: usize,
    clear_q: bool,
    clear_dc: bool,
) {
    use core::arch::wasm32::*;
    if s.flat {
        fill_tile16_4lane(token, top, ch, stride, off, s.llf[0][0]);
        if clear_dc {
            q[s.base[0]] = 0;
            q[s.base[1]] = 0;
        }
        return;
    }
    let zero = f32x4_splat(0.0);
    let has_aq = aq != 1.0;
    let aqv = f32x4_splat(aq);
    let dq4 = dq.as_chunks::<4>().0;
    let cn = s.cn as usize;

    let mut col0 = [zero; 8];
    load_quad_unit(
        token,
        q,
        s.base[0],
        s.er_lo[0] as usize,
        dq4,
        0,
        0,
        0,
        aqv,
        has_aq,
        clear_q,
        clear_dc,
        &mut col0,
    );
    col0[0] = f32x4_replace_lane::<0>(col0[0], s.llf[0][0]);
    col0[0] = f32x4_replace_lane::<1>(col0[0], s.llf[0][1]);
    pass8_nz_4lane(k, &mut col0, s.vr4[0] as usize);

    if cn <= 4 {
        if clear_dc {
            q[s.base[1]] = 0;
        }
        for ty in 0..2 {
            let t = transpose4_v128([
                col0[ty * 4],
                col0[ty * 4 + 1],
                col0[ty * 4 + 2],
                col0[ty * 4 + 3],
            ]);
            if cn == 1 {
                store_band4_16_const(token, top, ch, stride, ty * 4, off, t[0]);
            } else {
                let mut row16 = [zero; 16];
                row16[0] = t[0];
                row16[1] = t[1];
                row16[2] = t[2];
                row16[3] = t[3];
                pass16_nz_4lane(k, &mut row16, cn);
                store_band4_16(token, top, ch, stride, ty * 4, off, &row16);
            }
        }
        return;
    }

    let mut mid = [[[zero; 4]; 4]; 2];
    for ty in 0..2 {
        mid[ty][0] = transpose4_v128([
            col0[ty * 4],
            col0[ty * 4 + 1],
            col0[ty * 4 + 2],
            col0[ty * 4 + 3],
        ]);
    }
    if s.vr4[1] > 0 {
        let mut col = [zero; 8];
        load_quad_unit(
            token,
            q,
            s.base[0],
            s.er_hi[0] as usize,
            dq4,
            0,
            1,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col,
        );
        pass8_nz_4lane(k, &mut col, s.vr4[1] as usize);
        for ty in 0..2 {
            mid[ty][1] = transpose4_v128([
                col[ty * 4],
                col[ty * 4 + 1],
                col[ty * 4 + 2],
                col[ty * 4 + 3],
            ]);
        }
    }
    if s.vr4[2] > 0 {
        let mut col = [zero; 8];
        load_quad_unit(
            token,
            q,
            s.base[1],
            s.er_lo[1] as usize,
            dq4,
            0,
            2,
            0,
            aqv,
            has_aq,
            clear_q,
            clear_dc,
            &mut col,
        );
        col[0] = f32x4_replace_lane::<0>(col[0], s.ori[1]);
        pass8_nz_4lane(k, &mut col, s.vr4[2] as usize);
        for ty in 0..2 {
            mid[ty][2] = transpose4_v128([
                col[ty * 4],
                col[ty * 4 + 1],
                col[ty * 4 + 2],
                col[ty * 4 + 3],
            ]);
        }
    } else if clear_dc {
        q[s.base[1]] = 0;
    }
    if s.vr4[3] > 0 {
        let mut col = [zero; 8];
        load_quad_unit(
            token,
            q,
            s.base[1],
            s.er_hi[1] as usize,
            dq4,
            0,
            3,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col,
        );
        pass8_nz_4lane(k, &mut col, s.vr4[3] as usize);
        for ty in 0..2 {
            mid[ty][3] = transpose4_v128([
                col[ty * 4],
                col[ty * 4 + 1],
                col[ty * 4 + 2],
                col[ty * 4 + 3],
            ]);
        }
    }

    for ty in 0..2 {
        let mut row16 = [
            mid[ty][0][0],
            mid[ty][0][1],
            mid[ty][0][2],
            mid[ty][0][3],
            mid[ty][1][0],
            mid[ty][1][1],
            mid[ty][1][2],
            mid[ty][1][3],
            mid[ty][2][0],
            mid[ty][2][1],
            mid[ty][2][2],
            mid[ty][2][3],
            mid[ty][3][0],
            mid[ty][3][1],
            mid[ty][3][2],
            mid[ty][3][3],
        ];
        pass16_nz_4lane(k, &mut row16, cn);
        store_band4_16(token, top, ch, stride, ty * 4, off, &row16);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn group_channel_8x16_4lane_wasm128(
    token: Wasm128Token,
    k: &Kc4,
    ch: usize,
    q: &mut [i32],
    s: &Src4,
    dq: &[f32; 256],
    aq: f32,
    top: &mut [f32],
    bot: &mut [f32],
    stride: usize,
    off: usize,
    clear_q: bool,
    clear_dc: bool,
) {
    use core::arch::wasm32::*;
    if s.flat {
        let v = s.llf[0][0];
        fill_tile8_4lane(token, top, ch, stride, off, v);
        fill_tile8_4lane(token, bot, ch, stride, off, v);
        if clear_dc {
            q[s.base[0]] = 0;
            q[s.base[1]] = 0;
        }
        return;
    }
    let zero = f32x4_splat(0.0);
    let has_aq = aq != 1.0;
    let aqv = f32x4_splat(aq);
    let dq4 = dq.as_chunks::<4>().0;
    let cn = s.cn as usize;

    let mut col0 = [zero; 16];
    load_quad_unit(
        token,
        q,
        s.base[0],
        s.er_lo[0] as usize,
        dq4,
        0,
        0,
        0,
        aqv,
        has_aq,
        clear_q,
        clear_dc,
        &mut col0[0..8],
    );
    load_quad_unit(
        token,
        q,
        s.base[1],
        s.er_lo[1] as usize,
        dq4,
        8,
        0,
        0,
        aqv,
        has_aq,
        clear_q,
        clear_dc,
        &mut col0[8..16],
    );
    col0[0] = f32x4_replace_lane::<0>(col0[0], s.llf[0][0]);
    col0[1] = f32x4_replace_lane::<0>(col0[1], s.llf[1][0]);
    col0[8] = f32x4_replace_lane::<0>(col0[8], s.ori[1]);
    pass16_nz_4lane(k, &mut col0, s.vr4[0] as usize);

    if cn <= 4 {
        for ty in 0..4 {
            let t = transpose4_v128([
                col0[ty * 4],
                col0[ty * 4 + 1],
                col0[ty * 4 + 2],
                col0[ty * 4 + 3],
            ]);
            let mut row8 = [t[0], t[1], t[2], t[3], zero, zero, zero, zero];
            pass8_nz_4lane(k, &mut row8, cn);
            let (band, y0) = if ty < 2 {
                (&mut *top, ty * 4)
            } else {
                (&mut *bot, (ty - 2) * 4)
            };
            store_band4_8(token, band, ch, stride, y0, off, &row8);
        }
        return;
    }

    let mut col1 = [zero; 16];
    if s.vr4[1] > 0 {
        load_quad_unit(
            token,
            q,
            s.base[0],
            s.er_hi[0] as usize,
            dq4,
            0,
            1,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col1[0..8],
        );
        load_quad_unit(
            token,
            q,
            s.base[1],
            s.er_hi[1] as usize,
            dq4,
            8,
            1,
            1,
            aqv,
            has_aq,
            clear_q,
            false,
            &mut col1[8..16],
        );
        pass16_nz_4lane(k, &mut col1, s.vr4[1] as usize);
    }

    for ty in 0..4 {
        let t0 = transpose4_v128([
            col0[ty * 4],
            col0[ty * 4 + 1],
            col0[ty * 4 + 2],
            col0[ty * 4 + 3],
        ]);
        let t1 = if s.vr4[1] > 0 {
            transpose4_v128([
                col1[ty * 4],
                col1[ty * 4 + 1],
                col1[ty * 4 + 2],
                col1[ty * 4 + 3],
            ])
        } else {
            [zero; 4]
        };
        let mut row8 = [t0[0], t0[1], t0[2], t0[3], t1[0], t1[1], t1[2], t1[3]];
        pass8_nz_4lane(k, &mut row8, cn);
        let (band, y0) = if ty < 2 {
            (&mut *top, ty * 4)
        } else {
            (&mut *bot, (ty - 2) * 4)
        };
        store_band4_8(token, band, ch, stride, y0, off, &row8);
    }
}

/// 4-lane (`v128`) unmerged block reconstruction for blocks with at least one
/// 4x4 split channel (`small.split[b] != 0`): zero `f32x8` register spilling.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn recon_unmerged_4lane_wasm128(
    token: Wasm128Token,
    k: &Kc4,
    t: &Tables,
    mode: LossyEntropy,
    q: &mut [i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx: usize,
    px0: usize,
    dq8: &[[f32; 64]; 3],
    aqr: &[f32],
    top: &mut [f32],
    stride: usize,
    small: crate::lossy::simd::Small<'_>,
    clear_q: bool,
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{f32x4, i32x4};

    #[inline(always)]
    fn pass4_v(t4: v128, v0: v128, v1: v128, v2: v128, v3: v128) -> [v128; 4] {
        let e0 = f32x4_add(v0, v2);
        let e1 = f32x4_sub(v0, v2);
        let o0 = f32x4_add(v1, f32x4_mul(v3, t4));
        let o1 = f32x4_sub(f32x4_mul(v1, t4), v3);
        [
            f32x4_add(e0, o0),
            f32x4_add(e1, o1),
            f32x4_sub(e1, o1),
            f32x4_sub(e0, o0),
        ]
    }

    let b = r * bw + bx;
    let split = small.split.get(b).copied().unwrap_or(0);
    let aq_s = aqr.get(bx).copied();
    let has_aq = matches!(aq_s, Some(s) if s != 1.0);
    let a = aq_s.unwrap_or(1.0);
    let aqv = f32x4_splat(a);
    let aqv0 = f32x4_replace_lane::<0>(aqv, 1.0);
    let zero = f32x4_splat(0.0);
    let zero_q = i32x4::zero_t(token);
    let off = (bx - px0) * 8;

    for ch in 0..3 {
        let eob = eobs[b * 3 + ch];
        if split >> ch & 1 != 0 {
            let dq4 = &small.dq[ch];
            if eob == 0 {
                let dcv = if let Some(dc) = dc {
                    dc[b * 3 + ch]
                } else {
                    let qb0 = &mut q[(b * 3 + ch) * 64];
                    let v = *qb0;
                    if clear_q {
                        *qb0 = 0;
                    }
                    v
                };
                fill_tile8_4lane(token, top, ch, stride, off, dcv as f32 * dq4[0]);
                continue;
            }
            let qb: &mut [i32; 64] = (&mut q[(b * 3 + ch) * 64..][..64]).try_into().unwrap();
            let dc0 = if let Some(dc) = dc {
                dc[b * 3 + ch]
            } else {
                qb[0]
            };
            let haar = if has_aq {
                crate::lossy::small::haar_ref(
                    dc0 as f32 * dq4[0],
                    qb[1] as f32 * (dq4[1] * a),
                    qb[8] as f32 * (dq4[8] * a),
                    qb[9] as f32 * (dq4[9] * a),
                )
            } else {
                crate::lossy::small::haar_ref(
                    dc0 as f32 * dq4[0],
                    qb[1] as f32 * dq4[1],
                    qb[8] as f32 * dq4[8],
                    qb[9] as f32 * dq4[9],
                )
            };
            let q4 = qb.as_chunks::<4>().0;
            let d4 = dq4.as_chunks::<4>().0;
            let mut vl: [v128; 8] = core::array::from_fn(|y| {
                let d = f32x4::load_t(token, &d4[y * 2]).into_repr();
                let dv = if has_aq {
                    f32x4_mul(d, if y == 0 { aqv0 } else { aqv })
                } else {
                    d
                };
                f32x4_mul(
                    f32x4_convert_i32x4(i32x4::load_t(token, &q4[y * 2]).into_repr()),
                    dv,
                )
            });
            vl[0] = f32x4_replace_lane::<0>(vl[0], haar[0]);
            vl[0] = f32x4_replace_lane::<1>(vl[0], haar[1]);
            vl[1] = f32x4_replace_lane::<0>(vl[1], haar[2]);
            vl[1] = f32x4_replace_lane::<1>(vl[1], haar[3]);
            let tl = transpose4_v128(pass4_v(k.t4, vl[0], vl[2], vl[4], vl[6]));
            let bl = transpose4_v128(pass4_v(k.t4, vl[1], vl[3], vl[5], vl[7]));

            let vr: [v128; 8] = core::array::from_fn(|y| {
                let d = f32x4::load_t(token, &d4[y * 2 + 1]).into_repr();
                let dv = if has_aq { f32x4_mul(d, aqv) } else { d };
                f32x4_mul(
                    f32x4_convert_i32x4(i32x4::load_t(token, &q4[y * 2 + 1]).into_repr()),
                    dv,
                )
            });
            let tr = transpose4_v128(pass4_v(k.t4, vr[0], vr[2], vr[4], vr[6]));
            let br = transpose4_v128(pass4_v(k.t4, vr[1], vr[3], vr[5], vr[7]));

            if clear_q {
                for chunk in qb.as_chunks_mut::<4>().0 {
                    zero_q.store(chunk);
                }
            }
            let at = pass4_v(k.t4, tl[0], tl[2], tr[0], tr[2]);
            let bt = pass4_v(k.t4, tl[1], tl[3], tr[1], tr[3]);
            let row_top = [at[0], at[1], at[2], at[3], bt[0], bt[1], bt[2], bt[3]];
            store_band4_8(token, top, ch, stride, 0, off, &row_top);
            let ab = pass4_v(k.t4, bl[0], bl[2], br[0], br[2]);
            let bb = pass4_v(k.t4, bl[1], bl[3], br[1], br[3]);
            let row_bot = [ab[0], ab[1], ab[2], ab[3], bb[0], bb[1], bb[2], bb[3]];
            store_band4_8(token, top, ch, stride, 4, off, &row_bot);
            continue;
        }
        let dqc = &dq8[ch];
        if eob == 0 {
            let dcv = if let Some(dc) = dc {
                dc[b * 3 + ch]
            } else {
                let qb0 = &mut q[(b * 3 + ch) * 64];
                let v = *qb0;
                if clear_q {
                    *qb0 = 0;
                }
                v
            };
            fill_tile8_4lane(token, top, ch, stride, off, dcv as f32 * dqc[0]);
            continue;
        }
        let qb: &mut [i32; 64] = (&mut q[(b * 3 + ch) * 64..][..64]).try_into().unwrap();
        let (er_lo, er_hi, ec) = unit_extent_halves(t, mode, eob);
        let er_lo = (er_lo as usize).max(1);
        let er_hi = er_hi as usize;
        let ec = (ec as usize).max(1);
        let q4 = qb.as_chunks::<4>().0;
        let d4 = dqc.as_chunks::<4>().0;
        let mut col_l = [zero; 8];
        for y in 0..er_lo {
            let d = f32x4::load_t(token, &d4[y * 2]).into_repr();
            let dv = if has_aq {
                f32x4_mul(d, if y == 0 { aqv0 } else { aqv })
            } else {
                d
            };
            col_l[y] = f32x4_mul(
                f32x4_convert_i32x4(i32x4::load_t(token, &q4[y * 2]).into_repr()),
                dv,
            );
        }
        if let Some(dc) = dc {
            col_l[0] = f32x4_replace_lane::<0>(col_l[0], dc[b * 3 + ch] as f32 * dqc[0]);
        }
        pass8_nz_4lane(k, &mut col_l, er_lo);
        let tl = transpose4_v128([col_l[0], col_l[1], col_l[2], col_l[3]]);
        let bl = transpose4_v128([col_l[4], col_l[5], col_l[6], col_l[7]]);
        let (tr, br) = if er_hi > 0 {
            let mut col_r = [zero; 8];
            for y in 0..er_hi {
                let d = f32x4::load_t(token, &d4[y * 2 + 1]).into_repr();
                let dv = if has_aq { f32x4_mul(d, aqv) } else { d };
                col_r[y] = f32x4_mul(
                    f32x4_convert_i32x4(i32x4::load_t(token, &q4[y * 2 + 1]).into_repr()),
                    dv,
                );
            }
            pass8_nz_4lane(k, &mut col_r, er_hi);
            (
                transpose4_v128([col_r[0], col_r[1], col_r[2], col_r[3]]),
                transpose4_v128([col_r[4], col_r[5], col_r[6], col_r[7]]),
            )
        } else {
            ([zero; 4], [zero; 4])
        };
        if clear_q {
            let q4m = qb.as_chunks_mut::<4>().0;
            for y in 0..er_lo {
                zero_q.store(&mut q4m[y * 2]);
            }
            for y in 0..er_hi {
                zero_q.store(&mut q4m[y * 2 + 1]);
            }
        }
        let mut rtop = [tl[0], tl[1], tl[2], tl[3], tr[0], tr[1], tr[2], tr[3]];
        pass8_nz_4lane(k, &mut rtop, ec);
        store_band4_8(token, top, ch, stride, 0, off, &rtop);
        let mut rbot = [bl[0], bl[1], bl[2], bl[3], br[0], br[1], br[2], br[3]];
        pass8_nz_4lane(k, &mut rbot, ec);
        store_band4_8(token, top, ch, stride, 4, off, &rbot);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn recon_run_wasm128(
    token: Wasm128Token,
    kc: &Kc4,
    dq8: &[[f32; 64]; 3],
    t: &Tables,
    mode: LossyEntropy,
    q: &mut [i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    px0: usize,
    aqr: &[f32],
    rl: &[u8],
    top: &mut [f32],
    bot: &mut [f32],
    stride: usize,
    small: crate::lossy::simd::Small<'_>,
    clear_q: bool,
) -> (u32, u32) {
    let clear_dc = clear_q && dc.is_none();
    let eob_4x4_max = match mode {
        LossyEntropy::RunLevel => 9,
        LossyEntropy::SplitHuf => 2,
    };
    let track_flat = bx1 - px0 <= 32;
    let mut flat_top = 0u32;
    let mut flat_bot = 0u32;
    let mut x = bx0;
    while x < bx1 {
        let Some(sh) = Shape::from_role(rl[x]) else {
            // Collect contiguous unmerged 8x8 blocks without 4x4 splits and
            // dispatch them directly to the 4-lane `f32x4` wasm128 kernel.
            let b0 = r * bw + x;
            let split = small.split.get(b0).copied().unwrap_or(0);
            if split == 0 {
                let mut e = x + 1;
                while e < bx1
                    && Shape::from_role(rl[e]).is_none()
                    && small.split.get(r * bw + e).copied().unwrap_or(0) == 0
                {
                    e += 1;
                }
                let pl = &mut top[(x - px0) * 8..];
                crate::lossy::simd::recon_block_row_wasm128::<false>(
                    token,
                    q,
                    dc,
                    eobs,
                    r,
                    bw,
                    x,
                    e,
                    dq8,
                    aqr,
                    pl,
                    stride,
                    clear_q,
                    eob_4x4_max,
                );
                if track_flat {
                    for bx in x..e {
                        let b = (r * bw + bx) * NCH;
                        if eobs[b] == 0 && eobs[b + 1] == 0 && eobs[b + 2] == 0 {
                            flat_top |= 1u32 << (bx - px0);
                        }
                    }
                }
                x = e;
                continue;
            }
            recon_unmerged_4lane_wasm128(
                token, kc, t, mode, q, dc, eobs, r, bw, x, px0, dq8, aqr, top, stride, small,
                clear_q,
            );
            if track_flat {
                let b = (r * bw + x) * NCH;
                if eobs[b] == 0 && eobs[b + 1] == 0 && eobs[b + 2] == 0 {
                    flat_top |= 1u32 << (x - px0);
                }
            }
            x += 1;
            continue;
        };
        debug_assert_eq!((x - px0) % sh.pw(), 0);
        if r.is_multiple_of(sh.ph()) {
            let a = aqr.get(x).copied().unwrap_or(1.0);
            let off = (x - px0) * 8;
            let mut all_flat = track_flat;
            match sh {
                Shape::S16x16 => {
                    for ch in 0..NCH {
                        let s = make_src4_ch::<2, 2>(t, mode, ch, q, dc, eobs, (r, x, bw), a);
                        all_flat &= s.flat;
                        group_channel_16x16_4lane_wasm128(
                            token,
                            kc,
                            ch,
                            q,
                            &s,
                            &t.dq[ch][0],
                            a,
                            top,
                            bot,
                            stride,
                            off,
                            clear_q,
                            clear_dc,
                        );
                    }
                    if all_flat {
                        let bits = 0b11u32 << (x - px0);
                        flat_top |= bits;
                        flat_bot |= bits;
                    }
                }
                Shape::S16x8 => {
                    for ch in 0..NCH {
                        let s = make_src4_ch::<2, 1>(t, mode, ch, q, dc, eobs, (r, x, bw), a);
                        all_flat &= s.flat;
                        group_channel_16x8_4lane_wasm128(
                            token,
                            kc,
                            ch,
                            q,
                            &s,
                            &t.dq[ch][1],
                            a,
                            top,
                            stride,
                            off,
                            clear_q,
                            clear_dc,
                        );
                    }
                    if all_flat {
                        flat_top |= 0b11u32 << (x - px0);
                    }
                }
                Shape::S8x16 => {
                    for ch in 0..NCH {
                        let s = make_src4_ch::<1, 2>(t, mode, ch, q, dc, eobs, (r, x, bw), a);
                        all_flat &= s.flat;
                        group_channel_8x16_4lane_wasm128(
                            token,
                            kc,
                            ch,
                            q,
                            &s,
                            &t.dq[ch][2],
                            a,
                            top,
                            bot,
                            stride,
                            off,
                            clear_q,
                            clear_dc,
                        );
                    }
                    if all_flat {
                        let bits = 1u32 << (x - px0);
                        flat_top |= bits;
                        flat_bot |= bits;
                    }
                }
            }
        }
        x += sh.pw();
    }
    (flat_top, flat_bot)
}

pub(super) fn group_4lane_wasm128(
    token: Wasm128Token,
    shape: usize,
    q: &mut [i32],
    srcs: &[Src; NCH],
    dq: &[&[f32; 256]; NCH],
    aq: f32,
    dst: &mut Bands<'_>,
) {
    let k = Kc4::new();
    match shape {
        0 => {
            for (ch, s) in srcs.iter().enumerate() {
                let s4 = Src4::from_src(s);
                group_channel_16x16_4lane_wasm128(
                    token, &k, ch, q, &s4, dq[ch], aq, dst.top, dst.bot, dst.stride, dst.off, true,
                    true,
                );
            }
        }
        1 => {
            for (ch, s) in srcs.iter().enumerate() {
                let s4 = Src4::from_src(s);
                group_channel_16x8_4lane_wasm128(
                    token, &k, ch, q, &s4, dq[ch], aq, dst.top, dst.stride, dst.off, true, true,
                );
            }
        }
        _ => {
            for (ch, s) in srcs.iter().enumerate() {
                let s4 = Src4::from_src(s);
                group_channel_8x16_4lane_wasm128(
                    token, &k, ch, q, &s4, dq[ch], aq, dst.top, dst.bot, dst.stride, dst.off, true,
                    true,
                );
            }
        }
    }
}
