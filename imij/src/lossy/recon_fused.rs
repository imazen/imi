//! Fused L1-resident AVX2 (`X64V3Token`) and AArch64 NEON (`NeonToken`)
//! dequantization + inverse 8x8 DCT + `QYbr` -> RGB8 kernel.
//!
//! Eliminates the `planes: Vec<f32>` round-trip on AVX2 and ARM64/Apple Silicon
//! and adds `pass2` (`eob <= 2`, exact zigzag EOBs) and `pass4` (`eob <= eob_4x4_max`)
//! fast paths plus flat-block and luma-only fast paths.
//!
//! Bit-identical (`0.00` pixel diff) to `simd::recon_block_row` + `qybr::qybr_block_rows_u8`
//! and `recon_v4::recon_qybr_u8_v4x` across all SIMD tiers.

use super::dct::{AAN_C1, AAN_C2, AAN_C3, AAN_R2};
use super::qybr::ScaledParams;
#[cfg(target_arch = "aarch64")]
use super::xyb_power::store_rgb8_neon;
use super::xyb_power::store_rgb8_scalar;
#[cfg(target_arch = "x86_64")]
use super::xyb_power::store_rgb8_v3;
use archmage::prelude::*;

#[allow(dead_code, clippy::too_many_arguments)]
#[magetypes(define(f32x8, i32x8), v3, neon)]
fn recon_qybr_u8_impl<const FMA: bool, const INLINE_DC: bool>(
    token: Token,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
    sp: ScaledParams,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) {
    let r2 = f32x8::splat_t(token, AAN_R2);
    let c1 = f32x8::splat_t(token, AAN_C1);
    let c2 = f32x8::splat_t(token, AAN_C2);
    let c3 = f32x8::splat_t(token, AAN_C3);
    let zero_f = f32x8::splat_t(token, 0.0);
    let eob_2x2_max: u8 = if eob_4x4_max >= 9 { 2 } else { 0 };

    // Pre-splat QYbr constants once per chunk.
    let v_max = f32x8::splat_t(token, sp.full);
    let v_hi_cl = f32x8::splat_t(token, sp.hi_cl);
    let v_lo_c = f32x8::splat_t(token, sp.lo_c);
    let v_hi_c = f32x8::splat_t(token, sp.hi_c);
    let v_k0 = f32x8::splat_t(token, sp.k0_s);
    let v_k2 = f32x8::splat_t(token, sp.k2_s);
    let v_alpha = f32x8::splat_t(token, sp.alpha_s);
    let v_g1 = f32x8::splat_t(token, sp.g1);
    let v_g2 = f32x8::splat_t(token, sp.g2);
    let v_one = f32x8::splat_t(token, 1.0);
    let v_i0 = f32x8::splat_t(token, inv[0]);
    let v_i1 = f32x8::splat_t(token, inv[1]);
    let v_i2 = f32x8::splat_t(token, inv[2]);

    let pass_full = |v: &mut [f32x8; 8]| {
        let tmp10 = v[0] + v[4];
        let tmp11 = v[0] - v[4];
        let tmp13 = v[2] + v[6];
        let tmp12 = if FMA {
            (v[2] - v[6]).mul_sub_portable(r2, tmp13)
        } else {
            (v[2] - v[6]) * r2 - tmp13
        };
        let e0 = tmp10 + tmp13;
        let e3 = tmp10 - tmp13;
        let e1 = tmp11 + tmp12;
        let e2 = tmp11 - tmp12;
        let z13 = v[5] + v[3];
        let z10 = v[5] - v[3];
        let z11 = v[1] + v[7];
        let z12 = v[1] - v[7];
        let t7 = z11 + z13;
        let t11 = (z11 - z13) * r2;
        let z5 = (z10 + z12) * c1;
        let t10 = if FMA {
            z12.mul_add_portable(-c2, z5)
        } else {
            z5 - z12 * c2
        };
        let t12 = if FMA {
            z10.mul_add_portable(-c3, z5)
        } else {
            z5 - z10 * c3
        };
        let t6 = t12 - t7;
        let t5 = t11 - t6;
        let t4 = t10 - t5;
        v[0] = e0 + t7;
        v[7] = e0 - t7;
        v[1] = e1 + t6;
        v[6] = e1 - t6;
        v[2] = e2 + t5;
        v[5] = e2 - t5;
        v[3] = e3 + t4;
        v[4] = e3 - t4;
    };

    let pass4 = |v0: f32x8, v1: f32x8, v2: f32x8, v3: f32x8| -> [f32x8; 8] {
        let tmp12 = if FMA {
            v2.mul_sub_portable(r2, v2)
        } else {
            v2 * r2 - v2
        };
        let e0 = v0 + v2;
        let e3 = v0 - v2;
        let e1 = v0 + tmp12;
        let e2 = v0 - tmp12;
        let z10 = zero_f - v3;
        let t7 = v1 + v3;
        let t11 = (v1 - v3) * r2;
        let z5 = (z10 + v1) * c1;
        let t10 = if FMA {
            v1.mul_add_portable(-c2, z5)
        } else {
            z5 - v1 * c2
        };
        let t12 = if FMA {
            z10.mul_add_portable(-c3, z5)
        } else {
            z5 - z10 * c3
        };
        let t6 = t12 - t7;
        let t5 = t11 - t6;
        let t4 = t10 - t5;
        [
            e0 + t7,
            e1 + t6,
            e2 + t5,
            e3 + t4,
            e3 - t4,
            e2 - t5,
            e1 - t6,
            e0 - t7,
        ]
    };

    let pass2 = |v0: f32x8, v1: f32x8| -> [f32x8; 8] {
        let t11 = v1 * r2;
        let z5 = v1 * c1;
        let t10 = if FMA {
            v1.mul_add_portable(-c2, z5)
        } else {
            z5 - v1 * c2
        };
        let t6 = z5 - v1;
        let t5 = t11 - t6;
        let t4 = t10 - t5;
        [
            v0 + v1,
            v0 + t6,
            v0 + t5,
            v0 + t4,
            v0 - t4,
            v0 - t5,
            v0 - t6,
            v0 - v1,
        ]
    };

    let eval_qybr = |p0: f32x8, p1: f32x8, p2: f32x8| -> [f32x8; 3] {
        let s_cl = (p0 * v_i0).clamp(zero_f, v_hi_cl);
        let by = (p1 * v_i1).clamp(v_lo_c, v_hi_c);
        let rg = (p2 * v_i2).clamp(v_lo_c, v_hi_c);
        let qv = v_k0 * (rg * rg) + v_k2 * (by * by);
        let s_gam = s_cl - qv * (v_one - v_alpha * s_cl);
        let b = s_gam + by;
        let g = (s_gam - v_g1 * rg) - v_g2 * by;
        let r = g + rg;
        [
            r.clamp(zero_f, v_max),
            g.clamp(zero_f, v_max),
            b.clamp(zero_f, v_max),
        ]
    };

    macro_rules! take_dc {
        ($bc:expr) => {{
            if INLINE_DC {
                let idx = ($bc) * 64;
                let v = q[idx];
                q[idx] = 0;
                v
            } else {
                dc[$bc]
            }
        }};
    }

    macro_rules! recon_ch {
        ($ch:expr, $bc:expr, $e:expr) => {{
            let ch: usize = $ch;
            let bc: usize = $bc;
            let e: u8 = $e;
            let q0 = bc * 64;
            if e == 0 {
                let dcv = take_dc!(bc);
                [f32x8::splat_t(token, dcv as f32 * dq[ch][0]); 8]
            } else {
                let dqc = &dq[ch];
                let qb = &mut q[q0..q0 + 64];
                if !INLINE_DC {
                    qb[0] = dc[bc];
                }
                if eob_2x2_max != 0 && e <= eob_2x2_max {
                    let r0v = f32x8::from_i32x8_t(
                        token,
                        i32x8::load_t(token, <&[i32; 8]>::try_from(&qb[0..8]).unwrap()),
                    ) * f32x8::load_t(token, <&[f32; 8]>::try_from(&dqc[0..8]).unwrap());
                    let r1v = f32x8::from_i32x8_t(
                        token,
                        i32x8::load_t(token, <&[i32; 8]>::try_from(&qb[8..16]).unwrap()),
                    ) * f32x8::load_t(token, <&[f32; 8]>::try_from(&dqc[8..16]).unwrap());
                    qb[..16].fill(0);
                    let mut v = pass2(r0v, r1v);
                    f32x8::transpose_8x8(&mut v);
                    let mut v = pass2(v[0], v[1]);
                    f32x8::transpose_8x8(&mut v);
                    v
                } else if e <= eob_4x4_max {
                    let lr0 = f32x8::from_i32x8_t(
                        token,
                        i32x8::load_t(token, <&[i32; 8]>::try_from(&qb[0..8]).unwrap()),
                    ) * f32x8::load_t(token, <&[f32; 8]>::try_from(&dqc[0..8]).unwrap());
                    let lr1 = f32x8::from_i32x8_t(
                        token,
                        i32x8::load_t(token, <&[i32; 8]>::try_from(&qb[8..16]).unwrap()),
                    ) * f32x8::load_t(token, <&[f32; 8]>::try_from(&dqc[8..16]).unwrap());
                    let lr2 = f32x8::from_i32x8_t(
                        token,
                        i32x8::load_t(token, <&[i32; 8]>::try_from(&qb[16..24]).unwrap()),
                    ) * f32x8::load_t(token, <&[f32; 8]>::try_from(&dqc[16..24]).unwrap());
                    let lr3 = f32x8::from_i32x8_t(
                        token,
                        i32x8::load_t(token, <&[i32; 8]>::try_from(&qb[24..32]).unwrap()),
                    ) * f32x8::load_t(token, <&[f32; 8]>::try_from(&dqc[24..32]).unwrap());
                    qb[..32].fill(0);
                    let mut v = pass4(lr0, lr1, lr2, lr3);
                    f32x8::transpose_8x8(&mut v);
                    let mut v = pass4(v[0], v[1], v[2], v[3]);
                    f32x8::transpose_8x8(&mut v);
                    v
                } else {
                    let mut v: [f32x8; 8] = core::array::from_fn(|y| {
                        let qi: &[i32; 8] = qb[y * 8..y * 8 + 8].try_into().unwrap();
                        let dd: &[f32; 8] = dqc[y * 8..y * 8 + 8].try_into().unwrap();
                        f32x8::from_i32x8_t(token, i32x8::load_t(token, qi))
                            * f32x8::load_t(token, dd)
                    });
                    qb.fill(0);
                    pass_full(&mut v);
                    f32x8::transpose_8x8(&mut v);
                    pass_full(&mut v);
                    f32x8::transpose_8x8(&mut v);
                    v
                }
            }
        }};
    }

    for bx in 0..n_blk {
        let ba = bx * 3;
        let (e0, e1, e2) = (eobs[ba], eobs[ba + 1], eobs[ba + 2]);
        let col_byte = (x0 + bx * 8) * 3;

        if (e0 | e1 | e2) == 0 {
            let p0 = f32x8::splat_t(token, take_dc!(ba) as f32 * dq[0][0]);
            let p1 = f32x8::splat_t(token, take_dc!(ba + 1) as f32 * dq[1][0]);
            let p2 = f32x8::splat_t(token, take_dc!(ba + 2) as f32 * dq[2][0]);
            let [r, g, b] = eval_qybr(p0, p1, p2);
            let mut blk = [0u8; 24];
            incant!(store_rgb8(token, r, g, b, &mut blk) without token);
            for dst_row in &mut out[r0..r0 + rows] {
                dst_row[col_byte..col_byte + 24].copy_from_slice(&blk);
            }
            continue;
        }

        if (e1 | e2) == 0 {
            let p0 = recon_ch!(0, ba, e0);
            let p1 = f32x8::splat_t(token, take_dc!(ba + 1) as f32 * dq[1][0]);
            let p2 = f32x8::splat_t(token, take_dc!(ba + 2) as f32 * dq[2][0]);
            let by = (p1 * v_i1).clamp(v_lo_c, v_hi_c);
            let rg = (p2 * v_i2).clamp(v_lo_c, v_hi_c);
            let qv = v_k0 * (rg * rg) + v_k2 * (by * by);
            let g_off = v_g1 * rg;
            let b_off = v_g2 * by;
            for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
                let s_cl = (p0[y] * v_i0).clamp(zero_f, v_hi_cl);
                let s_gam = s_cl - qv * (v_one - v_alpha * s_cl);
                let b = (s_gam + by).clamp(zero_f, v_max);
                let g_raw = (s_gam - g_off) - b_off;
                let r = (g_raw + rg).clamp(zero_f, v_max);
                let g = g_raw.clamp(zero_f, v_max);
                let dst: &mut [u8; 24] =
                    (&mut dst_row[col_byte..col_byte + 24]).try_into().unwrap();
                incant!(store_rgb8(token, r, g, b, dst) without token);
            }
            continue;
        }

        let p0 = recon_ch!(0, ba, e0);
        let p1 = recon_ch!(1, ba + 1, e1);
        let p2 = recon_ch!(2, ba + 2, e2);
        for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
            let [r, g, b] = eval_qybr(p0[y], p1[y], p2[y]);
            let dst: &mut [u8; 24] = (&mut dst_row[col_byte..col_byte + 24]).try_into().unwrap();
            incant!(store_rgb8(token, r, g, b, dst) without token);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_qybr_u8_v3<const FMA: bool, const INLINE_DC: bool>(
    token: X64V3Token,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
    sp: ScaledParams,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) {
    recon_qybr_u8_impl_v3::<FMA, INLINE_DC>(
        token,
        q,
        dc,
        eobs,
        n_blk,
        dq,
        sp,
        inv,
        out,
        r0,
        x0,
        rows,
        eob_4x4_max,
    );
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_qybr_u8_neon<const FMA: bool, const INLINE_DC: bool>(
    token: NeonToken,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
    sp: ScaledParams,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) {
    recon_qybr_u8_impl_neon::<FMA, INLINE_DC>(
        token,
        q,
        dc,
        eobs,
        n_blk,
        dq,
        sp,
        inv,
        out,
        r0,
        x0,
        rows,
        eob_4x4_max,
    );
}
