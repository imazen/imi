//! Portable SIMD (magetypes f32x8) kernels for lossy reconstruction.
//!
//! Each kernel performs exactly the operations of the scalar reference
//! ([`super::dct::idct8x8`], [`super::color::inverse_xyb_linear`]) in the same
//! order, lane-wise, so output is bit-identical on every tier. Only
//! operations with identical semantics on every backend are used: IEEE
//! add/sub/mul, min/max-based clamps on finite values, round-to-nearest-even
//! through the +2^23 adder, and truncating conversion of in-range values.

use super::color::{CBRT_BIAS, OPSIN_BIAS};
use super::dct::{AAN_C1, AAN_C2, AAN_C3, AAN_R2};
use archmage::prelude::*;

/// Dequantizes and inverse-transforms blocks `bx0..bx1` of block row `r` of
/// a stripe into `planes` (3 channels x 8 rows x `pw`; block `bx` at column
/// `(bx - bx0) * 8`). `q` holds the stripe's
/// coefficients `[(block * 3 + ch) * 64 + raster]`, `eobs` the EOB of each
/// (block, ch); blocks with no AC coefficients take a flat fill.
#[magetypes(define(f32x8, i32x8), v3, neon, wasm128, scalar)]
fn recon_block_row_impl<const FMA: bool, const SPLIT: bool>(
    token: Token,
    q: &mut [i32],
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    dq: &[[f32; 64]; 3],
    planes: &mut [f32],
    pw: usize,
    small: Small<'_>,
    clear_q: bool,
    eob_4x4_max: u8,
) {
    let r2 = f32x8::splat_t(token, AAN_R2);
    let c1 = f32x8::splat_t(token, AAN_C1);
    let c2 = f32x8::splat_t(token, AAN_C2);
    let c3 = f32x8::splat_t(token, AAN_C3);
    let zero_f = f32x8::zero_t(token);
    // Bit-identical 8-point AAN pass when v[4..8] are all +0.0.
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
    // One 8-point pass over v[0..8] (lane-wise), identical to dct::idct8.
    let pass = |v: &mut [f32x8; 8]| {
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
    // Rows without 4x4 planes (SPLIT false) compile without their code.
    let k4 = super::small::Masks::new(token);
    // On wasm32 (+bulk-memory), `qb.fill(0)` lowers to `memory.fill`, which
    // V8 TurboFan executes via a C++ runtime call that spills all live XMM
    // registers on every block-channel. Hoisting an opaque zero vector once
    // per row emits 16 inline `v128.store`s with zero spills and zero calls.
    #[cfg(target_arch = "wasm32")]
    let zero_q = core::hint::black_box(i32x8::zero_t(token));
    let clear_q64 = |qb: &mut [i32]| {
        #[cfg(target_arch = "wasm32")]
        {
            for chunk in qb.as_chunks_mut::<8>().0 {
                zero_q.store(chunk);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        qb.fill(0);
    };
    for bx in bx0..bx1 {
        let b = r * bw + bx;
        let split = if SPLIT {
            small.split.get(b).copied().unwrap_or(0)
        } else {
            0
        };
        for ch in 0..3 {
            let qb = &mut q[(b * 3 + ch) * 64..][..64];
            let base = ch * 8 * pw + (bx - bx0) * 8;
            if SPLIT && split >> ch & 1 != 0 {
                // A 4x4 plane (SPEC 2.11). Without AC its pixels equal the 8x8
                // flat value (slot 0's factor is the 8x8 DC factor), so the
                // flat fill below serves both.
                let dq4 = &small.dq[ch];
                if eobs[b * 3 + ch] == 0 {
                    let v = qb[0] as f32 * dq4[0];
                    if clear_q {
                        qb[0] = 0;
                    }
                    for y in 0..8 {
                        planes[base + y * pw..][..8].fill(v);
                    }
                    continue;
                }
                let v: [f32x8; 8] = core::array::from_fn(|y| {
                    let qi: &[i32; 8] = qb[y * 8..y * 8 + 8].try_into().unwrap();
                    let dd: &[f32; 8] = dq4[y * 8..y * 8 + 8].try_into().unwrap();
                    f32x8::from_i32x8_t(token, i32x8::load_t(token, qi)) * f32x8::load_t(token, dd)
                });
                let haar = super::small::haar_of(qb, dq4);
                if clear_q {
                    clear_q64(qb);
                }
                let o = super::small::block4(token, &k4, v, haar);
                for (y, row) in o.iter().enumerate() {
                    let out: &mut [f32; 8] =
                        (&mut planes[base + y * pw..][..8]).try_into().unwrap();
                    row.store(out);
                }
                continue;
            }
            let dqc = &dq[ch];
            let eob = eobs[b * 3 + ch];
            if eob == 0 {
                let v = f32x8::splat_t(token, qb[0] as f32 * dqc[0]);
                if clear_q {
                    qb[0] = 0;
                }
                for y in 0..8 {
                    let o: &mut [f32; 8] = (&mut planes[base + y * pw..][..8]).try_into().unwrap();
                    v.store(o);
                }
                continue;
            }
            if eob <= eob_4x4_max {
                let load_row = |y: usize, qb_ref: &[i32]| -> f32x8 {
                    let qi: &[i32; 8] = qb_ref[y * 8..y * 8 + 8].try_into().unwrap();
                    let dd: &[f32; 8] = dqc[y * 8..y * 8 + 8].try_into().unwrap();
                    f32x8::from_i32x8_t(token, i32x8::load_t(token, qi)) * f32x8::load_t(token, dd)
                };
                let r0 = load_row(0, qb);
                let r1 = load_row(1, qb);
                let r2_in = load_row(2, qb);
                let r3 = load_row(3, qb);
                if clear_q {
                    clear_q64(&mut qb[..32]);
                }
                let mut v = pass4(r0, r1, r2_in, r3);
                f32x8::transpose_8x8(&mut v);
                let mut v = pass4(v[0], v[1], v[2], v[3]);
                f32x8::transpose_8x8(&mut v);
                for (y, row) in v.iter().enumerate() {
                    let o: &mut [f32; 8] = (&mut planes[base + y * pw..][..8]).try_into().unwrap();
                    row.store(o);
                }
                continue;
            }
            // Rows of the coefficient block: v[row][col] = coef(v=row, u=col).
            let mut v: [f32x8; 8] = core::array::from_fn(|y| {
                let qi: &[i32; 8] = qb[y * 8..y * 8 + 8].try_into().unwrap();
                let dd: &[f32; 8] = dqc[y * 8..y * 8 + 8].try_into().unwrap();
                f32x8::from_i32x8_t(token, i32x8::load_t(token, qi)) * f32x8::load_t(token, dd)
            });
            // Keep the scratch invariant: coefficients read are zeroed.
            if clear_q {
                clear_q64(qb);
            }
            // Columns: one pass across the row vectors.
            pass(&mut v);
            // Rows: transpose, pass, transpose back.
            f32x8::transpose_8x8(&mut v);
            pass(&mut v);
            f32x8::transpose_8x8(&mut v);
            for (y, row) in v.iter().enumerate() {
                let o: &mut [f32; 8] = (&mut planes[base + y * pw..][..8]).try_into().unwrap();
                row.store(o);
            }
        }
    }
}

/// Safe 4-lane (`f32x4`) 8x8 IDCT block-row kernel for `wasm32` (`simd128`):
/// processes left/right 4-column halves and top/bottom 4-row halves so at most
/// 8 data `v128`s + 4 hoisted butterfly constants stay live at once (fitting in
/// x86-64's 16 XMM registers without spilling), and clears `q` via explicit
/// `v128.store`s rather than `memory.fill`. Bit-identical to scalar `idct8x8`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_block_row_wasm128<const FMA: bool>(
    token: Wasm128Token,
    q: &mut [i32],
    dc: Option<&[i32]>,
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    dq: &[[f32; 64]; 3],
    planes: &mut [f32],
    pw: usize,
    clear_q: bool,
    eob_4x4_max: u8,
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{f32x4, i32x4};

    let r2 = f32x4_splat(core::hint::black_box(AAN_R2));
    let c1 = f32x4_splat(core::hint::black_box(AAN_C1));
    let c2 = f32x4_splat(core::hint::black_box(AAN_C2));
    let c3 = f32x4_splat(core::hint::black_box(AAN_C3));
    let zero_f = f32x4_splat(0.0);
    let zero_q = i32x4::from_repr_t(token, i32x4_splat(core::hint::black_box(0)));

    #[inline(always)]
    fn pass4_4<const FMA: bool>(
        v0: v128,
        v1: v128,
        v2: v128,
        v3: v128,
        zero: v128,
        r2: v128,
        c1: v128,
        c2: v128,
        c3: v128,
    ) -> [v128; 8] {
        let tmp12 = if FMA {
            #[cfg(target_feature = "relaxed-simd")]
            {
                f32x4_relaxed_madd(v2, r2, f32x4_neg(v2))
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                f32x4_sub(f32x4_mul(v2, r2), v2)
            }
        } else {
            f32x4_sub(f32x4_mul(v2, r2), v2)
        };
        let e0 = f32x4_add(v0, v2);
        let e3 = f32x4_sub(v0, v2);
        let e1 = f32x4_add(v0, tmp12);
        let e2 = f32x4_sub(v0, tmp12);
        let z10 = f32x4_sub(zero, v3);
        let t7 = f32x4_add(v1, v3);
        let t11 = f32x4_mul(f32x4_sub(v1, v3), r2);
        let z5 = f32x4_mul(f32x4_add(z10, v1), c1);
        let t10 = if FMA {
            #[cfg(target_feature = "relaxed-simd")]
            {
                f32x4_relaxed_nmadd(v1, c2, z5)
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                f32x4_sub(z5, f32x4_mul(v1, c2))
            }
        } else {
            f32x4_sub(z5, f32x4_mul(v1, c2))
        };
        let t12 = if FMA {
            #[cfg(target_feature = "relaxed-simd")]
            {
                f32x4_relaxed_nmadd(z10, c3, z5)
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                f32x4_sub(z5, f32x4_mul(z10, c3))
            }
        } else {
            f32x4_sub(z5, f32x4_mul(z10, c3))
        };
        let t6 = f32x4_sub(t12, t7);
        let t5 = f32x4_sub(t11, t6);
        let t4 = f32x4_sub(t10, t5);
        [
            f32x4_add(e0, t7),
            f32x4_add(e1, t6),
            f32x4_add(e2, t5),
            f32x4_add(e3, t4),
            f32x4_sub(e3, t4),
            f32x4_sub(e2, t5),
            f32x4_sub(e1, t6),
            f32x4_sub(e0, t7),
        ]
    }

    #[inline(always)]
    fn pass4<const FMA: bool>(v: &mut [v128; 8], r2: v128, c1: v128, c2: v128, c3: v128) {
        let tmp10 = f32x4_add(v[0], v[4]);
        let tmp11 = f32x4_sub(v[0], v[4]);
        let tmp13 = f32x4_add(v[2], v[6]);
        let tmp12 = if FMA {
            let d = f32x4_sub(v[2], v[6]);
            #[cfg(target_feature = "relaxed-simd")]
            {
                f32x4_relaxed_madd(d, r2, f32x4_neg(tmp13))
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                f32x4_sub(f32x4_mul(d, r2), tmp13)
            }
        } else {
            f32x4_sub(f32x4_mul(f32x4_sub(v[2], v[6]), r2), tmp13)
        };
        let e0 = f32x4_add(tmp10, tmp13);
        let e3 = f32x4_sub(tmp10, tmp13);
        let e1 = f32x4_add(tmp11, tmp12);
        let e2 = f32x4_sub(tmp11, tmp12);
        let z13 = f32x4_add(v[5], v[3]);
        let z10 = f32x4_sub(v[5], v[3]);
        let z11 = f32x4_add(v[1], v[7]);
        let z12 = f32x4_sub(v[1], v[7]);
        let t7 = f32x4_add(z11, z13);
        let t11 = f32x4_mul(f32x4_sub(z11, z13), r2);
        let z5 = f32x4_mul(f32x4_add(z10, z12), c1);
        let t10 = if FMA {
            #[cfg(target_feature = "relaxed-simd")]
            {
                f32x4_relaxed_nmadd(z12, c2, z5)
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                f32x4_sub(z5, f32x4_mul(z12, c2))
            }
        } else {
            f32x4_sub(z5, f32x4_mul(z12, c2))
        };
        let t12 = if FMA {
            #[cfg(target_feature = "relaxed-simd")]
            {
                f32x4_relaxed_nmadd(z10, c3, z5)
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                f32x4_sub(z5, f32x4_mul(z10, c3))
            }
        } else {
            f32x4_sub(z5, f32x4_mul(z10, c3))
        };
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
    fn transpose4(r: [v128; 4]) -> [v128; 4] {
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

    for bx in bx0..bx1 {
        let b = r * bw + bx;
        for ch in 0..3 {
            let base = ch * 8 * pw + (bx - bx0) * 8;
            let dqc = &dq[ch];
            let eob = eobs[b * 3 + ch];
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
                let vv = f32x4::splat_t(token, dcv as f32 * dqc[0]);
                for y in 0..8 {
                    let dst: &mut [f32; 8] =
                        (&mut planes[base + y * pw..][..8]).try_into().unwrap();
                    let (lo, hi) = dst.split_at_mut(4);
                    vv.store(lo.try_into().unwrap());
                    vv.store(hi.try_into().unwrap());
                }
                continue;
            }
            let qb: &mut [i32; 64] = (&mut q[(b * 3 + ch) * 64..][..64]).try_into().unwrap();
            let q4 = qb.as_chunks::<4>().0;
            let d4 = dqc.as_chunks::<4>().0;
            // Sparse top-left 4x4 fast path: all nonzero AC coefficients lie in
            // rows 0..4 and cols 0..4 (`ZIGZAG[0..=9]`), so right 4 columns and
            // bottom 4 rows are identically zero.
            if eob <= eob_4x4_max {
                let load_l = |y: usize| {
                    let d = f32x4::load_t(token, &d4[y * 2]).into_repr();
                    let mut v = f32x4_mul(
                        f32x4_convert_i32x4(i32x4::load_t(token, &q4[y * 2]).into_repr()),
                        d,
                    );
                    if y == 0
                        && let Some(dc) = dc
                    {
                        v = f32x4_replace_lane::<0>(v, dc[b * 3 + ch] as f32 * dqc[0]);
                    }
                    v
                };
                let col_l = pass4_4::<FMA>(
                    load_l(0),
                    load_l(1),
                    load_l(2),
                    load_l(3),
                    zero_f,
                    r2,
                    c1,
                    c2,
                    c3,
                );
                let tl = transpose4([col_l[0], col_l[1], col_l[2], col_l[3]]);
                let bl = transpose4([col_l[4], col_l[5], col_l[6], col_l[7]]);
                let top = pass4_4::<FMA>(tl[0], tl[1], tl[2], tl[3], zero_f, r2, c1, c2, c3);
                let out_tl = transpose4([top[0], top[1], top[2], top[3]]);
                let out_tr = transpose4([top[4], top[5], top[6], top[7]]);
                for y in 0..4 {
                    let dst: &mut [f32; 8] =
                        (&mut planes[base + y * pw..][..8]).try_into().unwrap();
                    let (lo, hi) = dst.split_at_mut(4);
                    f32x4::from_repr_t(token, out_tl[y]).store(lo.try_into().unwrap());
                    f32x4::from_repr_t(token, out_tr[y]).store(hi.try_into().unwrap());
                }
                let bot = pass4_4::<FMA>(bl[0], bl[1], bl[2], bl[3], zero_f, r2, c1, c2, c3);
                let out_bl = transpose4([bot[0], bot[1], bot[2], bot[3]]);
                let out_br = transpose4([bot[4], bot[5], bot[6], bot[7]]);
                for y in 0..4 {
                    let dst: &mut [f32; 8] = (&mut planes[base + (4 + y) * pw..][..8])
                        .try_into()
                        .unwrap();
                    let (lo, hi) = dst.split_at_mut(4);
                    f32x4::from_repr_t(token, out_bl[y]).store(lo.try_into().unwrap());
                    f32x4::from_repr_t(token, out_br[y]).store(hi.try_into().unwrap());
                }
                if clear_q {
                    let q4m = qb.as_chunks_mut::<4>().0;
                    zero_q.store(&mut q4m[0]);
                    zero_q.store(&mut q4m[2]);
                    zero_q.store(&mut q4m[4]);
                    zero_q.store(&mut q4m[6]);
                }
                continue;
            }
            // Left 4 columns (u = 0..4)
            let mut col_l: [v128; 8] = core::array::from_fn(|y| {
                let d = f32x4::load_t(token, &d4[y * 2]).into_repr();
                f32x4_mul(
                    f32x4_convert_i32x4(i32x4::load_t(token, &q4[y * 2]).into_repr()),
                    d,
                )
            });
            if let Some(dc) = dc {
                col_l[0] = f32x4_replace_lane::<0>(col_l[0], dc[b * 3 + ch] as f32 * dqc[0]);
            }
            pass4::<FMA>(&mut col_l, r2, c1, c2, c3);
            let tl = transpose4([col_l[0], col_l[1], col_l[2], col_l[3]]);
            let bl = transpose4([col_l[4], col_l[5], col_l[6], col_l[7]]);

            // Right 4 columns (u = 4..8)
            let mut col_r: [v128; 8] = core::array::from_fn(|y| {
                let d = f32x4::load_t(token, &d4[y * 2 + 1]).into_repr();
                f32x4_mul(
                    f32x4_convert_i32x4(i32x4::load_t(token, &q4[y * 2 + 1]).into_repr()),
                    d,
                )
            });
            pass4::<FMA>(&mut col_r, r2, c1, c2, c3);
            let tr = transpose4([col_r[0], col_r[1], col_r[2], col_r[3]]);
            let br = transpose4([col_r[4], col_r[5], col_r[6], col_r[7]]);

            // Top 4 rows (y = 0..4)
            let mut top = [tl[0], tl[1], tl[2], tl[3], tr[0], tr[1], tr[2], tr[3]];
            pass4::<FMA>(&mut top, r2, c1, c2, c3);
            let out_tl = transpose4([top[0], top[1], top[2], top[3]]);
            let out_tr = transpose4([top[4], top[5], top[6], top[7]]);
            for y in 0..4 {
                let dst: &mut [f32; 8] = (&mut planes[base + y * pw..][..8]).try_into().unwrap();
                let (lo, hi) = dst.split_at_mut(4);
                f32x4::from_repr_t(token, out_tl[y]).store(lo.try_into().unwrap());
                f32x4::from_repr_t(token, out_tr[y]).store(hi.try_into().unwrap());
            }

            // Bottom 4 rows (y = 4..8)
            let mut bot = [bl[0], bl[1], bl[2], bl[3], br[0], br[1], br[2], br[3]];
            pass4::<FMA>(&mut bot, r2, c1, c2, c3);
            let out_bl = transpose4([bot[0], bot[1], bot[2], bot[3]]);
            let out_br = transpose4([bot[4], bot[5], bot[6], bot[7]]);
            for y in 0..4 {
                let dst: &mut [f32; 8] = (&mut planes[base + (4 + y) * pw..][..8])
                    .try_into()
                    .unwrap();
                let (lo, hi) = dst.split_at_mut(4);
                f32x4::from_repr_t(token, out_bl[y]).store(lo.try_into().unwrap());
                f32x4::from_repr_t(token, out_br[y]).store(hi.try_into().unwrap());
            }

            if clear_q {
                for chunk in qb.as_chunks_mut::<4>().0 {
                    zero_q.store(chunk);
                }
            }
        }
    }
}

/// The 4x4 planes of a block row (SPEC 2.11): `split[b]` has bit `ch` when
/// plane `ch` of block `b` (the stripe's block index, as `eobs`) is coded as
/// four 4x4 transforms (empty: none), `dq` their dequantization factors
/// ([`super::small::dequant4`]).
#[derive(Clone, Copy)]
pub(crate) struct Small<'a> {
    pub split: &'a [u8],
    pub dq: &'a [[f32; 64]; 3],
    /// LAB: the integer candidate's inverse (`small_lab.rs`, scalar route).
    pub int: bool,
}

impl Small<'_> {
    /// No 4x4 planes.
    pub(crate) const NONE: Small<'static> = Small {
        split: &[],
        dq: &[[0.0; 64]; 3],
        int: false,
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_block_row(
    q: &mut [i32],
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    dq: &[[f32; 64]; 3],
    planes: &mut [f32],
    pw: usize,
    small: Small<'_>,
    clear_q: bool,
) {
    recon_block_row_inner(q, eobs, r, bw, bx0, bx1, dq, planes, pw, small, clear_q, 0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_block_row_with_mode(
    q: &mut [i32],
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    dq: &[[f32; 64]; 3],
    planes: &mut [f32],
    pw: usize,
    small: Small<'_>,
    clear_q: bool,
    mode: super::LossyEntropy,
) {
    let eob_4x4_max = match mode {
        super::LossyEntropy::RunLevel => 9,
        super::LossyEntropy::SplitHuf | super::LossyEntropy::TernaryHuf => 2,
    };
    recon_block_row_inner(
        q,
        eobs,
        r,
        bw,
        bx0,
        bx1,
        dq,
        planes,
        pw,
        small,
        clear_q,
        eob_4x4_max,
    )
}

#[allow(clippy::too_many_arguments)]
fn recon_block_row_inner(
    q: &mut [i32],
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    dq: &[[f32; 64]; 3],
    planes: &mut [f32],
    pw: usize,
    small: Small<'_>,
    clear_q: bool,
    eob_4x4_max: u8,
) {
    let _ = eob_4x4_max;
    // `IMIJ_SCALAR` must reach every decoder path: the callers in `mod` only
    // gate the entropy kernels on `force_scalar`, so the wrappers here do
    // their own check to keep the scalar reference a real oracle.
    if !small.split.is_empty() {
        return recon_block_row_split(q, eobs, r, bw, bx0, bx1, dq, planes, pw, small, clear_q);
    }
    if crate::v1::force_scalar() {
        #[cfg(feature = "lab")]
        if super::IDCT_FMA.load(core::sync::atomic::Ordering::Relaxed) {
            return recon_block_row_impl_scalar::<true, false>(
                ScalarToken,
                q,
                eobs,
                r,
                bw,
                bx0,
                bx1,
                dq,
                planes,
                pw,
                small,
                clear_q,
                eob_4x4_max,
            );
        }
        return recon_block_row_impl_scalar::<false, false>(
            ScalarToken,
            q,
            eobs,
            r,
            bw,
            bx0,
            bx1,
            dq,
            planes,
            pw,
            small,
            clear_q,
            eob_4x4_max,
        );
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if !crate::v1::force_avx2()
        && let Some(t) = archmage::X64V4Token::summon()
    {
        #[cfg(feature = "lab")]
        if super::IDCT_FMA.load(core::sync::atomic::Ordering::Relaxed) {
            return super::recon_v4::recon_block_row::<true>(
                t,
                q,
                eobs,
                r,
                bw,
                bx0,
                bx1,
                dq,
                planes,
                pw,
                clear_q,
                eob_4x4_max,
            );
        }
        return super::recon_v4::recon_block_row::<false>(
            t,
            q,
            eobs,
            r,
            bw,
            bx0,
            bx1,
            dq,
            planes,
            pw,
            clear_q,
            eob_4x4_max,
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = archmage::Wasm128Token::summon() {
        #[cfg(feature = "lab")]
        if super::IDCT_FMA.load(core::sync::atomic::Ordering::Relaxed) {
            return recon_block_row_wasm128::<true>(
                t,
                q,
                None,
                eobs,
                r,
                bw,
                bx0,
                bx1,
                dq,
                planes,
                pw,
                clear_q,
                eob_4x4_max,
            );
        }
        return recon_block_row_wasm128::<false>(
            t,
            q,
            None,
            eobs,
            r,
            bw,
            bx0,
            bx1,
            dq,
            planes,
            pw,
            clear_q,
            eob_4x4_max,
        );
    }
    #[cfg(feature = "lab")]
    if super::IDCT_FMA.load(core::sync::atomic::Ordering::Relaxed) {
        return incant!(
            recon_block_row_impl::<true, false>(
                q,
                eobs,
                r,
                bw,
                bx0,
                bx1,
                dq,
                planes,
                pw,
                small,
                clear_q,
                eob_4x4_max,
            ),
            [v3, neon, wasm128, scalar]
        );
    }
    incant!(
        recon_block_row_impl::<false, false>(
            q,
            eobs,
            r,
            bw,
            bx0,
            bx1,
            dq,
            planes,
            pw,
            small,
            clear_q,
            eob_4x4_max,
        ),
        [v3, neon, wasm128, scalar]
    )
}

/// Fused AVX2 (`X64V3Token`) dequantization + inverse 8x8 DCT + `QYbr` -> RGB8
/// for `n_blk` complete 8x8 blocks (output width `n_blk * 8`), keeping all
/// reconstructed plane samples off the heap (zero `planes` buffer round-trip).
///
/// Bit-identical to `recon_block_row` + `qybr::block_rows_u8_v3`.
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_qybr_u8_v3<const FMA: bool, const INLINE_DC: bool>(
    token: X64V3Token,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
    sp: super::qybr::ScaledParams,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) {
    use magetypes::simd::generic::{f32x8, i32x8};

    let r2 = f32x8::splat_t(token, AAN_R2);
    let c1 = f32x8::splat_t(token, AAN_C1);
    let c2 = f32x8::splat_t(token, AAN_C2);
    let c3 = f32x8::splat_t(token, AAN_C3);
    let zero_f = f32x8::zero_t(token);
    let zero_i = _mm256_setzero_si256();

    let vi0 = f32x8::splat_t(token, inv[0]);
    let vi1 = f32x8::splat_t(token, inv[1]);
    let vi2 = f32x8::splat_t(token, inv[2]);
    let vmax = f32x8::splat_t(token, sp.full);
    let vhi_cl = f32x8::splat_t(token, sp.hi_cl);
    let vlo_c = f32x8::splat_t(token, sp.lo_c);
    let vhi_c = f32x8::splat_t(token, sp.hi_c);
    let vk0 = f32x8::splat_t(token, sp.k0_s);
    let vk2 = f32x8::splat_t(token, sp.k2_s);
    let valpha = f32x8::splat_t(token, sp.alpha_s);
    let vone = f32x8::splat_t(token, 1.0);
    let vg1 = f32x8::splat_t(token, sp.g1);
    let vg2 = f32x8::splat_t(token, sp.g2);

    let shuf_rgb8 = _mm256_setr_epi8(
        0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1, 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11,
        -1, -1, -1, -1,
    );

    macro_rules! clamp8 {
        ($v:expr, $lo:expr, $hi:expr) => {{
            f32x8::from_repr_t(
                token,
                _mm256_min_ps(
                    _mm256_max_ps(($v).into_repr(), ($lo).into_repr()),
                    ($hi).into_repr(),
                ),
            )
        }};
    }

    macro_rules! store24 {
        ($r:expr, $g:expr, $b:expr, $dst:expr) => {{
            let ri = _mm256_cvtps_epi32(($r).into_repr());
            let gi = _mm256_cvtps_epi32(($g).into_repr());
            let bi = _mm256_cvtps_epi32(($b).into_repr());
            let rg16 = _mm256_packs_epi32(ri, gi);
            let b16 = _mm256_packs_epi32(bi, zero_i);
            let rgb8 = _mm256_packus_epi16(rg16, b16);
            let packed = _mm256_shuffle_epi8(rgb8, shuf_rgb8);
            let lo12 = _mm256_castsi256_si128(packed);
            let hi12 = _mm256_extracti128_si256::<1>(packed);
            let lo16 = _mm_or_si128(lo12, _mm_slli_si128::<12>(hi12));
            let hi8 = _mm_srli_si128::<4>(hi12);
            let o: &mut [u8; 24] = $dst;
            _mm_storeu_si128(o.first_chunk_mut::<16>().unwrap(), lo16);
            o.last_chunk_mut::<8>()
                .unwrap()
                .copy_from_slice(&(_mm_cvtsi128_si64(hi8) as u64).to_ne_bytes());
        }};
    }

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

    macro_rules! pass4_8 {
        ($v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
            let v0 = $v0;
            let v1 = $v1;
            let v2 = $v2;
            let v3 = $v3;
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
        }};
    }

    macro_rules! pass8 {
        ($v:expr) => {{
            let v: &mut [f32x8<X64V3Token>; 8] = $v;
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
        }};
    }

    macro_rules! recon_ch {
        ($ch:expr, $bc:expr, $eob:expr) => {{
            let ch: usize = $ch;
            let bc: usize = $bc;
            let eob: u8 = $eob;
            let qb_off: usize = bc * 64;
            let dqc = &dq[ch];
            if eob == 0 {
                [f32x8::splat_t(token, take_dc!(bc) as f32 * dqc[0]); 8]
            } else {
                let load_row = |y: usize, q_ref: &[i32]| -> f32x8<X64V3Token> {
                    let qi: &[i32; 8] = q_ref[qb_off + y * 8..qb_off + y * 8 + 8]
                        .try_into()
                        .unwrap();
                    let mut iv = _mm256_loadu_si256(qi);
                    if !INLINE_DC && y == 0 {
                        iv = _mm256_blend_epi32::<0x01>(iv, _mm256_set1_epi32(dc[bc]));
                    }
                    let dd: &[f32; 8] = dqc[y * 8..y * 8 + 8].try_into().unwrap();
                    f32x8::from_i32x8_t(token, i32x8::from_repr_t(token, iv))
                        * f32x8::load_t(token, dd)
                };
                if eob <= eob_4x4_max {
                    let lr0 = load_row(0, q);
                    let lr1 = load_row(1, q);
                    let lr2 = load_row(2, q);
                    let lr3 = load_row(3, q);
                    for k in 0..4 {
                        let dst: &mut [i32; 8] = (&mut q[qb_off + k * 8..qb_off + k * 8 + 8])
                            .try_into()
                            .unwrap();
                        _mm256_storeu_si256(dst, zero_i);
                    }
                    let mut v = pass4_8!(lr0, lr1, lr2, lr3);
                    f32x8::transpose_8x8(&mut v);
                    let mut v = pass4_8!(v[0], v[1], v[2], v[3]);
                    f32x8::transpose_8x8(&mut v);
                    v
                } else {
                    let mut v: [f32x8<X64V3Token>; 8] = core::array::from_fn(|y| load_row(y, q));
                    for k in 0..8 {
                        let dst: &mut [i32; 8] = (&mut q[qb_off + k * 8..qb_off + k * 8 + 8])
                            .try_into()
                            .unwrap();
                        _mm256_storeu_si256(dst, zero_i);
                    }
                    pass8!(&mut v);
                    f32x8::transpose_8x8(&mut v);
                    pass8!(&mut v);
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
            let s_cl = clamp8!(p0 * vi0, zero_f, vhi_cl);
            let by = clamp8!(p1 * vi1, vlo_c, vhi_c);
            let rg = clamp8!(p2 * vi2, vlo_c, vhi_c);
            let qv = vk0 * (rg * rg) + vk2 * (by * by);
            let s_gam = s_cl - qv * (vone - valpha * s_cl);
            let b = clamp8!(s_gam + by, zero_f, vmax);
            let g_raw = (s_gam - vg1 * rg) - vg2 * by;
            let r = clamp8!(g_raw + rg, zero_f, vmax);
            let g = clamp8!(g_raw, zero_f, vmax);
            let mut flat = [0u8; 24];
            store24!(r, g, b, &mut flat);
            let lo16 = _mm_loadu_si128(flat.first_chunk::<16>().unwrap());
            let hi8 = &flat[16..24];
            for dst_row in &mut out[r0..r0 + rows] {
                let o: &mut [u8; 24] = (&mut dst_row[col_byte..col_byte + 24]).try_into().unwrap();
                _mm_storeu_si128(o.first_chunk_mut::<16>().unwrap(), lo16);
                o[16..24].copy_from_slice(hi8);
            }
            continue;
        }

        if (e1 | e2) == 0 {
            let p0 = recon_ch!(0, ba, e0);
            let by = clamp8!(
                f32x8::splat_t(token, take_dc!(ba + 1) as f32 * dq[1][0]) * vi1,
                vlo_c,
                vhi_c
            );
            let rg = clamp8!(
                f32x8::splat_t(token, take_dc!(ba + 2) as f32 * dq[2][0]) * vi2,
                vlo_c,
                vhi_c
            );
            let qv = vk0 * (rg * rg) + vk2 * (by * by);
            let g1_rg = vg1 * rg;
            let g2_by = vg2 * by;
            for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
                let s_cl = clamp8!(p0[y] * vi0, zero_f, vhi_cl);
                let s_gam = s_cl - qv * (vone - valpha * s_cl);
                let b = clamp8!(s_gam + by, zero_f, vmax);
                let g_raw = (s_gam - g1_rg) - g2_by;
                let r = clamp8!(g_raw + rg, zero_f, vmax);
                let g = clamp8!(g_raw, zero_f, vmax);
                store24!(
                    r,
                    g,
                    b,
                    (&mut dst_row[col_byte..col_byte + 24]).try_into().unwrap()
                );
            }
            continue;
        }

        let p0 = recon_ch!(0, ba, e0);
        let p1 = recon_ch!(1, ba + 1, e1);
        let p2 = recon_ch!(2, ba + 2, e2);
        for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
            let s_cl = clamp8!(p0[y] * vi0, zero_f, vhi_cl);
            let by = clamp8!(p1[y] * vi1, vlo_c, vhi_c);
            let rg = clamp8!(p2[y] * vi2, vlo_c, vhi_c);
            let qv = vk0 * (rg * rg) + vk2 * (by * by);
            let s_gam = s_cl - qv * (vone - valpha * s_cl);
            let b = clamp8!(s_gam + by, zero_f, vmax);
            let g_raw = (s_gam - vg1 * rg) - vg2 * by;
            let r = clamp8!(g_raw + rg, zero_f, vmax);
            let g = clamp8!(g_raw, zero_f, vmax);
            store24!(
                r,
                g,
                b,
                (&mut dst_row[col_byte..col_byte + 24]).try_into().unwrap()
            );
        }
    }
}

/// [`recon_block_row`] of a block row with 4x4 planes (`small.split` not
/// empty): the same tiers, the 8x8 planes as there (the lab FMA switch
/// covers 8x8 rows only).
#[allow(clippy::too_many_arguments)]
fn recon_block_row_split(
    q: &mut [i32],
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    dq: &[[f32; 64]; 3],
    planes: &mut [f32],
    pw: usize,
    small: Small<'_>,
    clear_q: bool,
) {
    if crate::v1::force_scalar() {
        return recon_block_row_impl_scalar::<false, true>(
            ScalarToken,
            q,
            eobs,
            r,
            bw,
            bx0,
            bx1,
            dq,
            planes,
            pw,
            small,
            clear_q,
            0,
        );
    }
    // AVX-512 hosts take the 8-lane kernel too: on Zen 4 its 4x4 planes
    // cost 15.2 ns against 17.8 ns for two-block AVX-512 registers, 8x8
    // planes 17.1 against 16.6 (kernel probe, benchmarks/smallxf_2026-10-11).
    incant!(
        recon_block_row_impl::<false, true>(
            q, eobs, r, bw, bx0, bx1, dq, planes, pw, small, clear_q, 0
        ),
        [v3, neon, wasm128, scalar]
    )
}

/// Tests: [`recon_block_row`] on tier `tier` (1: the f32x8 kernel on the
/// best x86 / ARM / wasm tier without AVX-512; 2: the scalar instantiation).
#[cfg(all(test, feature = "encode"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_block_row_tier(
    tier: u8,
    q: &mut [i32],
    eobs: &[u8],
    r: usize,
    bw: usize,
    bx0: usize,
    bx1: usize,
    dq: &[[f32; 64]; 3],
    planes: &mut [f32],
    pw: usize,
    small: Small<'_>,
) {
    if tier == 2 {
        return recon_block_row_impl_scalar::<false, true>(
            ScalarToken,
            q,
            eobs,
            r,
            bw,
            bx0,
            bx1,
            dq,
            planes,
            pw,
            small,
            true,
            0,
        );
    }
    incant!(
        recon_block_row_impl::<false, true>(
            q, eobs, r, bw, bx0, bx1, dq, planes, pw, small, true, 0
        ),
        [v3, neon, wasm128, scalar]
    )
}

/// XYB planes -> `w` linear RGB pixels (f32, interleaved), using the shared
/// 4-multiply factored `xyb_linear_rgb!` inverse (0-ULP parity with scalar
/// [`super::color::inverse_xyb_linear`]).
#[magetypes(define(f32x8), v3, neon, wasm128, scalar)]
fn xyb_row_linear_impl(
    token: Token,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    out: &mut [f32],
    w: usize,
) {
    let splat = |v: f32| f32x8::splat_t(token, v);
    let clamp = |v: f32x8, lo: f32x8, hi: f32x8| incant!(crate::wasm_relaxed::clamp_f32x8(token, v, lo, hi) without token);
    let out = &mut out[..w * 3];
    let mut x = 0;
    for ((a, b), c) in p0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(p1.as_chunks::<8>().0)
        .zip(p2.as_chunks::<8>().0)
    {
        if x >= w {
            break;
        }
        let planes = [
            f32x8::load_t(token, a),
            f32x8::load_t(token, b),
            f32x8::load_t(token, c),
        ];
        let [r, g, b] = super::xyb_power::xyb_linear_rgb!(f32x8, splat, clamp, planes, inv);
        let v = [r.to_array(), g.to_array(), b.to_array()];
        for i in 0..(w - x).min(8) {
            for ch in 0..3 {
                out[(x + i) * 3 + ch] = v[ch][i];
            }
        }
        x += 8;
    }
}

pub(crate) fn xyb_row_linear(
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    out: &mut [f32],
    w: usize,
) {
    if crate::v1::force_scalar() {
        return xyb_row_linear_impl_scalar(ScalarToken, p0, p1, p2, inv, out, w);
    }
    incant!(
        xyb_row_linear_impl(p0, p1, p2, inv, out, w),
        [v3, neon, wasm128, scalar]
    )
}

/// Linear values -> native-endian 16-bit codes through a transfer table;
/// bit-identical to [`super::transfer::encode16`] per sample.
#[magetypes(define(f32x8, i32x8), v3, neon, wasm128, scalar)]
fn encode16_row_impl<const CUSTOM: bool>(
    token: Token,
    lin: &[f32],
    table: &[f32],
    lmax: f32,
    out: &mut [u8],
    ranges: [f32; 3],
    bps: usize,
) {
    use super::transfer::{TABLE_BASE, TABLE_N};
    let zero = f32x8::zero_t(token);
    let lm = f32x8::splat_t(token, lmax);
    let base = i32x8::splat_t(token, TABLE_BASE);
    let imin = i32x8::splat_t(token, 0);
    let imax = i32x8::splat_t(token, TABLE_N - 1);
    let low = i32x8::splat_t(token, 0xFFFF);
    let inv = f32x8::splat_t(token, 1.0 / 65536.0);
    let max = f32x8::splat_t(token, 65535.0);
    let big = f32x8::splat_t(token, 8_388_608.0);
    let range: [f32x8; 3] = core::array::from_fn(|phase| {
        f32x8::from_array_t(token, core::array::from_fn(|j| ranges[(phase + j) % 3]))
    });
    let factors: [f32x8; 3] = core::array::from_fn(|phase| {
        f32x8::from_array_t(
            token,
            core::array::from_fn(|j| ranges[(phase + j) % 3] / 65535.0),
        )
    });
    let n = lin.len().min(out.len() / bps);
    let (chunks, _) = lin[..n].as_chunks::<8>();
    for (i, c) in chunks.iter().enumerate() {
        let b = incant!(crate::wasm_relaxed::clamp_f32x8(token, f32x8::load_t(token, c), zero, lm) without token)
            .bitcast_to_i32();
        let idx = (b.shr_arithmetic_const::<16>() - base)
            .clamp(imin, imax)
            .to_array();
        let frac = (b & low).to_f32x8() * inv;
        let t0: [f32; 8] = core::array::from_fn(|j| table[idx[j] as usize]);
        let t1: [f32; 8] = core::array::from_fn(|j| table[idx[j] as usize + 1]);
        let (t0, t1) = (
            f32x8::from_array_t(token, t0),
            f32x8::from_array_t(token, t1),
        );
        let v = t0 + (t1 - t0) * frac;
        let (v, upper) = if CUSTOM {
            (v * factors[(i * 8) % 3], range[(i * 8) % 3])
        } else {
            (v, max)
        };
        let c = incant!(crate::wasm_relaxed::clamp_f32x8(token, v, zero, upper) without token);
        let q =
            incant!(crate::wasm_relaxed::to_i32x8(token, (c + big) - big) without token).to_array();
        if CUSTOM && bps == 1 {
            let o: &mut [u8; 8] = (&mut out[i * 8..i * 8 + 8]).try_into().unwrap();
            for j in 0..8 {
                o[j] = q[j] as u8;
            }
        } else {
            // Keep one slice check per vector, including the historical
            // full16 path. Individual dynamic subslices inhibit elimination.
            let o: &mut [u8; 16] = (&mut out[i * 16..i * 16 + 16]).try_into().unwrap();
            for j in 0..8 {
                o[j * 2..j * 2 + 2].copy_from_slice(&(q[j] as u16).to_ne_bytes());
            }
        }
    }
    for k in chunks.len() * 8..n {
        let v = if CUSTOM {
            super::transfer::encode_code(table, lmax, lin[k], ranges[k % 3])
        } else {
            super::transfer::encode16(table, lmax, lin[k])
        };
        if CUSTOM && bps == 1 {
            out[k] = v as u8;
        } else {
            out[k * bps..k * bps + 2].copy_from_slice(&v.to_ne_bytes());
        }
    }
}

pub(crate) fn encode16_row(lin: &[f32], table: &[f32], lmax: f32, out: &mut [u8]) {
    if crate::v1::force_scalar() {
        return encode16_row_impl_scalar::<false>(
            ScalarToken,
            lin,
            table,
            lmax,
            out,
            [65535.0; 3],
            2,
        );
    }
    incant!(
        encode16_row_impl::<false>(lin, table, lmax, out, [65535.0; 3], 2),
        [v3, neon, wasm128, scalar]
    )
}

pub(crate) fn encode_range_row(
    lin: &[f32],
    table: &[f32],
    lmax: f32,
    out: &mut [u8],
    ranges: [f32; 3],
    bps: usize,
) {
    if crate::v1::force_scalar() {
        return encode16_row_impl_scalar::<true>(ScalarToken, lin, table, lmax, out, ranges, bps);
    }
    incant!(
        encode16_row_impl::<true>(lin, table, lmax, out, ranges, bps),
        [v3, neon, wasm128, scalar]
    )
}

// Bit-identity of the relaxed wasm128 arms: each kernel is run with the same
// adversarial finite plane values through the relaxed build and the scalar
// reference and must produce identical output bytes.
#[cfg(all(
    all(test, feature = "encode"),
    target_arch = "wasm32",
    target_feature = "relaxed-simd"
))]
mod relaxed_wasm_tests {
    use super::*;
    use archmage::{ScalarToken, SimdToken, Wasm128Token};

    fn t() -> Wasm128Token {
        Wasm128Token::summon().expect("wasm128 compile-time feature")
    }

    // Values every plane lane cycles through; finite, spanning the clamps,
    // the rounding trick, both zero signs and subnormals.
    const VALUES: [f32; 16] = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        63.999_996,
        -63.999_996,
        64.0,
        -64.0,
        65_535.0,
        -65_535.0,
        255.0,
        -255.0,
        1.0,
        -1.0,
        1.0e30,
        -1.0e30,
    ];

    fn plane(mut seed: u64, w: usize) -> Vec<f32> {
        (0..w)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let pick = (seed >> 60) as usize % (VALUES.len() + 1);
                if pick == VALUES.len() {
                    let bits = (seed as u32) & 0x7F7F_FFFF | 0x0080_0000;
                    f32::from_bits(bits)
                } else {
                    VALUES[pick]
                }
            })
            .collect()
    }

    // Plane rows are padded to full 8-lane chunks, like the decoder's planes
    // (the kernels read the tail group as one more full chunk).
    fn rows(w: usize) -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let pw = w.div_ceil(8) * 8;
        (0..24)
            .map(|i| {
                (
                    plane(3 * i + 1, pw),
                    plane(3 * i + 2, pw),
                    plane(3 * i + 3, pw),
                )
            })
            .collect()
    }

    #[test]
    fn xyb_linear_relaxed_matches_scalar() {
        let t = t();
        for w in [8, 10, 16, 23] {
            for (p0, p1, p2) in rows(w) {
                let (mut a, mut b) = (vec![0.0f32; w * 3], vec![0.0f32; w * 3]);
                xyb_row_linear_impl_wasm128(t, &p0, &p1, &p2, [1.0, 1.0, 1.0], &mut a, w);
                xyb_row_linear_impl_scalar(ScalarToken, &p0, &p1, &p2, [1.0, 1.0, 1.0], &mut b, w);
                // f32 sample bits, not values: -0 and NaN payloads included.
                for (x, y) in a.iter().zip(&b) {
                    assert_eq!(x.to_bits(), y.to_bits(), "w {w}");
                }
            }
        }
    }

    #[test]
    fn transfer16_relaxed_matches_scalar() {
        use crate::lossy::transfer::{TABLE_BASE, TABLE_N};
        let t = t();
        // A finite monotone table over the kernel's index range.
        let table: Vec<f32> = (0..=TABLE_N).map(|i| i as f32 * 0.25).collect();
        let lmax = f32::from_bits((TABLE_BASE as u32 + TABLE_N as u32) << 16);
        for w in [8, 16, 23] {
            for (lin, _, _) in rows(w) {
                let (mut a, mut b) = (vec![0u8; w * 2 + 8], vec![0u8; w * 2 + 8]);
                encode16_row_impl_wasm128::<false>(t, &lin, &table, lmax, &mut a, [65535.0; 3], 2);
                encode16_row_impl_scalar::<false>(
                    ScalarToken,
                    &lin,
                    &table,
                    lmax,
                    &mut b,
                    [65535.0; 3],
                    2,
                );
                assert_eq!(a, b, "w {w}");
            }
        }
    }
}
