//! AVX-512 dequantization + inverse DCT of a block row, two horizontally
//! adjacent blocks per zmm (block bx in lanes 0..8, bx + 1 in lanes 8..16).
//!
//! Bit-identical to [`super::simd`]'s recon kernel and to
//! [`super::dct::idct8x8`]: the same IEEE operations in the same order, lane
//! for lane; transposes only move data. A flat block (no AC) paired with a
//! non-flat one goes through the transform: with only the DC nonzero, every
//! AAN output is exactly the DC value (x + 0, x - 0, 0 * c), so the result
//! equals the flat fill.

use super::dct::{AAN_C1, AAN_C2, AAN_C3, AAN_R2};
use archmage::prelude::*;

/// Indices for the cross-128 step of an 8x8 transpose done independently
/// in each 256-bit half: out_lo takes 128-bit chunks (a.q0, b.q0, a.q2,
/// b.q2), out_hi (a.q1, b.q1, a.q3, b.q3).
static PERM_LO: [u32; 16] = [0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27];
static PERM_HI: [u32; 16] = [4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31];

/// Transposes the two 8x8 matrices held in the 256-bit halves of `r`.
#[rite(import_intrinsics)]
fn transpose2(_t: X64V4Token, r: &mut [__m512; 8], plo: __m512i, phi: __m512i) {
    let t0 = _mm512_unpacklo_ps(r[0], r[1]);
    let t1 = _mm512_unpackhi_ps(r[0], r[1]);
    let t2 = _mm512_unpacklo_ps(r[2], r[3]);
    let t3 = _mm512_unpackhi_ps(r[2], r[3]);
    let t4 = _mm512_unpacklo_ps(r[4], r[5]);
    let t5 = _mm512_unpackhi_ps(r[4], r[5]);
    let t6 = _mm512_unpacklo_ps(r[6], r[7]);
    let t7 = _mm512_unpackhi_ps(r[6], r[7]);
    let u0 = _mm512_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm512_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm512_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm512_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm512_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm512_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm512_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm512_shuffle_ps::<0xEE>(t5, t7);
    r[0] = _mm512_permutex2var_ps(u0, plo, u4);
    r[1] = _mm512_permutex2var_ps(u1, plo, u5);
    r[2] = _mm512_permutex2var_ps(u2, plo, u6);
    r[3] = _mm512_permutex2var_ps(u3, plo, u7);
    r[4] = _mm512_permutex2var_ps(u0, phi, u4);
    r[5] = _mm512_permutex2var_ps(u1, phi, u5);
    r[6] = _mm512_permutex2var_ps(u2, phi, u6);
    r[7] = _mm512_permutex2var_ps(u3, phi, u7);
}

#[cfg(all(test, feature = "lab"))]
#[rite(import_intrinsics)]
pub(super) fn study_transpose2(t: X64V4Token, r: &mut [__m512; 8]) {
    transpose2(
        t,
        r,
        _mm512_loadu_si512(&PERM_LO),
        _mm512_loadu_si512(&PERM_HI),
    );
}

/// One 8-point AAN pass over v[0..8], lane-wise (as `dct::idct8`).
#[rite(import_intrinsics)]
fn pass<const FMA: bool>(
    _t: X64V4Token,
    v: &mut [__m512; 8],
    r2: __m512,
    c1: __m512,
    c2: __m512,
    c3: __m512,
) {
    let tmp10 = _mm512_add_ps(v[0], v[4]);
    let tmp11 = _mm512_sub_ps(v[0], v[4]);
    let tmp13 = _mm512_add_ps(v[2], v[6]);
    let tmp12 = if FMA {
        _mm512_fmsub_ps(_mm512_sub_ps(v[2], v[6]), r2, tmp13)
    } else {
        _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(v[2], v[6]), r2), tmp13)
    };
    let e0 = _mm512_add_ps(tmp10, tmp13);
    let e3 = _mm512_sub_ps(tmp10, tmp13);
    let e1 = _mm512_add_ps(tmp11, tmp12);
    let e2 = _mm512_sub_ps(tmp11, tmp12);
    let z13 = _mm512_add_ps(v[5], v[3]);
    let z10 = _mm512_sub_ps(v[5], v[3]);
    let z11 = _mm512_add_ps(v[1], v[7]);
    let z12 = _mm512_sub_ps(v[1], v[7]);
    let t7 = _mm512_add_ps(z11, z13);
    let t11 = _mm512_mul_ps(_mm512_sub_ps(z11, z13), r2);
    let z5 = _mm512_mul_ps(_mm512_add_ps(z10, z12), c1);
    let t10 = if FMA {
        _mm512_fnmadd_ps(z12, c2, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(z12, c2))
    };
    let t12 = if FMA {
        _mm512_fnmadd_ps(z10, c3, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(z10, c3))
    };
    let t6 = _mm512_sub_ps(t12, t7);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    v[0] = _mm512_add_ps(e0, t7);
    v[7] = _mm512_sub_ps(e0, t7);
    v[1] = _mm512_add_ps(e1, t6);
    v[6] = _mm512_sub_ps(e1, t6);
    v[2] = _mm512_add_ps(e2, t5);
    v[5] = _mm512_sub_ps(e2, t5);
    v[3] = _mm512_add_ps(e3, t4);
    v[4] = _mm512_sub_ps(e3, t4);
}

/// Bit-identical 8-point AAN pass when `v[4..8]` are all `+0.0`.
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pass4<const FMA: bool>(
    _t: X64V4Token,
    v0: __m512,
    v1: __m512,
    v2: __m512,
    v3: __m512,
    zero: __m512,
    r2: __m512,
    c1: __m512,
    c2: __m512,
    c3: __m512,
) -> [__m512; 8] {
    let tmp12 = if FMA {
        _mm512_fmsub_ps(v2, r2, v2)
    } else {
        _mm512_sub_ps(_mm512_mul_ps(v2, r2), v2)
    };
    let e0 = _mm512_add_ps(v0, v2);
    let e3 = _mm512_sub_ps(v0, v2);
    let e1 = _mm512_add_ps(v0, tmp12);
    let e2 = _mm512_sub_ps(v0, tmp12);
    let z10 = _mm512_sub_ps(zero, v3);
    let t7 = _mm512_add_ps(v1, v3);
    let t11 = _mm512_mul_ps(_mm512_sub_ps(v1, v3), r2);
    let z5 = _mm512_mul_ps(_mm512_add_ps(z10, v1), c1);
    let t10 = if FMA {
        _mm512_fnmadd_ps(v1, c2, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(v1, c2))
    };
    let t12 = if FMA {
        _mm512_fnmadd_ps(z10, c3, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(z10, c3))
    };
    let t6 = _mm512_sub_ps(t12, t7);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    [
        _mm512_add_ps(e0, t7),
        _mm512_add_ps(e1, t6),
        _mm512_add_ps(e2, t5),
        _mm512_add_ps(e3, t4),
        _mm512_sub_ps(e3, t4),
        _mm512_sub_ps(e2, t5),
        _mm512_sub_ps(e1, t6),
        _mm512_sub_ps(e0, t7),
    ]
}

/// Like `simd::recon_block_row`: dequantizes and inverse-transforms blocks
/// `bx0..bx1` of block row `r` of a stripe into `planes` (3 channels x 8
/// rows, row stride `pw`, block `bx` at column `(bx - bx0) * 8`), zeroing
/// the coefficients it reads.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_block_row<const FMA: bool>(
    t: X64V4Token,
    q: &mut [i32],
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
    let plo = _mm512_loadu_si512(&PERM_LO);
    let phi = _mm512_loadu_si512(&PERM_HI);
    let r2 = _mm512_set1_ps(AAN_R2);
    let c1 = _mm512_set1_ps(AAN_C1);
    let c2 = _mm512_set1_ps(AAN_C2);
    let c3 = _mm512_set1_ps(AAN_C3);
    let zero_f = _mm512_setzero_ps();
    let zero_i = _mm512_setzero_si512();
    let zero_i256 = _mm256_setzero_si256();
    let row_base = r * bw;

    for ch in 0..3 {
        let dqc = &dq[ch];
        let dc_step = dqc[0];
        let dq_v: [__m512; 8] = core::array::from_fn(|y| {
            let f: &[f32; 8] = dqc[y * 8..y * 8 + 8].try_into().unwrap();
            let fv = _mm256_loadu_ps(f);
            _mm512_insertf32x8::<1>(_mm512_castps256_ps512(fv), fv)
        });
        let ch_planes = &mut planes[ch * 8 * pw..];

        for bx in (bx0..bx1).step_by(2) {
            let pair = bx + 1 < bx1;
            let ba = row_base + bx;
            let ea = eobs[ba * 3 + ch];
            let eb = if pair { eobs[(ba + 1) * 3 + ch] } else { 0 };
            let col = (bx - bx0) * 8;
            let qa = (ba * 3 + ch) * 64;
            let qb = ((ba + 1) * 3 + ch) * 64;

            if ea == 0 && eb == 0 {
                let va = _mm256_set1_ps(q[qa] as f32 * dc_step);
                if clear_q {
                    q[qa] = 0;
                }
                if pair {
                    let vb = _mm256_set1_ps(q[qb] as f32 * dc_step);
                    if clear_q {
                        q[qb] = 0;
                    }
                    let vab = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(va), vb);
                    for y in 0..8 {
                        let o: &mut [f32; 16] =
                            (&mut ch_planes[y * pw + col..][..16]).try_into().unwrap();
                        _mm512_storeu_ps(o, vab);
                    }
                } else {
                    for y in 0..8 {
                        let o: &mut [f32; 8] =
                            (&mut ch_planes[y * pw + col..][..8]).try_into().unwrap();
                        _mm256_storeu_ps(o, va);
                    }
                }
                continue;
            }

            let mut v = if ea <= eob_4x4_max && eb <= eob_4x4_max {
                // Both blocks have nonzero coefficients strictly inside rows 0..4, cols 0..4.
                let load4 = |y: usize, q_ref: &[i32]| -> __m512 {
                    let ia: &[i32; 8] = q_ref[qa + y * 8..qa + y * 8 + 8].try_into().unwrap();
                    let ib = if pair {
                        let b: &[i32; 8] = q_ref[qb + y * 8..qb + y * 8 + 8].try_into().unwrap();
                        _mm256_loadu_si256(b)
                    } else {
                        zero_i256
                    };
                    let i =
                        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_loadu_si256(ia)), ib);
                    _mm512_mul_ps(_mm512_cvtepi32_ps(i), dq_v[y])
                };
                let r0 = load4(0, q);
                let r1 = load4(1, q);
                let r2_in = load4(2, q);
                let r3 = load4(3, q);
                if clear_q {
                    // Only rows 0..4 (first 32 ints = 2 ZMMs) can be nonzero.
                    for k in 0..2 {
                        let dst: &mut [i32; 16] =
                            (&mut q[qa + k * 16..qa + k * 16 + 16]).try_into().unwrap();
                        _mm512_storeu_si512(dst, zero_i);
                    }
                    if pair {
                        for k in 0..2 {
                            let dst: &mut [i32; 16] =
                                (&mut q[qb + k * 16..qb + k * 16 + 16]).try_into().unwrap();
                            _mm512_storeu_si512(dst, zero_i);
                        }
                    }
                }
                let mut v = pass4::<FMA>(t, r0, r1, r2_in, r3, zero_f, r2, c1, c2, c3);
                transpose2(t, &mut v, plo, phi);
                let mut v = pass4::<FMA>(t, v[0], v[1], v[2], v[3], zero_f, r2, c1, c2, c3);
                transpose2(t, &mut v, plo, phi);
                v
            } else {
                let mut v: [__m512; 8] = core::array::from_fn(|y| {
                    let ia: &[i32; 8] = q[qa + y * 8..qa + y * 8 + 8].try_into().unwrap();
                    let ib = if pair {
                        let b: &[i32; 8] = q[qb + y * 8..qb + y * 8 + 8].try_into().unwrap();
                        _mm256_loadu_si256(b)
                    } else {
                        zero_i256
                    };
                    let i =
                        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_loadu_si256(ia)), ib);
                    _mm512_mul_ps(_mm512_cvtepi32_ps(i), dq_v[y])
                });
                if clear_q {
                    for k in 0..4 {
                        let dst: &mut [i32; 16] =
                            (&mut q[qa + k * 16..qa + k * 16 + 16]).try_into().unwrap();
                        _mm512_storeu_si512(dst, zero_i);
                    }
                    if pair {
                        for k in 0..4 {
                            let dst: &mut [i32; 16] =
                                (&mut q[qb + k * 16..qb + k * 16 + 16]).try_into().unwrap();
                            _mm512_storeu_si512(dst, zero_i);
                        }
                    }
                }
                pass::<FMA>(t, &mut v, r2, c1, c2, c3);
                transpose2(t, &mut v, plo, phi);
                pass::<FMA>(t, &mut v, r2, c1, c2, c3);
                transpose2(t, &mut v, plo, phi);
                v
            };

            for (y, row) in v.iter_mut().enumerate() {
                if pair {
                    let o: &mut [f32; 16] =
                        (&mut ch_planes[y * pw + col..][..16]).try_into().unwrap();
                    _mm512_storeu_ps(o, *row);
                } else {
                    let o: &mut [f32; 8] =
                        (&mut ch_planes[y * pw + col..][..8]).try_into().unwrap();
                    _mm256_storeu_ps(o, _mm512_castps512_ps256(*row));
                }
            }
        }
    }
}

#[rite(import_intrinsics)]
#[inline(always)]
fn transpose2_v4x(_t: X64V4xToken, r: &mut [__m512; 8], plo: __m512i, phi: __m512i) {
    let t0 = _mm512_unpacklo_ps(r[0], r[1]);
    let t1 = _mm512_unpackhi_ps(r[0], r[1]);
    let t2 = _mm512_unpacklo_ps(r[2], r[3]);
    let t3 = _mm512_unpackhi_ps(r[2], r[3]);
    let t4 = _mm512_unpacklo_ps(r[4], r[5]);
    let t5 = _mm512_unpackhi_ps(r[4], r[5]);
    let t6 = _mm512_unpacklo_ps(r[6], r[7]);
    let t7 = _mm512_unpackhi_ps(r[6], r[7]);
    let u0 = _mm512_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm512_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm512_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm512_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm512_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm512_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm512_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm512_shuffle_ps::<0xEE>(t5, t7);
    r[0] = _mm512_permutex2var_ps(u0, plo, u4);
    r[1] = _mm512_permutex2var_ps(u1, plo, u5);
    r[2] = _mm512_permutex2var_ps(u2, plo, u6);
    r[3] = _mm512_permutex2var_ps(u3, plo, u7);
    r[4] = _mm512_permutex2var_ps(u0, phi, u4);
    r[5] = _mm512_permutex2var_ps(u1, phi, u5);
    r[6] = _mm512_permutex2var_ps(u2, phi, u6);
    r[7] = _mm512_permutex2var_ps(u3, phi, u7);
}

#[rite(import_intrinsics)]
#[inline(always)]
fn pass_v4x<const FMA: bool>(
    _t: X64V4xToken,
    v: &mut [__m512; 8],
    r2: __m512,
    c1: __m512,
    c2: __m512,
    c3: __m512,
) {
    let tmp10 = _mm512_add_ps(v[0], v[4]);
    let tmp11 = _mm512_sub_ps(v[0], v[4]);
    let tmp13 = _mm512_add_ps(v[2], v[6]);
    let tmp12 = if FMA {
        _mm512_fmsub_ps(_mm512_sub_ps(v[2], v[6]), r2, tmp13)
    } else {
        _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(v[2], v[6]), r2), tmp13)
    };
    let e0 = _mm512_add_ps(tmp10, tmp13);
    let e3 = _mm512_sub_ps(tmp10, tmp13);
    let e1 = _mm512_add_ps(tmp11, tmp12);
    let e2 = _mm512_sub_ps(tmp11, tmp12);
    let z13 = _mm512_add_ps(v[5], v[3]);
    let z10 = _mm512_sub_ps(v[5], v[3]);
    let z11 = _mm512_add_ps(v[1], v[7]);
    let z12 = _mm512_sub_ps(v[1], v[7]);
    let t7 = _mm512_add_ps(z11, z13);
    let t11 = _mm512_mul_ps(_mm512_sub_ps(z11, z13), r2);
    let z5 = _mm512_mul_ps(_mm512_add_ps(z10, z12), c1);
    let t10 = if FMA {
        _mm512_fnmadd_ps(z12, c2, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(z12, c2))
    };
    let t12 = if FMA {
        _mm512_fnmadd_ps(z10, c3, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(z10, c3))
    };
    let t6 = _mm512_sub_ps(t12, t7);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    v[0] = _mm512_add_ps(e0, t7);
    v[7] = _mm512_sub_ps(e0, t7);
    v[1] = _mm512_add_ps(e1, t6);
    v[6] = _mm512_sub_ps(e1, t6);
    v[2] = _mm512_add_ps(e2, t5);
    v[5] = _mm512_sub_ps(e2, t5);
    v[3] = _mm512_add_ps(e3, t4);
    v[4] = _mm512_sub_ps(e3, t4);
}

#[rite(import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pass4_v4x<const FMA: bool>(
    _t: X64V4xToken,
    v0: __m512,
    v1: __m512,
    v2: __m512,
    v3: __m512,
    zero: __m512,
    r2: __m512,
    c1: __m512,
    c2: __m512,
    c3: __m512,
) -> [__m512; 8] {
    let tmp12 = if FMA {
        _mm512_fmsub_ps(v2, r2, v2)
    } else {
        _mm512_sub_ps(_mm512_mul_ps(v2, r2), v2)
    };
    let e0 = _mm512_add_ps(v0, v2);
    let e3 = _mm512_sub_ps(v0, v2);
    let e1 = _mm512_add_ps(v0, tmp12);
    let e2 = _mm512_sub_ps(v0, tmp12);
    let z10 = _mm512_sub_ps(zero, v3);
    let t7 = _mm512_add_ps(v1, v3);
    let t11 = _mm512_mul_ps(_mm512_sub_ps(v1, v3), r2);
    let z5 = _mm512_mul_ps(_mm512_add_ps(z10, v1), c1);
    let t10 = if FMA {
        _mm512_fnmadd_ps(v1, c2, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(v1, c2))
    };
    let t12 = if FMA {
        _mm512_fnmadd_ps(z10, c3, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(z10, c3))
    };
    let t6 = _mm512_sub_ps(t12, t7);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    [
        _mm512_add_ps(e0, t7),
        _mm512_add_ps(e1, t6),
        _mm512_add_ps(e2, t5),
        _mm512_add_ps(e3, t4),
        _mm512_sub_ps(e3, t4),
        _mm512_sub_ps(e2, t5),
        _mm512_sub_ps(e1, t6),
        _mm512_sub_ps(e0, t7),
    ]
}

/// Bit-identical 8-point AAN pass when `v[2..8]` are all `+0.0` (exact zigzag `eob <= 2`).
#[rite(import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pass2_v4x<const FMA: bool>(
    _t: X64V4xToken,
    v0: __m512,
    v1: __m512,
    r2: __m512,
    c1: __m512,
    c2: __m512,
) -> [__m512; 8] {
    let t11 = _mm512_mul_ps(v1, r2);
    let z5 = _mm512_mul_ps(v1, c1);
    let t10 = if FMA {
        _mm512_fnmadd_ps(v1, c2, z5)
    } else {
        _mm512_sub_ps(z5, _mm512_mul_ps(v1, c2))
    };
    let t6 = _mm512_sub_ps(z5, v1);
    let t5 = _mm512_sub_ps(t11, t6);
    let t4 = _mm512_sub_ps(t10, t5);
    [
        _mm512_add_ps(v0, v1),
        _mm512_add_ps(v0, t6),
        _mm512_add_ps(v0, t5),
        _mm512_add_ps(v0, t4),
        _mm512_sub_ps(v0, t4),
        _mm512_sub_ps(v0, t5),
        _mm512_sub_ps(v0, t6),
        _mm512_sub_ps(v0, v1),
    ]
}

/// Fused AVX-512 (v4x) dequantization + inverse 8x8 DCT + `QYbr` -> RGB8
/// for an even number of complete 8x8 blocks (`n_blk % 2 == 0`, output width `n_blk * 8`),
/// keeping reconstructed plane samples off the heap (zero `planes` round-trip).
///
/// When `INLINE_DC == false`, DC values are read from `dc[..n_blk * 3]` without
/// dirtying `q[0]`. When `INLINE_DC == true`, DC values are already stored at
/// `q[bc * 64]` and are cleared to 0 as consumed (maintaining the zero-`q` invariant).
///
/// Bit-identical to `recon_block_row` + `color_v4x::qybr_block_rows_u8`.
#[cfg(feature = "avx512")]
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_qybr_u8_v4x<const FMA: bool, const INLINE_DC: bool>(
    t: X64V4xToken,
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
    let plo = _mm512_loadu_si512(&PERM_LO);
    let phi = _mm512_loadu_si512(&PERM_HI);
    let r2 = _mm512_set1_ps(AAN_R2);
    let c1 = _mm512_set1_ps(AAN_C1);
    let c2 = _mm512_set1_ps(AAN_C2);
    let c3 = _mm512_set1_ps(AAN_C3);
    let zero_f = _mm512_setzero_ps();
    let zero_i = _mm512_setzero_si512();
    let ilv16 = _mm512_loadu_si512(&super::color_v4x::ILV16_U8);
    // Exact zigzag EOBs (Pair256 passes eob_4x4_max = 9) guarantee eob <= 2 only
    // touches (0,0), (0,1), (1,0) — strictly inside rows 0..2 and cols 0..2!
    let eob_2x2_max: u8 = if eob_4x4_max >= 9 { 2 } else { 0 };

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

    // Inline pair-of-blocks channel reconstruction directly inside this `#[arcane]`
    // function so LLVM never emits an out-of-line call (which would spill all live
    // ZMM registers and pass `[__m512; 8]` via a 512-byte stack `sret`).
    macro_rules! recon_ch {
        ($ch:expr, $bca:expr, $bcb:expr, $ea:expr, $eb:expr) => {{
            let ch: usize = $ch;
            let bca: usize = $bca;
            let bcb: usize = $bcb;
            let qa: usize = bca * 64;
            let qb: usize = bcb * 64;
            let ea: u8 = $ea;
            let eb: u8 = $eb;
            if ea == 0 && eb == 0 {
                let dc_a = take_dc!(bca);
                let dc_b = take_dc!(bcb);
                let va = _mm256_set1_ps(dc_a as f32 * dq[ch][0]);
                let vb = _mm256_set1_ps(dc_b as f32 * dq[ch][0]);
                [_mm512_insertf32x8::<1>(_mm512_castps256_ps512(va), vb); 8]
            } else {
                let dc_vec = if INLINE_DC {
                    zero_i
                } else {
                    _mm512_inserti64x4::<1>(_mm512_set1_epi32(dc[bca]), _mm256_set1_epi32(dc[bcb]))
                };
                let load_row = |y: usize, q_ref: &[i32]| -> __m512 {
                    let ia: &[i32; 8] = q_ref[qa + y * 8..qa + y * 8 + 8].try_into().unwrap();
                    let ib: &[i32; 8] = q_ref[qb + y * 8..qb + y * 8 + 8].try_into().unwrap();
                    let mut i = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(ia)),
                        _mm256_loadu_si256(ib),
                    );
                    if !INLINE_DC && y == 0 {
                        i = _mm512_mask_blend_epi32(0x0101, i, dc_vec);
                    }
                    let dqf: &[f32; 8] = dq[ch][y * 8..y * 8 + 8].try_into().unwrap();
                    let dqv = _mm256_loadu_ps(dqf);
                    let dqv = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(dqv), dqv);
                    _mm512_mul_ps(_mm512_cvtepi32_ps(i), dqv)
                };
                if eob_2x2_max != 0 && ea <= eob_2x2_max && eb <= eob_2x2_max {
                    let lr0 = load_row(0, q);
                    let lr1 = load_row(1, q);
                    if ea != 0 {
                        let dst: &mut [i32; 16] = (&mut q[qa..qa + 16]).try_into().unwrap();
                        _mm512_storeu_si512(dst, zero_i);
                    } else if INLINE_DC {
                        q[qa] = 0;
                    }
                    if eb != 0 {
                        let dst: &mut [i32; 16] = (&mut q[qb..qb + 16]).try_into().unwrap();
                        _mm512_storeu_si512(dst, zero_i);
                    } else if INLINE_DC {
                        q[qb] = 0;
                    }
                    let mut v = pass2_v4x::<FMA>(t, lr0, lr1, r2, c1, c2);
                    transpose2_v4x(t, &mut v, plo, phi);
                    let mut v = pass2_v4x::<FMA>(t, v[0], v[1], r2, c1, c2);
                    transpose2_v4x(t, &mut v, plo, phi);
                    v
                } else if ea <= eob_4x4_max && eb <= eob_4x4_max {
                    let lr0 = load_row(0, q);
                    let lr1 = load_row(1, q);
                    let lr2 = load_row(2, q);
                    let lr3 = load_row(3, q);
                    if ea != 0 {
                        for k in 0..2 {
                            let dst: &mut [i32; 16] =
                                (&mut q[qa + k * 16..qa + k * 16 + 16]).try_into().unwrap();
                            _mm512_storeu_si512(dst, zero_i);
                        }
                    } else if INLINE_DC {
                        q[qa] = 0;
                    }
                    if eb != 0 {
                        for k in 0..2 {
                            let dst: &mut [i32; 16] =
                                (&mut q[qb + k * 16..qb + k * 16 + 16]).try_into().unwrap();
                            _mm512_storeu_si512(dst, zero_i);
                        }
                    } else if INLINE_DC {
                        q[qb] = 0;
                    }
                    let mut v = pass4_v4x::<FMA>(t, lr0, lr1, lr2, lr3, zero_f, r2, c1, c2, c3);
                    transpose2_v4x(t, &mut v, plo, phi);
                    let mut v = pass4_v4x::<FMA>(t, v[0], v[1], v[2], v[3], zero_f, r2, c1, c2, c3);
                    transpose2_v4x(t, &mut v, plo, phi);
                    v
                } else {
                    let mut v: [__m512; 8] = core::array::from_fn(|y| load_row(y, q));
                    if ea != 0 {
                        let nclear = if ea <= eob_4x4_max { 2 } else { 4 };
                        for k in 0..nclear {
                            let dst: &mut [i32; 16] =
                                (&mut q[qa + k * 16..qa + k * 16 + 16]).try_into().unwrap();
                            _mm512_storeu_si512(dst, zero_i);
                        }
                    } else if INLINE_DC {
                        q[qa] = 0;
                    }
                    if eb != 0 {
                        let nclear = if eb <= eob_4x4_max { 2 } else { 4 };
                        for k in 0..nclear {
                            let dst: &mut [i32; 16] =
                                (&mut q[qb + k * 16..qb + k * 16 + 16]).try_into().unwrap();
                            _mm512_storeu_si512(dst, zero_i);
                        }
                    } else if INLINE_DC {
                        q[qb] = 0;
                    }
                    pass_v4x::<FMA>(t, &mut v, r2, c1, c2, c3);
                    transpose2_v4x(t, &mut v, plo, phi);
                    pass_v4x::<FMA>(t, &mut v, r2, c1, c2, c3);
                    transpose2_v4x(t, &mut v, plo, phi);
                    v
                }
            }
        }};
    }

    for bx in (0..n_blk).step_by(2) {
        let ba = bx * 3;
        let bb = (bx + 1) * 3;
        let (e0a, e0b) = (eobs[ba], eobs[bb]);
        let (e1a, e1b) = (eobs[ba + 1], eobs[bb + 1]);
        let (e2a, e2b) = (eobs[ba + 2], eobs[bb + 2]);
        let col_byte = (x0 + bx * 8) * 3;

        if (e0a | e0b | e1a | e1b | e2a | e2b) == 0 {
            let p0 = _mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm256_set1_ps(take_dc!(ba) as f32 * dq[0][0])),
                _mm256_set1_ps(take_dc!(bb) as f32 * dq[0][0]),
            );
            let p1 = _mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm256_set1_ps(take_dc!(ba + 1) as f32 * dq[1][0])),
                _mm256_set1_ps(take_dc!(bb + 1) as f32 * dq[1][0]),
            );
            let p2 = _mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm256_set1_ps(take_dc!(ba + 2) as f32 * dq[2][0])),
                _mm256_set1_ps(take_dc!(bb + 2) as f32 * dq[2][0]),
            );
            let codes = super::color_v4x::eval16_vec::<true>(t, sp, [p0, p1, p2], inv);
            let mut rgb = _mm512_castsi128_si512(super::color_v4x::pack16_u8(t, codes[0]));
            rgb = _mm512_inserti32x4::<1>(rgb, super::color_v4x::pack16_u8(t, codes[1]));
            rgb = _mm512_inserti32x4::<2>(rgb, super::color_v4x::pack16_u8(t, codes[2]));
            let o = _mm512_permutexvar_epi8(ilv16, rgb);
            let o_lo = _mm512_castsi512_si256(o);
            let o_hi = _mm512_extracti32x4_epi32::<2>(o);
            for dst_row in &mut out[r0..r0 + rows] {
                let (h0, h1) = dst_row[col_byte..col_byte + 48].split_at_mut(32);
                _mm256_storeu_si256(<&mut [u8; 32]>::try_from(h0).unwrap(), o_lo);
                _mm_storeu_si128(<&mut [u8; 16]>::try_from(h1).unwrap(), o_hi);
            }
            continue;
        }

        // Luma-only AC (flat chroma): keeps live state to 10 ZMMs and lets LLVM
        // hoist the invariant chroma color terms out of the 8-row store loop.
        if (e1a | e1b | e2a | e2b) == 0 {
            let p0 = recon_ch!(0, ba, bb, e0a, e0b);
            let p1 = _mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm256_set1_ps(take_dc!(ba + 1) as f32 * dq[1][0])),
                _mm256_set1_ps(take_dc!(bb + 1) as f32 * dq[1][0]),
            );
            let p2 = _mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm256_set1_ps(take_dc!(ba + 2) as f32 * dq[2][0])),
                _mm256_set1_ps(take_dc!(bb + 2) as f32 * dq[2][0]),
            );
            for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
                let codes = super::color_v4x::eval16_vec::<true>(t, sp, [p0[y], p1, p2], inv);
                let mut rgb = _mm512_castsi128_si512(super::color_v4x::pack16_u8(t, codes[0]));
                rgb = _mm512_inserti32x4::<1>(rgb, super::color_v4x::pack16_u8(t, codes[1]));
                rgb = _mm512_inserti32x4::<2>(rgb, super::color_v4x::pack16_u8(t, codes[2]));
                let o = _mm512_permutexvar_epi8(ilv16, rgb);
                let (h0, h1) = dst_row[col_byte..col_byte + 48].split_at_mut(32);
                _mm256_storeu_si256(
                    <&mut [u8; 32]>::try_from(h0).unwrap(),
                    _mm512_castsi512_si256(o),
                );
                _mm_storeu_si128(
                    <&mut [u8; 16]>::try_from(h1).unwrap(),
                    _mm512_extracti32x4_epi32::<2>(o),
                );
            }
            continue;
        }

        let p0 = recon_ch!(0, ba, bb, e0a, e0b);
        let p1 = recon_ch!(1, ba + 1, bb + 1, e1a, e1b);
        let p2 = recon_ch!(2, ba + 2, bb + 2, e2a, e2b);

        for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
            let codes = super::color_v4x::eval16_vec::<true>(t, sp, [p0[y], p1[y], p2[y]], inv);
            let mut rgb = _mm512_castsi128_si512(super::color_v4x::pack16_u8(t, codes[0]));
            rgb = _mm512_inserti32x4::<1>(rgb, super::color_v4x::pack16_u8(t, codes[1]));
            rgb = _mm512_inserti32x4::<2>(rgb, super::color_v4x::pack16_u8(t, codes[2]));
            let o = _mm512_permutexvar_epi8(ilv16, rgb);
            let (h0, h1) = dst_row[col_byte..col_byte + 48].split_at_mut(32);
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(h0).unwrap(),
                _mm512_castsi512_si256(o),
            );
            _mm_storeu_si128(
                <&mut [u8; 16]>::try_from(h1).unwrap(),
                _mm512_extracti32x4_epi32::<2>(o),
            );
        }
    }
}
