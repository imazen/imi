//! Fused L1-resident XYB dequant + 8x8 AAN IDCT + linear RGB `f32` store
//! across AVX-512 (`X64V4xToken`, 2 blocks / 16 pixels per ZMM), AVX2
//! (`X64V3Token`, 1 block / 8 pixels per YMM), and AArch64 NEON (`NeonToken`).
//!
//! Eliminates both the intermediate `planes: Vec<f32>` buffer and the
//! `lin: Vec<f32>` row-buffer round-trips, staying 0-ULP bit-identical to
//! `simd::recon_block_row` + `xyb_power::linear_px` (identical non-FMA
//! IEEE-754 operations in identical order).

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
use archmage::prelude::*;

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
const AAN_R2: f32 = core::f32::consts::SQRT_2;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
const AAN_C1: f32 = 1.847_759;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
const AAN_C2: f32 = 1.082_392_2;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
const AAN_C3: f32 = 2.613_126;

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
static PERM_LO: [u32; 16] = [0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27];
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
static PERM_HI: [u32; 16] = [4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31];

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite(import_intrinsics)]
#[inline]
fn transpose2_v4x(_t: X64V4xToken, v: &mut [__m512; 8], plo: __m512i, phi: __m512i) {
    let t0 = _mm512_unpacklo_ps(v[0], v[1]);
    let t1 = _mm512_unpackhi_ps(v[0], v[1]);
    let t2 = _mm512_unpacklo_ps(v[2], v[3]);
    let t3 = _mm512_unpackhi_ps(v[2], v[3]);
    let t4 = _mm512_unpacklo_ps(v[4], v[5]);
    let t5 = _mm512_unpackhi_ps(v[4], v[5]);
    let t6 = _mm512_unpacklo_ps(v[6], v[7]);
    let t7 = _mm512_unpackhi_ps(v[6], v[7]);

    let s0 = _mm512_shuffle_ps::<0x44>(t0, t2);
    let s1 = _mm512_shuffle_ps::<0xEE>(t0, t2);
    let s2 = _mm512_shuffle_ps::<0x44>(t1, t3);
    let s3 = _mm512_shuffle_ps::<0xEE>(t1, t3);
    let s4 = _mm512_shuffle_ps::<0x44>(t4, t6);
    let s5 = _mm512_shuffle_ps::<0xEE>(t4, t6);
    let s6 = _mm512_shuffle_ps::<0x44>(t5, t7);
    let s7 = _mm512_shuffle_ps::<0xEE>(t5, t7);

    v[0] = _mm512_permutex2var_ps(s0, plo, s4);
    v[1] = _mm512_permutex2var_ps(s1, plo, s5);
    v[2] = _mm512_permutex2var_ps(s2, plo, s6);
    v[3] = _mm512_permutex2var_ps(s3, plo, s7);
    v[4] = _mm512_permutex2var_ps(s0, phi, s4);
    v[5] = _mm512_permutex2var_ps(s1, phi, s5);
    v[6] = _mm512_permutex2var_ps(s2, phi, s6);
    v[7] = _mm512_permutex2var_ps(s3, phi, s7);
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite(import_intrinsics)]
#[inline]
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

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite(import_intrinsics)]
#[inline]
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

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite(import_intrinsics)]
#[inline]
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

/// Fused AVX-512 XYB dequant + 8x8 AAN IDCT + linear RGB `f32` store
/// (2 blocks / 16 pixels per ZMM, 0-ULP bit-identical).
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn recon_xyb_f32_v4x<const FMA: bool, const INLINE_DC: bool>(
    t: X64V4xToken,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) {
    // 2-step AVX-512 16-pixel SoA (R[16], G[16], B[16]) -> AoS (48 x f32 = 3 ZMMs = 192 bytes)
    static RG0: [u32; 16] = [0, 16, 0, 1, 17, 0, 2, 18, 0, 3, 19, 0, 4, 20, 0, 5];
    static B0: [u32; 16] = [0, 1, 16, 3, 4, 17, 6, 7, 18, 9, 10, 19, 12, 13, 20, 15];
    static RG1: [u32; 16] = [21, 0, 6, 22, 0, 7, 23, 0, 8, 24, 0, 9, 25, 0, 10, 26];
    static B1: [u32; 16] = [0, 21, 2, 3, 22, 5, 6, 23, 8, 9, 24, 11, 12, 25, 14, 15];
    static RG2: [u32; 16] = [0, 11, 27, 0, 12, 28, 0, 13, 29, 0, 14, 30, 0, 15, 31, 0];
    static B2: [u32; 16] = [26, 1, 2, 27, 4, 5, 28, 7, 8, 29, 10, 11, 30, 13, 14, 31];

    let plo = _mm512_loadu_si512(&PERM_LO);
    let phi = _mm512_loadu_si512(&PERM_HI);
    let r2 = _mm512_set1_ps(AAN_R2);
    let c1 = _mm512_set1_ps(AAN_C1);
    let c2 = _mm512_set1_ps(AAN_C2);
    let c3 = _mm512_set1_ps(AAN_C3);
    let zero_f = _mm512_setzero_ps();
    let zero_i = _mm512_setzero_si512();
    let eob_2x2_max: u8 = if eob_4x4_max >= 9 { 2 } else { 0 };

    let idx_rg0 = _mm512_loadu_si512(&RG0);
    let idx_b0 = _mm512_loadu_si512(&B0);
    let idx_rg1 = _mm512_loadu_si512(&RG1);
    let idx_b1 = _mm512_loadu_si512(&B1);
    let idx_rg2 = _mm512_loadu_si512(&RG2);
    let idx_b2 = _mm512_loadu_si512(&B2);

    let k_iy = _mm512_set1_ps(inv[0]);
    let k_ix = _mm512_set1_ps(inv[1]);
    let k_iz = _mm512_set1_ps(inv[2]);
    let k_cb = _mm512_set1_ps(super::color::CBRT_BIAS);
    let k_ob = _mm512_set1_ps(super::color::OPSIN_BIAS);
    let k_lo64 = _mm512_set1_ps(-64.0);
    let k_hi64 = _mm512_set1_ps(64.0);
    let k_rgv = _mm512_set1_ps(0.164_623);
    let k_ru = _mm512_set1_ps(11.031_567);
    let k_gu = _mm512_set1_ps(3.254_147_3);
    let k_bv = _mm512_set1_ps(1.945_928_2);
    let k_bu = _mm512_set1_ps(3.658_851_2);

    macro_rules! eval_xyb16 {
        ($py:expr, $px:expr, $pz:expr) => {{
            let base = _mm512_add_ps(_mm512_mul_ps($py, k_iy), k_cb);
            let xv = _mm512_mul_ps($px, k_ix);
            let lm = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(base, xv), k_lo64), k_hi64);
            let lp = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(base, xv), k_lo64), k_hi64);
            let lz = _mm512_min_ps(
                _mm512_max_ps(_mm512_add_ps(base, _mm512_mul_ps($pz, k_iz)), k_lo64),
                k_hi64,
            );
            let m = _mm512_mul_ps(_mm512_mul_ps(lm, lm), lm);
            let u = _mm512_sub_ps(_mm512_mul_ps(_mm512_mul_ps(lp, lp), lp), m);
            let v = _mm512_sub_ps(_mm512_mul_ps(_mm512_mul_ps(lz, lz), lz), m);
            let qv = _mm512_sub_ps(m, k_ob);
            let rg = _mm512_sub_ps(qv, _mm512_mul_ps(k_rgv, v));
            let r = _mm512_add_ps(rg, _mm512_mul_ps(k_ru, u));
            let g = _mm512_sub_ps(rg, _mm512_mul_ps(k_gu, u));
            let b = _mm512_sub_ps(
                _mm512_add_ps(qv, _mm512_mul_ps(k_bv, v)),
                _mm512_mul_ps(k_bu, u),
            );
            (r, g, b)
        }};
    }

    macro_rules! store_rgb16_f32 {
        ($dst_row:expr, $col_byte:expr, $r:expr, $g:expr, $b:expr) => {{
            let o0 = _mm512_permutex2var_ps(_mm512_permutex2var_ps($r, idx_rg0, $g), idx_b0, $b);
            let o1 = _mm512_permutex2var_ps(_mm512_permutex2var_ps($r, idx_rg1, $g), idx_b1, $b);
            let o2 = _mm512_permutex2var_ps(_mm512_permutex2var_ps($r, idx_rg2, $g), idx_b2, $b);
            let dst = &mut $dst_row[$col_byte..$col_byte + 192];
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut dst[0..64]).unwrap(),
                _mm512_castps_si512(o0),
            );
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut dst[64..128]).unwrap(),
                _mm512_castps_si512(o1),
            );
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut dst[128..192]).unwrap(),
                _mm512_castps_si512(o2),
            );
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
                let va = _mm256_set1_ps(take_dc!(bca) as f32 * dq[ch][0]);
                let vb = _mm256_set1_ps(take_dc!(bcb) as f32 * dq[ch][0]);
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
        let col_byte = (x0 + bx * 8) * 12;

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
            let (r, g, b) = eval_xyb16!(p0, p1, p2);
            let o0 = _mm512_castps_si512(_mm512_permutex2var_ps(
                _mm512_permutex2var_ps(r, idx_rg0, g),
                idx_b0,
                b,
            ));
            let o1 = _mm512_castps_si512(_mm512_permutex2var_ps(
                _mm512_permutex2var_ps(r, idx_rg1, g),
                idx_b1,
                b,
            ));
            let o2 = _mm512_castps_si512(_mm512_permutex2var_ps(
                _mm512_permutex2var_ps(r, idx_rg2, g),
                idx_b2,
                b,
            ));
            for dst_row in &mut out[r0..r0 + rows] {
                let dst = &mut dst_row[col_byte..col_byte + 192];
                _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut dst[0..64]).unwrap(), o0);
                _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut dst[64..128]).unwrap(), o1);
                _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut dst[128..192]).unwrap(), o2);
            }
            continue;
        }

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
                let (r, g, b) = eval_xyb16!(p0[y], p1, p2);
                store_rgb16_f32!(dst_row, col_byte, r, g, b);
            }
            continue;
        }

        let p0 = recon_ch!(0, ba, bb, e0a, e0b);
        let p1 = recon_ch!(1, ba + 1, bb + 1, e1a, e1b);
        let p2 = recon_ch!(2, ba + 2, bb + 2, e2a, e2b);
        for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
            let (r, g, b) = eval_xyb16!(p0[y], p1[y], p2[y]);
            store_rgb16_f32!(dst_row, col_byte, r, g, b);
        }
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[allow(dead_code, clippy::too_many_arguments)]
#[magetypes(define(f32x8, i32x8), v3, neon)]
fn recon_xyb_f32_impl<const FMA: bool, const INLINE_DC: bool>(
    token: Token,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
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

    let k_iy = f32x8::splat_t(token, inv[0]);
    let k_ix = f32x8::splat_t(token, inv[1]);
    let k_iz = f32x8::splat_t(token, inv[2]);
    let k_cb = f32x8::splat_t(token, super::color::CBRT_BIAS);
    let k_ob = f32x8::splat_t(token, super::color::OPSIN_BIAS);
    let k_lo64 = f32x8::splat_t(token, -64.0);
    let k_hi64 = f32x8::splat_t(token, 64.0);
    let k_rgv = f32x8::splat_t(token, 0.164_623);
    let k_ru = f32x8::splat_t(token, 11.031_567);
    let k_gu = f32x8::splat_t(token, 3.254_147_3);
    let k_bv = f32x8::splat_t(token, 1.945_928_2);
    let k_bu = f32x8::splat_t(token, 3.658_851_2);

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

    let pass_4 = |v0: f32x8, v1: f32x8, v2: f32x8, v3: f32x8| -> [f32x8; 8] {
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

    let pass_2 = |v0: f32x8, v1: f32x8| -> [f32x8; 8] {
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

    let eval_xyb = |py: f32x8, px: f32x8, pz: f32x8| -> [f32x8; 3] {
        let base = py * k_iy + k_cb;
        let xv = px * k_ix;
        let lm = (base - xv).clamp(k_lo64, k_hi64);
        let lp = (base + xv).clamp(k_lo64, k_hi64);
        let lz = (base + pz * k_iz).clamp(k_lo64, k_hi64);
        let m = (lm * lm) * lm;
        let u = (lp * lp) * lp - m;
        let v = (lz * lz) * lz - m;
        let qv = m - k_ob;
        let rg = qv - k_rgv * v;
        [rg + k_ru * u, rg - k_gu * u, (qv + k_bv * v) - k_bu * u]
    };

    #[inline(always)]
    fn store8_rgb_f32(r: [f32; 8], g: [f32; 8], b: [f32; 8], dst: &mut [u8]) {
        for i in 0..8 {
            let o = i * 12;
            dst[o..o + 4].copy_from_slice(&r[i].to_ne_bytes());
            dst[o + 4..o + 8].copy_from_slice(&g[i].to_ne_bytes());
            dst[o + 8..o + 12].copy_from_slice(&b[i].to_ne_bytes());
        }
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

    macro_rules! recon_ch {
        ($ch:expr, $bc:expr, $eob:expr) => {{
            let ch: usize = $ch;
            let bc: usize = $bc;
            let qa: usize = bc * 64;
            let eob: u8 = $eob;
            if eob == 0 {
                [f32x8::splat_t(token, take_dc!(bc) as f32 * dq[ch][0]); 8]
            } else {
                let dc_val = if INLINE_DC { q[qa] } else { dc[bc] };
                let load_row = |y: usize, q_ref: &[i32]| -> f32x8 {
                    let mut row: [i32; 8] = q_ref[qa + y * 8..qa + y * 8 + 8].try_into().unwrap();
                    if y == 0 {
                        row[0] = dc_val;
                    }
                    let vf = i32x8::from_array_t(token, row).to_f32();
                    let dqv =
                        f32x8::from_array_t(token, dq[ch][y * 8..y * 8 + 8].try_into().unwrap());
                    vf * dqv
                };
                if eob_2x2_max != 0 && eob <= eob_2x2_max {
                    let lr0 = load_row(0, q);
                    let lr1 = load_row(1, q);
                    q[qa..qa + 16].fill(0);
                    let mut v = pass_2(lr0, lr1);
                    f32x8::transpose_8x8(&mut v);
                    let mut v = pass_2(v[0], v[1]);
                    f32x8::transpose_8x8(&mut v);
                    v
                } else if eob <= eob_4x4_max {
                    let lr0 = load_row(0, q);
                    let lr1 = load_row(1, q);
                    let lr2 = load_row(2, q);
                    let lr3 = load_row(3, q);
                    q[qa..qa + 32].fill(0);
                    let mut v = pass_4(lr0, lr1, lr2, lr3);
                    f32x8::transpose_8x8(&mut v);
                    let mut v = pass_4(v[0], v[1], v[2], v[3]);
                    f32x8::transpose_8x8(&mut v);
                    v
                } else {
                    let mut v: [f32x8; 8] = core::array::from_fn(|y| load_row(y, q));
                    q[qa..qa + 64].fill(0);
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
        let col_byte = (x0 + bx * 8) * 12;

        if (e0 | e1 | e2) == 0 {
            let p0 = f32x8::splat_t(token, take_dc!(ba) as f32 * dq[0][0]);
            let p1 = f32x8::splat_t(token, take_dc!(ba + 1) as f32 * dq[1][0]);
            let p2 = f32x8::splat_t(token, take_dc!(ba + 2) as f32 * dq[2][0]);
            let [r, g, b] = eval_xyb(p0, p1, p2);
            let mut row_bytes = [0u8; 96];
            store8_rgb_f32(r.to_array(), g.to_array(), b.to_array(), &mut row_bytes);
            for dst_row in &mut out[r0..r0 + rows] {
                dst_row[col_byte..col_byte + 96].copy_from_slice(&row_bytes);
            }
            continue;
        }

        if (e1 | e2) == 0 {
            let p0 = recon_ch!(0, ba, e0);
            let p1 = f32x8::splat_t(token, take_dc!(ba + 1) as f32 * dq[1][0]);
            let p2 = f32x8::splat_t(token, take_dc!(ba + 2) as f32 * dq[2][0]);
            for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
                let [r, g, b] = eval_xyb(p0[y], p1, p2);
                store8_rgb_f32(
                    r.to_array(),
                    g.to_array(),
                    b.to_array(),
                    &mut dst_row[col_byte..col_byte + 96],
                );
            }
            continue;
        }

        let p0 = recon_ch!(0, ba, e0);
        let p1 = recon_ch!(1, ba + 1, e1);
        let p2 = recon_ch!(2, ba + 2, e2);
        for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
            let [r, g, b] = eval_xyb(p0[y], p1[y], p2[y]);
            store8_rgb_f32(
                r.to_array(),
                g.to_array(),
                b.to_array(),
                &mut dst_row[col_byte..col_byte + 96],
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_xyb_f32_v3<const FMA: bool, const INLINE_DC: bool>(
    token: X64V3Token,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) {
    recon_xyb_f32_impl_v3::<FMA, INLINE_DC>(
        token,
        q,
        dc,
        eobs,
        n_blk,
        dq,
        inv,
        out,
        r0,
        x0,
        rows,
        eob_4x4_max,
    );
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_xyb_f32_neon<const FMA: bool, const INLINE_DC: bool>(
    token: NeonToken,
    q: &mut [i32],
    dc: &[i32],
    eobs: &[u8],
    n_blk: usize,
    dq: &[[f32; 64]; 3],
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    eob_4x4_max: u8,
) {
    recon_xyb_f32_impl_neon::<FMA, INLINE_DC>(
        token,
        q,
        dc,
        eobs,
        n_blk,
        dq,
        inv,
        out,
        r0,
        x0,
        rows,
        eob_4x4_max,
    );
}
