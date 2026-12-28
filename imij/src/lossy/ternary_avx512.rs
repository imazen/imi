//! AVX-512 VBMI (`X64V4xToken`) zero-scatter unpack of
//! [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf) bit
//! streams (`vpermt2b` ternary LUT lookup + `vpexpandd` width expansion) plus
//! `vpcompressb` `build_wid_tids` for `decode_side`:
//!
//! - Sparse blocks (`1 <= n <= 3`): hoisted 64-bit mag + 128-bit sign window
//!   with branchless `ONE_ONLY_VALS` lookup.
//! - Pure-ternary blocks (`gt1_any == 0`, `4 <= n <= 16`): single `vpermt2b`
//!   LUT lookup, zero `w2`/`mag` work, direct `{0, ±1}` sign + raster store.
//! - Half blocks (`4 <= n <= 8`): 3 `vpermt2b` LUT lookups, 256-bit `vpexpandd`,
//!   8-group prefix sum, single `vpermb`/`vpermi2b`, single-`vpermi2d` raster
//!   permute, 3 ZMM + 1 YMM stores (row 7 untouched zero).
//! - Dense blocks (`9 <= n <= 16`): full 16-group zmm unpack with `vpermt2b`,
//!   512-bit `vpexpandd`, 64B/128B gather, and bit-select shifts (zero `vpmullq`).
//!
//! Bit-identical to scalar [`super::ternary::unpack_bc`].

use super::coef::{NCH, PK_GROUPS, ZIGZAG};
use super::ternary::{LUT_CNT, LUT_MASK, LUT_SH, sanitize_tri, unpack_bc, unpack_bc_fast};
use archmage::prelude::*;

struct Perm {
    idx: [[u32; 16]; 4],
    hi: [u16; 4],
    ac: [u16; 4],
}

const PERM: Perm = {
    let mut idx = [[0u32; 16]; 4];
    let mut hi = [0u16; 4];
    let mut ac = [0u16; 4];
    let mut z = 1;
    while z < 64 {
        let r = ZIGZAG[z] as usize;
        let (gi, j) = ((z - 1) / 4, (z - 1) % 4);
        let (k, m) = (r / 16, r % 16);
        idx[k][m] = (gi + 16 * (j & 1)) as u32;
        if j >= 2 {
            hi[k] |= 1 << m;
        }
        ac[k] |= 1 << m;
        z += 1;
    }
    Perm { idx, hi, ac }
};

struct HalfPerm {
    idx: [[u32; 16]; 4],
    ac: [u16; 4],
}

const HALF_PERM: HalfPerm = {
    let mut idx = [[0u32; 16]; 4];
    let mut ac = [0u16; 4];
    let mut z = 1;
    while z <= 32 {
        let r = ZIGZAG[z] as usize;
        let (gi, j) = ((z - 1) / 4, (z - 1) % 4);
        let (k, m) = (r / 16, r % 16);
        idx[k][m] = (j * 8 + gi) as u32;
        ac[k] |= 1 << m;
        z += 1;
    }
    HalfPerm { idx, ac }
};

const _: () = assert!(HALF_PERM.ac[3] & 0xFF00 == 0);

const SPREAD_SHUF: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8,
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8,
];

#[rite(import_intrinsics)]
#[inline(always)]
fn sh_for_v4(
    _t: X64V4xToken,
    bits: __m512i,
    one64: __m512i,
    two64: __m512i,
    w0: __m512i,
    w0_2: __m512i,
) -> __m512i {
    let b0 = _mm512_test_epi64_mask(bits, one64);
    let b1 = _mm512_test_epi64_mask(bits, two64);
    _mm512_add_epi64(
        _mm512_maskz_mov_epi64(b0, w0),
        _mm512_maskz_mov_epi64(b1, w0_2),
    )
}

#[rite(import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn unpack_j_v4(
    _t: X64V4xToken,
    sl: __m512i,
    sh: __m512i,
    wl: __m512i,
    wh: __m512i,
    w0: __m512i,
    w0_2: __m512i,
    w1: __m512i,
    w1_2: __m512i,
    m0: __m512i,
    m1: __m512i,
    one64: __m512i,
    two64: __m512i,
    one32: __m512i,
    two32: __m512i,
    gm: __mmask16,
    omask: __mmask16,
) -> __m512i {
    let sl_bits = _mm512_add_epi64(
        _mm512_maskz_mov_epi64(_mm512_test_epi64_mask(sl, one64), w0),
        _mm512_maskz_mov_epi64(_mm512_test_epi64_mask(sl, two64), w0_2),
    );
    let sh_bits = _mm512_add_epi64(
        _mm512_maskz_mov_epi64(_mm512_test_epi64_mask(sh, one64), w1),
        _mm512_maskz_mov_epi64(_mm512_test_epi64_mask(sh, two64), w1_2),
    );
    let lo = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, sl_bits), m0));
    let hi = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wh, sh_bits), m1));
    let raw = _mm512_add_epi32(
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi),
        two32,
    );
    _mm512_mask_mov_epi32(_mm512_maskz_mov_epi32(gm, raw), omask, one32)
}

/// Vectorized AVX-512 VBMI2 builder for `decode_side` step 4: sanitizes
/// group-15 lane 3 in place and compacts `wid_rows[c][gi]` for every group
/// with `gt1 != 0` via `vpcompressb`. Requires `tids_out.len() >= total + 16`.
#[arcane(import_intrinsics)]
pub(crate) fn build_wid_tids(
    _t: X64V4xToken,
    counts: &[u8],
    nblocks: usize,
    tris: &mut [u8],
    wid_rows: &[[u8; PK_GROUPS]; NCH],
    tids_out: &mut [u8],
) -> usize {
    let lm0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_MASK[..64]).unwrap());
    let lm1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_MASK[64..]).unwrap());
    let wrows = [
        _mm_loadu_si128(&wid_rows[0]),
        _mm_loadu_si128(&wid_rows[1]),
        _mm_loadu_si128(&wid_rows[2]),
    ];
    let c80 = _mm_set1_epi8(80);
    let gt1_pat = _mm_set1_epi8(-16i8); // 0xF0
    let mut ti = 0usize;
    let mut wi = 0usize;
    let mut c = 0usize;
    let nbc = nblocks * NCH;
    for &cnt in &counts[..nbc] {
        let n = (cnt as usize).min(PK_GROUPS);
        if n != 0 {
            if n == PK_GROUPS {
                let idx = ti + PK_GROUPS - 1;
                let v = tris[idx];
                if v >= 27 {
                    tris[idx] = sanitize_tri(v, PK_GROUPS - 1) as u8;
                }
            }
            let valid_b = ((1u32 << n) - 1) as u64;
            let tv_raw: &[u8; PK_GROUPS] = (&tris[ti..ti + PK_GROUPS]).try_into().unwrap();
            let tv128 = _mm_min_epu8(_mm_loadu_si128(tv_raw), c80);
            let mask_b =
                _mm512_maskz_permutex2var_epi8(valid_b, lm0, _mm512_castsi128_si512(tv128), lm1);
            let gt1_any = _mm_test_epi8_mask(_mm512_castsi512_si128(mask_b), gt1_pat);
            if gt1_any != 0 {
                let packed = _mm_maskz_compress_epi8(gt1_any, wrows[c]);
                let dst: &mut [u8; PK_GROUPS] =
                    (&mut tids_out[wi..wi + PK_GROUPS]).try_into().unwrap();
                _mm_storeu_si128(dst, packed);
                wi += gt1_any.count_ones() as usize;
            }
            ti += n;
        }
        c += 1;
        if c == NCH {
            c = 0;
        }
    }
    wi
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat packed `tris`
/// and `w2` (both padded with at least `PK_GROUPS` trailing zeros) into zeroed
/// `q[..nbc * 64]`. Returns `(om, os, ti_used, wi_used)`.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    t: X64V4xToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    tris: &[u8],
    w2: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize, usize) {
    let (mut om, mut os) = (om, os);
    let mut ti = 0usize;
    let mut wi = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;

    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();
    let one64 = _mm512_set1_epi64(1);
    let two64 = _mm512_set1_epi64(2);
    let three64 = _mm512_set1_epi64(3);
    let one32 = _mm512_set1_epi32(1);
    let two32 = _mm512_set1_epi32(2);
    let c80 = _mm_set1_epi8(80);
    let pidx = PERM.idx.map(|a| _mm512_loadu_si512(&a));
    let hidx = HALF_PERM.idx.map(|a| _mm512_loadu_si512(&a));
    let ramp = _mm512_set1_epi64(0x0706_0504_0302_0100);
    let spread_shuf = _mm512_loadu_si512(&SPREAD_SHUF);

    let lm0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_MASK[..64]).unwrap());
    let lm1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_MASK[64..]).unwrap());
    let ls0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_SH[..64]).unwrap());
    let ls1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_SH[64..]).unwrap());
    let lc0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_CNT[..64]).unwrap());
    let lc1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_CNT[64..]).unwrap());

    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        if om >= mag_safe || os >= sgn_safe {
            let wi_used;
            (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            ti += n;
            wi += wi_used;
            continue;
        }
        if n <= 3 {
            let wi_used;
            (om, os, wi_used) =
                unpack_bc_fast::<false>(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            ti += n;
            wi += wi_used;
            continue;
        }

        let mut tb_local: [u8; PK_GROUPS] = tris[ti..ti + PK_GROUPS].try_into().unwrap();
        if n == PK_GROUPS && tb_local[PK_GROUPS - 1] >= 27 {
            tb_local[PK_GROUPS - 1] = sanitize_tri(tb_local[PK_GROUPS - 1], PK_GROUPS - 1) as u8;
        }
        let valid_b = ((1u32 << n) - 1) as u64;
        let tv128 = _mm_min_epu8(_mm_loadu_si128(&tb_local), c80);
        let tv512 = _mm512_castsi128_si512(tv128);
        let mask_b = _mm512_maskz_permutex2var_epi8(valid_b, lm0, tv512, lm1);
        let m128 = _mm512_castsi512_si128(mask_b);

        let gt1_any = _mm_test_epi8_mask(m128, _mm_set1_epi8(-16i8)); // 0xF0
        let one_m0 = _mm_test_epi8_mask(m128, _mm_set1_epi8(1));
        let one_m1 = _mm_test_epi8_mask(m128, _mm_set1_epi8(2));
        let one_m2 = _mm_test_epi8_mask(m128, _mm_set1_epi8(4));
        let one_m3 = _mm_test_epi8_mask(m128, _mm_set1_epi8(8));

        // Pure-ternary fast path: no |coef| >= 2 in this block (skip sh/cnt/w2/mag).
        if gt1_any == 0 {
            ti += n;
            if n <= 8 {
                let o01 = ((one_m0 as u16 & 0xFF) | ((one_m1 as u16 & 0xFF) << 8)) as __mmask16;
                let o23 = ((one_m2 as u16 & 0xFF) | ((one_m3 as u16 & 0xFF) << 8)) as __mmask16;
                let f01 = _mm512_maskz_mov_epi32(o01, one32);
                let f23 = _mm512_maskz_mov_epi32(o23, one32);
                let rep8 = 0x1111_1111u64;
                let zz = (_pdep_u64((o01 as u64) & 0xFF, rep8)
                    | _pdep_u64((o01 as u64) >> 8, rep8 << 1)
                    | _pdep_u64((o23 as u64) & 0xFF, rep8 << 2)
                    | _pdep_u64((o23 as u64) >> 8, rep8 << 3))
                    << 1;
                let nz = zz.count_ones() as u64;
                let sb = (os >> 3) as usize;
                let raw_s =
                    (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
                let sbits = raw_s & ((1u64 << nz) - 1);
                os += nz;
                let neg = _pdep_u64(sbits, zz) >> 1;
                let m01 = (_pext_u64(neg, rep8) | (_pext_u64(neg, rep8 << 1) << 8)) as __mmask16;
                let m23 =
                    (_pext_u64(neg, rep8 << 2) | (_pext_u64(neg, rep8 << 3) << 8)) as __mmask16;
                let f01 = _mm512_mask_sub_epi32(f01, m01, zero, f01);
                let f23 = _mm512_mask_sub_epi32(f23, m23, zero, f23);
                for k in 0..3 {
                    let r = _mm512_maskz_permutex2var_epi32(HALF_PERM.ac[k], f01, hidx[k], f23);
                    let o: &mut [i32; 16] = (&mut qb[k * 16..k * 16 + 16]).try_into().unwrap();
                    _mm512_storeu_si512(o, r);
                }
                let r3 = _mm512_maskz_permutex2var_epi32(HALF_PERM.ac[3], f01, hidx[3], f23);
                let o3: &mut [i32; 8] = (&mut qb[48..56]).try_into().unwrap();
                _mm256_storeu_si256(o3, _mm512_castsi512_si256(r3));
            } else {
                let o3m = (one_m3 & 0x7FFF) as __mmask16;
                let f0 = _mm512_maskz_mov_epi32(one_m0, one32);
                let f1 = _mm512_maskz_mov_epi32(one_m1, one32);
                let f2 = _mm512_maskz_mov_epi32(one_m2, one32);
                let f3 = _mm512_maskz_mov_epi32(o3m, one32);
                let rep = 0x1111_1111_1111_1111u64;
                let zz = (_pdep_u64(one_m0 as u64, rep)
                    | _pdep_u64(one_m1 as u64, rep << 1)
                    | _pdep_u64(one_m2 as u64, rep << 2)
                    | _pdep_u64(o3m as u64, rep << 3))
                    << 1;
                let nz = zz.count_ones() as u64;
                let sb = (os >> 3) as usize;
                let raw_s =
                    (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
                let sbits = raw_s & ((1u64 << nz) - 1);
                os += nz;
                let neg = _pdep_u64(sbits, zz) >> 1;
                let f = [
                    _mm512_mask_sub_epi32(f0, _pext_u64(neg, rep) as __mmask16, zero, f0),
                    _mm512_mask_sub_epi32(f1, _pext_u64(neg, rep << 1) as __mmask16, zero, f1),
                    _mm512_mask_sub_epi32(f2, _pext_u64(neg, rep << 2) as __mmask16, zero, f2),
                    _mm512_mask_sub_epi32(f3, _pext_u64(neg, rep << 3) as __mmask16, zero, f3),
                ];
                for k in 0..4 {
                    let a = _mm512_permutex2var_epi32(f[0], pidx[k], f[1]);
                    let b = _mm512_permutex2var_epi32(f[2], pidx[k], f[3]);
                    let r =
                        _mm512_maskz_mov_epi32(PERM.ac[k], _mm512_mask_mov_epi32(a, PERM.hi[k], b));
                    let o: &mut [i32; 16] = (&mut qb[k * 16..k * 16 + 16]).try_into().unwrap();
                    _mm512_storeu_si512(o, r);
                }
            }
            continue;
        }

        let sh_b = _mm512_maskz_permutex2var_epi8(valid_b, ls0, tv512, ls1);
        let cnt_b = _mm512_maskz_permutex2var_epi8(valid_b, lc0, tv512, lc1);
        let s128 = _mm512_castsi512_si128(sh_b);
        let c128 = _mm512_castsi512_si128(cnt_b);

        let wb_slice: &[u8; PK_GROUPS] = w2[wi..wi + PK_GROUPS].try_into().unwrap();
        let wi_step = gt1_any.count_ones() as usize;

        let gt1_m0 = _mm_test_epi8_mask(m128, _mm_set1_epi8(16));
        let gt1_m1 = _mm_test_epi8_mask(m128, _mm_set1_epi8(32));
        let gt1_m2 = _mm_test_epi8_mask(m128, _mm_set1_epi8(64));
        let gt1_m3 = _mm_test_epi8_mask(m128, _mm_set1_epi8(-128i8));

        if n <= 8 {
            let wv_packed = _mm256_cvtepu8_epi32(_mm_loadu_si128(wb_slice));
            let wv = _mm256_maskz_expand_epi32(gt1_any as u8, wv_packed);
            let cntv = _mm256_cvtepu8_epi32(c128);
            let field = _mm256_mullo_epi32(wv, cntv);
            let mut inc = field;
            inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<7>(inc, z256));
            inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<6>(inc, z256));
            inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<4>(inc, z256));
            let total = _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(inc)) as u32 as u64;
            let span = (om & 7) + total;
            if _mm256_cmpgt_epu32_mask(field, _mm256_set1_epi32(57)) != 0 || span > 960 {
                let wi_used;
                (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
                ti += n;
                wi += wi_used;
                continue;
            }
            ti += n;
            wi += wi_step;

            let base = (om >> 3) as usize;
            let rel = _mm256_add_epi32(
                _mm256_sub_epi32(inc, field),
                _mm256_set1_epi32((om & 7) as i32),
            );
            let boff = _mm256_srli_epi32::<3>(rel);
            let bsh = _mm256_and_si256(rel, _mm256_set1_epi32(7));
            let idx_lo = _mm512_add_epi8(
                _mm512_shuffle_epi8(_mm512_cvtepu32_epi64(boff), spread_shuf),
                ramp,
            );
            let sh_lo = _mm512_cvtepu32_epi64(bsh);
            let v0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&mag[base..base + 64]).unwrap());
            let wl = if span <= 448 {
                _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_lo, v0), sh_lo)
            } else {
                let v1 =
                    _mm512_loadu_si512(<&[u8; 64]>::try_from(&mag[base + 64..base + 128]).unwrap());
                _mm512_srlv_epi64(_mm512_permutex2var_epi8(v0, idx_lo, v1), sh_lo)
            };
            om += total;

            let w0 = _mm512_cvtepu32_epi64(wv);
            let m0 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w0), one64);
            let sh_u64 = _mm512_cvtepu8_epi64(s128);
            let w0_2 = _mm512_add_epi64(w0, w0);

            let s0 = sh_for_v4(t, _mm512_and_si512(sh_u64, three64), one64, two64, w0, w0_2);
            let s1 = sh_for_v4(
                t,
                _mm512_and_si512(_mm512_srli_epi64::<2>(sh_u64), three64),
                one64,
                two64,
                w0,
                w0_2,
            );
            let s2 = sh_for_v4(
                t,
                _mm512_and_si512(_mm512_srli_epi64::<4>(sh_u64), three64),
                one64,
                two64,
                w0,
                w0_2,
            );
            let s3 = sh_for_v4(t, _mm512_srli_epi64::<6>(sh_u64), one64, two64, w0, w0_2);

            let f0 = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, s0), m0));
            let f1 = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, s1), m0));
            let f2 = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, s2), m0));
            let f3 = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, s3), m0));

            let raw01 = _mm512_add_epi32(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(f0), f1),
                two32,
            );
            let raw23 = _mm512_add_epi32(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(f2), f3),
                two32,
            );
            let g01 = ((gt1_m0 as u16 & 0xFF) | ((gt1_m1 as u16 & 0xFF) << 8)) as __mmask16;
            let g23 = ((gt1_m2 as u16 & 0xFF) | ((gt1_m3 as u16 & 0xFF) << 8)) as __mmask16;
            let o01 = ((one_m0 as u16 & 0xFF) | ((one_m1 as u16 & 0xFF) << 8)) as __mmask16;
            let o23 = ((one_m2 as u16 & 0xFF) | ((one_m3 as u16 & 0xFF) << 8)) as __mmask16;
            let f01 = _mm512_mask_mov_epi32(_mm512_maskz_mov_epi32(g01, raw01), o01, one32);
            let f23 = _mm512_mask_mov_epi32(_mm512_maskz_mov_epi32(g23, raw23), o23, one32);

            let nzm01 = (g01 | o01) as u64;
            let nzm23 = (g23 | o23) as u64;
            let rep8 = 0x1111_1111u64;
            let zz = (_pdep_u64(nzm01 & 0xFF, rep8)
                | _pdep_u64(nzm01 >> 8, rep8 << 1)
                | _pdep_u64(nzm23 & 0xFF, rep8 << 2)
                | _pdep_u64(nzm23 >> 8, rep8 << 3))
                << 1;
            let nz = zz.count_ones() as u64;
            let sb = (os >> 3) as usize;
            let raw_s =
                (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
            let sbits = raw_s & ((1u64 << nz) - 1);
            os += nz;
            let neg = _pdep_u64(sbits, zz) >> 1;
            let m01 = (_pext_u64(neg, rep8) | (_pext_u64(neg, rep8 << 1) << 8)) as __mmask16;
            let m23 = (_pext_u64(neg, rep8 << 2) | (_pext_u64(neg, rep8 << 3) << 8)) as __mmask16;
            let f01 = _mm512_mask_sub_epi32(f01, m01, zero, f01);
            let f23 = _mm512_mask_sub_epi32(f23, m23, zero, f23);
            for k in 0..3 {
                let r = _mm512_maskz_permutex2var_epi32(HALF_PERM.ac[k], f01, hidx[k], f23);
                let o: &mut [i32; 16] = (&mut qb[k * 16..k * 16 + 16]).try_into().unwrap();
                _mm512_storeu_si512(o, r);
            }
            let r3 = _mm512_maskz_permutex2var_epi32(HALF_PERM.ac[3], f01, hidx[3], f23);
            let o3: &mut [i32; 8] = (&mut qb[48..56]).try_into().unwrap();
            _mm256_storeu_si256(o3, _mm512_castsi512_si256(r3));
            continue;
        }

        // Full-block path (9 <= n <= 16).
        let wv_packed = _mm512_cvtepu8_epi32(_mm_loadu_si128(wb_slice));
        let wv = _mm512_maskz_expand_epi32(gt1_any, wv_packed);
        let cntv = _mm512_cvtepu8_epi32(c128);
        let field = _mm512_mullo_epi32(wv, cntv);
        let mut inc = field;
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<15>(inc, zero));
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<14>(inc, zero));
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<12>(inc, zero));
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<8>(inc, zero));
        let total = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(inc)) as u32 as u64;
        let span = (om & 7) + total;
        if _mm512_cmpgt_epu32_mask(field, _mm512_set1_epi32(57)) != 0 || span > 960 {
            let wi_used;
            (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            ti += n;
            wi += wi_used;
            continue;
        }
        ti += n;
        wi += wi_step;

        let base = (om >> 3) as usize;
        let rel = _mm512_add_epi32(
            _mm512_sub_epi32(inc, field),
            _mm512_set1_epi32((om & 7) as i32),
        );
        let boff = _mm512_srli_epi32::<3>(rel);
        let bsh = _mm512_and_si512(rel, _mm512_set1_epi32(7));
        let idx_lo = _mm512_add_epi8(
            _mm512_shuffle_epi8(
                _mm512_cvtepu32_epi64(_mm512_castsi512_si256(boff)),
                spread_shuf,
            ),
            ramp,
        );
        let idx_hi = _mm512_add_epi8(
            _mm512_shuffle_epi8(
                _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(boff)),
                spread_shuf,
            ),
            ramp,
        );
        let sh_lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(bsh));
        let sh_hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(bsh));
        let v0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&mag[base..base + 64]).unwrap());
        let (wl, wh) = if span <= 448 {
            (
                _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_lo, v0), sh_lo),
                _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_hi, v0), sh_hi),
            )
        } else {
            let v1 =
                _mm512_loadu_si512(<&[u8; 64]>::try_from(&mag[base + 64..base + 128]).unwrap());
            (
                _mm512_srlv_epi64(_mm512_permutex2var_epi8(v0, idx_lo, v1), sh_lo),
                _mm512_srlv_epi64(_mm512_permutex2var_epi8(v0, idx_hi, v1), sh_hi),
            )
        };
        om += total;

        let w0 = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(wv));
        let w1 = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(wv));
        let w0_2 = _mm512_add_epi64(w0, w0);
        let w1_2 = _mm512_add_epi64(w1, w1);
        let m0 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w0), one64);
        let m1 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w1), one64);
        let sh_lo64 = _mm512_cvtepu8_epi64(s128);
        let sh_hi64 = _mm512_cvtepu8_epi64(_mm_srli_si128::<8>(s128));

        let f0 = unpack_j_v4(
            t,
            _mm512_and_si512(sh_lo64, three64),
            _mm512_and_si512(sh_hi64, three64),
            wl,
            wh,
            w0,
            w0_2,
            w1,
            w1_2,
            m0,
            m1,
            one64,
            two64,
            one32,
            two32,
            gt1_m0,
            one_m0,
        );
        let f1 = unpack_j_v4(
            t,
            _mm512_and_si512(_mm512_srli_epi64::<2>(sh_lo64), three64),
            _mm512_and_si512(_mm512_srli_epi64::<2>(sh_hi64), three64),
            wl,
            wh,
            w0,
            w0_2,
            w1,
            w1_2,
            m0,
            m1,
            one64,
            two64,
            one32,
            two32,
            gt1_m1,
            one_m1,
        );
        let f2 = unpack_j_v4(
            t,
            _mm512_and_si512(_mm512_srli_epi64::<4>(sh_lo64), three64),
            _mm512_and_si512(_mm512_srli_epi64::<4>(sh_hi64), three64),
            wl,
            wh,
            w0,
            w0_2,
            w1,
            w1_2,
            m0,
            m1,
            one64,
            two64,
            one32,
            two32,
            gt1_m2,
            one_m2,
        );
        let f3 = _mm512_maskz_mov_epi32(
            0x7FFF,
            unpack_j_v4(
                t,
                _mm512_srli_epi64::<6>(sh_lo64),
                _mm512_srli_epi64::<6>(sh_hi64),
                wl,
                wh,
                w0,
                w0_2,
                w1,
                w1_2,
                m0,
                m1,
                one64,
                two64,
                one32,
                two32,
                gt1_m3,
                one_m3,
            ),
        );

        let rep = 0x1111_1111_1111_1111u64;
        let nz0 = (gt1_m0 | one_m0) as u64;
        let nz1 = (gt1_m1 | one_m1) as u64;
        let nz2 = (gt1_m2 | one_m2) as u64;
        let nz3 = ((gt1_m3 | one_m3) & 0x7FFF) as u64;
        let zz = (_pdep_u64(nz0, rep)
            | _pdep_u64(nz1, rep << 1)
            | _pdep_u64(nz2, rep << 2)
            | _pdep_u64(nz3, rep << 3))
            << 1;
        let nz = zz.count_ones() as u64;
        let sb = (os >> 3) as usize;
        let raw_s = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
        let sbits = raw_s & ((1u64 << nz) - 1);
        os += nz;
        let neg = _pdep_u64(sbits, zz) >> 1;
        let f = [
            _mm512_mask_sub_epi32(f0, _pext_u64(neg, rep) as __mmask16, zero, f0),
            _mm512_mask_sub_epi32(f1, _pext_u64(neg, rep << 1) as __mmask16, zero, f1),
            _mm512_mask_sub_epi32(f2, _pext_u64(neg, rep << 2) as __mmask16, zero, f2),
            _mm512_mask_sub_epi32(f3, _pext_u64(neg, rep << 3) as __mmask16, zero, f3),
        ];

        for k in 0..4 {
            let a = _mm512_permutex2var_epi32(f[0], pidx[k], f[1]);
            let b = _mm512_permutex2var_epi32(f[2], pidx[k], f[3]);
            let r = _mm512_maskz_mov_epi32(PERM.ac[k], _mm512_mask_mov_epi32(a, PERM.hi[k], b));
            let o: &mut [i32; 16] = (&mut qb[k * 16..k * 16 + 16]).try_into().unwrap();
            _mm512_storeu_si512(o, r);
        }
    }
    (om, os, ti, wi)
}
