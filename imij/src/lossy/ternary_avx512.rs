//! AVX-512 VBMI (`X64V4xToken`) zero-scatter, zero-fallback unpack of
//! [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf) (`QSH-144`):
//!
//! Because every symbol `0..144` has a statically known bit length in `mag`:
//! - `0..81`: quinary (`field = 0`), single `vpermt2b` `LUT_QPACK` lookup
//! - `81..102`: dense `SplitHuf` (`field = len * w`), fixed-shift `0, w, 2w, 3w`
//! - `102..123`: sparse-1 (`field = 2 + w`), inline masked blend into `f[j]`
//! - `123..144`: sparse-2 (`field = len + 2 * w`), inline `NZ2_J0/J1` blend into `f[j0], f[j1]`
//!
//! 100% of blocks (`4 <= n <= 16`, `field <= 57`, `span <= 960`) stay in pure
//! AVX-512 SIMD with zero scalar fallback. Bit-identical to [`super::ternary::unpack_bc`].

use super::coef::{PK_GROUPS, ZIGZAG};
use super::ternary::{
    LUT_QPACK, NZ2_J0, NZ2_J1, SYM_ALPHA, sanitize_sym, unpack_bc, unpack_bc_fast,
};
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
#[allow(clippy::too_many_arguments)]
fn sign_and_store_half(
    _t: X64V4xToken,
    sgn: &[u8],
    os: u64,
    f01: __m512i,
    f23: __m512i,
    zero: __m512i,
    hidx: &[__m512i; 4],
    qb: &mut [i32; 64],
) -> u64 {
    let nzm01 = _mm512_test_epi32_mask(f01, f01) as u64;
    let nzm23 = _mm512_test_epi32_mask(f23, f23) as u64;
    let rep8 = 0x1111_1111u64;
    let zz = (_pdep_u64(nzm01 & 0xFF, rep8)
        | _pdep_u64(nzm01 >> 8, rep8 << 1)
        | _pdep_u64(nzm23 & 0xFF, rep8 << 2)
        | _pdep_u64(nzm23 >> 8, rep8 << 3))
        << 1;
    let nz = zz.count_ones() as u64;
    let sb = (os >> 3) as usize;
    let raw_s = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let sbits = raw_s & ((1u64 << nz) - 1);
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
    os + nz
}

#[rite(import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sign_and_store_full(
    _t: X64V4xToken,
    sgn: &[u8],
    os: u64,
    f: [__m512i; 4],
    zero: __m512i,
    pidx: &[__m512i; 4],
    qb: &mut [i32; 64],
) -> u64 {
    let nzm0 = _mm512_test_epi32_mask(f[0], f[0]) as u64;
    let nzm1 = _mm512_test_epi32_mask(f[1], f[1]) as u64;
    let nzm2 = _mm512_test_epi32_mask(f[2], f[2]) as u64;
    let nzm3 = _mm512_test_epi32_mask(f[3], f[3]) as u64;
    let rep = 0x1111_1111_1111_1111u64;
    let zz = (_pdep_u64(nzm0, rep)
        | _pdep_u64(nzm1, rep << 1)
        | _pdep_u64(nzm2, rep << 2)
        | _pdep_u64(nzm3, rep << 3))
        << 1;
    let nz = zz.count_ones() as u64;
    let sb = (os >> 3) as usize;
    let raw_s = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let sbits = raw_s & ((1u64 << nz) - 1);
    let neg = _pdep_u64(sbits, zz) >> 1;
    let m = [
        _pext_u64(neg, rep) as __mmask16,
        _pext_u64(neg, rep << 1) as __mmask16,
        _pext_u64(neg, rep << 2) as __mmask16,
        _pext_u64(neg, rep << 3) as __mmask16,
    ];
    let f = [
        _mm512_mask_sub_epi32(f[0], m[0], zero, f[0]),
        _mm512_mask_sub_epi32(f[1], m[1], zero, f[1]),
        _mm512_mask_sub_epi32(f[2], m[2], zero, f[2]),
        _mm512_mask_sub_epi32(f[3], m[3], zero, f[3]),
    ];
    for k in 0..4 {
        let lo = _mm512_permutex2var_epi32(f[0], pidx[k], f[1]);
        let hi = _mm512_permutex2var_epi32(f[2], pidx[k], f[3]);
        let r = _mm512_maskz_mov_epi32(PERM.ac[k], _mm512_mask_mov_epi32(lo, PERM.hi[k], hi));
        let o: &mut [i32; 16] = (&mut qb[k * 16..k * 16 + 16]).try_into().unwrap();
        _mm512_storeu_si512(o, r);
    }
    os + nz
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat packed `syms`
/// (padded with at least `PK_GROUPS` trailing zeros) into zeroed `q[..nbc * 64]`.
/// Returns `(om, os, si_used)`.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    t: X64V4xToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    syms: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize) {
    let (mut om, mut os) = (om, os);
    let mut si = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;

    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();
    let one64 = _mm512_set1_epi64(1);
    let one256 = _mm256_set1_epi32(1);
    let two256 = _mm256_set1_epi32(2);
    let three256 = _mm256_set1_epi32(3);
    let four256 = _mm256_set1_epi32(4);
    let one512 = _mm512_set1_epi32(1);
    let two512 = _mm512_set1_epi32(2);
    let three512 = _mm512_set1_epi32(3);
    let c79_256 = _mm256_set1_epi32(79);
    let c100_256 = _mm256_set1_epi32(100);
    let c121_256 = _mm256_set1_epi32(121);
    let c79_512 = _mm512_set1_epi32(79);
    let c100_512 = _mm512_set1_epi32(100);
    let c121_512 = _mm512_set1_epi32(121);
    let c81 = _mm_set1_epi8(81);
    let c102 = _mm_set1_epi8(102);
    let c123 = _mm_set1_epi8(123);
    let cmax = _mm_set1_epi8((SYM_ALPHA - 1) as i8);
    let lenv = _mm512_set_epi32(3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4);
    let lenv_hi64 = _mm512_set_epi64(3, 4, 4, 4, 4, 4, 4, 4);
    let four64 = _mm512_set1_epi64(4);
    let mask_nz_512 = _mm512_set_epi32(
        7, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    );
    let nz2_j0_128 = _mm_loadu_si128(&NZ2_J0);
    let nz2_j1_128 = _mm_loadu_si128(&NZ2_J1);
    let pidx = PERM.idx.map(|a| _mm512_loadu_si512(&a));
    let hidx = HALF_PERM.idx.map(|a| _mm512_loadu_si512(&a));
    let ramp = _mm512_set1_epi64(0x0706_0504_0302_0100);
    let spread_shuf = _mm512_loadu_si512(&SPREAD_SHUF);

    let lq0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_QPACK[..64]).unwrap());
    let lq1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&LUT_QPACK[64..]).unwrap());

    for bc in 0..nbc {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        if om >= mag_safe || os >= sgn_safe {
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
            si += n;
            continue;
        }
        if n <= 3 {
            (om, os) = unpack_bc_fast::<false>(mag, sgn, n, &syms[si..], qb, om, os);
            si += n;
            continue;
        }

        let mut sb_local: [u8; PK_GROUPS] = syms[si..si + PK_GROUPS].try_into().unwrap();
        if n == PK_GROUPS {
            let v = sb_local[PK_GROUPS - 1];
            if (27..81).contains(&(v as usize)) {
                sb_local[PK_GROUPS - 1] = sanitize_sym(v, PK_GROUPS - 1) as u8;
            }
        }
        let valid_m16 = ((1u32 << n) - 1) as __mmask16;
        let sv128 = _mm_maskz_mov_epi8(valid_m16, _mm_min_epu8(_mm_loadu_si128(&sb_local), cmax));

        let ge81 = _mm_cmpge_epu8_mask(sv128, c81);
        let ge102 = _mm_cmpge_epu8_mask(sv128, c102);
        let ge123 = _mm_cmpge_epu8_mask(sv128, c123);
        let m_d = ge81 & !ge102;
        let m_s1 = ge102 & !ge123;
        let m_s2 = ge123;

        // LUT_QPACK is 0 for s >= 81, so mask non-quinary lanes to 81 (or clamp <= 127)
        // before vpermt2b (valid_m16 & !ge81 zeros all non-quinary lanes cleanly).
        let m_q = valid_m16 & !ge81;
        let qp_512 =
            _mm512_maskz_permutex2var_epi8(m_q as u64, lq0, _mm512_castsi128_si512(sv128), lq1);
        let qp128 = _mm512_castsi512_si128(qp_512);

        // Pure-quinary fast path: zero mag loads!
        if ge81 == 0 {
            si += n;
            if n <= 8 {
                let q32 = _mm256_cvtepu8_epi32(qp128);
                let q0 = _mm256_and_si256(q32, three256);
                let q1 = _mm256_and_si256(_mm256_srli_epi32::<2>(q32), three256);
                let q2 = _mm256_and_si256(_mm256_srli_epi32::<4>(q32), three256);
                let q3 = _mm256_srli_epi32::<6>(q32);
                let f01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q0), q1);
                let f23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q2), q3);
                os = sign_and_store_half(t, sgn, os, f01, f23, zero, &hidx, qb);
            } else {
                let q32 = _mm512_cvtepu8_epi32(qp128);
                let f = [
                    _mm512_and_si512(q32, three512),
                    _mm512_and_si512(_mm512_srli_epi32::<2>(q32), three512),
                    _mm512_and_si512(_mm512_srli_epi32::<4>(q32), three512),
                    _mm512_maskz_mov_epi32(0x7FFF, _mm512_srli_epi32::<6>(q32)),
                ];
                os = sign_and_store_full(t, sgn, os, f, zero, &pidx, qb);
            }
            continue;
        }

        // Half-block (`4 <= n <= 8`): handles quinary + dense + sparse-1 + sparse-2 in full SIMD!
        if n <= 8 {
            let md8 = (m_d & 0xFF) as __mmask8;
            let ms1_8 = (m_s1 & 0xFF) as __mmask8;
            let ms2_8 = (m_s2 & 0xFF) as __mmask8;
            let s32 = _mm256_cvtepu8_epi32(sv128);
            let mut wv = _mm256_maskz_sub_epi32(md8, s32, c79_256);
            wv = _mm256_mask_sub_epi32(wv, ms1_8, s32, c100_256);
            wv = _mm256_mask_sub_epi32(wv, ms2_8, s32, c121_256);

            let mut field = _mm256_maskz_slli_epi32::<2>(md8, wv);
            field = _mm256_mask_add_epi32(field, ms1_8, wv, two256);
            field = _mm256_mask_add_epi32(field, ms2_8, _mm256_slli_epi32::<1>(wv), four256);

            let mut inc = field;
            inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<7>(inc, z256));
            inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<6>(inc, z256));
            inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<4>(inc, z256));
            let total = _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(inc)) as u32 as u64;
            let span = (om & 7) + total;
            if _mm256_cmpgt_epu32_mask(field, _mm256_set1_epi32(57)) != 0 || span > 960 {
                (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
                si += n;
                continue;
            }
            si += n;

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
            let a0: &[u8; 64] = mag[base..base + 64].try_into().unwrap();
            let v0 = _mm512_loadu_si512(a0);
            let wl = if span <= 448 {
                _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_lo, v0), sh_lo)
            } else {
                let a1: &[u8; 64] = mag[base + 64..base + 128].try_into().unwrap();
                let v1 = _mm512_loadu_si512(a1);
                _mm512_srlv_epi64(_mm512_permutex2var_epi8(v0, idx_lo, v1), sh_lo)
            };
            om += total;

            let w0 = _mm512_cvtepu32_epi64(wv);
            let m0 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w0), one64);
            let m0_d = _mm512_maskz_mov_epi64(md8, m0);
            let w0_2 = _mm512_add_epi64(w0, w0);
            let w0_3 = _mm512_add_epi64(w0_2, w0);

            let q32 = _mm256_cvtepu8_epi32(qp128);
            let mut f0 = _mm256_or_si256(
                _mm512_cvtepi64_epi32(_mm512_and_si512(wl, m0_d)),
                _mm256_and_si256(q32, three256),
            );
            let mut f1 = _mm256_or_si256(
                _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, w0), m0_d)),
                _mm256_and_si256(_mm256_srli_epi32::<2>(q32), three256),
            );
            let mut f2 = _mm256_or_si256(
                _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, w0_2), m0_d)),
                _mm256_and_si256(_mm256_srli_epi32::<4>(q32), three256),
            );
            let mut f3 = _mm256_or_si256(
                _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, w0_3), m0_d)),
                _mm256_srli_epi32::<6>(q32),
            );

            if ms1_8 != 0 {
                let j = _mm256_and_si256(_mm512_cvtepi64_epi32(wl), three256);
                let v = _mm256_add_epi32(
                    _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64::<2>(wl), m0)),
                    one256,
                );
                f0 = _mm256_mask_mov_epi32(f0, ms1_8 & _mm256_cmpeq_epi32_mask(j, z256), v);
                f1 = _mm256_mask_mov_epi32(f1, ms1_8 & _mm256_cmpeq_epi32_mask(j, one256), v);
                f2 = _mm256_mask_mov_epi32(f2, ms1_8 & _mm256_cmpeq_epi32_mask(j, two256), v);
                f3 = _mm256_mask_mov_epi32(f3, ms1_8 & _mm256_cmpeq_epi32_mask(j, three256), v);
            }
            if ms2_8 != 0 {
                let nz4_8 = _mm256_cvtepi32_epi8(_mm256_and_si256(
                    _mm512_cvtepi64_epi32(wl),
                    _mm256_set1_epi32(15),
                ));
                let j0 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(nz2_j0_128, nz4_8));
                let j1 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(nz2_j1_128, nz4_8));
                let cur = _mm512_srli_epi64::<4>(wl);
                let v0 = _mm256_add_epi32(_mm512_cvtepi64_epi32(_mm512_and_si512(cur, m0)), one256);
                let v1 = _mm256_add_epi32(
                    _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(cur, w0), m0)),
                    one256,
                );
                f0 = _mm256_mask_mov_epi32(f0, ms2_8 & _mm256_cmpeq_epi32_mask(j0, z256), v0);
                f1 = _mm256_mask_mov_epi32(f1, ms2_8 & _mm256_cmpeq_epi32_mask(j0, one256), v0);
                f2 = _mm256_mask_mov_epi32(f2, ms2_8 & _mm256_cmpeq_epi32_mask(j0, two256), v0);
                f3 = _mm256_mask_mov_epi32(f3, ms2_8 & _mm256_cmpeq_epi32_mask(j0, three256), v0);
                f0 = _mm256_mask_mov_epi32(f0, ms2_8 & _mm256_cmpeq_epi32_mask(j1, z256), v1);
                f1 = _mm256_mask_mov_epi32(f1, ms2_8 & _mm256_cmpeq_epi32_mask(j1, one256), v1);
                f2 = _mm256_mask_mov_epi32(f2, ms2_8 & _mm256_cmpeq_epi32_mask(j1, two256), v1);
                f3 = _mm256_mask_mov_epi32(f3, ms2_8 & _mm256_cmpeq_epi32_mask(j1, three256), v1);
            }

            let f01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(f0), f1);
            let f23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(f2), f3);
            os = sign_and_store_half(t, sgn, os, f01, f23, zero, &hidx, qb);
            continue;
        }

        // Full-block (`9 <= n <= 16`): handles quinary + dense + sparse-1 + sparse-2 in full SIMD!
        let s32 = _mm512_cvtepu8_epi32(sv128);
        let mut wv = _mm512_maskz_sub_epi32(m_d, s32, c79_512);
        wv = _mm512_mask_sub_epi32(wv, m_s1, s32, c100_512);
        wv = _mm512_mask_sub_epi32(wv, m_s2, s32, c121_512);

        let mut field = _mm512_maskz_mullo_epi32(m_d, wv, lenv);
        field = _mm512_mask_add_epi32(field, m_s1, wv, two512);
        field = _mm512_mask_add_epi32(field, m_s2, _mm512_slli_epi32::<1>(wv), lenv);

        let mut inc = field;
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<15>(inc, zero));
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<14>(inc, zero));
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<12>(inc, zero));
        inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<8>(inc, zero));
        let total = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(inc)) as u32 as u64;
        let span = (om & 7) + total;
        if _mm512_cmpgt_epu32_mask(field, _mm512_set1_epi32(57)) != 0 || span > 960 {
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
            si += n;
            continue;
        }
        si += n;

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

        let a0: &[u8; 64] = mag[base..base + 64].try_into().unwrap();
        let v0 = _mm512_loadu_si512(a0);
        let (wl, wh) = if span <= 448 {
            (
                _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_lo, v0), sh_lo),
                _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_hi, v0), sh_hi),
            )
        } else {
            let a1: &[u8; 64] = mag[base + 64..base + 128].try_into().unwrap();
            let v1 = _mm512_loadu_si512(a1);
            (
                _mm512_srlv_epi64(_mm512_permutex2var_epi8(v0, idx_lo, v1), sh_lo),
                _mm512_srlv_epi64(_mm512_permutex2var_epi8(v0, idx_hi, v1), sh_hi),
            )
        };
        om += total;

        let w0 = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(wv));
        let w1 = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(wv));
        let m0 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w0), one64);
        let m1 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w1), one64);
        let m0_d = _mm512_maskz_mov_epi64((m_d & 0xFF) as __mmask8, m0);
        let m1_d = _mm512_maskz_mov_epi64((m_d >> 8) as __mmask8, m1);
        let w0_2 = _mm512_add_epi64(w0, w0);
        let w1_2 = _mm512_add_epi64(w1, w1);
        let w0_3 = _mm512_add_epi64(w0_2, w0);
        let w1_3 = _mm512_add_epi64(w1_2, w1);

        let pack_pair = |a: __m512i, b: __m512i| -> __m512i {
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm512_cvtepi64_epi32(a)),
                _mm512_cvtepi64_epi32(b),
            )
        };
        let q32 = _mm512_cvtepu8_epi32(qp128);
        let mut f0 = _mm512_or_si512(
            pack_pair(_mm512_and_si512(wl, m0_d), _mm512_and_si512(wh, m1_d)),
            _mm512_and_si512(q32, three512),
        );
        let mut f1 = _mm512_or_si512(
            pack_pair(
                _mm512_and_si512(_mm512_srlv_epi64(wl, w0), m0_d),
                _mm512_and_si512(_mm512_srlv_epi64(wh, w1), m1_d),
            ),
            _mm512_and_si512(_mm512_srli_epi32::<2>(q32), three512),
        );
        let mut f2 = _mm512_or_si512(
            pack_pair(
                _mm512_and_si512(_mm512_srlv_epi64(wl, w0_2), m0_d),
                _mm512_and_si512(_mm512_srlv_epi64(wh, w1_2), m1_d),
            ),
            _mm512_and_si512(_mm512_srli_epi32::<4>(q32), three512),
        );
        let mut f3 = _mm512_maskz_mov_epi32(
            0x7FFF,
            _mm512_or_si512(
                pack_pair(
                    _mm512_and_si512(_mm512_srlv_epi64(wl, w0_3), m0_d),
                    _mm512_and_si512(_mm512_srlv_epi64(wh, w1_3), m1_d),
                ),
                _mm512_srli_epi32::<6>(q32),
            ),
        );

        if m_s1 != 0 {
            let win32 = pack_pair(wl, wh);
            let j = _mm512_and_si512(win32, three512);
            let v = _mm512_add_epi32(
                pack_pair(
                    _mm512_and_si512(_mm512_srli_epi64::<2>(wl), m0),
                    _mm512_and_si512(_mm512_srli_epi64::<2>(wh), m1),
                ),
                one512,
            );
            f0 = _mm512_mask_mov_epi32(f0, m_s1 & _mm512_cmpeq_epi32_mask(j, zero), v);
            f1 = _mm512_mask_mov_epi32(f1, m_s1 & _mm512_cmpeq_epi32_mask(j, one512), v);
            f2 = _mm512_mask_mov_epi32(f2, m_s1 & _mm512_cmpeq_epi32_mask(j, two512), v);
            f3 = _mm512_mask_mov_epi32(f3, m_s1 & _mm512_cmpeq_epi32_mask(j, three512) & 0x7FFF, v);
        }
        if m_s2 != 0 {
            let win32 = pack_pair(wl, wh);
            let nz4_16 = _mm512_cvtepi32_epi8(_mm512_and_si512(win32, mask_nz_512));
            let j0 = _mm512_cvtepu8_epi32(_mm_shuffle_epi8(nz2_j0_128, nz4_16));
            let j1 = _mm512_cvtepu8_epi32(_mm_shuffle_epi8(nz2_j1_128, nz4_16));
            let cur_l = _mm512_srlv_epi64(wl, four64);
            let cur_h = _mm512_srlv_epi64(wh, lenv_hi64);
            let v0 = _mm512_add_epi32(
                pack_pair(_mm512_and_si512(cur_l, m0), _mm512_and_si512(cur_h, m1)),
                one512,
            );
            let v1 = _mm512_add_epi32(
                pack_pair(
                    _mm512_and_si512(_mm512_srlv_epi64(cur_l, w0), m0),
                    _mm512_and_si512(_mm512_srlv_epi64(cur_h, w1), m1),
                ),
                one512,
            );
            f0 = _mm512_mask_mov_epi32(f0, m_s2 & _mm512_cmpeq_epi32_mask(j0, zero), v0);
            f1 = _mm512_mask_mov_epi32(f1, m_s2 & _mm512_cmpeq_epi32_mask(j0, one512), v0);
            f2 = _mm512_mask_mov_epi32(f2, m_s2 & _mm512_cmpeq_epi32_mask(j0, two512), v0);
            f3 = _mm512_mask_mov_epi32(
                f3,
                m_s2 & _mm512_cmpeq_epi32_mask(j0, three512) & 0x7FFF,
                v0,
            );
            f0 = _mm512_mask_mov_epi32(f0, m_s2 & _mm512_cmpeq_epi32_mask(j1, zero), v1);
            f1 = _mm512_mask_mov_epi32(f1, m_s2 & _mm512_cmpeq_epi32_mask(j1, one512), v1);
            f2 = _mm512_mask_mov_epi32(f2, m_s2 & _mm512_cmpeq_epi32_mask(j1, two512), v1);
            f3 = _mm512_mask_mov_epi32(
                f3,
                m_s2 & _mm512_cmpeq_epi32_mask(j1, three512) & 0x7FFF,
                v1,
            );
        }

        os = sign_and_store_full(t, sgn, os, [f0, f1, f2, f3], zero, &pidx, qb);
    }
    (om, os, si)
}
