//! AVX-512 (v4x: VBMI byte permutes) unpack of the split-Huffman mode's
//! plain bit streams:
//! - Sparse blocks (`1 <= n <= 3`): hoisted 64-bit mag + 128-bit sign window
//!   (`split_tables::unpack_bc_fast::<false>`), avoiding 256B stores.
//! - Half blocks (`4 <= n <= 8`): 8-group 256-bit prefix sum, single `vpermb`,
//!   single-`vpermi2d` raster permute (`HALF_PERM`), 3 ZMM + 1 YMM stores
//!   (row 7 stays untouched zero).
//! - Dense blocks (`9 <= n <= 16`): full 16-group zmm unpack with 64B (`vpermb`)
//!   or 128B (`vpermi2b`) byte permute and hoisted headroom checks.
//!
//! Bit-identical to the scalar `split_unpack`.

use super::coef::{PK_GROUPS, ZIGZAG};
use super::split_tables::{unpack_bc_fast, unpack_bc_tail};
use archmage::prelude::*;

/// For raster position r: source register (j = coefficient within the
/// group) and lane (group) of its zigzag position, or DC.
struct Perm {
    /// Per output register k: indices into (F0 | F1) and (F2 | F3).
    idx: [[u32; 16]; 4],
    /// Per output register: lanes taken from (F2 | F3).
    hi: [u16; 4],
    /// Per output register: lanes that are not DC.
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

/// Half-block (`n <= 8`, zigzag `1..=32`) single-`vpermi2d` raster table:
/// source registers are `f01 = (f0 | f1)` (indices `0..16`) and
/// `f23 = (f2 | f3)` (indices `16..32`), where `(gi, j)` lives at `j * 8 + gi`.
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

// Zigzag positions 1..=32 never touch raster row 7 (positions 56..64).
const _: () = assert!(HALF_PERM.ac[3] & 0xFF00 == 0);

/// `vpshufb` mask broadcasting byte 0 of each 64-bit lane to all 8 bytes of that lane.
const SPREAD_SHUF: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8,
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8,
];

/// Half-block (`4 <= n <= 8`) AVX-512 unpack with full headroom (`om < mag_safe && os < sgn_safe`).
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn unpack_half(
    _t: X64V4xToken,
    mag: &[u8],
    sgn: &[u8],
    n: u32,
    wb: &[u8; PK_GROUPS],
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
    lane8: __m256i,
    hidx: &[__m512i; 4],
    ramp: __m512i,
    spread_shuf: __m512i,
) -> (u64, u64) {
    let z256 = _mm256_setzero_si256();
    let zero = _mm512_setzero_si512();
    let one64 = _mm512_set1_epi64(1);
    let valid = _mm256_cmplt_epu32_mask(lane8, _mm256_set1_epi32(n as i32));
    let wv = _mm256_maskz_mov_epi32(valid, _mm256_cvtepu8_epi32(_mm_loadu_si128(wb)));
    let field = _mm256_slli_epi32::<2>(wv);
    // 8-lane inclusive prefix sum (3 steps).
    let mut inc = field;
    inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<7>(inc, z256));
    inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<6>(inc, z256));
    inc = _mm256_add_epi32(inc, _mm256_alignr_epi32::<4>(inc, z256));
    let total = _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(inc)) as u32 as u64;
    let span = (om & 7) + total;
    if _mm256_cmpgt_epu32_mask(field, _mm256_set1_epi32(57)) != 0 || span > 960 {
        return super::split_unpack_bc(mag, sgn, n as usize, wb, qb, om, os);
    }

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
    let w0_2 = _mm512_add_epi64(w0, w0);
    let w0_3 = _mm512_add_epi64(w0_2, w0);

    let f0 = _mm512_cvtepi64_epi32(_mm512_and_si512(wl, m0));
    let f1 = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, w0), m0));
    let f2 = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, w0_2), m0));
    let f3 = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(wl, w0_3), m0));

    let f01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(f0), f1);
    let f23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(f2), f3);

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
    (om, os)
}

/// Full-block (`9 <= n <= 16`) AVX-512 unpack with full headroom (`om < mag_safe && os < sgn_safe`).
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn unpack_full(
    _t: X64V4xToken,
    mag: &[u8],
    sgn: &[u8],
    n: u32,
    wb: &[u8; PK_GROUPS],
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
    lane: __m512i,
    lenv: __m512i,
    pidx: &[__m512i; 4],
    ramp: __m512i,
    spread_shuf: __m512i,
) -> (u64, u64) {
    let zero = _mm512_setzero_si512();
    let one64 = _mm512_set1_epi64(1);
    let valid = _mm512_cmplt_epu32_mask(lane, _mm512_set1_epi32(n as i32));
    let wv = _mm512_maskz_mov_epi32(valid, _mm512_cvtepu8_epi32(_mm_loadu_si128(wb)));
    let field = _mm512_mullo_epi32(wv, lenv);
    // Inclusive prefix sum of the field sizes, then exclusive offsets.
    let mut inc = field;
    inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<15>(inc, zero));
    inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<14>(inc, zero));
    inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<12>(inc, zero));
    inc = _mm512_add_epi32(inc, _mm512_alignr_epi32::<8>(inc, zero));
    let total = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(inc)) as u32 as u64;
    let span = (om & 7) + total;
    if _mm512_cmpgt_epu32_mask(field, _mm512_set1_epi32(57)) != 0 || span > 960 {
        return super::split_unpack_bc(mag, sgn, n as usize, wb, qb, om, os);
    }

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

    // Widths as u64 halves and additive shift offsets (0, w, 2w, 3w via vpaddq; zero vpmullq).
    let w0 = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(wv));
    let w1 = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(wv));
    let m0 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w0), one64);
    let m1 = _mm512_sub_epi64(_mm512_sllv_epi64(one64, w1), one64);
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
    let f0 = pack_pair(_mm512_and_si512(wl, m0), _mm512_and_si512(wh, m1));
    let f1 = pack_pair(
        _mm512_and_si512(_mm512_srlv_epi64(wl, w0), m0),
        _mm512_and_si512(_mm512_srlv_epi64(wh, w1), m1),
    );
    let f2 = pack_pair(
        _mm512_and_si512(_mm512_srlv_epi64(wl, w0_2), m0),
        _mm512_and_si512(_mm512_srlv_epi64(wh, w1_2), m1),
    );
    // Group 15 has three coefficients.
    let f3 = _mm512_maskz_mov_epi32(
        0x7FFF,
        pack_pair(
            _mm512_and_si512(_mm512_srlv_epi64(wl, w0_3), m0),
            _mm512_and_si512(_mm512_srlv_epi64(wh, w1_3), m1),
        ),
    );
    let f = [f0, f1, f2, f3];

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
    os += nz;
    let neg = _pdep_u64(sbits, zz) >> 1;
    let f = [
        _mm512_mask_sub_epi32(f[0], _pext_u64(neg, rep) as __mmask16, zero, f[0]),
        _mm512_mask_sub_epi32(f[1], _pext_u64(neg, rep << 1) as __mmask16, zero, f[1]),
        _mm512_mask_sub_epi32(f[2], _pext_u64(neg, rep << 2) as __mmask16, zero, f[2]),
        _mm512_mask_sub_epi32(f[3], _pext_u64(neg, rep << 3) as __mmask16, zero, f[3]),
    ];

    for k in 0..4 {
        let a = _mm512_permutex2var_epi32(f[0], pidx[k], f[1]);
        let b = _mm512_permutex2var_epi32(f[2], pidx[k], f[3]);
        let r = _mm512_maskz_mov_epi32(PERM.ac[k], _mm512_mask_mov_epi32(a, PERM.hi[k], b));
        let o: &mut [i32; 16] = (&mut qb[k * 16..k * 16 + 16]).try_into().unwrap();
        _mm512_storeu_si512(o, r);
    }
    (om, os)
}

/// Unpacks every block-channel starting at `(om, os)` from flat packed `wid`;
/// returns the final `(magnitude, sign, widths_consumed)` offsets for the
/// overrun check and fused chunk cursor.
#[arcane(import_intrinsics)]
pub(crate) fn unpack_range(
    t: X64V4xToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
    om: u64,
    os: u64,
) -> (u64, u64, usize) {
    let (mut om, mut os) = (om, os);
    let mut wi = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;
    let lanes: [u32; 16] = core::array::from_fn(|i| i as u32);
    let lane = _mm512_loadu_si512(&lanes);
    let lane8 = _mm512_castsi512_si256(lane);
    let lens: [u32; 16] = core::array::from_fn(|i| if i == PK_GROUPS - 1 { 3 } else { 4 });
    let lenv = _mm512_loadu_si512(&lens);
    let pidx = PERM.idx.map(|a| _mm512_loadu_si512(&a));
    let hidx = HALF_PERM.idx.map(|a| _mm512_loadu_si512(&a));
    let ramp = _mm512_set1_epi64(0x0706_0504_0302_0100);
    let spread_shuf = _mm512_loadu_si512(&SPREAD_SHUF);
    for bc in 0..nbc {
        let n = (counts[bc] as u32).min(PK_GROUPS as u32);
        if n == 0 {
            continue;
        }
        let wb: &[u8; PK_GROUPS] = wid[wi..wi + PK_GROUPS].try_into().unwrap();
        wi += n as usize;
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        if om < mag_safe && os < sgn_safe {
            if n <= 3 {
                (om, os) = unpack_bc_fast::<false>(mag, sgn, n as usize, wb, qb, om, os);
            } else if n <= 8 {
                (om, os) = unpack_half(
                    t,
                    mag,
                    sgn,
                    n,
                    wb,
                    qb,
                    om,
                    os,
                    lane8,
                    &hidx,
                    ramp,
                    spread_shuf,
                );
            } else {
                (om, os) = unpack_full(
                    t,
                    mag,
                    sgn,
                    n,
                    wb,
                    qb,
                    om,
                    os,
                    lane,
                    lenv,
                    &pidx,
                    ramp,
                    spread_shuf,
                );
            }
        } else {
            (om, os) = unpack_bc_tail(mag, sgn, n as usize, wb, qb, om, os);
        }
    }
    (om, os, wi)
}

/// Unpacks every block-channel; returns the final (magnitude, sign) bit
/// offsets for the overrun check.
#[cfg(test)]
pub(crate) fn unpack(
    t: X64V4xToken,
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    wid: &[u8],
    q: &mut [i32],
) -> (u64, u64) {
    let (om, os, _) = unpack_range(t, mag, sgn, nbc, counts, wid, q, 0, 0);
    (om, os)
}
