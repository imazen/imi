//! AVX-512 (v4x: VBMI byte permutes) unpack of the split-Huffman mode's
//! plain bit streams, one block-channel per iteration with its 16 groups
//! in the lanes of one zmm: field sizes, an in-register prefix sum for the
//! bit offsets, a 64-byte (`vpermb`, <=448 bits) or 128-byte (`vpermi2b`,
//! <=960 bits) load of the block-channel's magnitude bits, four extractions
//! (coefficient j of every group via `vpaddq` shifts, no `vpmullq`), signs
//! deposited with `pdep`/`pext` from a hoisted 128-bit sign window, and one
//! permutation to raster order. Bit-identical to the scalar `split_unpack`.

use super::coef::{PK_GROUPS, ZIGZAG};
use super::rawbits;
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

/// `vpshufb` mask broadcasting byte 0 of each 64-bit lane to all 8 bytes of that lane.
const SPREAD_SHUF: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8,
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8,
];

/// 64 bytes of `buf` from byte `i`, zero past the end (cold tail helper).
#[cold]
#[inline(never)]
fn load64_tail(buf: &[u8], i: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    if i < buf.len() {
        let n = (buf.len() - i).min(64);
        t[..n].copy_from_slice(&buf[i..i + n]);
    }
    t
}

/// Unpacks one block-channel at bit offsets `(om, os)` into `qb` (must start zeroed).
/// Returns updated `(om, os)`.
#[rite(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_one(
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
    // Direct lane-15 register extract (no 64B stack round-trip).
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

    let (wl, wh) = if span <= 448 {
        let v0 = if let Some(b) = mag.get(base..base + 64) {
            let arr: &[u8; 64] = b.try_into().unwrap();
            _mm512_loadu_si512(arr)
        } else {
            let tmp = load64_tail(mag, base);
            _mm512_loadu_si512(&tmp)
        };
        (
            _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_lo, v0), sh_lo),
            _mm512_srlv_epi64(_mm512_permutexvar_epi8(idx_hi, v0), sh_hi),
        )
    } else {
        // Dense block (448 < span <= 960): single-instruction 128-byte VBMI permute (`vpermi2b`).
        let (v0, v1) = if let Some(b) = mag.get(base..base + 128) {
            let a0: &[u8; 64] = b[..64].try_into().unwrap();
            let a1: &[u8; 64] = b[64..128].try_into().unwrap();
            (_mm512_loadu_si512(a0), _mm512_loadu_si512(a1))
        } else {
            let t0 = load64_tail(mag, base);
            let t1 = load64_tail(mag, base + 64);
            (_mm512_loadu_si512(&t0), _mm512_loadu_si512(&t1))
        };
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

    // Nonzero mask in zigzag order (bit 1 + 4 gi + j), signs deposited on it.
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
    let sh = (os & 7) as u32;
    // Fast 16-byte unaligned load covers up to 63 sign bits + 7-bit alignment shift (<=70 bits <= 128).
    let raw_s = if let Some(b) = sgn.get(sb..sb + 16) {
        (u128::from_le_bytes(b.try_into().unwrap()) >> sh) as u64
    } else {
        let lo = rawbits::window(sgn, sb) >> sh;
        let hi = if sh == 0 {
            0
        } else {
            rawbits::window(sgn, sb + 8) << (64 - sh)
        };
        lo | hi
    };
    // nz <= 63 always (at most 63 AC coefficients), so (1u64 << nz) - 1 never shifts by 64.
    let sbits = raw_s & ((1u64 << nz) - 1);
    os += nz;
    let neg = _pdep_u64(sbits, zz) >> 1;
    let f = [
        _mm512_mask_sub_epi32(f[0], _pext_u64(neg, rep) as __mmask16, zero, f[0]),
        _mm512_mask_sub_epi32(f[1], _pext_u64(neg, rep << 1) as __mmask16, zero, f[1]),
        _mm512_mask_sub_epi32(f[2], _pext_u64(neg, rep << 2) as __mmask16, zero, f[2]),
        _mm512_mask_sub_epi32(f[3], _pext_u64(neg, rep << 3) as __mmask16, zero, f[3]),
    ];

    // Permute to raster order and store (slot 0 stays 0).
    for k in 0..4 {
        let a = _mm512_permutex2var_epi32(f[0], pidx[k], f[1]);
        let b = _mm512_permutex2var_epi32(f[2], pidx[k], f[3]);
        let r = _mm512_maskz_mov_epi32(PERM.ac[k], _mm512_mask_mov_epi32(a, PERM.hi[k], b));
        let o: &mut [i32; 16] = (&mut qb[k * 16..k * 16 + 16]).try_into().unwrap();
        _mm512_storeu_si512(o, r);
    }
    (om, os)
}

/// Unpacks every block-channel starting at `(om, os)`; returns the final
/// `(magnitude, sign)` bit offsets for the overrun check.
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
) -> (u64, u64) {
    let (mut om, mut os) = (om, os);
    let lanes: [u32; 16] = core::array::from_fn(|i| i as u32);
    let lane = _mm512_loadu_si512(&lanes);
    let lens: [u32; 16] = core::array::from_fn(|i| if i == PK_GROUPS - 1 { 3 } else { 4 });
    let lenv = _mm512_loadu_si512(&lens);
    let pidx = PERM.idx.map(|a| _mm512_loadu_si512(&a));
    let ramp = _mm512_set1_epi64(0x0706_0504_0302_0100);
    let spread_shuf = _mm512_loadu_si512(&SPREAD_SHUF);
    for bc in 0..nbc {
        let n = (counts[bc] as u32).min(PK_GROUPS as u32);
        if n == 0 {
            continue;
        }
        let wb: &[u8; PK_GROUPS] = wid[bc * PK_GROUPS..][..PK_GROUPS].try_into().unwrap();
        let qb: &mut [i32; 64] = (&mut q[bc * 64..bc * 64 + 64]).try_into().unwrap();
        (om, os) = unpack_one(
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
    (om, os)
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
    unpack_range(t, mag, sgn, nbc, counts, wid, q, 0, 0)
}
