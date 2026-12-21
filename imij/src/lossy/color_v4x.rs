//! AVX-512 (x86-64-v4x: BW for word permutes, VBMI for byte permutes)
//! `SrgbPower` XYB and `QYbr` -> RGB8 / RGB16 row kernels.
//!
//! Bit-identical to scalar and every other SIMD tier: the float math is the
//! same non-FMA IEEE binary32 operations in the same order, 16 lanes wide,
//! interleaved with `vpermt2b` / `vpermt2w`.

use archmage::prelude::*;

/// Byte n of 32 interleaved RGB pixels is R (0..32), G (32..64) or B
/// (64..96) of pixel n / 3 in the (RG, B) register pair.
static ILV: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut n = 0;
    while n < 96 {
        t[n] = ((n % 3) * 32 + n / 3) as u8;
        n += 1;
    }
    t
};

/// Word n of 16 interleaved RGB16 pixels is R (0..16), G (16..32) or B
/// (32..48) of pixel n / 3 in the (RG, B) register pair.
static ILV16: [u16; 64] = {
    let mut t = [0u16; 64];
    let mut n = 0;
    while n < 48 {
        t[n] = ((n % 3) * 16 + n / 3) as u16;
        n += 1;
    }
    t
};

/// Converts the first `w / 32 * 32` pixels of three XYB plane rows to RGB8
/// using the `u8_dsqrt_d4` sRGB power transfer; returns the number of pixels done.
#[arcane(import_intrinsics)]
pub(crate) fn xyb_row(
    t: X64V4xToken,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    out: &mut [u8],
    w: usize,
) -> usize {
    pack_row_u8(t, p0, p1, p2, out, w, |planes| {
        super::xyb_power::codes16_u8(t, planes, inv)
    })
}

/// Converts the first `w / 16 * 16` pixels of three XYB plane rows to RGB16
/// using the `u16_dsqrt_d6` sRGB power transfer; returns the number of pixels done.
#[arcane(import_intrinsics)]
pub(crate) fn xyb_row_u16(
    t: X64V4xToken,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    out: &mut [u8],
    w: usize,
) -> usize {
    pack_row_u16(t, p0, p1, p2, out, w, |planes| {
        super::xyb_power::codes16_u16(t, planes, inv)
    })
}

/// Converts the first `w / 32 * 32` pixels of three `QYbr` plane rows to RGB8;
/// returns the number of pixels done.
#[arcane(import_intrinsics)]
pub(crate) fn qybr_row_u8(
    t: X64V4xToken,
    sp: super::qybr::ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    out: &mut [u8],
    w: usize,
) -> usize {
    pack_row_u8(t, p0, p1, p2, out, w, |planes| {
        super::qybr::codes16(t, sp, planes, inv)
    })
}

/// Converts the first `w / 16 * 16` pixels of three `QYbr` plane rows to RGB16;
/// returns the number of pixels done.
#[arcane(import_intrinsics)]
pub(crate) fn qybr_row_u16(
    t: X64V4xToken,
    sp: super::qybr::ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    out: &mut [u8],
    w: usize,
) -> usize {
    pack_row_u16(t, p0, p1, p2, out, w, |planes| {
        super::qybr::codes16(t, sp, planes, inv)
    })
}

#[rite(import_intrinsics)]
fn pack_row_u8(
    _t: X64V4xToken,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    out: &mut [u8],
    w: usize,
    mut eval16: impl FnMut([&[f32; 16]; 3]) -> [__m512; 3],
) -> usize {
    let ilv0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[..64]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[64..]).unwrap());
    let n = w / 32;
    let a32 = p0.as_chunks::<32>().0;
    let b32 = p1.as_chunks::<32>().0;
    let c32 = p2.as_chunks::<32>().0;
    for (g, o) in out[..n * 96].as_chunks_mut::<96>().0.iter_mut().enumerate() {
        let (a, b, c) = (&a32[g], &b32[g], &c32[g]);
        let (a0, a1) = a.as_chunks::<16>().0.split_at(1);
        let (b0, b1) = b.as_chunks::<16>().0.split_at(1);
        let (c0, c1) = c.as_chunks::<16>().0.split_at(1);
        let lo = eval16([&a0[0], &b0[0], &c0[0]]);
        let hi = eval16([&a1[0], &b1[0], &c1[0]]);
        let ch: [__m256i; 3] = core::array::from_fn(|k| {
            let pack = |v| {
                let q = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    v,
                );
                _mm512_cvtusepi32_epi8(q)
            };
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(pack(lo[k])), pack(hi[k]))
        });
        let rg = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ch[0]), ch[1]);
        let bz = _mm512_castsi256_si512(ch[2]);
        let o0 = _mm512_permutex2var_epi8(rg, ilv0, bz);
        let o1 = _mm512_permutex2var_epi8(rg, ilv1, bz);
        let (h0, h1) = o.split_at_mut(64);
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(h0).unwrap(), o0);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(h1).unwrap(),
            _mm512_castsi512_si256(o1),
        );
    }
    n * 32
}

#[rite(import_intrinsics)]
fn pack_row_u16(
    _t: X64V4xToken,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    out: &mut [u8],
    w: usize,
    mut eval16: impl FnMut([&[f32; 16]; 3]) -> [__m512; 3],
) -> usize {
    let ilv0 = _mm512_loadu_si512(<&[u16; 32]>::try_from(&ILV16[..32]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u16; 32]>::try_from(&ILV16[32..]).unwrap());
    let n = w / 16;
    let a16 = p0.as_chunks::<16>().0;
    let b16 = p1.as_chunks::<16>().0;
    let c16 = p2.as_chunks::<16>().0;
    for (g, o) in out[..n * 96].as_chunks_mut::<96>().0.iter_mut().enumerate() {
        let codes = eval16([&a16[g], &b16[g], &c16[g]]);
        let ch: [__m256i; 3] = codes.map(|v| {
            let q =
                _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
            _mm512_cvtusepi32_epi16(q)
        });
        let rg = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ch[0]), ch[1]);
        let bz = _mm512_castsi256_si512(ch[2]);
        let o0 = _mm512_permutex2var_epi16(rg, ilv0, bz);
        let o1 = _mm512_permutex2var_epi16(rg, ilv1, bz);
        let (h0, h1) = o.split_at_mut(64);
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(h0).unwrap(), o0);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(h1).unwrap(),
            _mm512_castsi512_si256(o1),
        );
    }
    n * 16
}
