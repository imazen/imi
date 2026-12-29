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

/// Byte n of 16 interleaved RGB pixels is R (0..16), G (16..32) or B (32..48)
/// of pixel n / 3 packed into one `__m512i`.
pub(super) static ILV16_U8: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut n = 0;
    while n < 48 {
        t[n] = ((n % 3) * 16 + n / 3) as u8;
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

macro_rules! pack_row_u8_32_inline {
    ($is_qybr:expr, $t:expr, $sp:expr, $ilv0:expr, $ilv1:expr, $p0:expr, $p1:expr, $p2:expr, $inv:expr, $out:expr, $w:expr) => {{
        let n = ($w) / 32;
        let a32 = ($p0).as_chunks::<32>().0;
        let b32 = ($p1).as_chunks::<32>().0;
        let c32 = ($p2).as_chunks::<32>().0;
        for (g, o) in ($out)[..n * 96]
            .as_chunks_mut::<96>()
            .0
            .iter_mut()
            .enumerate()
        {
            let (a, b, c) = (&a32[g], &b32[g], &c32[g]);
            let (a0, a1) = a.as_chunks::<16>().0.split_at(1);
            let (b0, b1) = b.as_chunks::<16>().0.split_at(1);
            let (c0, c1) = c.as_chunks::<16>().0.split_at(1);
            let lo = eval16_vec::<$is_qybr>(
                $t,
                $sp,
                [
                    _mm512_loadu_ps(&a0[0]),
                    _mm512_loadu_ps(&b0[0]),
                    _mm512_loadu_ps(&c0[0]),
                ],
                $inv,
            );
            let hi = eval16_vec::<$is_qybr>(
                $t,
                $sp,
                [
                    _mm512_loadu_ps(&a1[0]),
                    _mm512_loadu_ps(&b1[0]),
                    _mm512_loadu_ps(&c1[0]),
                ],
                $inv,
            );
            let ch0 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(pack16_u8($t, lo[0])),
                pack16_u8($t, hi[0]),
            );
            let ch1 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(pack16_u8($t, lo[1])),
                pack16_u8($t, hi[1]),
            );
            let ch2 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(pack16_u8($t, lo[2])),
                pack16_u8($t, hi[2]),
            );
            let rg = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ch0), ch1);
            let bz = _mm512_castsi256_si512(ch2);
            let o0 = _mm512_permutex2var_epi8(rg, $ilv0, bz);
            let o1 = _mm512_permutex2var_epi8(rg, $ilv1, bz);
            let (h0, h1) = o.split_at_mut(64);
            _mm512_storeu_si512(<&mut [u8; 64]>::try_from(h0).unwrap(), o0);
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(h1).unwrap(),
                _mm512_castsi512_si256(o1),
            );
        }
        n * 32
    }};
}

/// Converts the first `w & !7` pixels of three XYB plane rows to RGB8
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
    let ilv0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[..64]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[64..]).unwrap());
    let dummy_sp = super::qybr::ScaledParams::new(super::qybr::QYbrParams::SRGB, 255.0);
    let done = pack_row_u8_32_inline!(false, t, dummy_sp, ilv0, ilv1, p0, p1, p2, inv, out, w);
    if w - done >= 8 {
        pack_row_u8_tail::<false>(t, dummy_sp, p0, p1, p2, inv, out, done, w)
    } else {
        done
    }
}

/// Converts `rows` scanlines of `n & !7` pixels of three XYB plane bands to RGB8
/// with hoisted permute tables. Returns pixels converted per row.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn xyb_block_rows_u8(
    t: X64V4xToken,
    planes: &[f32],
    ps: usize,
    xb: usize,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    n: usize,
) -> usize {
    let ilv0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[..64]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[64..]).unwrap());
    let dummy_sp = super::qybr::ScaledParams::new(super::qybr::QYbrParams::SRGB, 255.0);
    let mut done = 0usize;
    let rb = n * 3;
    let has_tail = (n & 31) >= 8;
    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..ps - xb];
        let p1 = &planes[(8 + y) * ps + xb..][..ps - xb];
        let p2 = &planes[(16 + y) * ps + xb..][..ps - xb];
        let dst = &mut dst_row[x0 * 3..][..rb];
        done = pack_row_u8_32_inline!(false, t, dummy_sp, ilv0, ilv1, p0, p1, p2, inv, dst, n);
        if has_tail {
            done = pack_row_u8_tail::<false>(t, dummy_sp, p0, p1, p2, inv, dst, done, n);
        }
    }
    done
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

/// Converts the first `w & !7` pixels of three `QYbr` plane rows to RGB8;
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
    let ilv0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[..64]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[64..]).unwrap());
    let done = pack_row_u8_32_inline!(true, t, sp, ilv0, ilv1, p0, p1, p2, inv, out, w);
    if w - done >= 8 {
        pack_row_u8_tail::<true>(t, sp, p0, p1, p2, inv, out, done, w)
    } else {
        done
    }
}

/// Converts `rows` scanlines of `n & !7` pixels of three `QYbr` plane bands to RGB8
/// with hoisted permute tables and `ScaledParams`. Returns pixels converted per row.
#[arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qybr_block_rows_u8(
    t: X64V4xToken,
    sp: super::qybr::ScaledParams,
    planes: &[f32],
    ps: usize,
    xb: usize,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    n: usize,
) -> usize {
    let ilv0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[..64]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV[64..]).unwrap());
    let mut done = 0usize;
    let rb = n * 3;
    let has_tail = (n & 31) >= 8;
    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..ps - xb];
        let p1 = &planes[(8 + y) * ps + xb..][..ps - xb];
        let p2 = &planes[(16 + y) * ps + xb..][..ps - xb];
        let dst = &mut dst_row[x0 * 3..][..rb];
        done = pack_row_u8_32_inline!(true, t, sp, ilv0, ilv1, p0, p1, p2, inv, dst, n);
        if has_tail {
            done = pack_row_u8_tail::<true>(t, sp, p0, p1, p2, inv, dst, done, n);
        }
    }
    done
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
#[inline(always)]
pub(super) fn pack16_u8(_t: X64V4xToken, v: __m512) -> __m128i {
    let q = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
    _mm512_cvtusepi32_epi8(q)
}

#[rite(import_intrinsics)]
#[inline(always)]
pub(super) fn eval16_vec<const IS_QYBR: bool>(
    t: X64V4xToken,
    sp: super::qybr::ScaledParams,
    planes: [__m512; 3],
    inv: [f32; 3],
) -> [__m512; 3] {
    if IS_QYBR {
        super::qybr::codes16_vec(t, sp, planes, inv)
    } else {
        super::xyb_power::codes16_u8_vec(t, planes, inv)
    }
}

#[rite(import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pack_row_u8_tail<const IS_QYBR: bool>(
    t: X64V4xToken,
    sp: super::qybr::ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    out: &mut [u8],
    mut done: usize,
    w: usize,
) -> usize {
    let ilv16 = _mm512_loadu_si512(&ILV16_U8);
    if w - done >= 16 {
        let codes = eval16_vec::<IS_QYBR>(
            t,
            sp,
            [
                _mm512_loadu_ps(<&[f32; 16]>::try_from(&p0[done..done + 16]).unwrap()),
                _mm512_loadu_ps(<&[f32; 16]>::try_from(&p1[done..done + 16]).unwrap()),
                _mm512_loadu_ps(<&[f32; 16]>::try_from(&p2[done..done + 16]).unwrap()),
            ],
            inv,
        );
        let mut rgb = _mm512_castsi128_si512(pack16_u8(t, codes[0]));
        rgb = _mm512_inserti32x4::<1>(rgb, pack16_u8(t, codes[1]));
        rgb = _mm512_inserti32x4::<2>(rgb, pack16_u8(t, codes[2]));
        let o = _mm512_permutexvar_epi8(ilv16, rgb);
        let (h0, h1) = out[done * 3..done * 3 + 48].split_at_mut(32);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(h0).unwrap(),
            _mm512_castsi512_si256(o),
        );
        _mm_storeu_si128(
            <&mut [u8; 16]>::try_from(h1).unwrap(),
            _mm512_extracti32x4_epi32::<2>(o),
        );
        done += 16;
    }
    if w - done >= 8 {
        let z = _mm512_setzero_ps();
        let a = _mm512_insertf32x8::<0>(
            z,
            _mm256_loadu_ps(<&[f32; 8]>::try_from(&p0[done..done + 8]).unwrap()),
        );
        let b = _mm512_insertf32x8::<0>(
            z,
            _mm256_loadu_ps(<&[f32; 8]>::try_from(&p1[done..done + 8]).unwrap()),
        );
        let c = _mm512_insertf32x8::<0>(
            z,
            _mm256_loadu_ps(<&[f32; 8]>::try_from(&p2[done..done + 8]).unwrap()),
        );
        let codes = eval16_vec::<IS_QYBR>(t, sp, [a, b, c], inv);
        let mut rgb = _mm512_castsi128_si512(pack16_u8(t, codes[0]));
        rgb = _mm512_inserti32x4::<1>(rgb, pack16_u8(t, codes[1]));
        rgb = _mm512_inserti32x4::<2>(rgb, pack16_u8(t, codes[2]));
        let o = _mm512_permutexvar_epi8(ilv16, rgb);
        let (h0, h1) = out[done * 3..done * 3 + 24].split_at_mut(16);
        _mm_storeu_si128(
            <&mut [u8; 16]>::try_from(h0).unwrap(),
            _mm512_castsi512_si128(o),
        );
        let hi8 = _mm_extract_epi64::<0>(_mm512_extracti32x4_epi32::<1>(o)) as u64;
        h1.copy_from_slice(&hi8.to_ne_bytes());
        done += 8;
    }
    done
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
