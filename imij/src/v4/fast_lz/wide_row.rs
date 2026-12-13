//! Narrowed, fused wide-word row inverses.
//!
//! Each kernel unshuffles the byte-shuffled residual stream directly into
//! channel-interleaved SIMD registers, applies unzigzag, optional west-prefix
//! and north prediction, updates `prev` in interleaved order, unorders the
//! word bits branchlessly, and writes packed little-endian pixels straight to
//! `dst` — eliminating intermediate residual arrays and scalar interleaving.
//!
//! Monomorphs per ISA and word width are limited to four: one channel-agnostic
//! non-prefix kernel (`PRED_NONE`, `PRED_N`) and three `<const CH>` prefix
//! kernels (`CH ∈ {1, 3, 4}` for `PRED_W`, `PRED_GRAD`, and ordered-W).

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use archmage::prelude::*;

use crate::SampleType;

#[inline]
const fn has_prefix(mode: u8) -> bool {
    mode & 1 != 0
}

#[inline]
const fn has_north(mode: u8) -> bool {
    mode & 2 != 0
}

#[inline]
const fn unzigzag32(z: u32) -> u32 {
    (z >> 1) ^ 0u32.wrapping_sub(z & 1)
}

#[inline]
const fn unzigzag64(z: u64) -> u64 {
    (z >> 1) ^ 0u64.wrapping_sub(z & 1)
}

#[inline]
const fn unordered_masks32(sample: SampleType) -> (u32, u32) {
    match sample {
        SampleType::U32 => (0, 0),
        SampleType::I32 => (0, 0x8000_0000),
        SampleType::F32 => (0x7fff_ffff, 0x8000_0000),
        _ => unreachable!(),
    }
}

#[inline]
const fn unordered_masks64(sample: SampleType) -> (u64, u64) {
    match sample {
        SampleType::U64 => (0, 0),
        SampleType::I64 => (0, 0x8000_0000_0000_0000),
        SampleType::F64 => (0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000),
        _ => unreachable!(),
    }
}

#[inline]
fn unordered32(v: u32, sample: SampleType) -> u32 {
    let (fmask, xmask) = unordered_masks32(sample);
    let s = ((v as i32) >> 31) as u32;
    v ^ ((!s & fmask) ^ xmask)
}

#[inline]
fn unordered64(v: u64, sample: SampleType) -> u64 {
    let (fmask, xmask) = unordered_masks64(sample);
    let s = ((v as i64) >> 63) as u64;
    v ^ ((!s & fmask) ^ xmask)
}

#[allow(clippy::too_many_arguments)]
fn inverse_row32_scalar(
    p: [&[u8]; 4],
    mut prev: Option<&mut [u32]>,
    dst: &mut [u8],
    sample: SampleType,
    ch: usize,
    prefix: bool,
    has_north: bool,
    from: usize,
    mut acc: [u32; 4],
) {
    let n = p[0].len();
    debug_assert!(!prefix || from.is_multiple_of(ch));
    let mut c = 0usize;
    for i in from..n {
        let z = u32::from_le_bytes([p[0][i], p[1][i], p[2][i], p[3][i]]);
        let d = unzigzag32(z);
        let mut v = if prefix {
            acc[c] = acc[c].wrapping_add(d);
            acc[c]
        } else {
            d
        };
        if let Some(prev) = prev.as_deref_mut() {
            if has_north {
                v = v.wrapping_add(prev[i]);
            }
            prev[i] = v;
        }
        let u = unordered32(v, sample);
        let off = i * 4;
        dst[off..off + 4].copy_from_slice(&u.to_le_bytes());
        c += 1;
        if c == ch {
            c = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn inverse_row64_scalar(
    p: [&[u8]; 8],
    mut prev: Option<&mut [u64]>,
    dst: &mut [u8],
    sample: SampleType,
    ch: usize,
    prefix: bool,
    has_north: bool,
    from: usize,
    mut acc: [u64; 4],
) {
    let n = p[0].len();
    debug_assert!(!prefix || from.is_multiple_of(ch));
    let mut c = 0usize;
    for i in from..n {
        let z = u64::from_le_bytes([
            p[0][i], p[1][i], p[2][i], p[3][i], p[4][i], p[5][i], p[6][i], p[7][i],
        ]);
        let d = unzigzag64(z);
        let mut v = if prefix {
            acc[c] = acc[c].wrapping_add(d);
            acc[c]
        } else {
            d
        };
        if let Some(prev) = prev.as_deref_mut() {
            if has_north {
                v = v.wrapping_add(prev[i]);
            }
            prev[i] = v;
        }
        let u = unordered64(v, sample);
        let off = i * 8;
        dst[off..off + 8].copy_from_slice(&u.to_le_bytes());
        c += 1;
        if c == ch {
            c = 0;
        }
    }
}

// =============================================================================
// x86-64 AVX2
// =============================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;

    #[attune(wrap, import_intrinsics)]
    fn unshuffle32x16_v3(
        _t: X64V3Token,
        b0: &[u8; 16],
        b1: &[u8; 16],
        b2: &[u8; 16],
        b3: &[u8; 16],
    ) -> (__m256i, __m256i) {
        let b0 = _mm_loadu_si128(b0);
        let b1 = _mm_loadu_si128(b1);
        let b2 = _mm_loadu_si128(b2);
        let b3 = _mm_loadu_si128(b3);
        let lo01 = _mm_unpacklo_epi8(b0, b1);
        let hi01 = _mm_unpackhi_epi8(b0, b1);
        let lo23 = _mm_unpacklo_epi8(b2, b3);
        let hi23 = _mm_unpackhi_epi8(b2, b3);
        let w0 = _mm_unpacklo_epi16(lo01, lo23);
        let w1 = _mm_unpackhi_epi16(lo01, lo23);
        let w2 = _mm_unpacklo_epi16(hi01, hi23);
        let w3 = _mm_unpackhi_epi16(hi01, hi23);
        (_mm256_set_m128i(w1, w0), _mm256_set_m128i(w3, w2))
    }

    #[attune(wrap, import_intrinsics)]
    fn load_unshuffle32x8_v3(_t: X64V3Token, p: [&[u8]; 4], i: usize) -> __m256i {
        let b0 = _mm_cvtsi64_si128(i64::from_le_bytes(
            <[u8; 8]>::try_from(&p[0][i..i + 8]).unwrap(),
        ));
        let b1 = _mm_cvtsi64_si128(i64::from_le_bytes(
            <[u8; 8]>::try_from(&p[1][i..i + 8]).unwrap(),
        ));
        let b2 = _mm_cvtsi64_si128(i64::from_le_bytes(
            <[u8; 8]>::try_from(&p[2][i..i + 8]).unwrap(),
        ));
        let b3 = _mm_cvtsi64_si128(i64::from_le_bytes(
            <[u8; 8]>::try_from(&p[3][i..i + 8]).unwrap(),
        ));
        let lo01 = _mm_unpacklo_epi8(b0, b1);
        let lo23 = _mm_unpacklo_epi8(b2, b3);
        let w0 = _mm_unpacklo_epi16(lo01, lo23);
        let w1 = _mm_unpackhi_epi16(lo01, lo23);
        _mm256_set_m128i(w1, w0)
    }

    #[attune(wrap, import_intrinsics)]
    fn load_unshuffle64x4_v3(_t: X64V3Token, p: [&[u8]; 8], i: usize) -> __m256i {
        let b0 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap(),
        ));
        let b1 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap(),
        ));
        let b2 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap(),
        ));
        let b3 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap(),
        ));
        let b4 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[4][i..i + 4]).unwrap(),
        ));
        let b5 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[5][i..i + 4]).unwrap(),
        ));
        let b6 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[6][i..i + 4]).unwrap(),
        ));
        let b7 = _mm_cvtsi32_si128(i32::from_le_bytes(
            <[u8; 4]>::try_from(&p[7][i..i + 4]).unwrap(),
        ));
        let p01 = _mm_unpacklo_epi8(b0, b1);
        let p23 = _mm_unpacklo_epi8(b2, b3);
        let p45 = _mm_unpacklo_epi8(b4, b5);
        let p67 = _mm_unpacklo_epi8(b6, b7);
        let lo32 = _mm_unpacklo_epi16(p01, p23);
        let hi32 = _mm_unpacklo_epi16(p45, p67);
        let w0 = _mm_unpacklo_epi32(lo32, hi32);
        let w1 = _mm_unpackhi_epi32(lo32, hi32);
        _mm256_set_m128i(w1, w0)
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag32x8_v3(_t: X64V3Token, z: __m256i, zero: __m256i, one: __m256i) -> __m256i {
        let mask = _mm256_sub_epi32(zero, _mm256_and_si256(z, one));
        _mm256_xor_si256(_mm256_srli_epi32::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag64x4_v3(_t: X64V3Token, z: __m256i, zero: __m256i, one: __m256i) -> __m256i {
        let mask = _mm256_sub_epi64(zero, _mm256_and_si256(z, one));
        _mm256_xor_si256(_mm256_srli_epi64::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered32x8_v3(_t: X64V3Token, v: __m256i, fmask: __m256i, xmask: __m256i) -> __m256i {
        let s = _mm256_srai_epi32::<31>(v);
        let flip = _mm256_xor_si256(_mm256_andnot_si256(s, fmask), xmask);
        _mm256_xor_si256(v, flip)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered64x4_v3(
        _t: X64V3Token,
        v: __m256i,
        zero: __m256i,
        fmask: __m256i,
        xmask: __m256i,
    ) -> __m256i {
        let s = _mm256_cmpgt_epi64(zero, v);
        let flip = _mm256_xor_si256(_mm256_andnot_si256(s, fmask), xmask);
        _mm256_xor_si256(v, flip)
    }

    #[attune(wrap, import_intrinsics)]
    fn finish32x8_v3(
        t: X64V3Token,
        v: __m256i,
        prev: Option<&mut [u32]>,
        dst: &mut [u8],
        i: usize,
        has_north: bool,
        fmask: __m256i,
        xmask: __m256i,
    ) {
        let mut v = v;
        if let Some(prev) = prev {
            let pv = <&mut [u32; 8]>::try_from(&mut prev[i..i + 8]).unwrap();
            if has_north {
                v = _mm256_add_epi32(v, _mm256_loadu_si256(&*pv));
            }
            _mm256_storeu_si256(pv, v);
        }
        let out = unordered32x8_v3(t, v, fmask, xmask);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4..i * 4 + 32]).unwrap(),
            out,
        );
    }

    #[attune(wrap, import_intrinsics)]
    fn finish64x4_v3(
        t: X64V3Token,
        v: __m256i,
        prev: Option<&mut [u64]>,
        dst: &mut [u8],
        i: usize,
        has_north: bool,
        zero: __m256i,
        fmask: __m256i,
        xmask: __m256i,
    ) {
        let mut v = v;
        if let Some(prev) = prev {
            let pv = <&mut [u64; 4]>::try_from(&mut prev[i..i + 4]).unwrap();
            if has_north {
                v = _mm256_add_epi64(v, _mm256_loadu_si256(&*pv));
            }
            _mm256_storeu_si256(pv, v);
        }
        let out = unordered64x4_v3(t, v, zero, fmask, xmask);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 8..i * 8 + 32]).unwrap(),
            out,
        );
    }

    #[attune(wrap, import_intrinsics)]
    fn rgb32_prefix4_v3(
        _t: X64V3Token,
        v0: __m128i,
        v1: __m128i,
        v2: __m128i,
        c0: &mut __m128i,
    ) -> (__m128i, __m128i, __m128i) {
        let t0 = _mm_add_epi32(v0, _mm_slli_si128::<12>(v0));
        let out0 = _mm_add_epi32(t0, *c0);
        let c1 = _mm_shuffle_epi32::<0x79>(out0);
        let t1 = _mm_add_epi32(v1, _mm_slli_si128::<12>(v1));
        let out1 = _mm_add_epi32(t1, c1);
        let c2 = _mm_shuffle_epi32::<0x79>(out1);
        let t2 = _mm_add_epi32(v2, _mm_slli_si128::<12>(v2));
        let out2 = _mm_add_epi32(t2, c2);
        *c0 = _mm_shuffle_epi32::<0x79>(out2);
        (out0, out1, out2)
    }

    #[attune(wrap, import_intrinsics)]
    fn rgb64_prefix2_v3(
        _t: X64V3Token,
        v0: __m128i,
        v1: __m128i,
        v2: __m128i,
        c_rg: &mut __m128i,
        c_b: &mut __m128i,
    ) -> (__m128i, __m128i, __m128i) {
        let out0 = _mm_add_epi64(v0, *c_rg);
        let c_br = _mm_unpacklo_epi64(*c_b, out0);
        let out1 = _mm_add_epi64(v1, c_br);
        let c_gb = _mm_alignr_epi8::<8>(out1, out0);
        let out2 = _mm_add_epi64(v2, c_gb);
        *c_rg = _mm_alignr_epi8::<8>(out2, out1);
        *c_b = _mm_unpackhi_epi64(out2, out2);
        (out0, out1, out2)
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_noprefix_v3(
        t: X64V3Token,
        p: [&[u8]; 4],
        prev: &mut [u32],
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
    ) {
        let n = p[0].len();
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let (fm, xm) = unordered_masks32(sample);
        let fmask = _mm256_set1_epi32(fm as i32);
        let xmask = _mm256_set1_epi32(xm as i32);
        let c0 = p[0].as_chunks::<16>().0;
        let c1 = p[1].as_chunks::<16>().0;
        let c2 = p[2].as_chunks::<16>().0;
        let c3 = p[3].as_chunks::<16>().0;
        let cp = prev.as_chunks_mut::<16>().0;
        let cd = dst.as_chunks_mut::<64>().0;
        let blocks = c0
            .len()
            .min(c1.len())
            .min(c2.len())
            .min(c3.len())
            .min(cp.len())
            .min(cd.len());
        if has_north {
            for (((((b0, b1), b2), b3), pv), d) in c0[..blocks]
                .iter()
                .zip(&c1[..blocks])
                .zip(&c2[..blocks])
                .zip(&c3[..blocks])
                .zip(cp[..blocks].iter_mut())
                .zip(cd[..blocks].iter_mut())
            {
                let (z0, z1) = unshuffle32x16_v3(t, b0, b1, b2, b3);
                let v0 = unzigzag32x8_v3(t, z0, zero, one);
                let v1 = unzigzag32x8_v3(t, z1, zero, one);
                let pv2 = pv.as_chunks_mut::<8>().0;
                let r0 = _mm256_add_epi32(v0, _mm256_loadu_si256(&pv2[0]));
                let r1 = _mm256_add_epi32(v1, _mm256_loadu_si256(&pv2[1]));
                _mm256_storeu_si256(&mut pv2[0], r0);
                _mm256_storeu_si256(&mut pv2[1], r1);
                let d2 = d.as_chunks_mut::<32>().0;
                _mm256_storeu_si256(&mut d2[0], unordered32x8_v3(t, r0, fmask, xmask));
                _mm256_storeu_si256(&mut d2[1], unordered32x8_v3(t, r1, fmask, xmask));
            }
        } else {
            for (((((b0, b1), b2), b3), pv), d) in c0[..blocks]
                .iter()
                .zip(&c1[..blocks])
                .zip(&c2[..blocks])
                .zip(&c3[..blocks])
                .zip(cp[..blocks].iter_mut())
                .zip(cd[..blocks].iter_mut())
            {
                let (z0, z1) = unshuffle32x16_v3(t, b0, b1, b2, b3);
                let v0 = unzigzag32x8_v3(t, z0, zero, one);
                let v1 = unzigzag32x8_v3(t, z1, zero, one);
                let pv2 = pv.as_chunks_mut::<8>().0;
                _mm256_storeu_si256(&mut pv2[0], v0);
                _mm256_storeu_si256(&mut pv2[1], v1);
                let d2 = d.as_chunks_mut::<32>().0;
                _mm256_storeu_si256(&mut d2[0], unordered32x8_v3(t, v0, fmask, xmask));
                _mm256_storeu_si256(&mut d2[1], unordered32x8_v3(t, v1, fmask, xmask));
            }
        }
        let mut i = blocks * 16;
        while i + 8 <= n {
            let z = load_unshuffle32x8_v3(t, p, i);
            let v = unzigzag32x8_v3(t, z, zero, one);
            finish32x8_v3(t, v, Some(prev), dst, i, has_north, fmask, xmask);
            i += 8;
        }
        if i < n {
            inverse_row32_scalar(p, Some(prev), dst, sample, 1, false, has_north, i, [0; 4]);
        }
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_prefix_v3<const CH: usize>(
        t: X64V3Token,
        p: [&[u8]; 4],
        prev: Option<&mut [u32]>,
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
        acc0: [u32; 4],
    ) {
        let mut prev = prev;
        let n = p[0].len();
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let (fm, xm) = unordered_masks32(sample);
        let fmask = _mm256_set1_epi32(fm as i32);
        let xmask = _mm256_set1_epi32(xm as i32);
        let mut acc = acc0;
        let mut i = 0;

        if CH == 1 {
            let mut carry = _mm256_set1_epi32(acc[0] as i32);
            let idx7 = _mm256_set1_epi32(7);
            while i + 8 <= n {
                let z = load_unshuffle32x8_v3(t, p, i);
                let mut v = unzigzag32x8_v3(t, z, zero, one);
                v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
                v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
                let lo = _mm256_permute2x128_si256::<0x08>(v, v);
                let cross = _mm256_shuffle_epi32::<0xFF>(lo);
                v = _mm256_add_epi32(v, cross);
                let sum_all = _mm256_permutevar8x32_epi32(v, idx7);
                let out = _mm256_add_epi32(v, carry);
                carry = _mm256_add_epi32(carry, sum_all);
                finish32x8_v3(t, out, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                i += 8;
            }
            acc[0] = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)) as u32;
        } else if CH == 2 {
            let c64 = _mm_set_epi32(acc[1] as i32, acc[0] as i32, acc[1] as i32, acc[0] as i32);
            let mut carry = _mm256_set_m128i(c64, c64);
            while i + 8 <= n {
                let z = load_unshuffle32x8_v3(t, p, i);
                let mut v = unzigzag32x8_v3(t, z, zero, one);
                v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
                let lo = _mm256_permute2x128_si256::<0x08>(v, v);
                let cross = _mm256_shuffle_epi32::<0xEE>(lo);
                v = _mm256_add_epi32(v, cross);
                let sum_all = _mm256_permute4x64_epi64::<0xFF>(v);
                let out = _mm256_add_epi32(v, carry);
                carry = _mm256_add_epi32(carry, sum_all);
                finish32x8_v3(t, out, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                i += 8;
            }
            let mut tmp = [0u32; 4];
            _mm_storeu_si128(&mut tmp, _mm256_castsi256_si128(carry));
            acc = [tmp[0], tmp[1], 0, 0];
        } else if CH == 4 {
            let c128 = _mm_loadu_si128(&acc);
            let mut carry = _mm256_set_m128i(c128, c128);
            let c0 = p[0].as_chunks::<16>().0;
            let c1 = p[1].as_chunks::<16>().0;
            let c2 = p[2].as_chunks::<16>().0;
            let c3 = p[3].as_chunks::<16>().0;
            let cd = dst.as_chunks_mut::<64>().0;
            let base_blocks = c0
                .len()
                .min(c1.len())
                .min(c2.len())
                .min(c3.len())
                .min(cd.len());
            match prev.as_deref_mut() {
                None => {
                    for ((((b0, b1), b2), b3), d) in c0[..base_blocks]
                        .iter()
                        .zip(&c1[..base_blocks])
                        .zip(&c2[..base_blocks])
                        .zip(&c3[..base_blocks])
                        .zip(cd[..base_blocks].iter_mut())
                    {
                        let (z0, z1) = unshuffle32x16_v3(t, b0, b1, b2, b3);
                        let d0 = unzigzag32x8_v3(t, z0, zero, one);
                        let d1 = unzigzag32x8_v3(t, z1, zero, one);
                        let v0 = _mm256_add_epi32(d0, _mm256_permute2x128_si256::<0x08>(d0, d0));
                        let s0 = _mm256_permute2x128_si256::<0x11>(v0, v0);
                        let out0 = _mm256_add_epi32(v0, carry);
                        let c1 = _mm256_add_epi32(carry, s0);
                        let v1 = _mm256_add_epi32(d1, _mm256_permute2x128_si256::<0x08>(d1, d1));
                        let s1 = _mm256_permute2x128_si256::<0x11>(v1, v1);
                        let out1 = _mm256_add_epi32(v1, c1);
                        carry = _mm256_add_epi32(carry, _mm256_add_epi32(s0, s1));
                        let d2 = d.as_chunks_mut::<32>().0;
                        _mm256_storeu_si256(&mut d2[0], unordered32x8_v3(t, out0, fmask, xmask));
                        _mm256_storeu_si256(&mut d2[1], unordered32x8_v3(t, out1, fmask, xmask));
                    }
                    i = base_blocks * 16;
                }
                Some(prev_slice) if has_north => {
                    let cp = prev_slice.as_chunks_mut::<16>().0;
                    let blocks = base_blocks.min(cp.len());
                    for (((((b0, b1), b2), b3), pv), d) in c0[..blocks]
                        .iter()
                        .zip(&c1[..blocks])
                        .zip(&c2[..blocks])
                        .zip(&c3[..blocks])
                        .zip(cp[..blocks].iter_mut())
                        .zip(cd[..blocks].iter_mut())
                    {
                        let (z0, z1) = unshuffle32x16_v3(t, b0, b1, b2, b3);
                        let d0 = unzigzag32x8_v3(t, z0, zero, one);
                        let d1 = unzigzag32x8_v3(t, z1, zero, one);
                        let v0 = _mm256_add_epi32(d0, _mm256_permute2x128_si256::<0x08>(d0, d0));
                        let s0 = _mm256_permute2x128_si256::<0x11>(v0, v0);
                        let out0 = _mm256_add_epi32(v0, carry);
                        let c1 = _mm256_add_epi32(carry, s0);
                        let v1 = _mm256_add_epi32(d1, _mm256_permute2x128_si256::<0x08>(d1, d1));
                        let s1 = _mm256_permute2x128_si256::<0x11>(v1, v1);
                        let out1 = _mm256_add_epi32(v1, c1);
                        carry = _mm256_add_epi32(carry, _mm256_add_epi32(s0, s1));
                        let pv2 = pv.as_chunks_mut::<8>().0;
                        let r0 = _mm256_add_epi32(out0, _mm256_loadu_si256(&pv2[0]));
                        let r1 = _mm256_add_epi32(out1, _mm256_loadu_si256(&pv2[1]));
                        _mm256_storeu_si256(&mut pv2[0], r0);
                        _mm256_storeu_si256(&mut pv2[1], r1);
                        let d2 = d.as_chunks_mut::<32>().0;
                        _mm256_storeu_si256(&mut d2[0], unordered32x8_v3(t, r0, fmask, xmask));
                        _mm256_storeu_si256(&mut d2[1], unordered32x8_v3(t, r1, fmask, xmask));
                    }
                    i = blocks * 16;
                }
                Some(prev_slice) => {
                    let cp = prev_slice.as_chunks_mut::<16>().0;
                    let blocks = base_blocks.min(cp.len());
                    for (((((b0, b1), b2), b3), pv), d) in c0[..blocks]
                        .iter()
                        .zip(&c1[..blocks])
                        .zip(&c2[..blocks])
                        .zip(&c3[..blocks])
                        .zip(cp[..blocks].iter_mut())
                        .zip(cd[..blocks].iter_mut())
                    {
                        let (z0, z1) = unshuffle32x16_v3(t, b0, b1, b2, b3);
                        let d0 = unzigzag32x8_v3(t, z0, zero, one);
                        let d1 = unzigzag32x8_v3(t, z1, zero, one);
                        let v0 = _mm256_add_epi32(d0, _mm256_permute2x128_si256::<0x08>(d0, d0));
                        let s0 = _mm256_permute2x128_si256::<0x11>(v0, v0);
                        let out0 = _mm256_add_epi32(v0, carry);
                        let c1 = _mm256_add_epi32(carry, s0);
                        let v1 = _mm256_add_epi32(d1, _mm256_permute2x128_si256::<0x08>(d1, d1));
                        let s1 = _mm256_permute2x128_si256::<0x11>(v1, v1);
                        let out1 = _mm256_add_epi32(v1, c1);
                        carry = _mm256_add_epi32(carry, _mm256_add_epi32(s0, s1));
                        let pv2 = pv.as_chunks_mut::<8>().0;
                        _mm256_storeu_si256(&mut pv2[0], out0);
                        _mm256_storeu_si256(&mut pv2[1], out1);
                        let d2 = d.as_chunks_mut::<32>().0;
                        _mm256_storeu_si256(&mut d2[0], unordered32x8_v3(t, out0, fmask, xmask));
                        _mm256_storeu_si256(&mut d2[1], unordered32x8_v3(t, out1, fmask, xmask));
                    }
                    i = blocks * 16;
                }
            }
            while i + 8 <= n {
                let z = load_unshuffle32x8_v3(t, p, i);
                let d = unzigzag32x8_v3(t, z, zero, one);
                let p0_hi = _mm256_permute2x128_si256::<0x08>(d, d);
                let v = _mm256_add_epi32(d, p0_hi);
                let sum2 = _mm256_permute2x128_si256::<0x11>(v, v);
                let out = _mm256_add_epi32(v, carry);
                carry = _mm256_add_epi32(carry, sum2);
                finish32x8_v3(t, out, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                i += 8;
            }
            if i + 4 <= n {
                let b0 = _mm_cvtsi32_si128(i32::from_le_bytes(
                    <[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap(),
                ));
                let b1 = _mm_cvtsi32_si128(i32::from_le_bytes(
                    <[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap(),
                ));
                let b2 = _mm_cvtsi32_si128(i32::from_le_bytes(
                    <[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap(),
                ));
                let b3 = _mm_cvtsi32_si128(i32::from_le_bytes(
                    <[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap(),
                ));
                let z = _mm_unpacklo_epi16(_mm_unpacklo_epi8(b0, b1), _mm_unpacklo_epi8(b2, b3));
                let z0 = _mm256_castsi256_si128(zero);
                let o1 = _mm256_castsi256_si128(one);
                let d = _mm_xor_si128(
                    _mm_srli_epi32::<1>(z),
                    _mm_sub_epi32(z0, _mm_and_si128(z, o1)),
                );
                let c128 = _mm_add_epi32(_mm256_castsi256_si128(carry), d);
                carry = _mm256_set_m128i(c128, c128);
                let mut out = c128;
                if let Some(prev) = prev.as_deref_mut() {
                    let pv = <&mut [u32; 4]>::try_from(&mut prev[i..i + 4]).unwrap();
                    if has_north {
                        out = _mm_add_epi32(out, _mm_loadu_si128(&*pv));
                    }
                    _mm_storeu_si128(pv, out);
                }
                let s = _mm_srai_epi32::<31>(out);
                let fm128 = _mm256_castsi256_si128(fmask);
                let xm128 = _mm256_castsi256_si128(xmask);
                let u = _mm_xor_si128(out, _mm_xor_si128(_mm_andnot_si128(s, fm128), xm128));
                _mm_storeu_si128(
                    <&mut [u8; 16]>::try_from(&mut dst[i * 4..i * 4 + 16]).unwrap(),
                    u,
                );
                i += 4;
            }
            _mm_storeu_si128(&mut acc, _mm256_castsi256_si128(carry));
        } else {
            let mut c0 = _mm_set_epi32(acc[0] as i32, acc[2] as i32, acc[1] as i32, acc[0] as i32);
            while i + 24 <= n {
                let d0 = unzigzag32x8_v3(t, load_unshuffle32x8_v3(t, p, i), zero, one);
                let d1 = unzigzag32x8_v3(t, load_unshuffle32x8_v3(t, p, i + 8), zero, one);
                let d2 = unzigzag32x8_v3(t, load_unshuffle32x8_v3(t, p, i + 16), zero, one);
                let (a0, a1, b0) = rgb32_prefix4_v3(
                    t,
                    _mm256_castsi256_si128(d0),
                    _mm256_extracti128_si256::<1>(d0),
                    _mm256_castsi256_si128(d1),
                    &mut c0,
                );
                let (b1, q0, q1) = rgb32_prefix4_v3(
                    t,
                    _mm256_extracti128_si256::<1>(d1),
                    _mm256_castsi256_si128(d2),
                    _mm256_extracti128_si256::<1>(d2),
                    &mut c0,
                );
                finish32x8_v3(
                    t,
                    _mm256_set_m128i(a1, a0),
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x8_v3(
                    t,
                    _mm256_set_m128i(b1, b0),
                    prev.as_deref_mut(),
                    dst,
                    i + 8,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x8_v3(
                    t,
                    _mm256_set_m128i(q1, q0),
                    prev.as_deref_mut(),
                    dst,
                    i + 16,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 24;
            }
            let mut tmp = [0u32; 4];
            _mm_storeu_si128(&mut tmp, c0);
            acc = [tmp[0], tmp[1], tmp[2], 0];
        }

        if i < n {
            inverse_row32_scalar(p, prev, dst, sample, CH, true, has_north, i, acc);
        }
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_noprefix_v3(
        t: X64V3Token,
        p: [&[u8]; 8],
        prev: &mut [u64],
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
    ) {
        let n = p[0].len();
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi64x(1);
        let (fm, xm) = unordered_masks64(sample);
        let fmask = _mm256_set1_epi64x(fm as i64);
        let xmask = _mm256_set1_epi64x(xm as i64);
        let mut i = 0;
        while i + 4 <= n {
            let z = load_unshuffle64x4_v3(t, p, i);
            let v = unzigzag64x4_v3(t, z, zero, one);
            finish64x4_v3(t, v, Some(prev), dst, i, has_north, zero, fmask, xmask);
            i += 4;
        }
        inverse_row64_scalar(p, Some(prev), dst, sample, 1, false, has_north, i, [0; 4]);
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_prefix_v3<const CH: usize>(
        t: X64V3Token,
        p: [&[u8]; 8],
        prev: Option<&mut [u64]>,
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
        acc0: [u64; 4],
    ) {
        let mut prev = prev;
        let n = p[0].len();
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi64x(1);
        let (fm, xm) = unordered_masks64(sample);
        let fmask = _mm256_set1_epi64x(fm as i64);
        let xmask = _mm256_set1_epi64x(xm as i64);
        let mut acc = acc0;
        let mut i = 0;

        if CH == 1 {
            let mut carry = _mm256_set1_epi64x(acc[0] as i64);
            while i + 4 <= n {
                let z = load_unshuffle64x4_v3(t, p, i);
                let mut v = unzigzag64x4_v3(t, z, zero, one);
                v = _mm256_add_epi64(v, _mm256_slli_si256::<8>(v));
                let lo = _mm256_permute2x128_si256::<0x08>(v, v);
                let cross = _mm256_unpackhi_epi64(lo, lo);
                v = _mm256_add_epi64(v, cross);
                let sum_all = _mm256_permute4x64_epi64::<0xFF>(v);
                let out = _mm256_add_epi64(v, carry);
                carry = _mm256_add_epi64(carry, sum_all);
                finish64x4_v3(
                    t,
                    out,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    zero,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            acc[0] = _mm_cvtsi128_si64(_mm256_castsi256_si128(carry)) as u64;
        } else if CH == 2 {
            let c128 = _mm_set_epi64x(acc[1] as i64, acc[0] as i64);
            let mut carry = _mm256_set_m128i(c128, c128);
            while i + 4 <= n {
                let z = load_unshuffle64x4_v3(t, p, i);
                let d = unzigzag64x4_v3(t, z, zero, one);
                let p0_hi = _mm256_permute2x128_si256::<0x08>(d, d);
                let v = _mm256_add_epi64(d, p0_hi);
                let sum2 = _mm256_permute2x128_si256::<0x11>(v, v);
                let out = _mm256_add_epi64(v, carry);
                carry = _mm256_add_epi64(carry, sum2);
                finish64x4_v3(
                    t,
                    out,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    zero,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            let mut tmp = [0u64; 2];
            _mm_storeu_si128(&mut tmp, _mm256_castsi256_si128(carry));
            acc = [tmp[0], tmp[1], 0, 0];
        } else if CH == 4 {
            let mut carry = _mm256_loadu_si256(&acc);
            while i + 4 <= n {
                let z = load_unshuffle64x4_v3(t, p, i);
                let d = unzigzag64x4_v3(t, z, zero, one);
                carry = _mm256_add_epi64(carry, d);
                finish64x4_v3(
                    t,
                    carry,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    zero,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            _mm256_storeu_si256(&mut acc, carry);
        } else {
            let mut c_rg = _mm_set_epi64x(acc[1] as i64, acc[0] as i64);
            let mut c_b = _mm_set1_epi64x(acc[2] as i64);
            while i + 12 <= n {
                let d0 = unzigzag64x4_v3(t, load_unshuffle64x4_v3(t, p, i), zero, one);
                let d1 = unzigzag64x4_v3(t, load_unshuffle64x4_v3(t, p, i + 4), zero, one);
                let d2 = unzigzag64x4_v3(t, load_unshuffle64x4_v3(t, p, i + 8), zero, one);
                let (a0, a1, b0) = rgb64_prefix2_v3(
                    t,
                    _mm256_castsi256_si128(d0),
                    _mm256_extracti128_si256::<1>(d0),
                    _mm256_castsi256_si128(d1),
                    &mut c_rg,
                    &mut c_b,
                );
                let (b1, q0, q1) = rgb64_prefix2_v3(
                    t,
                    _mm256_extracti128_si256::<1>(d1),
                    _mm256_castsi256_si128(d2),
                    _mm256_extracti128_si256::<1>(d2),
                    &mut c_rg,
                    &mut c_b,
                );
                finish64x4_v3(
                    t,
                    _mm256_set_m128i(a1, a0),
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    zero,
                    fmask,
                    xmask,
                );
                finish64x4_v3(
                    t,
                    _mm256_set_m128i(b1, b0),
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    zero,
                    fmask,
                    xmask,
                );
                finish64x4_v3(
                    t,
                    _mm256_set_m128i(q1, q0),
                    prev.as_deref_mut(),
                    dst,
                    i + 8,
                    has_north,
                    zero,
                    fmask,
                    xmask,
                );
                i += 12;
            }
            let mut rg = [0u64; 2];
            _mm_storeu_si128(&mut rg, c_rg);
            acc = [rg[0], rg[1], _mm_cvtsi128_si64(c_b) as u64, 0];
        }

        inverse_row64_scalar(p, prev, dst, sample, CH, true, has_north, i, acc);
    }
}

// =============================================================================
// AArch64 NEON
// =============================================================================

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use super::*;

    #[attune(wrap, import_intrinsics)]
    fn load_unshuffle32x8_neon(_t: NeonToken, p: [&[u8]; 4], i: usize) -> (uint32x4_t, uint32x4_t) {
        let z8 = vdup_n_u8(0);
        let q0 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[0][i..i + 8]).unwrap()), z8);
        let q1 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[1][i..i + 8]).unwrap()), z8);
        let q2 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[2][i..i + 8]).unwrap()), z8);
        let q3 = vcombine_u8(vld1_u8(<&[u8; 8]>::try_from(&p[3][i..i + 8]).unwrap()), z8);
        let lo01 = vreinterpretq_u16_u8(vzip1q_u8(q0, q1));
        let lo23 = vreinterpretq_u16_u8(vzip1q_u8(q2, q3));
        (
            vreinterpretq_u32_u16(vzip1q_u16(lo01, lo23)),
            vreinterpretq_u32_u16(vzip2q_u16(lo01, lo23)),
        )
    }

    #[attune(wrap, import_intrinsics)]
    fn load_unshuffle64x4_neon(_t: NeonToken, p: [&[u8]; 8], i: usize) -> (uint64x2_t, uint64x2_t) {
        let z8 = vdup_n_u8(0);
        let q0 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let q1 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let q2 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let q3 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let q4 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[4][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let q5 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[5][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let q6 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[6][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let q7 = vcombine_u8(
            vcreate_u8(u64::from(u32::from_le_bytes(
                <[u8; 4]>::try_from(&p[7][i..i + 4]).unwrap(),
            ))),
            z8,
        );
        let p01 = vreinterpretq_u16_u8(vzip1q_u8(q0, q1));
        let p23 = vreinterpretq_u16_u8(vzip1q_u8(q2, q3));
        let p45 = vreinterpretq_u16_u8(vzip1q_u8(q4, q5));
        let p67 = vreinterpretq_u16_u8(vzip1q_u8(q6, q7));
        let lo32 = vreinterpretq_u32_u16(vzip1q_u16(p01, p23));
        let hi32 = vreinterpretq_u32_u16(vzip1q_u16(p45, p67));
        (
            vreinterpretq_u64_u32(vzip1q_u32(lo32, hi32)),
            vreinterpretq_u64_u32(vzip2q_u32(lo32, hi32)),
        )
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag32x4_neon(
        _t: NeonToken,
        z: uint32x4_t,
        zero: uint32x4_t,
        one: uint32x4_t,
    ) -> uint32x4_t {
        let mask = vsubq_u32(zero, vandq_u32(z, one));
        veorq_u32(vshrq_n_u32::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag64x2_neon(
        _t: NeonToken,
        z: uint64x2_t,
        zero: uint64x2_t,
        one: uint64x2_t,
    ) -> uint64x2_t {
        let mask = vsubq_u64(zero, vandq_u64(z, one));
        veorq_u64(vshrq_n_u64::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered32x4_neon(
        _t: NeonToken,
        v: uint32x4_t,
        fmask: uint32x4_t,
        xmask: uint32x4_t,
    ) -> uint32x4_t {
        let s = vreinterpretq_u32_s32(vshrq_n_s32::<31>(vreinterpretq_s32_u32(v)));
        let flip = veorq_u32(vbicq_u32(fmask, s), xmask);
        veorq_u32(v, flip)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered64x2_neon(
        _t: NeonToken,
        v: uint64x2_t,
        fmask: uint64x2_t,
        xmask: uint64x2_t,
    ) -> uint64x2_t {
        let s = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(v)));
        let flip = veorq_u64(vbicq_u64(fmask, s), xmask);
        veorq_u64(v, flip)
    }

    #[attune(wrap, import_intrinsics)]
    fn finish32x4_neon(
        t: NeonToken,
        v: uint32x4_t,
        prev: Option<&mut [u32]>,
        dst: &mut [u8],
        i: usize,
        has_north: bool,
        fmask: uint32x4_t,
        xmask: uint32x4_t,
    ) {
        let mut v = v;
        if let Some(prev) = prev {
            let pv = <&mut [u32; 4]>::try_from(&mut prev[i..i + 4]).unwrap();
            if has_north {
                v = vaddq_u32(v, vld1q_u32(&*pv));
            }
            vst1q_u32(pv, v);
        }
        let out = unordered32x4_neon(t, v, fmask, xmask);
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 4..i * 4 + 16]).unwrap(),
            vreinterpretq_u8_u32(out),
        );
    }

    #[attune(wrap, import_intrinsics)]
    fn finish64x2_neon(
        t: NeonToken,
        v: uint64x2_t,
        prev: Option<&mut [u64]>,
        dst: &mut [u8],
        i: usize,
        has_north: bool,
        fmask: uint64x2_t,
        xmask: uint64x2_t,
    ) {
        let mut v = v;
        if let Some(prev) = prev {
            let pv = <&mut [u64; 2]>::try_from(&mut prev[i..i + 2]).unwrap();
            if has_north {
                v = vaddq_u64(v, vld1q_u64(&*pv));
            }
            vst1q_u64(pv, v);
        }
        let out = unordered64x2_neon(t, v, fmask, xmask);
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 8..i * 8 + 16]).unwrap(),
            vreinterpretq_u8_u64(out),
        );
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix32x4_ch1_neon(
        _t: NeonToken,
        v: uint32x4_t,
        zero: uint32x4_t,
        carry: &mut uint32x4_t,
    ) -> uint32x4_t {
        let mut v = v;
        v = vaddq_u32(v, vextq_u32::<3>(zero, v));
        v = vaddq_u32(v, vextq_u32::<2>(zero, v));
        let sum_all = vdupq_laneq_u32::<3>(v);
        let out = vaddq_u32(v, *carry);
        *carry = vaddq_u32(*carry, sum_all);
        out
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix64x2_ch1_neon(
        _t: NeonToken,
        v: uint64x2_t,
        zero: uint64x2_t,
        carry: &mut uint64x2_t,
    ) -> uint64x2_t {
        let mut v = v;
        v = vaddq_u64(v, vextq_u64::<1>(zero, v));
        let sum_all = vdupq_laneq_u64::<1>(v);
        let out = vaddq_u64(v, *carry);
        *carry = vaddq_u64(*carry, sum_all);
        out
    }

    #[attune(wrap, import_intrinsics)]
    fn rgb32_prefix4_neon(
        _t: NeonToken,
        v0: uint32x4_t,
        v1: uint32x4_t,
        v2: uint32x4_t,
        zero: uint32x4_t,
        tbl_1231: uint8x16_t,
        c0: &mut uint32x4_t,
    ) -> (uint32x4_t, uint32x4_t, uint32x4_t) {
        let t0 = vaddq_u32(v0, vextq_u32::<1>(zero, v0));
        let out0 = vaddq_u32(t0, *c0);
        let c1 = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(out0), tbl_1231));
        let t1 = vaddq_u32(v1, vextq_u32::<1>(zero, v1));
        let out1 = vaddq_u32(t1, c1);
        let c2 = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(out1), tbl_1231));
        let t2 = vaddq_u32(v2, vextq_u32::<1>(zero, v2));
        let out2 = vaddq_u32(t2, c2);
        *c0 = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(out2), tbl_1231));
        (out0, out1, out2)
    }

    #[attune(wrap, import_intrinsics)]
    fn rgb64_prefix2_neon(
        _t: NeonToken,
        v0: uint64x2_t,
        v1: uint64x2_t,
        v2: uint64x2_t,
        c_rg: &mut uint64x2_t,
        c_b: &mut uint64x2_t,
    ) -> (uint64x2_t, uint64x2_t, uint64x2_t) {
        let out0 = vaddq_u64(v0, *c_rg);
        let c_br = vzip1q_u64(*c_b, out0);
        let out1 = vaddq_u64(v1, c_br);
        let c_gb = vextq_u64::<1>(out0, out1);
        let out2 = vaddq_u64(v2, c_gb);
        *c_rg = vextq_u64::<1>(out1, out2);
        *c_b = vdupq_laneq_u64::<1>(out2);
        (out0, out1, out2)
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_noprefix_neon(
        t: NeonToken,
        p: [&[u8]; 4],
        prev: &mut [u32],
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
    ) {
        let n = p[0].len();
        let zero = vdupq_n_u32(0);
        let one = vdupq_n_u32(1);
        let (fm, xm) = unordered_masks32(sample);
        let fmask = vdupq_n_u32(fm);
        let xmask = vdupq_n_u32(xm);
        let mut i = 0;
        while i + 8 <= n {
            let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
            let v0 = unzigzag32x4_neon(t, z0, zero, one);
            let v1 = unzigzag32x4_neon(t, z1, zero, one);
            finish32x4_neon(t, v0, Some(prev), dst, i, has_north, fmask, xmask);
            finish32x4_neon(t, v1, Some(prev), dst, i + 4, has_north, fmask, xmask);
            i += 8;
        }
        inverse_row32_scalar(p, Some(prev), dst, sample, 1, false, has_north, i, [0; 4]);
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_prefix_neon<const CH: usize>(
        t: NeonToken,
        p: [&[u8]; 4],
        prev: Option<&mut [u32]>,
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
        acc0: [u32; 4],
    ) {
        let mut prev = prev;
        let n = p[0].len();
        let zero = vdupq_n_u32(0);
        let one = vdupq_n_u32(1);
        let (fm, xm) = unordered_masks32(sample);
        let fmask = vdupq_n_u32(fm);
        let xmask = vdupq_n_u32(xm);
        let mut acc = acc0;
        let mut i = 0;

        if CH == 1 {
            let mut carry = vdupq_n_u32(acc[0]);
            while i + 8 <= n {
                let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
                let out0 =
                    prefix32x4_ch1_neon(t, unzigzag32x4_neon(t, z0, zero, one), zero, &mut carry);
                let out1 =
                    prefix32x4_ch1_neon(t, unzigzag32x4_neon(t, z1, zero, one), zero, &mut carry);
                finish32x4_neon(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_neon(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 8;
            }
            acc[0] = vgetq_lane_u32::<0>(carry);
        } else if CH == 2 {
            let mut carry = vld1q_u32(&[acc[0], acc[1], acc[0], acc[1]]);
            while i + 8 <= n {
                let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
                let d0 = unzigzag32x4_neon(t, z0, zero, one);
                let s0 = vaddq_u32(d0, vextq_u32::<2>(zero, d0));
                let out0 = vaddq_u32(s0, carry);
                let hi0 = vget_high_u32(out0);
                carry = vcombine_u32(hi0, hi0);
                let d1 = unzigzag32x4_neon(t, z1, zero, one);
                let s1 = vaddq_u32(d1, vextq_u32::<2>(zero, d1));
                let out1 = vaddq_u32(s1, carry);
                let hi1 = vget_high_u32(out1);
                carry = vcombine_u32(hi1, hi1);
                finish32x4_neon(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_neon(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 8;
            }
            acc = [vgetq_lane_u32::<0>(carry), vgetq_lane_u32::<1>(carry), 0, 0];
        } else if CH == 4 {
            let mut carry = vld1q_u32(&acc);
            while i + 8 <= n {
                let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
                let d0 = unzigzag32x4_neon(t, z0, zero, one);
                let d1 = unzigzag32x4_neon(t, z1, zero, one);
                carry = vaddq_u32(carry, d0);
                let out0 = carry;
                carry = vaddq_u32(carry, d1);
                let out1 = carry;
                finish32x4_neon(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_neon(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 8;
            }
            vst1q_u32(&mut acc, carry);
        } else {
            let tbl_1231 = vld1q_u8(&[4u8, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7]);
            let mut c0 = vld1q_u32(&[acc[0], acc[1], acc[2], acc[0]]);
            while i + 24 <= n {
                let (z0, z1) = load_unshuffle32x8_neon(t, p, i);
                let (z2, z3) = load_unshuffle32x8_neon(t, p, i + 8);
                let (z4, z5) = load_unshuffle32x8_neon(t, p, i + 16);
                let (o0, o1, o2) = rgb32_prefix4_neon(
                    t,
                    unzigzag32x4_neon(t, z0, zero, one),
                    unzigzag32x4_neon(t, z1, zero, one),
                    unzigzag32x4_neon(t, z2, zero, one),
                    zero,
                    tbl_1231,
                    &mut c0,
                );
                let (o3, o4, o5) = rgb32_prefix4_neon(
                    t,
                    unzigzag32x4_neon(t, z3, zero, one),
                    unzigzag32x4_neon(t, z4, zero, one),
                    unzigzag32x4_neon(t, z5, zero, one),
                    zero,
                    tbl_1231,
                    &mut c0,
                );
                finish32x4_neon(t, o0, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                finish32x4_neon(
                    t,
                    o1,
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_neon(
                    t,
                    o2,
                    prev.as_deref_mut(),
                    dst,
                    i + 8,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_neon(
                    t,
                    o3,
                    prev.as_deref_mut(),
                    dst,
                    i + 12,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_neon(
                    t,
                    o4,
                    prev.as_deref_mut(),
                    dst,
                    i + 16,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_neon(
                    t,
                    o5,
                    prev.as_deref_mut(),
                    dst,
                    i + 20,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 24;
            }
            let mut tmp = [0u32; 4];
            vst1q_u32(&mut tmp, c0);
            acc = [tmp[0], tmp[1], tmp[2], 0];
        }

        if i < n {
            inverse_row32_scalar(p, prev, dst, sample, CH, true, has_north, i, acc);
        }
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_noprefix_neon(
        t: NeonToken,
        p: [&[u8]; 8],
        prev: &mut [u64],
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
    ) {
        let n = p[0].len();
        let zero = vdupq_n_u64(0);
        let one = vdupq_n_u64(1);
        let (fm, xm) = unordered_masks64(sample);
        let fmask = vdupq_n_u64(fm);
        let xmask = vdupq_n_u64(xm);
        let mut i = 0;
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
            let v0 = unzigzag64x2_neon(t, z0, zero, one);
            let v1 = unzigzag64x2_neon(t, z1, zero, one);
            finish64x2_neon(t, v0, Some(prev), dst, i, has_north, fmask, xmask);
            finish64x2_neon(t, v1, Some(prev), dst, i + 2, has_north, fmask, xmask);
            i += 4;
        }
        inverse_row64_scalar(p, Some(prev), dst, sample, 1, false, has_north, i, [0; 4]);
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_prefix_neon<const CH: usize>(
        t: NeonToken,
        p: [&[u8]; 8],
        prev: Option<&mut [u64]>,
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
        acc0: [u64; 4],
    ) {
        let mut prev = prev;
        let n = p[0].len();
        let zero = vdupq_n_u64(0);
        let one = vdupq_n_u64(1);
        let (fm, xm) = unordered_masks64(sample);
        let fmask = vdupq_n_u64(fm);
        let xmask = vdupq_n_u64(xm);
        let mut acc = acc0;
        let mut i = 0;

        if CH == 1 {
            let mut carry = vdupq_n_u64(acc[0]);
            while i + 4 <= n {
                let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
                let out0 =
                    prefix64x2_ch1_neon(t, unzigzag64x2_neon(t, z0, zero, one), zero, &mut carry);
                let out1 =
                    prefix64x2_ch1_neon(t, unzigzag64x2_neon(t, z1, zero, one), zero, &mut carry);
                finish64x2_neon(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_neon(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            acc[0] = vgetq_lane_u64::<0>(carry);
        } else if CH == 2 {
            let mut carry = vld1q_u64(&[acc[0], acc[1]]);
            while i + 4 <= n {
                let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
                carry = vaddq_u64(carry, unzigzag64x2_neon(t, z0, zero, one));
                let out0 = carry;
                carry = vaddq_u64(carry, unzigzag64x2_neon(t, z1, zero, one));
                let out1 = carry;
                finish64x2_neon(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_neon(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            acc = [vgetq_lane_u64::<0>(carry), vgetq_lane_u64::<1>(carry), 0, 0];
        } else if CH == 4 {
            let mut carry0 = vld1q_u64(&[acc[0], acc[1]]);
            let mut carry1 = vld1q_u64(&[acc[2], acc[3]]);
            while i + 4 <= n {
                let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
                carry0 = vaddq_u64(carry0, unzigzag64x2_neon(t, z0, zero, one));
                carry1 = vaddq_u64(carry1, unzigzag64x2_neon(t, z1, zero, one));
                finish64x2_neon(
                    t,
                    carry0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_neon(
                    t,
                    carry1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            let mut lo = [0u64; 2];
            let mut hi = [0u64; 2];
            vst1q_u64(&mut lo, carry0);
            vst1q_u64(&mut hi, carry1);
            acc = [lo[0], lo[1], hi[0], hi[1]];
        } else {
            let mut c_rg = vld1q_u64(&[acc[0], acc[1]]);
            let mut c_b = vdupq_n_u64(acc[2]);
            while i + 12 <= n {
                let (z0, z1) = load_unshuffle64x4_neon(t, p, i);
                let (z2, z3) = load_unshuffle64x4_neon(t, p, i + 4);
                let (z4, z5) = load_unshuffle64x4_neon(t, p, i + 8);
                let (o0, o1, o2) = rgb64_prefix2_neon(
                    t,
                    unzigzag64x2_neon(t, z0, zero, one),
                    unzigzag64x2_neon(t, z1, zero, one),
                    unzigzag64x2_neon(t, z2, zero, one),
                    &mut c_rg,
                    &mut c_b,
                );
                let (o3, o4, o5) = rgb64_prefix2_neon(
                    t,
                    unzigzag64x2_neon(t, z3, zero, one),
                    unzigzag64x2_neon(t, z4, zero, one),
                    unzigzag64x2_neon(t, z5, zero, one),
                    &mut c_rg,
                    &mut c_b,
                );
                finish64x2_neon(t, o0, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                finish64x2_neon(
                    t,
                    o1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_neon(
                    t,
                    o2,
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_neon(
                    t,
                    o3,
                    prev.as_deref_mut(),
                    dst,
                    i + 6,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_neon(
                    t,
                    o4,
                    prev.as_deref_mut(),
                    dst,
                    i + 8,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_neon(
                    t,
                    o5,
                    prev.as_deref_mut(),
                    dst,
                    i + 10,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 12;
            }
            let mut rg = [0u64; 2];
            vst1q_u64(&mut rg, c_rg);
            acc = [rg[0], rg[1], vgetq_lane_u64::<0>(c_b), 0];
        }

        inverse_row64_scalar(p, prev, dst, sample, CH, true, has_north, i, acc);
    }
}

// =============================================================================
// WASM simd128
// =============================================================================

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::*;

    #[attune(wrap, import_intrinsics)]
    fn load_unshuffle32x4_wasm(_t: Wasm128Token, p: [&[u8]; 4], i: usize) -> v128 {
        let b0 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b1 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b2 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b3 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let lo01 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
        let lo23 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(lo01, lo23)
    }

    #[attune(wrap, import_intrinsics)]
    fn load_unshuffle64x4_wasm(_t: Wasm128Token, p: [&[u8]; 8], i: usize) -> (v128, v128) {
        let b0 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[0][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b1 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[1][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b2 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[2][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b3 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[3][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b4 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[4][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b5 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[5][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b6 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[6][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let b7 = u32x4(
            u32::from_le_bytes(<[u8; 4]>::try_from(&p[7][i..i + 4]).unwrap()),
            0,
            0,
            0,
        );
        let p01 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
        let p23 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
        let p45 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b4, b5);
        let p67 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b6, b7);
        let lo32 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p01, p23);
        let hi32 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p45, p67);
        (
            i32x4_shuffle::<0, 4, 1, 5>(lo32, hi32),
            i32x4_shuffle::<2, 6, 3, 7>(lo32, hi32),
        )
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag32x4_wasm(_t: Wasm128Token, z: v128, one: v128) -> v128 {
        v128_xor(u32x4_shr(z, 1), i32x4_neg(v128_and(z, one)))
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag64x2_wasm(_t: Wasm128Token, z: v128, one: v128) -> v128 {
        v128_xor(u64x2_shr(z, 1), i64x2_neg(v128_and(z, one)))
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered32x4_wasm(_t: Wasm128Token, v: v128, fmask: v128, xmask: v128) -> v128 {
        let s = i32x4_shr(v, 31);
        let flip = v128_xor(v128_andnot(fmask, s), xmask);
        v128_xor(v, flip)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered64x2_wasm(_t: Wasm128Token, v: v128, fmask: v128, xmask: v128) -> v128 {
        let s = i64x2_shr(v, 63);
        let flip = v128_xor(v128_andnot(fmask, s), xmask);
        v128_xor(v, flip)
    }

    #[attune(wrap, import_intrinsics)]
    fn finish32x4_wasm(
        t: Wasm128Token,
        v: v128,
        prev: Option<&mut [u32]>,
        dst: &mut [u8],
        i: usize,
        has_north: bool,
        fmask: v128,
        xmask: v128,
    ) {
        let mut v = v;
        if let Some(prev) = prev {
            let pv = <&mut [u32; 4]>::try_from(&mut prev[i..i + 4]).unwrap();
            if has_north {
                v = i32x4_add(v, v128_load(&*pv));
            }
            v128_store(pv, v);
        }
        let out = unordered32x4_wasm(t, v, fmask, xmask);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[i * 4..i * 4 + 16]).unwrap(),
            out,
        );
    }

    #[attune(wrap, import_intrinsics)]
    fn finish64x2_wasm(
        t: Wasm128Token,
        v: v128,
        prev: Option<&mut [u64]>,
        dst: &mut [u8],
        i: usize,
        has_north: bool,
        fmask: v128,
        xmask: v128,
    ) {
        let mut v = v;
        if let Some(prev) = prev {
            let pv = <&mut [u64; 2]>::try_from(&mut prev[i..i + 2]).unwrap();
            if has_north {
                v = i64x2_add(v, v128_load(&*pv));
            }
            v128_store(pv, v);
        }
        let out = unordered64x2_wasm(t, v, fmask, xmask);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[i * 8..i * 8 + 16]).unwrap(),
            out,
        );
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix64x2_ch1_wasm(_t: Wasm128Token, v: v128, zero: v128, carry: &mut v128) -> v128 {
        let mut v = v;
        v = i64x2_add(v, i64x2_shuffle::<2, 0>(v, zero));
        let sum_all = i64x2_shuffle::<1, 1>(v, v);
        let out = i64x2_add(v, *carry);
        *carry = i64x2_add(*carry, sum_all);
        out
    }

    #[attune(wrap, import_intrinsics)]
    fn rgb64_prefix2_wasm(
        _t: Wasm128Token,
        v0: v128,
        v1: v128,
        v2: v128,
        c_rg: &mut v128,
        c_b: &mut v128,
    ) -> (v128, v128, v128) {
        let out0 = i64x2_add(v0, *c_rg);
        let c_br = i64x2_shuffle::<0, 2>(*c_b, out0);
        let out1 = i64x2_add(v1, c_br);
        let c_gb = i64x2_shuffle::<1, 2>(out0, out1);
        let out2 = i64x2_add(v2, c_gb);
        *c_rg = i64x2_shuffle::<1, 2>(out1, out2);
        *c_b = i64x2_shuffle::<1, 1>(out2, out2);
        (out0, out1, out2)
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_noprefix_wasm(
        t: Wasm128Token,
        p: [&[u8]; 4],
        prev: &mut [u32],
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
    ) {
        let n = p[0].len();
        let one = u32x4_splat(1);
        let (fm, xm) = unordered_masks32(sample);
        let fmask = u32x4_splat(fm);
        let xmask = u32x4_splat(xm);
        let mut i = 0;
        while i + 4 <= n {
            let z = load_unshuffle32x4_wasm(t, p, i);
            let v = unzigzag32x4_wasm(t, z, one);
            finish32x4_wasm(t, v, Some(prev), dst, i, has_north, fmask, xmask);
            i += 4;
        }
        inverse_row32_scalar(p, Some(prev), dst, sample, 1, false, has_north, i, [0; 4]);
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_prefix_wasm<const CH: usize>(
        t: Wasm128Token,
        p: [&[u8]; 4],
        prev: Option<&mut [u32]>,
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
        acc0: [u32; 4],
    ) {
        let mut prev = prev;
        let n = p[0].len();
        let zero = u32x4_splat(0);
        let one = u32x4_splat(1);
        let (fm, xm) = unordered_masks32(sample);
        let fmask = u32x4_splat(fm);
        let xmask = u32x4_splat(xm);
        let mut acc = acc0;
        let mut i = 0;

        if CH == 1 {
            let mut carry = u32x4_splat(acc[0]);
            while i + 4 <= n {
                let mut v = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
                v = i32x4_add(v, i32x4_shuffle::<4, 0, 1, 2>(v, zero));
                v = i32x4_add(v, i32x4_shuffle::<4, 5, 0, 1>(v, zero));
                let sum_all = i32x4_shuffle::<3, 3, 3, 3>(v, v);
                let out = i32x4_add(v, carry);
                carry = i32x4_add(carry, sum_all);
                finish32x4_wasm(t, out, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                i += 4;
            }
            acc[0] = u32x4_extract_lane::<0>(carry);
        } else if CH == 2 {
            let mut carry = u32x4(acc[0], acc[1], acc[0], acc[1]);
            while i + 4 <= n {
                let d = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
                let v = i32x4_add(d, i32x4_shuffle::<4, 5, 0, 1>(d, zero));
                let out = i32x4_add(v, carry);
                carry = i32x4_shuffle::<2, 3, 2, 3>(out, out);
                finish32x4_wasm(t, out, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                i += 4;
            }
            acc = [
                u32x4_extract_lane::<0>(carry),
                u32x4_extract_lane::<1>(carry),
                0,
                0,
            ];
        } else if CH == 4 {
            let mut carry = v128_load(&acc);
            while i + 4 <= n {
                let d = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
                carry = i32x4_add(carry, d);
                finish32x4_wasm(
                    t,
                    carry,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            v128_store(&mut acc, carry);
        } else {
            let mut c0 = u32x4(acc[0], acc[1], acc[2], acc[0]);
            while i + 12 <= n {
                let v0 = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i), one);
                let v1 = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i + 4), one);
                let v2 = unzigzag32x4_wasm(t, load_unshuffle32x4_wasm(t, p, i + 8), one);
                let t0 = i32x4_add(v0, i32x4_shuffle::<4, 4, 4, 0>(v0, zero));
                let out0 = i32x4_add(t0, c0);
                let c1 = i32x4_shuffle::<1, 2, 3, 1>(out0, out0);
                let t1 = i32x4_add(v1, i32x4_shuffle::<4, 4, 4, 0>(v1, zero));
                let out1 = i32x4_add(t1, c1);
                let c2 = i32x4_shuffle::<1, 2, 3, 1>(out1, out1);
                let t2 = i32x4_add(v2, i32x4_shuffle::<4, 4, 4, 0>(v2, zero));
                let out2 = i32x4_add(t2, c2);
                c0 = i32x4_shuffle::<1, 2, 3, 1>(out2, out2);
                finish32x4_wasm(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_wasm(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    fmask,
                    xmask,
                );
                finish32x4_wasm(
                    t,
                    out2,
                    prev.as_deref_mut(),
                    dst,
                    i + 8,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 12;
            }
            let mut tmp = [0u32; 4];
            v128_store(&mut tmp, c0);
            acc = [tmp[0], tmp[1], tmp[2], 0];
        }

        if i < n {
            inverse_row32_scalar(p, prev, dst, sample, CH, true, has_north, i, acc);
        }
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_noprefix_wasm(
        t: Wasm128Token,
        p: [&[u8]; 8],
        prev: &mut [u64],
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
    ) {
        let n = p[0].len();
        let one = u64x2_splat(1);
        let (fm, xm) = unordered_masks64(sample);
        let fmask = u64x2_splat(fm);
        let xmask = u64x2_splat(xm);
        let mut i = 0;
        while i + 4 <= n {
            let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
            let v0 = unzigzag64x2_wasm(t, z0, one);
            let v1 = unzigzag64x2_wasm(t, z1, one);
            finish64x2_wasm(t, v0, Some(prev), dst, i, has_north, fmask, xmask);
            finish64x2_wasm(t, v1, Some(prev), dst, i + 2, has_north, fmask, xmask);
            i += 4;
        }
        inverse_row64_scalar(p, Some(prev), dst, sample, 1, false, has_north, i, [0; 4]);
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_prefix_wasm<const CH: usize>(
        t: Wasm128Token,
        p: [&[u8]; 8],
        prev: Option<&mut [u64]>,
        dst: &mut [u8],
        sample: SampleType,
        has_north: bool,
        acc0: [u64; 4],
    ) {
        let mut prev = prev;
        let n = p[0].len();
        let zero = u64x2_splat(0);
        let one = u64x2_splat(1);
        let (fm, xm) = unordered_masks64(sample);
        let fmask = u64x2_splat(fm);
        let xmask = u64x2_splat(xm);
        let mut acc = acc0;
        let mut i = 0;

        if CH == 1 {
            let mut carry = u64x2_splat(acc[0]);
            while i + 4 <= n {
                let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
                let out0 = prefix64x2_ch1_wasm(t, unzigzag64x2_wasm(t, z0, one), zero, &mut carry);
                let out1 = prefix64x2_ch1_wasm(t, unzigzag64x2_wasm(t, z1, one), zero, &mut carry);
                finish64x2_wasm(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_wasm(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            acc[0] = u64x2_extract_lane::<0>(carry);
        } else if CH == 2 {
            let mut carry = u64x2(acc[0], acc[1]);
            while i + 4 <= n {
                let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
                carry = i64x2_add(carry, unzigzag64x2_wasm(t, z0, one));
                let out0 = carry;
                carry = i64x2_add(carry, unzigzag64x2_wasm(t, z1, one));
                let out1 = carry;
                finish64x2_wasm(
                    t,
                    out0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_wasm(
                    t,
                    out1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            acc = [
                u64x2_extract_lane::<0>(carry),
                u64x2_extract_lane::<1>(carry),
                0,
                0,
            ];
        } else if CH == 4 {
            let mut carry0 = u64x2(acc[0], acc[1]);
            let mut carry1 = u64x2(acc[2], acc[3]);
            while i + 4 <= n {
                let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
                carry0 = i64x2_add(carry0, unzigzag64x2_wasm(t, z0, one));
                carry1 = i64x2_add(carry1, unzigzag64x2_wasm(t, z1, one));
                finish64x2_wasm(
                    t,
                    carry0,
                    prev.as_deref_mut(),
                    dst,
                    i,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_wasm(
                    t,
                    carry1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 4;
            }
            let mut lo = [0u64; 2];
            let mut hi = [0u64; 2];
            v128_store(&mut lo, carry0);
            v128_store(&mut hi, carry1);
            acc = [lo[0], lo[1], hi[0], hi[1]];
        } else {
            let mut c_rg = u64x2(acc[0], acc[1]);
            let mut c_b = u64x2_splat(acc[2]);
            while i + 12 <= n {
                let (z0, z1) = load_unshuffle64x4_wasm(t, p, i);
                let (z2, z3) = load_unshuffle64x4_wasm(t, p, i + 4);
                let (z4, z5) = load_unshuffle64x4_wasm(t, p, i + 8);
                let (o0, o1, o2) = rgb64_prefix2_wasm(
                    t,
                    unzigzag64x2_wasm(t, z0, one),
                    unzigzag64x2_wasm(t, z1, one),
                    unzigzag64x2_wasm(t, z2, one),
                    &mut c_rg,
                    &mut c_b,
                );
                let (o3, o4, o5) = rgb64_prefix2_wasm(
                    t,
                    unzigzag64x2_wasm(t, z3, one),
                    unzigzag64x2_wasm(t, z4, one),
                    unzigzag64x2_wasm(t, z5, one),
                    &mut c_rg,
                    &mut c_b,
                );
                finish64x2_wasm(t, o0, prev.as_deref_mut(), dst, i, has_north, fmask, xmask);
                finish64x2_wasm(
                    t,
                    o1,
                    prev.as_deref_mut(),
                    dst,
                    i + 2,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_wasm(
                    t,
                    o2,
                    prev.as_deref_mut(),
                    dst,
                    i + 4,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_wasm(
                    t,
                    o3,
                    prev.as_deref_mut(),
                    dst,
                    i + 6,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_wasm(
                    t,
                    o4,
                    prev.as_deref_mut(),
                    dst,
                    i + 8,
                    has_north,
                    fmask,
                    xmask,
                );
                finish64x2_wasm(
                    t,
                    o5,
                    prev.as_deref_mut(),
                    dst,
                    i + 10,
                    has_north,
                    fmask,
                    xmask,
                );
                i += 12;
            }
            let mut rg = [0u64; 2];
            v128_store(&mut rg, c_rg);
            acc = [rg[0], rg[1], u64x2_extract_lane::<0>(c_b), 0];
        }

        inverse_row64_scalar(p, prev, dst, sample, CH, true, has_north, i, acc);
    }
}

// =============================================================================
// Dispatch
// =============================================================================

fn inverse_row32_noprefix(
    p: [&[u8]; 4],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row32_noprefix_v3(t, p, prev, dst, sample, has_north);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row32_noprefix_neon(t, p, prev, dst, sample, has_north);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row32_noprefix_wasm(t, p, prev, dst, sample, has_north);
    }
    inverse_row32_scalar(p, Some(prev), dst, sample, 1, false, has_north, 0, [0; 4]);
}

fn inverse_row32_prefix<const CH: usize>(
    p: [&[u8]; 4],
    prev: Option<&mut [u32]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row32_prefix_v3::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row32_prefix_neon::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row32_prefix_wasm::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    inverse_row32_scalar(p, prev, dst, sample, CH, true, has_north, 0, acc0);
}

fn inverse_row64_noprefix(
    p: [&[u8]; 8],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row64_noprefix_v3(t, p, prev, dst, sample, has_north);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row64_noprefix_neon(t, p, prev, dst, sample, has_north);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row64_noprefix_wasm(t, p, prev, dst, sample, has_north);
    }
    inverse_row64_scalar(p, Some(prev), dst, sample, 1, false, has_north, 0, [0; 4]);
}

fn inverse_row64_prefix<const CH: usize>(
    p: [&[u8]; 8],
    prev: Option<&mut [u64]>,
    dst: &mut [u8],
    sample: SampleType,
    has_north: bool,
    acc0: [u64; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row64_prefix_v3::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(t) = NeonToken::summon() {
        return neon::inverse_row64_prefix_neon::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row64_prefix_wasm::<CH>(t, p, prev, dst, sample, has_north, acc0);
    }
    inverse_row64_scalar(p, prev, dst, sample, CH, true, has_north, 0, acc0);
}

/// Fused planar per-row inverse for 32-bit byte-shuffled words.
pub(crate) fn planar_row32<const CH: usize>(
    mode: u8,
    p: [&[u8]; 4],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
) {
    if has_prefix(mode) {
        inverse_row32_prefix::<CH>(p, Some(prev), dst, sample, has_north(mode), [0; 4]);
    } else {
        inverse_row32_noprefix(p, prev, dst, sample, has_north(mode));
    }
}

/// Fused planar per-row inverse for 64-bit byte-shuffled words.
pub(crate) fn planar_row64<const CH: usize>(
    mode: u8,
    p: [&[u8]; 8],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
) {
    if has_prefix(mode) {
        inverse_row64_prefix::<CH>(p, Some(prev), dst, sample, has_north(mode), [0; 4]);
    } else {
        inverse_row64_noprefix(p, prev, dst, sample, has_north(mode));
    }
}

/// Fused ordered-W row inverse for 32-bit byte-shuffled words.
/// Column 0 predicts from north (zero on the first row) using only `[u32; 4]`;
/// remaining columns run the west-prefix kernel with no row-scratch writes.
pub(crate) fn ordered_row32<const CH: usize>(
    p: [&[u8]; 4],
    col0_prev: &mut [u32; 4],
    dst: &mut [u8],
    sample: SampleType,
    first_row: bool,
) {
    let n = p[0].len();
    if n < CH {
        return;
    }
    let mut acc = [0u32; 4];
    for c in 0..CH {
        let z = u32::from_le_bytes([p[0][c], p[1][c], p[2][c], p[3][c]]);
        let pred = if first_row { 0 } else { col0_prev[c] };
        let v = pred.wrapping_add(unzigzag32(z));
        col0_prev[c] = v;
        acc[c] = v;
        let u = unordered32(v, sample);
        dst[c * 4..c * 4 + 4].copy_from_slice(&u.to_le_bytes());
    }
    if n == CH {
        return;
    }
    let p_tail: [&[u8]; 4] = core::array::from_fn(|k| &p[k][CH..]);
    inverse_row32_prefix::<CH>(p_tail, None, &mut dst[CH * 4..], sample, false, acc);
}

/// Fused ordered-W row inverse for 64-bit byte-shuffled words.
pub(crate) fn ordered_row64<const CH: usize>(
    p: [&[u8]; 8],
    col0_prev: &mut [u64; 4],
    dst: &mut [u8],
    sample: SampleType,
    first_row: bool,
) {
    let n = p[0].len();
    if n < CH {
        return;
    }
    let mut acc = [0u64; 4];
    for c in 0..CH {
        let z = u64::from_le_bytes([
            p[0][c], p[1][c], p[2][c], p[3][c], p[4][c], p[5][c], p[6][c], p[7][c],
        ]);
        let pred = if first_row { 0 } else { col0_prev[c] };
        let v = pred.wrapping_add(unzigzag64(z));
        col0_prev[c] = v;
        acc[c] = v;
        let u = unordered64(v, sample);
        dst[c * 8..c * 8 + 8].copy_from_slice(&u.to_le_bytes());
    }
    if n == CH {
        return;
    }
    let p_tail: [&[u8]; 8] = core::array::from_fn(|k| &p[k][CH..]);
    inverse_row64_prefix::<CH>(p_tail, None, &mut dst[CH * 8..], sample, false, acc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    const WIDTHS: &[usize] = &[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 127, 128, 129,
        255, 1000,
    ];

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed >> 12;
        *seed ^= *seed << 25;
        *seed ^= *seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn planes32(p: &[Vec<u8>; 4]) -> [&[u8]; 4] {
        core::array::from_fn(|k| p[k].as_slice())
    }

    fn planes64(p: &[Vec<u8>; 8]) -> [&[u8]; 8] {
        core::array::from_fn(|k| p[k].as_slice())
    }

    fn gen_planes<const B: usize>(n: usize, s: &mut u64) -> [Vec<u8>; B] {
        core::array::from_fn(|_| (0..n).map(|_| (rng(s) >> 24) as u8).collect())
    }

    struct PlanarCase32 {
        planes: [Vec<u8>; 4],
        prev0: Vec<u32>,
        want_prev: Vec<u32>,
        want_dst: Vec<u8>,
        sample: SampleType,
    }

    struct PlanarCase64 {
        planes: [Vec<u8>; 8],
        prev0: Vec<u64>,
        want_prev: Vec<u64>,
        want_dst: Vec<u8>,
        sample: SampleType,
    }

    struct OrderedCase32 {
        planes: [Vec<u8>; 4],
        col0_in: [u32; 4],
        want_col0: [u32; 4],
        want_dst: Vec<u8>,
        first_row: bool,
        sample: SampleType,
    }

    struct OrderedCase64 {
        planes: [Vec<u8>; 8],
        col0_in: [u64; 4],
        want_col0: [u64; 4],
        want_dst: Vec<u8>,
        first_row: bool,
        sample: SampleType,
    }

    fn make_planar32<const CH: usize>(
        mode: u8,
        sample: SampleType,
        seed: u64,
    ) -> Vec<PlanarCase32> {
        let mut s = seed;
        WIDTHS
            .iter()
            .map(|&width| {
                let n = width * CH;
                let planes = gen_planes::<4>(n, &mut s);
                let prev0: Vec<u32> = (0..n).map(|_| rng(&mut s) as u32).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; n * 4];
                inverse_row32_scalar(
                    planes32(&planes),
                    Some(&mut want_prev),
                    &mut want_dst,
                    sample,
                    CH,
                    has_prefix(mode),
                    has_north(mode),
                    0,
                    [0; 4],
                );
                PlanarCase32 {
                    planes,
                    prev0,
                    want_prev,
                    want_dst,
                    sample,
                }
            })
            .collect()
    }

    fn make_planar64<const CH: usize>(
        mode: u8,
        sample: SampleType,
        seed: u64,
    ) -> Vec<PlanarCase64> {
        let mut s = seed;
        WIDTHS
            .iter()
            .map(|&width| {
                let n = width * CH;
                let planes = gen_planes::<8>(n, &mut s);
                let prev0: Vec<u64> = (0..n).map(|_| rng(&mut s)).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; n * 8];
                inverse_row64_scalar(
                    planes64(&planes),
                    Some(&mut want_prev),
                    &mut want_dst,
                    sample,
                    CH,
                    has_prefix(mode),
                    has_north(mode),
                    0,
                    [0; 4],
                );
                PlanarCase64 {
                    planes,
                    prev0,
                    want_prev,
                    want_dst,
                    sample,
                }
            })
            .collect()
    }

    fn ordered_ref32<const CH: usize>(
        p: [&[u8]; 4],
        col0: &mut [u32; 4],
        dst: &mut [u8],
        sample: SampleType,
        first_row: bool,
    ) {
        let mut acc = [0u32; 4];
        for c in 0..CH {
            let z = u32::from_le_bytes([p[0][c], p[1][c], p[2][c], p[3][c]]);
            let pred = if first_row { 0 } else { col0[c] };
            let v = pred.wrapping_add(unzigzag32(z));
            col0[c] = v;
            acc[c] = v;
            dst[c * 4..c * 4 + 4].copy_from_slice(&unordered32(v, sample).to_le_bytes());
        }
        let n = p[0].len();
        if n > CH {
            let p_tail: [&[u8]; 4] = core::array::from_fn(|k| &p[k][CH..]);
            inverse_row32_scalar(
                p_tail,
                None,
                &mut dst[CH * 4..],
                sample,
                CH,
                true,
                false,
                0,
                acc,
            );
        }
    }

    fn ordered_ref64<const CH: usize>(
        p: [&[u8]; 8],
        col0: &mut [u64; 4],
        dst: &mut [u8],
        sample: SampleType,
        first_row: bool,
    ) {
        let mut acc = [0u64; 4];
        for c in 0..CH {
            let z = u64::from_le_bytes([
                p[0][c], p[1][c], p[2][c], p[3][c], p[4][c], p[5][c], p[6][c], p[7][c],
            ]);
            let pred = if first_row { 0 } else { col0[c] };
            let v = pred.wrapping_add(unzigzag64(z));
            col0[c] = v;
            acc[c] = v;
            dst[c * 8..c * 8 + 8].copy_from_slice(&unordered64(v, sample).to_le_bytes());
        }
        let n = p[0].len();
        if n > CH {
            let p_tail: [&[u8]; 8] = core::array::from_fn(|k| &p[k][CH..]);
            inverse_row64_scalar(
                p_tail,
                None,
                &mut dst[CH * 8..],
                sample,
                CH,
                true,
                false,
                0,
                acc,
            );
        }
    }

    fn make_ordered32<const CH: usize>(sample: SampleType, seed: u64) -> Vec<OrderedCase32> {
        let mut s = seed;
        let mut out = Vec::new();
        for &width in WIDTHS {
            for first_row in [true, false] {
                let n = width * CH;
                let planes = gen_planes::<4>(n, &mut s);
                let col0_in = core::array::from_fn(|_| rng(&mut s) as u32);
                let mut want_col0 = col0_in;
                let mut want_dst = vec![0u8; n * 4];
                ordered_ref32::<CH>(
                    planes32(&planes),
                    &mut want_col0,
                    &mut want_dst,
                    sample,
                    first_row,
                );
                out.push(OrderedCase32 {
                    planes,
                    col0_in,
                    want_col0,
                    want_dst,
                    first_row,
                    sample,
                });
            }
        }
        out
    }

    fn make_ordered64<const CH: usize>(sample: SampleType, seed: u64) -> Vec<OrderedCase64> {
        let mut s = seed;
        let mut out = Vec::new();
        for &width in WIDTHS {
            for first_row in [true, false] {
                let n = width * CH;
                let planes = gen_planes::<8>(n, &mut s);
                let col0_in = core::array::from_fn(|_| rng(&mut s));
                let mut want_col0 = col0_in;
                let mut want_dst = vec![0u8; n * 8];
                ordered_ref64::<CH>(
                    planes64(&planes),
                    &mut want_col0,
                    &mut want_dst,
                    sample,
                    first_row,
                );
                out.push(OrderedCase64 {
                    planes,
                    col0_in,
                    want_col0,
                    want_dst,
                    first_row,
                    sample,
                });
            }
        }
        out
    }

    fn check_planar32<const CH: usize>(
        mode: u8,
        cases: &[PlanarCase32],
        perm: &dyn core::fmt::Display,
    ) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            planar_row32::<CH>(
                mode,
                planes32(&case.planes),
                &mut prev,
                &mut dst,
                case.sample,
            );
            assert_eq!(
                prev, case.want_prev,
                "u32 {:?} CH{CH} P{mode} case{i} prev {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "u32 {:?} CH{CH} P{mode} case{i} dst {perm}",
                case.sample
            );
        }
    }

    fn check_planar64<const CH: usize>(
        mode: u8,
        cases: &[PlanarCase64],
        perm: &dyn core::fmt::Display,
    ) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            planar_row64::<CH>(
                mode,
                planes64(&case.planes),
                &mut prev,
                &mut dst,
                case.sample,
            );
            assert_eq!(
                prev, case.want_prev,
                "u64 {:?} CH{CH} P{mode} case{i} prev {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "u64 {:?} CH{CH} P{mode} case{i} dst {perm}",
                case.sample
            );
        }
    }

    fn check_ordered32<const CH: usize>(cases: &[OrderedCase32], perm: &dyn core::fmt::Display) {
        for (i, case) in cases.iter().enumerate() {
            let mut col0 = case.col0_in;
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            ordered_row32::<CH>(
                planes32(&case.planes),
                &mut col0,
                &mut dst,
                case.sample,
                case.first_row,
            );
            assert_eq!(
                col0, case.want_col0,
                "ordered u32 {:?} CH{CH} case{i} col0 {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "ordered u32 {:?} CH{CH} case{i} dst {perm}",
                case.sample
            );
        }
    }

    fn check_ordered64<const CH: usize>(cases: &[OrderedCase64], perm: &dyn core::fmt::Display) {
        for (i, case) in cases.iter().enumerate() {
            let mut col0 = case.col0_in;
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            ordered_row64::<CH>(
                planes64(&case.planes),
                &mut col0,
                &mut dst,
                case.sample,
                case.first_row,
            );
            assert_eq!(
                col0, case.want_col0,
                "ordered u64 {:?} CH{CH} case{i} col0 {perm}",
                case.sample
            );
            assert_eq!(
                dst, case.want_dst,
                "ordered u64 {:?} CH{CH} case{i} dst {perm}",
                case.sample
            );
        }
    }

    #[test]
    fn fused_rows_match_scalar_all_types_widths_and_tiers() {
        let samples32 = [SampleType::U32, SampleType::I32, SampleType::F32];
        let samples64 = [SampleType::U64, SampleType::I64, SampleType::F64];

        let mut p32: Vec<(
            u8,
            Vec<PlanarCase32>,
            Vec<PlanarCase32>,
            Vec<PlanarCase32>,
            Vec<PlanarCase32>,
        )> = Vec::new();
        let mut p64: Vec<(
            u8,
            Vec<PlanarCase64>,
            Vec<PlanarCase64>,
            Vec<PlanarCase64>,
            Vec<PlanarCase64>,
        )> = Vec::new();
        for (si, &st) in samples32.iter().enumerate() {
            for mode in 0u8..4 {
                let base = 0x1000 + (si as u64) * 0x100 + u64::from(mode);
                p32.push((
                    mode,
                    make_planar32::<1>(mode, st, base + 0x10),
                    make_planar32::<2>(mode, st, base + 0x18),
                    make_planar32::<3>(mode, st, base + 0x20),
                    make_planar32::<4>(mode, st, base + 0x30),
                ));
            }
        }
        for (si, &st) in samples64.iter().enumerate() {
            for mode in 0u8..4 {
                let base = 0x4000 + (si as u64) * 0x100 + u64::from(mode);
                p64.push((
                    mode,
                    make_planar64::<1>(mode, st, base + 0x10),
                    make_planar64::<2>(mode, st, base + 0x18),
                    make_planar64::<3>(mode, st, base + 0x20),
                    make_planar64::<4>(mode, st, base + 0x30),
                ));
            }
        }

        let o32: Vec<_> = samples32
            .iter()
            .enumerate()
            .map(|(si, &st)| {
                let base = 0x7000 + (si as u64) * 0x100;
                (
                    make_ordered32::<1>(st, base + 1),
                    make_ordered32::<2>(st, base + 2),
                    make_ordered32::<3>(st, base + 3),
                    make_ordered32::<4>(st, base + 4),
                )
            })
            .collect();
        let o64: Vec<_> = samples64
            .iter()
            .enumerate()
            .map(|(si, &st)| {
                let base = 0x8000 + (si as u64) * 0x100;
                (
                    make_ordered64::<1>(st, base + 1),
                    make_ordered64::<2>(st, base + 2),
                    make_ordered64::<3>(st, base + 3),
                    make_ordered64::<4>(st, base + 4),
                )
            })
            .collect();

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for (mode, c1, c2, c3, c4) in &p32 {
                check_planar32::<1>(*mode, c1, perm);
                check_planar32::<2>(*mode, c2, perm);
                check_planar32::<3>(*mode, c3, perm);
                check_planar32::<4>(*mode, c4, perm);
            }
            for (mode, c1, c2, c3, c4) in &p64 {
                check_planar64::<1>(*mode, c1, perm);
                check_planar64::<2>(*mode, c2, perm);
                check_planar64::<3>(*mode, c3, perm);
                check_planar64::<4>(*mode, c4, perm);
            }
            for (c1, c2, c3, c4) in &o32 {
                check_ordered32::<1>(c1, perm);
                check_ordered32::<2>(c2, perm);
                check_ordered32::<3>(c3, perm);
                check_ordered32::<4>(c4, perm);
            }
            for (c1, c2, c3, c4) in &o64 {
                check_ordered64::<1>(c1, perm);
                check_ordered64::<2>(c2, perm);
                check_ordered64::<3>(c3, perm);
                check_ordered64::<4>(c4, perm);
            }
        });
        assert!(report.permutations_run >= 1);
    }
}
