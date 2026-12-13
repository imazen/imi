//! x86-64 AVX2 fused wide-word row inverses.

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
        inverse_row32_scalar(
            p,
            Some(prev),
            dst,
            ScalarRowParams::noprefix(sample, has_north, i),
        );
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
        inverse_row32_scalar(
            p,
            prev,
            dst,
            ScalarRowParams::prefix(sample, CH, has_north, i, acc),
        );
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
    inverse_row64_scalar(
        p,
        Some(prev),
        dst,
        ScalarRowParams::noprefix(sample, has_north, i),
    );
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

    inverse_row64_scalar(
        p,
        prev,
        dst,
        ScalarRowParams::prefix(sample, CH, has_north, i, acc),
    );
}
