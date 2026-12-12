//! Const-generic fused wide-word row inverses.
//!
//! `inverse_row32::<CH, PRED>` / `inverse_row64::<CH, PRED>` reconstruct one
//! pixel row across all channels and interleave packed output in the same
//! pass. `PRED` is the row predictor shared by the channels in the wide-word
//! planar filters. SIMD tiers keep only per-vector temporary lanes; the
//! north-row state in `prev` remains the single whole-row intermediate.

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use archmage::prelude::*;

use crate::SampleType;

use super::super::planar_pred::PRED_W;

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
fn unordered32(v: u32, sample: SampleType) -> u32 {
    match sample {
        SampleType::U32 => v,
        SampleType::I32 => v ^ 0x8000_0000,
        SampleType::F32 => {
            if v & 0x8000_0000 != 0 {
                v & 0x7fff_ffff
            } else {
                !v
            }
        }
        _ => unreachable!("u32 wide filter sample"),
    }
}

#[inline]
fn unordered64(v: u64, sample: SampleType) -> u64 {
    match sample {
        SampleType::U64 => v,
        SampleType::I64 => v ^ 0x8000_0000_0000_0000,
        SampleType::F64 => {
            if v & 0x8000_0000_0000_0000 != 0 {
                v & 0x7fff_ffff_ffff_ffff
            } else {
                !v
            }
        }
        _ => unreachable!("u64 wide filter sample"),
    }
}

#[inline]
fn interleave32<const CH: usize, const N: usize>(vals: &[[u32; N]; CH], dst: &mut [u8], x: usize) {
    for lane in 0..N {
        for cp in 0..CH {
            let pos = ((x + lane) * CH + cp) * 4;
            dst[pos..pos + 4].copy_from_slice(&vals[cp][lane].to_le_bytes());
        }
    }
}

#[inline]
fn interleave64<const CH: usize, const N: usize>(vals: &[[u64; N]; CH], dst: &mut [u8], x: usize) {
    for lane in 0..N {
        for cp in 0..CH {
            let pos = ((x + lane) * CH + cp) * 8;
            dst[pos..pos + 8].copy_from_slice(&vals[cp][lane].to_le_bytes());
        }
    }
}

/// Scalar fused row body. Returns the final west-prefix accumulator per channel.
fn inverse_row32_scalar<const CH: usize, const PRED: u8>(
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u32; CH],
) -> [u32; CH] {
    let width = res[0].len();
    let mut acc = acc0;
    for x in from..width {
        let mut vals = [0u32; CH];
        for cp in 0..CH {
            let d = unzigzag32(res[cp][x]);
            let at = cp * width + x;
            let mut v = if has_prefix(PRED) {
                acc[cp] = acc[cp].wrapping_add(d);
                acc[cp]
            } else {
                d
            };
            if has_north(PRED) {
                v = v.wrapping_add(prev[at]);
            }
            prev[at] = v;
            vals[cp] = unordered32(v, sample);
        }
        for cp in 0..CH {
            let pos = (x * CH + cp) * 4;
            dst[pos..pos + 4].copy_from_slice(&vals[cp].to_le_bytes());
        }
    }
    acc
}

fn inverse_row64_scalar<const CH: usize, const PRED: u8>(
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u64; CH],
) -> [u64; CH] {
    let width = res[0].len();
    let mut acc = acc0;
    for x in from..width {
        let mut vals = [0u64; CH];
        for cp in 0..CH {
            let d = unzigzag64(res[cp][x]);
            let at = cp * width + x;
            let mut v = if has_prefix(PRED) {
                acc[cp] = acc[cp].wrapping_add(d);
                acc[cp]
            } else {
                d
            };
            if has_north(PRED) {
                v = v.wrapping_add(prev[at]);
            }
            prev[at] = v;
            vals[cp] = unordered64(v, sample);
        }
        for cp in 0..CH {
            let pos = (x * CH + cp) * 8;
            dst[pos..pos + 8].copy_from_slice(&vals[cp].to_le_bytes());
        }
    }
    acc
}

// =============================================================================
// AArch64 NEON
// =============================================================================

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use super::*;

    #[attune(wrap, import_intrinsics)]
    fn unzigzag32x4_neon(_t: NeonToken, z: uint32x4_t) -> uint32x4_t {
        let zero = vdupq_n_u32(0);
        let mask = vsubq_u32(zero, vandq_u32(z, vdupq_n_u32(1)));
        veorq_u32(vshrq_n_u32::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered32x4_neon(_t: NeonToken, v: uint32x4_t, sample: SampleType) -> uint32x4_t {
        match sample {
            SampleType::U32 => v,
            SampleType::I32 => veorq_u32(v, vdupq_n_u32(0x8000_0000)),
            SampleType::F32 => {
                let zero = vdupq_n_u32(0);
                let smask = vsubq_u32(zero, vshrq_n_u32::<31>(v));
                let signbit = vdupq_n_u32(0x8000_0000);
                let ones = vdupq_n_u32(u32::MAX);
                let flip = vorrq_u32(vandq_u32(smask, signbit), vbicq_u32(ones, smask));
                veorq_u32(v, flip)
            }
            _ => unreachable!("u32 wide filter sample"),
        }
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix32x4_neon(_t: NeonToken, z: uint32x4_t, carry: &mut u32) -> uint32x4_t {
        let zero = vdupq_n_u32(0);
        let mut v = z;
        v = vaddq_u32(v, vextq_u32::<3>(zero, v));
        v = vaddq_u32(v, vextq_u32::<2>(zero, v));
        v = vaddq_u32(v, vdupq_n_u32(*carry));
        *carry = vgetq_lane_u32::<3>(v);
        v
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_neon<const CH: usize, const PRED: u8>(
        t: NeonToken,
        res: [&[u32]; CH],
        prev: &mut [u32],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u32; CH],
    ) -> [u32; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 4 <= width {
            let mut vals = [[0u32; 4]; CH];
            for cp in 0..CH {
                let z = vld1q_u32(<&[u32; 4]>::try_from(&res[cp][x..x + 4]).unwrap());
                let mut v = unzigzag32x4_neon(t, z);
                if has_prefix(PRED) {
                    v = prefix32x4_neon(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u32; 4]>::try_from(&mut prev[at..at + 4]).unwrap();
                if has_north(PRED) {
                    v = vaddq_u32(v, vld1q_u32(&*pv));
                }
                vst1q_u32(pv, v);
                vst1q_u32(&mut vals[cp], unordered32x4_neon(t, v, sample));
            }
            interleave32::<CH, 4>(&vals, dst, x);
            x += 4;
        }
        inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag64x2_neon(_t: NeonToken, z: uint64x2_t) -> uint64x2_t {
        let zero = vdupq_n_u64(0);
        let mask = vsubq_u64(zero, vandq_u64(z, vdupq_n_u64(1)));
        veorq_u64(vshrq_n_u64::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered64x2_neon(_t: NeonToken, v: uint64x2_t, sample: SampleType) -> uint64x2_t {
        match sample {
            SampleType::U64 => v,
            SampleType::I64 => veorq_u64(v, vdupq_n_u64(0x8000_0000_0000_0000)),
            SampleType::F64 => {
                let zero = vdupq_n_u64(0);
                let smask = vsubq_u64(zero, vshrq_n_u64::<63>(v));
                let signbit = vdupq_n_u64(0x8000_0000_0000_0000);
                let ones = vdupq_n_u64(u64::MAX);
                let flip = vorrq_u64(vandq_u64(smask, signbit), vbicq_u64(ones, smask));
                veorq_u64(v, flip)
            }
            _ => unreachable!("u64 wide filter sample"),
        }
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix64x2_neon(_t: NeonToken, z: uint64x2_t, carry: &mut u64) -> uint64x2_t {
        let zero = vdupq_n_u64(0);
        let mut v = z;
        v = vaddq_u64(v, vextq_u64::<1>(zero, v));
        v = vaddq_u64(v, vdupq_n_u64(*carry));
        *carry = vgetq_lane_u64::<1>(v);
        v
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_neon<const CH: usize, const PRED: u8>(
        t: NeonToken,
        res: [&[u64]; CH],
        prev: &mut [u64],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u64; CH],
    ) -> [u64; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 2 <= width {
            let mut vals = [[0u64; 2]; CH];
            for cp in 0..CH {
                let z = vld1q_u64(<&[u64; 2]>::try_from(&res[cp][x..x + 2]).unwrap());
                let mut v = unzigzag64x2_neon(t, z);
                if has_prefix(PRED) {
                    v = prefix64x2_neon(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u64; 2]>::try_from(&mut prev[at..at + 2]).unwrap();
                if has_north(PRED) {
                    v = vaddq_u64(v, vld1q_u64(&*pv));
                }
                vst1q_u64(pv, v);
                vst1q_u64(&mut vals[cp], unordered64x2_neon(t, v, sample));
            }
            interleave64::<CH, 2>(&vals, dst, x);
            x += 2;
        }
        inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }
}

// =============================================================================
// WASM simd128
// =============================================================================

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::*;

    #[attune(wrap, import_intrinsics)]
    fn unzigzag32x4_wasm(_t: Wasm128Token, z: v128) -> v128 {
        let mask = i32x4_sub(u32x4_splat(0), v128_and(z, u32x4_splat(1)));
        v128_xor(u32x4_shr(z, 1), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered32x4_wasm(_t: Wasm128Token, v: v128, sample: SampleType) -> v128 {
        match sample {
            SampleType::U32 => v,
            SampleType::I32 => v128_xor(v, u32x4_splat(0x8000_0000)),
            SampleType::F32 => {
                let smask = i32x4_sub(u32x4_splat(0), u32x4_shr(v, 31));
                let signbit = u32x4_splat(0x8000_0000);
                let ones = u32x4_splat(u32::MAX);
                let flip = v128_or(v128_and(smask, signbit), v128_andnot(ones, smask));
                v128_xor(v, flip)
            }
            _ => unreachable!("u32 wide filter sample"),
        }
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix32x4_wasm(_t: Wasm128Token, z: v128, carry: &mut u32) -> v128 {
        let sh1 = v128_load(&[255u8, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        let sh2 = v128_load(&[
            255u8, 255, 255, 255, 255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7,
        ]);
        let mut v = z;
        v = i32x4_add(v, i8x16_swizzle(v, sh1));
        v = i32x4_add(v, i8x16_swizzle(v, sh2));
        v = i32x4_add(v, u32x4_splat(*carry));
        *carry = u32x4_extract_lane::<3>(v);
        v
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_wasm<const CH: usize, const PRED: u8>(
        t: Wasm128Token,
        res: [&[u32]; CH],
        prev: &mut [u32],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u32; CH],
    ) -> [u32; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 4 <= width {
            let mut vals = [[0u32; 4]; CH];
            for cp in 0..CH {
                let z = v128_load(<&[u32; 4]>::try_from(&res[cp][x..x + 4]).unwrap());
                let mut v = unzigzag32x4_wasm(t, z);
                if has_prefix(PRED) {
                    v = prefix32x4_wasm(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u32; 4]>::try_from(&mut prev[at..at + 4]).unwrap();
                if has_north(PRED) {
                    v = i32x4_add(v, v128_load(&*pv));
                }
                v128_store(pv, v);
                v128_store(&mut vals[cp], unordered32x4_wasm(t, v, sample));
            }
            interleave32::<CH, 4>(&vals, dst, x);
            x += 4;
        }
        inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag64x2_wasm(_t: Wasm128Token, z: v128) -> v128 {
        let mask = i64x2_sub(u64x2_splat(0), v128_and(z, u64x2_splat(1)));
        v128_xor(u64x2_shr(z, 1), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered64x2_wasm(_t: Wasm128Token, v: v128, sample: SampleType) -> v128 {
        match sample {
            SampleType::U64 => v,
            SampleType::I64 => v128_xor(v, u64x2_splat(0x8000_0000_0000_0000)),
            SampleType::F64 => {
                let smask = i64x2_sub(u64x2_splat(0), u64x2_shr(v, 63));
                let signbit = u64x2_splat(0x8000_0000_0000_0000);
                let ones = u64x2_splat(u64::MAX);
                let flip = v128_or(v128_and(smask, signbit), v128_andnot(ones, smask));
                v128_xor(v, flip)
            }
            _ => unreachable!("u64 wide filter sample"),
        }
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix64x2_wasm(_t: Wasm128Token, z: v128, carry: &mut u64) -> v128 {
        let sh1 = v128_load(&[
            255u8, 255, 255, 255, 255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7,
        ]);
        let mut v = z;
        v = i64x2_add(v, i8x16_swizzle(v, sh1));
        v = i64x2_add(v, u64x2_splat(*carry));
        *carry = u64x2_extract_lane::<1>(v);
        v
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_wasm<const CH: usize, const PRED: u8>(
        t: Wasm128Token,
        res: [&[u64]; CH],
        prev: &mut [u64],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u64; CH],
    ) -> [u64; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 2 <= width {
            let mut vals = [[0u64; 2]; CH];
            for cp in 0..CH {
                let z = v128_load(<&[u64; 2]>::try_from(&res[cp][x..x + 2]).unwrap());
                let mut v = unzigzag64x2_wasm(t, z);
                if has_prefix(PRED) {
                    v = prefix64x2_wasm(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u64; 2]>::try_from(&mut prev[at..at + 2]).unwrap();
                if has_north(PRED) {
                    v = i64x2_add(v, v128_load(&*pv));
                }
                v128_store(pv, v);
                v128_store(&mut vals[cp], unordered64x2_wasm(t, v, sample));
            }
            interleave64::<CH, 2>(&vals, dst, x);
            x += 2;
        }
        inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }
}

// =============================================================================
// x86-64 AVX2 and AVX-512
// =============================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;

    #[attune(wrap, import_intrinsics)]
    fn unzigzag32x8_v3(_t: X64V3Token, z: __m256i) -> __m256i {
        let zero = _mm256_setzero_si256();
        let mask = _mm256_sub_epi32(zero, _mm256_and_si256(z, _mm256_set1_epi32(1)));
        _mm256_xor_si256(_mm256_srli_epi32::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered32x8_v3(_t: X64V3Token, v: __m256i, sample: SampleType) -> __m256i {
        match sample {
            SampleType::U32 => v,
            SampleType::I32 => _mm256_xor_si256(v, _mm256_set1_epi32(0x8000_0000u32 as i32)),
            SampleType::F32 => {
                let zero = _mm256_setzero_si256();
                let high = _mm256_srli_epi32::<31>(v);
                let smask = _mm256_sub_epi32(zero, high);
                let signbit = _mm256_set1_epi32(0x8000_0000u32 as i32);
                let ones = _mm256_set1_epi32(-1);
                let flip = _mm256_or_si256(
                    _mm256_and_si256(smask, signbit),
                    _mm256_andnot_si256(smask, ones),
                );
                _mm256_xor_si256(v, flip)
            }
            _ => unreachable!("u32 wide filter sample"),
        }
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix32x8_v3(_t: X64V3Token, z: __m256i, carry: &mut u32) -> __m256i {
        let mut v = z;
        v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
        let lower = _mm256_extract_epi32::<3>(v);
        let cross = _mm256_set_epi32(lower, lower, lower, lower, 0, 0, 0, 0);
        v = _mm256_add_epi32(v, cross);
        v = _mm256_add_epi32(v, _mm256_set1_epi32(*carry as i32));
        *carry = _mm256_extract_epi32::<7>(v) as u32;
        v
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_v3<const CH: usize, const PRED: u8>(
        t: X64V3Token,
        res: [&[u32]; CH],
        prev: &mut [u32],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u32; CH],
    ) -> [u32; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 8 <= width {
            let mut vals = [[0u32; 8]; CH];
            for cp in 0..CH {
                let z = _mm256_loadu_si256(<&[u32; 8]>::try_from(&res[cp][x..x + 8]).unwrap());
                let mut v = unzigzag32x8_v3(t, z);
                if has_prefix(PRED) {
                    v = prefix32x8_v3(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u32; 8]>::try_from(&mut prev[at..at + 8]).unwrap();
                if has_north(PRED) {
                    v = _mm256_add_epi32(v, _mm256_loadu_si256(&*pv));
                }
                _mm256_storeu_si256(pv, v);
                _mm256_storeu_si256(&mut vals[cp], unordered32x8_v3(t, v, sample));
            }
            interleave32::<CH, 8>(&vals, dst, x);
            x += 8;
        }
        inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }

    #[attune(wrap, import_intrinsics)]
    fn unzigzag64x4_v3(_t: X64V3Token, z: __m256i) -> __m256i {
        let zero = _mm256_setzero_si256();
        let mask = _mm256_sub_epi64(zero, _mm256_and_si256(z, _mm256_set1_epi64x(1)));
        _mm256_xor_si256(_mm256_srli_epi64::<1>(z), mask)
    }

    #[attune(wrap, import_intrinsics)]
    fn unordered64x4_v3(_t: X64V3Token, v: __m256i, sample: SampleType) -> __m256i {
        match sample {
            SampleType::U64 => v,
            SampleType::I64 => {
                _mm256_xor_si256(v, _mm256_set1_epi64x(0x8000_0000_0000_0000u64 as i64))
            }
            SampleType::F64 => {
                let zero = _mm256_setzero_si256();
                let high = _mm256_srli_epi64::<63>(v);
                let smask = _mm256_sub_epi64(zero, high);
                let signbit = _mm256_set1_epi64x(0x8000_0000_0000_0000u64 as i64);
                let ones = _mm256_set1_epi64x(-1);
                let flip = _mm256_or_si256(
                    _mm256_and_si256(smask, signbit),
                    _mm256_andnot_si256(smask, ones),
                );
                _mm256_xor_si256(v, flip)
            }
            _ => unreachable!("u64 wide filter sample"),
        }
    }

    #[attune(wrap, import_intrinsics)]
    fn prefix64x4_v3(_t: X64V3Token, z: __m256i, carry: &mut u64) -> __m256i {
        let mut v = z;
        v = _mm256_add_epi64(v, _mm256_slli_si256::<8>(v));
        let lower = _mm256_extract_epi64::<1>(v);
        let cross = _mm256_set_epi64x(lower, lower, 0, 0);
        v = _mm256_add_epi64(v, cross);
        v = _mm256_add_epi64(v, _mm256_set1_epi64x(*carry as i64));
        *carry = _mm256_extract_epi64::<3>(v) as u64;
        v
    }

    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_v3<const CH: usize, const PRED: u8>(
        t: X64V3Token,
        res: [&[u64]; CH],
        prev: &mut [u64],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u64; CH],
    ) -> [u64; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 4 <= width {
            let mut vals = [[0u64; 4]; CH];
            for cp in 0..CH {
                let z = _mm256_loadu_si256(<&[u64; 4]>::try_from(&res[cp][x..x + 4]).unwrap());
                let mut v = unzigzag64x4_v3(t, z);
                if has_prefix(PRED) {
                    v = prefix64x4_v3(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u64; 4]>::try_from(&mut prev[at..at + 4]).unwrap();
                if has_north(PRED) {
                    v = _mm256_add_epi64(v, _mm256_loadu_si256(&*pv));
                }
                _mm256_storeu_si256(pv, v);
                _mm256_storeu_si256(&mut vals[cp], unordered64x4_v3(t, v, sample));
            }
            interleave64::<CH, 4>(&vals, dst, x);
            x += 4;
        }
        inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }
    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    fn unzigzag32x16_v4(_t: X64V4Token, z: __m512i) -> __m512i {
        let zero = _mm512_setzero_si512();
        let mask = _mm512_sub_epi32(zero, _mm512_and_si512(z, _mm512_set1_epi32(1)));
        _mm512_xor_si512(_mm512_srli_epi32::<1>(z), mask)
    }

    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    fn unordered32x16_v4(_t: X64V4Token, v: __m512i, sample: SampleType) -> __m512i {
        match sample {
            SampleType::U32 => v,
            SampleType::I32 => _mm512_xor_si512(v, _mm512_set1_epi32(0x8000_0000u32 as i32)),
            SampleType::F32 => {
                let zero = _mm512_setzero_si512();
                let high = _mm512_srli_epi32::<31>(v);
                let smask = _mm512_sub_epi32(zero, high);
                let signbit = _mm512_set1_epi32(0x8000_0000u32 as i32);
                let ones = _mm512_set1_epi32(-1);
                let flip = _mm512_or_si512(
                    _mm512_and_si512(smask, signbit),
                    _mm512_andnot_si512(smask, ones),
                );
                _mm512_xor_si512(v, flip)
            }
            _ => unreachable!("u32 wide filter sample"),
        }
    }

    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    fn prefix32x16_v4(_t: X64V4Token, z: __m512i, carry: &mut u32) -> __m512i {
        let zero = _mm512_setzero_si512();
        let mut v = z;
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<15>(v, zero));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<14>(v, zero));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<12>(v, zero));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<8>(v, zero));
        v = _mm512_add_epi32(v, _mm512_set1_epi32(*carry as i32));
        let top = _mm512_alignr_epi32::<15>(v, v);
        *carry = _mm_cvtsi128_si32(_mm512_castsi512_si128(top)) as u32;
        v
    }

    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row32_v4<const CH: usize, const PRED: u8>(
        t: X64V4Token,
        res: [&[u32]; CH],
        prev: &mut [u32],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u32; CH],
    ) -> [u32; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 16 <= width {
            let mut vals = [[0u32; 16]; CH];
            for cp in 0..CH {
                let z = _mm512_loadu_si512(<&[u32; 16]>::try_from(&res[cp][x..x + 16]).unwrap());
                let mut v = unzigzag32x16_v4(t, z);
                if has_prefix(PRED) {
                    v = prefix32x16_v4(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u32; 16]>::try_from(&mut prev[at..at + 16]).unwrap();
                if has_north(PRED) {
                    v = _mm512_add_epi32(v, _mm512_loadu_si512(&*pv));
                }
                _mm512_storeu_si512(pv, v);
                _mm512_storeu_si512(&mut vals[cp], unordered32x16_v4(t, v, sample));
            }
            interleave32::<CH, 16>(&vals, dst, x);
            x += 16;
        }
        inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }

    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    fn unzigzag64x8_v4(_t: X64V4Token, z: __m512i) -> __m512i {
        let zero = _mm512_setzero_si512();
        let mask = _mm512_sub_epi64(zero, _mm512_and_si512(z, _mm512_set1_epi64(1)));
        _mm512_xor_si512(_mm512_srli_epi64::<1>(z), mask)
    }

    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    fn unordered64x8_v4(_t: X64V4Token, v: __m512i, sample: SampleType) -> __m512i {
        match sample {
            SampleType::U64 => v,
            SampleType::I64 => {
                _mm512_xor_si512(v, _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64))
            }
            SampleType::F64 => {
                let zero = _mm512_setzero_si512();
                let high = _mm512_srli_epi64::<63>(v);
                let smask = _mm512_sub_epi64(zero, high);
                let signbit = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);
                let ones = _mm512_set1_epi64(-1);
                let flip = _mm512_or_si512(
                    _mm512_and_si512(smask, signbit),
                    _mm512_andnot_si512(smask, ones),
                );
                _mm512_xor_si512(v, flip)
            }
            _ => unreachable!("u64 wide filter sample"),
        }
    }

    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    fn prefix64x8_v4(_t: X64V4Token, z: __m512i, carry: &mut u64) -> __m512i {
        let zero = _mm512_setzero_si512();
        let mut v = z;
        v = _mm512_add_epi64(v, _mm512_alignr_epi64::<7>(v, zero));
        v = _mm512_add_epi64(v, _mm512_alignr_epi64::<6>(v, zero));
        v = _mm512_add_epi64(v, _mm512_alignr_epi64::<4>(v, zero));
        v = _mm512_add_epi64(v, _mm512_set1_epi64(*carry as i64));
        let top = _mm512_alignr_epi64::<7>(v, v);
        *carry = _mm_cvtsi128_si64(_mm512_castsi512_si128(top)) as u64;
        v
    }

    #[cfg(feature = "avx512")]
    #[attune(wrap, import_intrinsics)]
    pub(super) fn inverse_row64_v4<const CH: usize, const PRED: u8>(
        t: X64V4Token,
        res: [&[u64]; CH],
        prev: &mut [u64],
        dst: &mut [u8],
        sample: SampleType,
        from: usize,
        acc0: [u64; CH],
    ) -> [u64; CH] {
        let width = res[0].len();
        let mut carry = acc0;
        let mut x = from;
        while x + 8 <= width {
            let mut vals = [[0u64; 8]; CH];
            for cp in 0..CH {
                let z = _mm512_loadu_si512(<&[u64; 8]>::try_from(&res[cp][x..x + 8]).unwrap());
                let mut v = unzigzag64x8_v4(t, z);
                if has_prefix(PRED) {
                    v = prefix64x8_v4(t, v, &mut carry[cp]);
                }
                let at = cp * width + x;
                let pv = <&mut [u64; 8]>::try_from(&mut prev[at..at + 8]).unwrap();
                if has_north(PRED) {
                    v = _mm512_add_epi64(v, _mm512_loadu_si512(&*pv));
                }
                _mm512_storeu_si512(pv, v);
                _mm512_storeu_si512(&mut vals[cp], unordered64x8_v4(t, v, sample));
            }
            interleave64::<CH, 8>(&vals, dst, x);
            x += 8;
        }
        inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, x, carry)
    }
}

#[cfg(target_arch = "x86_64")]
fn inverse_row32_from<const CH: usize, const PRED: u8>(
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u32; CH],
) -> [u32; CH] {
    #[cfg(feature = "avx512")]
    if CH == 4
        && let Some(t) = X64V4Token::summon()
    {
        return x86::inverse_row32_v4::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row32_v3::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

#[cfg(target_arch = "x86_64")]
fn inverse_row64_from<const CH: usize, const PRED: u8>(
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u64; CH],
) -> [u64; CH] {
    #[cfg(feature = "avx512")]
    if CH != 3
        && let Some(t) = X64V4Token::summon()
    {
        return x86::inverse_row64_v4::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    if let Some(t) = X64V3Token::summon() {
        return x86::inverse_row64_v3::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn inverse_row32_from<const CH: usize, const PRED: u8>(
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u32; CH],
) -> [u32; CH] {
    if (CH != 1 || !has_prefix(PRED))
        && let Some(t) = NeonToken::summon()
    {
        return neon::inverse_row32_neon::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn inverse_row64_from<const CH: usize, const PRED: u8>(
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u64; CH],
) -> [u64; CH] {
    if (CH != 1 || !has_prefix(PRED))
        && let Some(t) = NeonToken::summon()
    {
        return neon::inverse_row64_neon::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

#[cfg(target_arch = "wasm32")]
fn inverse_row32_from<const CH: usize, const PRED: u8>(
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u32; CH],
) -> [u32; CH] {
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row32_wasm::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

#[cfg(target_arch = "wasm32")]
fn inverse_row64_from<const CH: usize, const PRED: u8>(
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u64; CH],
) -> [u64; CH] {
    if let Some(t) = Wasm128Token::summon() {
        return wasm::inverse_row64_wasm::<CH, PRED>(t, res, prev, dst, sample, from, acc0);
    }
    inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "wasm32"
)))]
fn inverse_row32_from<const CH: usize, const PRED: u8>(
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u32; CH],
) -> [u32; CH] {
    inverse_row32_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "wasm32"
)))]
fn inverse_row64_from<const CH: usize, const PRED: u8>(
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    from: usize,
    acc0: [u64; CH],
) -> [u64; CH] {
    inverse_row64_scalar::<CH, PRED>(res, prev, dst, sample, from, acc0)
}

/// Const-generic fused 32-bit row inverse.
pub(crate) fn inverse_row32<const CH: usize, const PRED: u8>(
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
) {
    inverse_row32_from::<CH, PRED>(res, prev, dst, sample, 0, [0; CH]);
}

/// Const-generic fused 64-bit row inverse.
pub(crate) fn inverse_row64<const CH: usize, const PRED: u8>(
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
) {
    inverse_row64_from::<CH, PRED>(res, prev, dst, sample, 0, [0; CH]);
}

/// Runtime predictor dispatch retaining the const-generic row kernels.
pub(crate) fn planar_row32<const CH: usize>(
    mode: u8,
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
) {
    match mode {
        0 => inverse_row32::<CH, 0>(res, prev, dst, sample),
        PRED_W => inverse_row32::<CH, PRED_W>(res, prev, dst, sample),
        2 => inverse_row32::<CH, 2>(res, prev, dst, sample),
        _ => inverse_row32::<CH, 3>(res, prev, dst, sample),
    }
}

pub(crate) fn planar_row64<const CH: usize>(
    mode: u8,
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
) {
    match mode {
        0 => inverse_row64::<CH, 0>(res, prev, dst, sample),
        PRED_W => inverse_row64::<CH, PRED_W>(res, prev, dst, sample),
        2 => inverse_row64::<CH, 2>(res, prev, dst, sample),
        _ => inverse_row64::<CH, 3>(res, prev, dst, sample),
    }
}

/// Fused ordered-W row inverse for 32-bit words. The first column predicts
/// from north (zero on the first row); remaining columns use the const-generic
/// west-prefix row kernel.
pub(crate) fn ordered_row32<const CH: usize>(
    res: [&[u32]; CH],
    prev: &mut [u32],
    dst: &mut [u8],
    sample: SampleType,
    first_row: bool,
) {
    let width = res[0].len();
    if width == 0 {
        return;
    }
    let mut acc = [0u32; CH];
    let mut vals = [0u32; CH];
    for cp in 0..CH {
        let n = prev[cp * width];
        let pred = if first_row { 0 } else { n };
        acc[cp] = pred.wrapping_add(unzigzag32(res[cp][0]));
        prev[cp * width] = acc[cp];
        vals[cp] = unordered32(acc[cp], sample);
    }
    for cp in 0..CH {
        dst[cp * 4..cp * 4 + 4].copy_from_slice(&vals[cp].to_le_bytes());
    }
    inverse_row32_from::<CH, PRED_W>(res, prev, dst, sample, 1, acc);
}

pub(crate) fn ordered_row64<const CH: usize>(
    res: [&[u64]; CH],
    prev: &mut [u64],
    dst: &mut [u8],
    sample: SampleType,
    first_row: bool,
) {
    let width = res[0].len();
    if width == 0 {
        return;
    }
    let mut acc = [0u64; CH];
    let mut vals = [0u64; CH];
    for cp in 0..CH {
        let n = prev[cp * width];
        let pred = if first_row { 0 } else { n };
        acc[cp] = pred.wrapping_add(unzigzag64(res[cp][0]));
        prev[cp * width] = acc[cp];
        vals[cp] = unordered64(acc[cp], sample);
    }
    for cp in 0..CH {
        dst[cp * 8..cp * 8 + 8].copy_from_slice(&vals[cp].to_le_bytes());
    }
    inverse_row64_from::<CH, PRED_W>(res, prev, dst, sample, 1, acc);
}

#[cfg(test)]
mod tests {
    use super::*;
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

    struct Case32 {
        res: Vec<Vec<u32>>,
        prev0: Vec<u32>,
        want_prev: Vec<u32>,
        want_dst: Vec<u8>,
        first_row: bool,
    }

    struct Case64 {
        res: Vec<Vec<u64>>,
        prev0: Vec<u64>,
        want_prev: Vec<u64>,
        want_dst: Vec<u8>,
        first_row: bool,
    }

    fn rows32<const CH: usize>(v: &[Vec<u32>]) -> [&[u32]; CH] {
        core::array::from_fn(|cp| v[cp].as_slice())
    }

    fn rows64<const CH: usize>(v: &[Vec<u64>]) -> [&[u64]; CH] {
        core::array::from_fn(|cp| v[cp].as_slice())
    }

    fn make_planar32<const CH: usize, const PRED: u8>(seed: u64) -> Vec<Case32> {
        let mut s = seed;
        WIDTHS
            .iter()
            .map(|&width| {
                let res: Vec<Vec<u32>> = (0..CH)
                    .map(|_| (0..width).map(|_| rng(&mut s) as u32).collect())
                    .collect();
                let prev0: Vec<u32> = (0..width * CH).map(|_| rng(&mut s) as u32).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; width * CH * 4];
                inverse_row32_scalar::<CH, PRED>(
                    rows32::<CH>(&res),
                    &mut want_prev,
                    &mut want_dst,
                    SampleType::F32,
                    0,
                    [0; CH],
                );
                Case32 {
                    res,
                    prev0,
                    want_prev,
                    want_dst,
                    first_row: false,
                }
            })
            .collect()
    }

    fn make_planar64<const CH: usize, const PRED: u8>(seed: u64) -> Vec<Case64> {
        let mut s = seed;
        WIDTHS
            .iter()
            .map(|&width| {
                let res: Vec<Vec<u64>> = (0..CH)
                    .map(|_| (0..width).map(|_| rng(&mut s)).collect())
                    .collect();
                let prev0: Vec<u64> = (0..width * CH).map(|_| rng(&mut s)).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; width * CH * 8];
                inverse_row64_scalar::<CH, PRED>(
                    rows64::<CH>(&res),
                    &mut want_prev,
                    &mut want_dst,
                    SampleType::F64,
                    0,
                    [0; CH],
                );
                Case64 {
                    res,
                    prev0,
                    want_prev,
                    want_dst,
                    first_row: false,
                }
            })
            .collect()
    }

    fn ordered_ref32<const CH: usize>(
        res: [&[u32]; CH],
        prev: &mut [u32],
        dst: &mut [u8],
        first_row: bool,
    ) {
        let width = res[0].len();
        let mut acc = [0u32; CH];
        let mut vals = [0u32; CH];
        for cp in 0..CH {
            let n = prev[cp * width];
            let pred = if first_row { 0 } else { n };
            acc[cp] = pred.wrapping_add(unzigzag32(res[cp][0]));
            prev[cp * width] = acc[cp];
            vals[cp] = unordered32(acc[cp], SampleType::F32);
        }
        for cp in 0..CH {
            dst[cp * 4..cp * 4 + 4].copy_from_slice(&vals[cp].to_le_bytes());
        }
        inverse_row32_scalar::<CH, PRED_W>(res, prev, dst, SampleType::F32, 1, acc);
    }

    fn ordered_ref64<const CH: usize>(
        res: [&[u64]; CH],
        prev: &mut [u64],
        dst: &mut [u8],
        first_row: bool,
    ) {
        let width = res[0].len();
        let mut acc = [0u64; CH];
        let mut vals = [0u64; CH];
        for cp in 0..CH {
            let n = prev[cp * width];
            let pred = if first_row { 0 } else { n };
            acc[cp] = pred.wrapping_add(unzigzag64(res[cp][0]));
            prev[cp * width] = acc[cp];
            vals[cp] = unordered64(acc[cp], SampleType::F64);
        }
        for cp in 0..CH {
            dst[cp * 8..cp * 8 + 8].copy_from_slice(&vals[cp].to_le_bytes());
        }
        inverse_row64_scalar::<CH, PRED_W>(res, prev, dst, SampleType::F64, 1, acc);
    }

    fn make_ordered32<const CH: usize>(seed: u64) -> Vec<Case32> {
        let mut s = seed;
        let mut out = Vec::new();
        for &width in WIDTHS {
            for first_row in [true, false] {
                let res: Vec<Vec<u32>> = (0..CH)
                    .map(|_| (0..width).map(|_| rng(&mut s) as u32).collect())
                    .collect();
                let prev0: Vec<u32> = (0..width * CH).map(|_| rng(&mut s) as u32).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; width * CH * 4];
                ordered_ref32::<CH>(rows32::<CH>(&res), &mut want_prev, &mut want_dst, first_row);
                out.push(Case32 {
                    res,
                    prev0,
                    want_prev,
                    want_dst,
                    first_row,
                });
            }
        }
        out
    }

    fn make_ordered64<const CH: usize>(seed: u64) -> Vec<Case64> {
        let mut s = seed;
        let mut out = Vec::new();
        for &width in WIDTHS {
            for first_row in [true, false] {
                let res: Vec<Vec<u64>> = (0..CH)
                    .map(|_| (0..width).map(|_| rng(&mut s)).collect())
                    .collect();
                let prev0: Vec<u64> = (0..width * CH).map(|_| rng(&mut s)).collect();
                let mut want_prev = prev0.clone();
                let mut want_dst = vec![0u8; width * CH * 8];
                ordered_ref64::<CH>(rows64::<CH>(&res), &mut want_prev, &mut want_dst, first_row);
                out.push(Case64 {
                    res,
                    prev0,
                    want_prev,
                    want_dst,
                    first_row,
                });
            }
        }
        out
    }

    fn check_planar32<const CH: usize, const PRED: u8>(
        cases: &[Case32],
        perm: &dyn core::fmt::Display,
    ) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            inverse_row32::<CH, PRED>(
                rows32::<CH>(&case.res),
                &mut prev,
                &mut dst,
                SampleType::F32,
            );
            assert_eq!(
                prev, case.want_prev,
                "u32 CH{CH} P{PRED} case{i} prev {perm}"
            );
            assert_eq!(dst, case.want_dst, "u32 CH{CH} P{PRED} case{i} dst {perm}");

            #[cfg(target_arch = "x86_64")]
            {
                if let Some(t) = X64V3Token::summon() {
                    let mut prev_t = case.prev0.clone();
                    let mut dst_t = vec![0xa5u8; case.want_dst.len()];
                    x86::inverse_row32_v3::<CH, PRED>(
                        t,
                        rows32::<CH>(&case.res),
                        &mut prev_t,
                        &mut dst_t,
                        SampleType::F32,
                        0,
                        [0; CH],
                    );
                    assert_eq!(prev_t, case.want_prev, "u32 AVX2 CH{CH} P{PRED} prev");
                    assert_eq!(dst_t, case.want_dst, "u32 AVX2 CH{CH} P{PRED} dst");
                }
                #[cfg(feature = "avx512")]
                if let Some(t) = X64V4Token::summon() {
                    let mut prev_t = case.prev0.clone();
                    let mut dst_t = vec![0xa5u8; case.want_dst.len()];
                    x86::inverse_row32_v4::<CH, PRED>(
                        t,
                        rows32::<CH>(&case.res),
                        &mut prev_t,
                        &mut dst_t,
                        SampleType::F32,
                        0,
                        [0; CH],
                    );
                    assert_eq!(prev_t, case.want_prev, "u32 AVX512 CH{CH} P{PRED} prev");
                    assert_eq!(dst_t, case.want_dst, "u32 AVX512 CH{CH} P{PRED} dst");
                }
            }
        }
    }

    fn check_planar64<const CH: usize, const PRED: u8>(
        cases: &[Case64],
        perm: &dyn core::fmt::Display,
    ) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            inverse_row64::<CH, PRED>(
                rows64::<CH>(&case.res),
                &mut prev,
                &mut dst,
                SampleType::F64,
            );
            assert_eq!(
                prev, case.want_prev,
                "u64 CH{CH} P{PRED} case{i} prev {perm}"
            );
            assert_eq!(dst, case.want_dst, "u64 CH{CH} P{PRED} case{i} dst {perm}");

            #[cfg(target_arch = "x86_64")]
            {
                if let Some(t) = X64V3Token::summon() {
                    let mut prev_t = case.prev0.clone();
                    let mut dst_t = vec![0xa5u8; case.want_dst.len()];
                    x86::inverse_row64_v3::<CH, PRED>(
                        t,
                        rows64::<CH>(&case.res),
                        &mut prev_t,
                        &mut dst_t,
                        SampleType::F64,
                        0,
                        [0; CH],
                    );
                    assert_eq!(prev_t, case.want_prev, "u64 AVX2 CH{CH} P{PRED} prev");
                    assert_eq!(dst_t, case.want_dst, "u64 AVX2 CH{CH} P{PRED} dst");
                }
                #[cfg(feature = "avx512")]
                if let Some(t) = X64V4Token::summon() {
                    let mut prev_t = case.prev0.clone();
                    let mut dst_t = vec![0xa5u8; case.want_dst.len()];
                    x86::inverse_row64_v4::<CH, PRED>(
                        t,
                        rows64::<CH>(&case.res),
                        &mut prev_t,
                        &mut dst_t,
                        SampleType::F64,
                        0,
                        [0; CH],
                    );
                    assert_eq!(prev_t, case.want_prev, "u64 AVX512 CH{CH} P{PRED} prev");
                    assert_eq!(dst_t, case.want_dst, "u64 AVX512 CH{CH} P{PRED} dst");
                }
            }
        }
    }

    fn check_ordered32<const CH: usize>(cases: &[Case32], perm: &dyn core::fmt::Display) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            ordered_row32::<CH>(
                rows32::<CH>(&case.res),
                &mut prev,
                &mut dst,
                SampleType::F32,
                case.first_row,
            );
            assert_eq!(
                prev, case.want_prev,
                "ordered u32 CH{CH} case{i} prev {perm}"
            );
            assert_eq!(dst, case.want_dst, "ordered u32 CH{CH} case{i} dst {perm}");
        }
    }

    fn check_ordered64<const CH: usize>(cases: &[Case64], perm: &dyn core::fmt::Display) {
        for (i, case) in cases.iter().enumerate() {
            let mut prev = case.prev0.clone();
            let mut dst = vec![0xa5u8; case.want_dst.len()];
            ordered_row64::<CH>(
                rows64::<CH>(&case.res),
                &mut prev,
                &mut dst,
                SampleType::F64,
                case.first_row,
            );
            assert_eq!(
                prev, case.want_prev,
                "ordered u64 CH{CH} case{i} prev {perm}"
            );
            assert_eq!(dst, case.want_dst, "ordered u64 CH{CH} case{i} dst {perm}");
        }
    }

    macro_rules! planar_cases {
        ($name:ident, $make32:ident, $make64:ident, $pred:expr) => {
            let $name = (
                $make32::<1, $pred>(0x1000 + $pred as u64),
                $make32::<3, $pred>(0x2000 + $pred as u64),
                $make32::<4, $pred>(0x3000 + $pred as u64),
                $make64::<1, $pred>(0x4000 + $pred as u64),
                $make64::<3, $pred>(0x5000 + $pred as u64),
                $make64::<4, $pred>(0x6000 + $pred as u64),
            );
        };
    }

    macro_rules! check_planar_cases {
        ($name:ident, $pred:expr, $perm:expr) => {
            check_planar32::<1, $pred>(&$name.0, $perm);
            check_planar32::<3, $pred>(&$name.1, $perm);
            check_planar32::<4, $pred>(&$name.2, $perm);
            check_planar64::<1, $pred>(&$name.3, $perm);
            check_planar64::<3, $pred>(&$name.4, $perm);
            check_planar64::<4, $pred>(&$name.5, $perm);
        };
    }

    #[test]
    fn fused_rows_match_scalar_generated_widths_all_tiers() {
        planar_cases!(p0, make_planar32, make_planar64, 0);
        planar_cases!(p1, make_planar32, make_planar64, 1);
        planar_cases!(p2, make_planar32, make_planar64, 2);
        planar_cases!(p3, make_planar32, make_planar64, 3);
        let o32_1 = make_ordered32::<1>(0x7100);
        let o32_3 = make_ordered32::<3>(0x7200);
        let o32_4 = make_ordered32::<4>(0x7300);
        let o64_1 = make_ordered64::<1>(0x7400);
        let o64_3 = make_ordered64::<3>(0x7500);
        let o64_4 = make_ordered64::<4>(0x7600);

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            check_planar_cases!(p0, 0, perm);
            check_planar_cases!(p1, 1, perm);
            check_planar_cases!(p2, 2, perm);
            check_planar_cases!(p3, 3, perm);
            check_ordered32::<1>(&o32_1, perm);
            check_ordered32::<3>(&o32_3, perm);
            check_ordered32::<4>(&o32_4, perm);
            check_ordered64::<1>(&o64_1, perm);
            check_ordered64::<3>(&o64_3, perm);
            check_ordered64::<4>(&o64_4, perm);
        });
        assert!(report.permutations_run >= 1);
    }
}
