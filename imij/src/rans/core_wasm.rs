//! Shared WASM128 16-lane rANS core primitives (`#![forbid(unsafe_code)]`).
//!
//! Single canonical 4 KiB `REFILL_SHUFFLES` table and 8-lane `refill_wasm128`
//! shared by Tag 0 portable, Tag 4 North-context rANS, and `lossy/entropy_portable.rs`.

use super::core::Words;

/// 4 KiB byte-swizzle expansion table for 8-lane wasm128 refill: compacts
/// 16-bit LE stream words into the lanes needing refill in low-to-high lane order.
pub(crate) const REFILL_SHUFFLES: [[u8; 16]; 256] = {
    let mut table = [[128; 16]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut rank = 0;
        let mut lane = 0;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                table[mask][2 * lane] = 2 * rank;
                table[mask][2 * lane + 1] = 2 * rank + 1;
                rank += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

/// Byte swizzle using `i8x16_relaxed_swizzle` on `relaxed-simd` (deterministic
/// here because every selected lane index in `REFILL_SHUFFLES` is in `0..16`,
/// and unselected lanes are masked away by `laneselect_wasm`), falling back to
/// strict `u8x16_swizzle` otherwise.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(crate) fn swizzle_wasm(
    input: core::arch::wasm32::v128,
    indices: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    #[cfg(target_feature = "relaxed-simd")]
    {
        core::arch::wasm32::i8x16_relaxed_swizzle(input, indices)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        core::arch::wasm32::u8x16_swizzle(input, indices)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(crate) fn laneselect_wasm(
    a: core::arch::wasm32::v128,
    b: core::arch::wasm32::v128,
    mask: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    #[cfg(target_feature = "relaxed-simd")]
    {
        core::arch::wasm32::i32x4_relaxed_laneselect(a, b, mask)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        core::arch::wasm32::v128_bitselect(a, b, mask)
    }
}

/// 8-lane wasm128 rANS renormalization refill from [`Words`] (magetypes `u32x8` API).
#[inline(always)]
pub(crate) fn refill_wasm128(
    token: archmage::Wasm128Token,
    value: magetypes::simd::generic::u32x8<archmage::Wasm128Token>,
    need: magetypes::simd::generic::u32x8<archmage::Wasm128Token>,
    words: &Words<'_>,
    wp: &mut usize,
) -> magetypes::simd::generic::u32x8<archmage::Wasm128Token> {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{u8x16, u32x8};
    let mask = need.bitmask();
    if mask == 0 {
        return value;
    }
    let input = u8x16::load_t(token, words.chunk(*wp)[..16].try_into().unwrap()).into_repr();
    let indices = u8x16::load_t(token, &REFILL_SHUFFLES[mask as usize & 255]).into_repr();
    let packed = swizzle_wasm(input, indices);
    let refill = u32x8::from_repr_t(
        token,
        [
            u32x4_extend_low_u16x8(packed),
            u32x4_extend_high_u16x8(packed),
        ],
    );
    *wp += mask.count_ones() as usize;
    crate::wasm_relaxed::sel_u32x8_wasm128(token, need, value.shl_const::<16>() | refill, value)
}

/// 8-lane wasm128 rANS renormalization refill on a pair of raw `v128` quarters,
/// sharing one [`Words::chunk`] load and one byte swizzle across 8 lanes.
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn refill8_wasm128(
    _token: archmage::Wasm128Token,
    lo: core::arch::wasm32::v128,
    hi: core::arch::wasm32::v128,
    words: &Words<'_>,
    wp: &mut usize,
) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use super::core::RANS_L;
    let lim = u32x4_splat(RANS_L);
    let need0 = u32x4_lt(lo, lim);
    let need1 = u32x4_lt(hi, lim);
    let mask = (i32x4_bitmask(need0) | (i32x4_bitmask(need1) << 4)) as usize;
    if mask == 0 {
        return (lo, hi);
    }
    let chunk: &[u8; 16] = words.chunk(*wp)[..16].try_into().unwrap();
    let input = v128_load(chunk);
    let indices = v128_load(&REFILL_SHUFFLES[mask & 255]);
    let packed = swizzle_wasm(input, indices);
    let w0 = u32x4_extend_low_u16x8(packed);
    let w1 = u32x4_extend_high_u16x8(packed);
    *wp += mask.count_ones() as usize;
    (
        laneselect_wasm(v128_or(i32x4_shl(lo, 16), w0), lo, need0),
        laneselect_wasm(v128_or(i32x4_shl(hi, 16), w1), hi, need1),
    )
}

/// 4-lane wasm128 rANS renormalization refill from [`Words`] reusing the low
/// 16 entries of [`REFILL_SHUFFLES`] (zero extra shuffle tables).
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn refill4_wasm128(
    _token: archmage::Wasm128Token,
    state: core::arch::wasm32::v128,
    words: &Words<'_>,
    wp: &mut usize,
) -> core::arch::wasm32::v128 {
    use super::core::RANS_L;
    let need = u32x4_lt(state, u32x4_splat(RANS_L));
    let mask = i32x4_bitmask(need) as usize;
    if mask == 0 {
        return state;
    }
    let chunk: &[u8; 16] = words.chunk(*wp)[..16].try_into().unwrap();
    let input = v128_load(chunk);
    let indices = v128_load(&REFILL_SHUFFLES[mask & 15]);
    let w = u32x4_extend_low_u16x8(swizzle_wasm(input, indices));
    *wp += mask.count_ones() as usize;
    laneselect_wasm(v128_or(i32x4_shl(state, 16), w), state, need)
}

/// Scalar counterpart of [`refill_wasm128`] for portable `#[magetypes]` bodies.
#[inline(always)]
pub(crate) fn refill_scalar(
    token: archmage::ScalarToken,
    value: magetypes::simd::generic::u32x8<archmage::ScalarToken>,
    need: magetypes::simd::generic::u32x8<archmage::ScalarToken>,
    words: &Words<'_>,
    wp: &mut usize,
) -> magetypes::simd::generic::u32x8<archmage::ScalarToken> {
    use magetypes::simd::generic::u32x8;
    let mut out = value.to_array();
    let mut mask = need.bitmask();
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        out[lane] = (out[lane] << 16) | words.word(*wp) as u32;
        *wp += 1;
    }
    u32x8::from_array_t(token, out)
}
