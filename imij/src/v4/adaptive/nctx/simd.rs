#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(target_arch = "x86_64")]
mod x86;
use super::pixels::{self, Sample};
use super::wire::Coded;
use super::*;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use archmage::prelude::*;

pub(super) fn contexts<T: Sample>(north: &[[T; LANES]], dst: &mut [[u16; LANES]]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        if T::WIDE {
            x86::contexts16(t, bytemuck::cast_slice(north), dst);
        } else {
            x86::contexts8(t, bytemuck::cast_slice(north), dst);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        if T::WIDE {
            neon::contexts16(t, bytemuck::cast_slice(north), dst);
        } else {
            neon::contexts8(t, bytemuck::cast_slice(north), dst);
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = Wasm128Token::summon() {
        if T::WIDE {
            wasm::contexts16(t, bytemuck::cast_slice(north), dst);
        } else {
            wasm::contexts8(t, bytemuck::cast_slice(north), dst);
        }
        return;
    }
    pixels::contexts(north, dst);
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) struct EntropyRow<'a, 'w, T> {
    pub coded: &'a mut Coded<'w>,
    pub table: &'a [u32; TABLE_SIZE],
    pub ctx: &'a [[u16; LANES]],
    pub dst: &'a mut [[T; LANES]],
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) fn decode_rgb<T: Sample>(rows: [EntropyRow<'_, '_, T>; 3]) -> Result<bool, Error> {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if !crate::v1::force_scalar()
        && !crate::v1::force_avx2()
        && let Some(t) = X64V4Token::summon()
    {
        x86::decode_avx512(t, rows)?;
        return Ok(true);
    }
    #[cfg(target_arch = "x86_64")]
    if !crate::v1::force_scalar()
        && let Some(t) = X64V3Token::summon()
    {
        x86::decode_avx2(t, rows)?;
        return Ok(true);
    }
    #[cfg(target_arch = "aarch64")]
    if !crate::v1::force_scalar()
        && let Some(t) = NeonToken::summon()
    {
        neon::decode_neon(t, rows)?;
        return Ok(true);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if !crate::v1::force_scalar()
        && let Some(t) = Wasm128Token::summon()
    {
        wasm::decode_wasm(t, rows)?;
        return Ok(true);
    }
    Ok(false)
}

#[inline(never)]
pub(super) fn decode_row<T: Sample>(
    coded: &mut Coded<'_>,
    table: &[u32],
    ctx: &[[u16; LANES]],
    dst: &mut [[T; LANES]],
) -> Result<(), Error> {
    let table: &[u32; TABLE_SIZE] = table.try_into().map_err(|_| BAD)?;
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if !crate::v1::force_scalar()
        && !crate::v1::force_avx2()
        && let Some(t) = X64V4Token::summon()
    {
        return x86::decode_avx512(
            t,
            [EntropyRow {
                coded,
                table,
                ctx,
                dst,
            }],
        );
    }
    #[cfg(target_arch = "x86_64")]
    if !crate::v1::force_scalar()
        && let Some(t) = X64V3Token::summon()
    {
        return x86::decode_avx2(
            t,
            [EntropyRow {
                coded,
                table,
                ctx,
                dst,
            }],
        );
    }
    #[cfg(target_arch = "aarch64")]
    if !crate::v1::force_scalar()
        && let Some(t) = NeonToken::summon()
    {
        return neon::decode_neon(
            t,
            [EntropyRow {
                coded,
                table,
                ctx,
                dst,
            }],
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if !crate::v1::force_scalar()
        && let Some(t) = Wasm128Token::summon()
    {
        return wasm::decode_wasm(
            t,
            [EntropyRow {
                coded,
                table,
                ctx,
                dst,
            }],
        );
    }
    super::decode::scalar(coded, table, ctx, dst)
}

#[cfg(feature = "encode")]
pub(super) fn select_predictor<T: Sample>(
    row: &[[T; LANES]],
    north: &[[T; LANES]],
    widths: &[u32; LANES],
    dst: &mut [[T; LANES]],
    candidates: &mut [[[T; LANES]; 5]],
) -> u8 {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return if T::WIDE {
            x86::select16(
                t,
                bytemuck::cast_slice(row),
                bytemuck::cast_slice(north),
                widths,
                bytemuck::cast_slice_mut(dst),
                bytemuck::cast_slice_mut(candidates),
            )
        } else {
            x86::select8(
                t,
                bytemuck::cast_slice(row),
                bytemuck::cast_slice(north),
                widths,
                bytemuck::cast_slice_mut(dst),
                bytemuck::cast_slice_mut(candidates),
            )
        };
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        return if T::WIDE {
            neon::select16(
                t,
                bytemuck::cast_slice(row),
                bytemuck::cast_slice(north),
                widths,
                bytemuck::cast_slice_mut(dst),
                bytemuck::cast_slice_mut(candidates),
            )
        } else {
            neon::select8(
                t,
                bytemuck::cast_slice(row),
                bytemuck::cast_slice(north),
                widths,
                bytemuck::cast_slice_mut(dst),
                bytemuck::cast_slice_mut(candidates),
            )
        };
    }
    super::encode::select_scalar(row, north, widths, dst, candidates)
}

#[cfg(all(
    feature = "encode",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
// Only the last active lane can be short. The two masks cover all steps.
fn lane_masks<T: Sample>(widths: &[u32; LANES]) -> (usize, [T; LANES], [T; LANES]) {
    let steps = widths[0];
    let edge = widths
        .iter()
        .copied()
        .find(|&width| width != 0 && width != steps)
        .unwrap_or(steps) as usize;
    let full = widths.map(|w| T::from_u16(if w == steps { u16::MAX } else { 0 }));
    let active = widths.map(|w| T::from_u16(if w != 0 { u16::MAX } else { 0 }));
    (edge, full, active)
}

pub(super) fn write_rgb16_row(
    slots: [&[[u16; LANES]]; 3],
    sub_green: bool,
    widths: &[u32; LANES],
    dst: &mut [u8],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if !crate::v1::force_scalar()
        && let Some(t) = X64V3Token::summon()
    {
        if sub_green {
            x86::write_rgb16::<true>(t, slots, widths, dst);
        } else {
            x86::write_rgb16::<false>(t, slots, widths, dst);
        }
        return true;
    }
    #[cfg(target_arch = "aarch64")]
    if !crate::v1::force_scalar()
        && let Some(t) = NeonToken::summon()
    {
        if sub_green {
            neon::write_rgb16::<true>(t, slots, widths, dst);
        } else {
            neon::write_rgb16::<false>(t, slots, widths, dst);
        }
        return true;
    }
    let _ = (slots, sub_green, widths, dst);
    false
}
