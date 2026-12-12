use super::*;

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn refill4(_t: Wasm128Token, state: v128, coded: &mut Coded<'_>) -> Result<v128, Error> {
    let need = u32x4_lt(state, u32x4_splat(LOWER));
    let mask = i32x4_bitmask(need) as usize;
    if mask == 0 {
        return Ok(state);
    }
    let mut tail = core::mem::MaybeUninit::uninit();
    let words = coded.pop_block::<8>(mask.count_ones() as usize, &mut tail)?;
    let words = u64x2(u64::from_le_bytes(*words), 0);
    let shuffle = u128::from_le_bytes(EXPAND4[mask]);
    let shuffle = bytemuck::cast::<u128, [u64; 2]>(shuffle);
    let w = u8x16_swizzle(words, u64x2(shuffle[0], shuffle[1]));
    Ok(v128_bitselect(
        v128_or(i32x4_shl(state, 16), w),
        state,
        need,
    ))
}

#[attune(wrap, import_intrinsics)]
pub(super) fn decode_wasm<T: Sample>(
    t: Wasm128Token,
    coded: &mut Coded<'_>,
    table: &[u32; TABLE_SIZE],
    ctx: &[[u16; LANES]],
    dst: &mut [[T; LANES]],
) -> Result<(), Error> {
    let initial = bytemuck::cast_ref::<_, [[u64; 2]; 4]>(&coded.states);
    let mut state = initial.map(|[lo, hi]| u64x2(lo, hi));
    let mut invalid = u32x4_splat(0);
    for (ctx, dst) in ctx.iter().zip(dst) {
        let ctx = bytemuck::cast_ref::<_, [u64; 4]>(ctx);
        let mut values = [u32x4_splat(0); 4];
        let mut widths = [[0; 4]; 4];
        for q in 0..4 {
            let index = v128_or(
                v128_and(state[q], u32x4_splat(511)),
                u32x4_extend_low_u16x8(u64x2(ctx[q], 0)),
            );
            let entries = gather4(
                table,
                [
                    u64x2_extract_lane::<0>(index),
                    u64x2_extract_lane::<1>(index),
                ],
            );
            let e = u64x2(entries[0], entries[1]);
            invalid = v128_or(invalid, e);
            let f = i32x4_add(v128_and(e, u32x4_splat(1023)), u32x4_splat(1));
            let bias = v128_and(u32x4_shr(e, 10), u32x4_splat(1023));
            let next = i32x4_add(i32x4_mul(f, u32x4_shr(state[q], 9)), bias);
            state[q] = refill4(t, next, coded)?;
            values[q] = u32x4_shr(e, 20);
            if T::WIDE {
                widths[q] = bytemuck::cast(entries);
            }
        }
        if T::WIDE {
            for q in 0..4 {
                // WASM SIMD shifts share one count. Extract the token's
                // variable-width bypass field for each lane, then refill
                // the four resulting states together.
                let mut states = bytemuck::cast::<_, [u32; 4]>([
                    u64x2_extract_lane::<0>(state[q]),
                    u64x2_extract_lane::<1>(state[q]),
                ]);
                for lane in 0..4 {
                    let token = (widths[q][lane] >> 20) & 63;
                    let (base, width) = super::super::wire::token_parts(token);
                    dst[4 * q + lane] =
                        T::from_u16(base + (states[lane] & ((1 << width) - 1)) as u16);
                    states[lane] >>= width;
                }
                let [lo, hi] = bytemuck::cast::<_, [u64; 2]>(states);
                state[q] = refill4(t, u64x2(lo, hi), coded)?;
            }
        } else {
            let lo = u16x8_narrow_i32x4(values[0], values[1]);
            let hi = u16x8_narrow_i32x4(values[2], values[3]);
            let out = u8x16_narrow_i16x8(lo, hi);
            *bytemuck::cast_mut::<_, [u64; 2]>(dst) =
                [u64x2_extract_lane::<0>(out), u64x2_extract_lane::<1>(out)];
        }
    }
    if i32x4_bitmask(invalid) != 0 {
        return Err(BAD);
    }
    for (dst, value) in bytemuck::cast_mut::<_, [[u64; 2]; 4]>(&mut coded.states)
        .iter_mut()
        .zip(state)
    {
        *dst = [
            u64x2_extract_lane::<0>(value),
            u64x2_extract_lane::<1>(value),
        ];
    }
    Ok(())
}
