use super::*;
use crate::rans::core_wasm::refill4_wasm128;

#[inline(always)]
fn gather4(table: &[u32; TABLE_SIZE], indices: [u64; 2]) -> [u64; 2] {
    indices.map(|pair| {
        let lo = table[(pair as usize) & (TABLE_SIZE - 1)];
        let hi = table[((pair >> 32) as usize) & (TABLE_SIZE - 1)];
        u64::from(lo) | (u64::from(hi) << 32)
    })
}

#[attune(wrap, import_intrinsics)]
pub(super) fn decode_wasm<T: Sample>(
    t: Wasm128Token,
    coded: &mut Coded<'_>,
    table: &[u32; TABLE_SIZE],
    ctx: &[[u16; LANES]],
    dst: &mut [[T; LANES]],
) -> Result<(), Error> {
    let initial = bytemuck::cast_ref::<[u32; LANES], [[u8; 16]; 4]>(&coded.states);
    let mut state = initial.map(|q| v128_load(&q));
    let mut wp = coded.wp;
    let words = &coded.words;
    let mut invalid = u32x4_splat(0);
    for (ctx, dst) in ctx.iter().zip(dst) {
        let ctx = bytemuck::cast_ref::<[u16; LANES], [[u8; 8]; 4]>(ctx);
        let mut values = [u32x4_splat(0); 4];
        let mut entries_raw = [[0u32; 4]; 4];
        for q in 0..4 {
            let index = v128_or(
                v128_and(state[q], u32x4_splat(511)),
                u32x4_extend_low_u16x8(u64x2(u64::from_ne_bytes(ctx[q]), 0)),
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
            state[q] = refill4_wasm128(t, next, words, &mut wp);
            values[q] = u32x4_shr(e, 20);
            if T::WIDE {
                entries_raw[q] = bytemuck::cast(entries);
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
                    let token = (entries_raw[q][lane] >> 20) & 63;
                    let (base, width) = super::super::wire::token_parts(token);
                    dst[4 * q + lane] =
                        T::from_u16(base + (states[lane] & ((1 << width) - 1)) as u16);
                    states[lane] >>= width;
                }
                let [lo, hi] = bytemuck::cast::<_, [u64; 2]>(states);
                state[q] = refill4_wasm128(t, u64x2(lo, hi), words, &mut wp);
            }
        } else {
            let lo = u16x8_narrow_i32x4(values[0], values[1]);
            let hi = u16x8_narrow_i32x4(values[2], values[3]);
            let out = u8x16_narrow_i16x8(lo, hi);
            v128_store(bytemuck::cast_mut::<_, [u8; LANES]>(dst), out);
        }
    }
    if v128_any_true(v128_and(invalid, u32x4_splat(MISSING_ENTRY))) || wp > words.len {
        return Err(BAD);
    }
    for (dst, value) in bytemuck::cast_mut::<[u32; LANES], [[u8; 16]; 4]>(&mut coded.states)
        .iter_mut()
        .zip(state)
    {
        v128_store(dst, value);
    }
    coded.wp = wp;
    Ok(())
}

#[attune(wrap, import_intrinsics)]
pub(super) fn contexts8(_t: Wasm128Token, north: &[[u8; LANES]], dst: &mut [[u16; LANES]]) {
    let mut center = i8x16_abs(v128_load(&north[0]));
    let mut left = center;
    for (x, dst) in dst.iter_mut().enumerate() {
        let right = north
            .get(x + 1)
            .map_or(center, |row| i8x16_abs(v128_load(row)));
        let act = u8x16_add_sat(u8x16_add_sat(center, center), u8x16_add_sat(left, right));
        let mut ctx = u8x16_splat(0);
        for threshold in <u8 as Sample>::THRESHOLDS {
            ctx = i8x16_sub(ctx, u8x16_gt(act, u8x16_splat(threshold as u8)));
        }
        let [lo, hi] = bytemuck::cast_mut::<_, [[u8; 16]; 2]>(dst);
        v128_store(lo, i16x8_shl(u16x8_extend_low_u8x16(ctx), 9));
        v128_store(hi, i16x8_shl(u16x8_extend_high_u8x16(ctx), 9));
        left = center;
        center = right;
    }
}

#[attune(wrap, import_intrinsics)]
pub(super) fn contexts16(_t: Wasm128Token, north: &[[u16; LANES]], dst: &mut [[u16; LANES]]) {
    let load = |row: &[u16; LANES]| {
        let [lo, hi] = bytemuck::cast_ref::<_, [[u8; 16]; 2]>(row);
        [v128_load(lo), v128_load(hi)]
    };
    let mut center = load(&north[0]);
    let mut left = center;
    for (x, dst) in dst.iter_mut().enumerate() {
        let right = north.get(x + 1).map_or(center, load);
        for (part, dst) in bytemuck::cast_mut::<_, [[u8; 16]; 2]>(dst)
            .iter_mut()
            .enumerate()
        {
            let act = u16x8_add_sat(
                u16x8_add_sat(center[part], center[part]),
                u16x8_add_sat(left[part], right[part]),
            );
            let mut ctx = u16x8_splat(0);
            for threshold in <u16 as Sample>::THRESHOLDS {
                ctx = i16x8_sub(ctx, u16x8_gt(act, u16x8_splat(threshold)));
            }
            v128_store(dst, i16x8_shl(ctx, 9));
        }
        left = center;
        center = right;
    }
}
