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
