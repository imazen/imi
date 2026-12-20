use super::*;
use crate::rans::core_wasm::refill8_wasm128;

#[inline(always)]
fn gather4(table: &[u32; TABLE_SIZE], indices: [u64; 2]) -> [u64; 2] {
    indices.map(|pair| {
        let lo = table[(pair as usize) & (TABLE_SIZE - 1)];
        let hi = table[((pair >> 32) as usize) & (TABLE_SIZE - 1)];
        u64::from(lo) | (u64::from(hi) << 32)
    })
}

#[attune(wrap, import_intrinsics)]
pub(super) fn decode_wasm<T: Sample, const K: usize>(
    t: Wasm128Token,
    rows: [EntropyRow<'_, '_, T>; K],
) -> Result<(), Error> {
    let mut rows = rows;
    let mut state = rows.each_ref().map(|row| {
        let initial = bytemuck::cast_ref::<[u32; LANES], [[u8; 16]; 4]>(&row.coded.states);
        initial.map(|q| v128_load(&q))
    });
    let mut wp = rows.each_ref().map(|row| row.coded.wp);
    let mut invalid = u32x4_splat(0);
    let mut entries = [[u32x4_splat(0); 4]; K];
    let mut entries_raw = [[[0u32; 4]; 4]; K];
    let scale_mask = u32x4_splat((SCALE - 1) as u32);
    let c1023 = u32x4_splat(1023);
    let one = u32x4_splat(1);

    for col in 0..rows[0].dst.len() {
        for (ch, row) in rows.iter().enumerate() {
            let ctx = bytemuck::cast_ref::<[u16; LANES], [[u8; 8]; 4]>(&row.ctx[col]);
            for q in 0..4 {
                let index = v128_or(
                    v128_and(state[ch][q], scale_mask),
                    u32x4_extend_low_u16x8(u64x2(u64::from_ne_bytes(ctx[q]), 0)),
                );
                let g = gather4(
                    row.table,
                    [
                        u64x2_extract_lane::<0>(index),
                        u64x2_extract_lane::<1>(index),
                    ],
                );
                entries[ch][q] = u64x2(g[0], g[1]);
                if T::WIDE {
                    entries_raw[ch][q] = bytemuck::cast(g);
                }
            }
        }
        for (ch, row) in rows.iter_mut().enumerate() {
            let es = entries[ch];
            invalid = v128_or(
                invalid,
                v128_or(v128_or(es[0], es[1]), v128_or(es[2], es[3])),
            );
            let mut next = [u32x4_splat(0); 4];
            for q in 0..4 {
                let e = es[q];
                let f = i32x4_add(v128_and(e, c1023), one);
                let bias = v128_and(u32x4_shr(e, 10), c1023);
                next[q] = i32x4_add(i32x4_mul(f, u32x4_shr(state[ch][q], 9)), bias);
            }
            let (s0, s1) = refill8_wasm128(t, next[0], next[1], &row.coded.words, &mut wp[ch]);
            let (s2, s3) = refill8_wasm128(t, next[2], next[3], &row.coded.words, &mut wp[ch]);
            state[ch] = [s0, s1, s2, s3];

            let dst = &mut row.dst[col];
            if T::WIDE {
                let any_extra = v128_and(
                    v128_or(v128_or(es[0], es[1]), v128_or(es[2], es[3])),
                    u32x4_splat(0xF000_0000),
                );
                if !v128_any_true(any_extra) {
                    let mask63 = u32x4_splat(63);
                    let v0 = v128_and(u32x4_shr(es[0], 20), mask63);
                    let v1 = v128_and(u32x4_shr(es[1], 20), mask63);
                    let v2 = v128_and(u32x4_shr(es[2], 20), mask63);
                    let v3 = v128_and(u32x4_shr(es[3], 20), mask63);
                    let [lo, hi] = bytemuck::cast_mut::<_, [[u8; 16]; 2]>(dst);
                    v128_store(lo, u16x8_narrow_i32x4(v0, v1));
                    v128_store(hi, u16x8_narrow_i32x4(v2, v3));
                } else {
                    let mut shifted = [u32x4_splat(0); 4];
                    for q in 0..4 {
                        let mut st = bytemuck::cast::<_, [u32; 4]>([
                            u64x2_extract_lane::<0>(state[ch][q]),
                            u64x2_extract_lane::<1>(state[ch][q]),
                        ]);
                        for lane in 0..4 {
                            let token = (entries_raw[ch][q][lane] >> 20) & 63;
                            let (base, width) = super::super::wire::token_parts(token);
                            dst[4 * q + lane] =
                                T::from_u16(base + (st[lane] & ((1 << width) - 1)) as u16);
                            st[lane] >>= width;
                        }
                        let [lo, hi] = bytemuck::cast::<_, [u64; 2]>(st);
                        shifted[q] = u64x2(lo, hi);
                    }
                    let (r0, r1) =
                        refill8_wasm128(t, shifted[0], shifted[1], &row.coded.words, &mut wp[ch]);
                    let (r2, r3) =
                        refill8_wasm128(t, shifted[2], shifted[3], &row.coded.words, &mut wp[ch]);
                    state[ch] = [r0, r1, r2, r3];
                }
            } else {
                let lo = u16x8_narrow_i32x4(u32x4_shr(es[0], 20), u32x4_shr(es[1], 20));
                let hi = u16x8_narrow_i32x4(u32x4_shr(es[2], 20), u32x4_shr(es[3], 20));
                let out = u8x16_narrow_i16x8(lo, hi);
                v128_store(bytemuck::cast_mut::<_, [u8; LANES]>(dst), out);
            }
        }
    }
    if v128_any_true(v128_and(invalid, u32x4_splat(MISSING_ENTRY)))
        || rows.iter().zip(wp).any(|(r, p)| p > r.coded.words.len)
    {
        return Err(BAD);
    }
    for (ch, row) in rows.iter_mut().enumerate() {
        row.coded.wp = wp[ch];
        for (dst, value) in bytemuck::cast_mut::<[u32; LANES], [[u8; 16]; 4]>(&mut row.coded.states)
            .iter_mut()
            .zip(state[ch])
        {
            v128_store(dst, value);
        }
    }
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
