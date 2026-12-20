use super::*;
use crate::rans::core_avx2::{gather8, ld32, refill, st32, token_update_all};
#[cfg(feature = "avx512")]
use crate::rans::core_avx512::{gather_dec512, ld32 as ld32_512, refill512};
use archmage::prelude::*;

#[attune(wrap, import_intrinsics)]
pub(super) fn decode_avx2<T: Sample, const K: usize>(
    t: X64V3Token,
    rows: [EntropyRow<'_, '_, T>; K],
) -> Result<(), Error> {
    let mut rows = rows;
    let mut state = rows.each_ref().map(|row| {
        [
            ld32(t, &row.coded.states[..8]),
            ld32(t, &row.coded.states[8..]),
        ]
    });
    let mut wp = rows.each_ref().map(|row| row.coded.wp);
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let mut invalid = zero;
    let mut entries = [[zero; 2]; K];

    for col in 0..rows[0].dst.len() {
        for (ch, row) in rows.iter().enumerate() {
            let co = bytemuck::cast_ref::<_, [[u16; 8]; 2]>(&row.ctx[col]);
            for half in 0..2 {
                let index = _mm256_or_si256(
                    _mm256_and_si256(state[ch][half], _mm256_set1_epi32(511)),
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(&co[half])),
                );
                entries[ch][half] = gather8::<TABLE_SIZE>(t, row.table, index);
            }
        }
        for (ch, row) in rows.iter_mut().enumerate() {
            let mut symbol = [zero; 2];
            for half in 0..2 {
                let e = entries[ch][half];
                invalid = _mm256_or_si256(invalid, e);
                token_update_all::<9>(t, e, &row.coded.words, &mut wp[ch], &mut state[ch][half]);
                symbol[half] = _mm256_srli_epi32::<20>(e);
            }
            if T::WIDE {
                let any_extra = _mm256_or_si256(entries[ch][0], entries[ch][1]);
                if _mm256_testz_si256(any_extra, _mm256_set1_epi32(0xF000_0000u32 as i32)) != 0 {
                    symbol[0] = _mm256_and_si256(symbol[0], _mm256_set1_epi32(63));
                    symbol[1] = _mm256_and_si256(symbol[1], _mm256_set1_epi32(63));
                } else {
                    for half in 0..2 {
                        let bits = _mm256_srli_epi32::<28>(entries[ch][half]);
                        let mask = _mm256_sub_epi32(_mm256_sllv_epi32(one, bits), one);
                        let extra = _mm256_and_si256(state[ch][half], mask);
                        let shifted = _mm256_srlv_epi32(state[ch][half], bits);
                        let need = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(shifted), zero);
                        state[ch][half] = refill(t, shifted, need, &row.coded.words, &mut wp[ch]);
                        let token = _mm256_and_si256(symbol[half], _mm256_set1_epi32(63));
                        let base = _mm256_sllv_epi32(
                            _mm256_or_si256(
                                _mm256_set1_epi32(4),
                                _mm256_and_si256(token, _mm256_set1_epi32(3)),
                            ),
                            bits,
                        );
                        let direct = _mm256_cmpgt_epi32(_mm256_set1_epi32(16), token);
                        symbol[half] =
                            _mm256_add_epi32(extra, _mm256_blendv_epi8(base, token, direct));
                    }
                }
            }
            let dst = &mut row.dst[col];
            let narrowed =
                _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(symbol[0], symbol[1]));
            if T::WIDE {
                _mm256_storeu_si256(bytemuck::cast_mut::<_, [u16; LANES]>(dst), narrowed);
            } else {
                let lo = _mm256_castsi256_si128(narrowed);
                let hi = _mm256_extracti128_si256::<1>(narrowed);
                _mm_storeu_si128(
                    bytemuck::cast_mut::<_, [u8; LANES]>(dst),
                    _mm_packus_epi16(lo, hi),
                );
            }
        }
    }
    if _mm256_testz_si256(invalid, _mm256_set1_epi32(MISSING_ENTRY as i32)) == 0
        || rows.iter().zip(wp).any(|(r, p)| p > r.coded.words.len)
    {
        return Err(BAD);
    }
    for (ch, row) in rows.iter_mut().enumerate() {
        st32(t, &mut row.coded.states[..8], state[ch][0]);
        st32(t, &mut row.coded.states[8..], state[ch][1]);
        row.coded.wp = wp[ch];
    }
    Ok(())
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn decode_avx512<T: Sample, const K: usize>(
    t: X64V4Token,
    rows: [EntropyRow<'_, '_, T>; K],
) -> Result<(), Error> {
    let mut rows = rows;
    let mut states = core::array::from_fn::<_, K, _>(|ch| ld32_512(t, &rows[ch].coded.states));
    let mut invalid = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let prefix = _mm512_set1_epi32(511);
    let field = _mm512_set1_epi32(1023);
    let lim = _mm512_set1_epi32(LOWER as i32);
    let mut entries = [_mm512_setzero_si512(); K];
    for col in 0..rows[0].dst.len() {
        for (ch, row) in rows.iter().enumerate() {
            let ctx = _mm512_cvtepu16_epi32(_mm256_loadu_si256(&row.ctx[col]));
            let index = _mm512_or_si512(_mm512_and_si512(states[ch], prefix), ctx);
            entries[ch] = gather_dec512::<TABLE_SIZE>(t, row.table, index);
        }
        for (ch, row) in rows.iter_mut().enumerate() {
            let e = entries[ch];
            invalid = _mm512_or_si512(invalid, e);
            let f = _mm512_add_epi32(_mm512_and_si512(e, field), one);
            let bias = _mm512_and_si512(_mm512_srli_epi32::<10>(e), field);
            let next = _mm512_add_epi32(
                _mm512_mullo_epi32(f, _mm512_srli_epi32::<9>(states[ch])),
                bias,
            );
            let need = _mm512_cmplt_epu32_mask(next, lim);
            let state = refill512(t, next, need, &row.coded.words, &mut row.coded.wp);
            let dst = &mut row.dst[col];
            if T::WIDE {
                let token = _mm512_and_si512(_mm512_srli_epi32::<20>(e), _mm512_set1_epi32(63));
                let value = if _mm512_test_epi32_mask(e, _mm512_set1_epi32(0xF000_0000u32 as i32))
                    == 0
                {
                    states[ch] = state;
                    token
                } else {
                    let bits = _mm512_srli_epi32::<28>(e);
                    let base = _mm512_sllv_epi32(
                        _mm512_or_si512(
                            _mm512_set1_epi32(4),
                            _mm512_and_si512(token, _mm512_set1_epi32(3)),
                        ),
                        bits,
                    );
                    let direct = _mm512_cmplt_epu32_mask(token, _mm512_set1_epi32(16));
                    let extra = _mm512_and_si512(
                        state,
                        _mm512_sub_epi32(_mm512_sllv_epi32(one, bits), one),
                    );
                    let shifted = _mm512_srlv_epi32(state, bits);
                    let need2 = _mm512_cmplt_epu32_mask(shifted, lim);
                    states[ch] = refill512(t, shifted, need2, &row.coded.words, &mut row.coded.wp);
                    _mm512_add_epi32(extra, _mm512_mask_mov_epi32(base, direct, token))
                };
                _mm256_storeu_si256(
                    bytemuck::cast_mut::<_, [u16; LANES]>(dst),
                    _mm512_cvtepi32_epi16(value),
                );
            } else {
                states[ch] = state;
                let value = _mm512_cvtepi32_epi8(_mm512_srli_epi32::<20>(e));
                _mm_storeu_si128(bytemuck::cast_mut::<_, [u8; LANES]>(dst), value);
            }
        }
    }
    if _mm512_test_epi32_mask(invalid, _mm512_set1_epi32(MISSING_ENTRY as i32)) != 0
        || rows.iter().any(|r| r.coded.wp > r.coded.words.len)
    {
        return Err(BAD);
    }
    for (row, state) in rows.iter_mut().zip(states) {
        _mm512_storeu_si512(&mut row.coded.states, state);
    }
    Ok(())
}

#[attune(wrap, import_intrinsics)]
pub(super) fn contexts8(_t: X64V3Token, north: &[[u8; LANES]], dst: &mut [[u16; LANES]]) {
    let zero = _mm_setzero_si128();
    let mut center = _mm_abs_epi8(_mm_loadu_si128(&north[0]));
    let mut left = center;
    for (x, out) in dst.iter_mut().enumerate() {
        let right = if let Some(next) = north.get(x + 1) {
            _mm_abs_epi8(_mm_loadu_si128(next))
        } else {
            center
        };
        let activity = _mm_adds_epu8(_mm_adds_epu8(center, center), _mm_adds_epu8(left, right));
        let mut ctx = zero;
        for threshold in <u8 as Sample>::THRESHOLDS {
            ctx = _mm_sub_epi8(
                ctx,
                _mm_cmpeq_epi8(
                    _mm_subs_epu8(activity, _mm_set1_epi8(threshold as i8)),
                    zero,
                ),
            );
        }
        // The comparisons above count the thresholds that were not exceeded.
        let ctx = _mm_sub_epi8(_mm_set1_epi8(3), ctx);
        _mm256_storeu_si256(out, _mm256_slli_epi16::<9>(_mm256_cvtepu8_epi16(ctx)));
        left = center;
        center = right;
    }
}

#[attune(wrap, import_intrinsics)]
pub(super) fn contexts16(_t: X64V3Token, north: &[[u16; LANES]], dst: &mut [[u16; LANES]]) {
    let zero = _mm256_setzero_si256();
    let sign = _mm256_set1_epi16(i16::MIN);
    let mut center = _mm256_loadu_si256(&north[0]);
    let mut left = center;
    for (x, out) in dst.iter_mut().enumerate() {
        let right = north
            .get(x + 1)
            .map_or(center, |row| _mm256_loadu_si256(row));
        let activity = _mm256_adds_epu16(
            _mm256_adds_epu16(center, center),
            _mm256_adds_epu16(left, right),
        );
        let biased = _mm256_xor_si256(activity, sign);
        let mut ctx = zero;
        for threshold in <u16 as Sample>::THRESHOLDS {
            ctx = _mm256_sub_epi16(
                ctx,
                _mm256_cmpgt_epi16(biased, _mm256_set1_epi16((threshold ^ 0x8000) as i16)),
            );
        }
        _mm256_storeu_si256(out, _mm256_slli_epi16::<9>(ctx));
        left = center;
        center = right;
    }
}

#[cfg(feature = "encode")]
macro_rules! spatial_select {
    ($predict:ident, $select:ident, $ty:ty, $vec:ident,
     $load:ident, $store:ident, $zero:ident, $one:expr,
     $add:ident, $sub:ident, $and:ident, $xor:ident, $blend:ident,
     $avg:ident, $minu:ident, $maxu:ident, $mins:ident, $maxs:ident, $subs:ident,
     $zig:expr, $abs:ident, $add_cost:expr, $sum_cost:expr) => {
        #[attune(v3, import_intrinsics)]
        fn $predict(_t: X64V3Token, id: u8, w: $vec, n: $vec, nw: $vec, ne: $vec) -> $vec {
            match id {
                pixels::W => w,
                pixels::N => n,
                pixels::AVG => $sub($avg(w, n), $and($xor(w, n), $one)),
                pixels::MED => $sub($add(w, n), $minu($maxu(w, n), $maxu($minu(w, n), nw))),
                pixels::CLAMPED => {
                    let dn = $sub(n, w);
                    let dne = $sub(ne, w);
                    let grad = $subs(dn, $sub(nw, w));
                    let lo = $mins($mins(dn, dne), $zero());
                    let hi = $maxs($maxs(dn, dne), $zero());
                    $add(w, $mins($maxs(grad, lo), hi))
                }
                _ => unreachable!(),
            }
        }

        #[attune(wrap, import_intrinsics)]
        pub(super) fn $select(
            t: X64V3Token,
            row: &[[$ty; LANES]],
            north: &[[$ty; LANES]],
            widths: &[u32; LANES],
            dst: &mut [[$ty; LANES]],
            saved: &mut [[[$ty; LANES]; 5]],
        ) -> u8 {
            let mut w = $load(&north[0]);
            let mut nw = w;
            let (edge, full, active) = lane_masks::<$ty>(widths);
            let (full, active) = ($load(&full), $load(&active));
            let mut costs = [($add_cost)(None, $zero()); 5];
            let last = row.len() - 1;
            for (x, ((cur, n), saved)) in row.iter().zip(north).zip(saved.iter_mut()).enumerate() {
                let cur = $load(cur);
                let n = $load(n);
                let ne = if x < last {
                    $blend(
                        n,
                        $load(&north[x + 1]),
                        if x + 1 < edge { active } else { full },
                    )
                } else {
                    n
                };
                let mask = if x < edge { active } else { full };
                for id in 0..5 {
                    let p = $predict(t, id as u8, w, n, nw, ne);
                    let delta = $and($sub(cur, p), mask);
                    costs[id] = ($add_cost)(Some(costs[id]), $abs(delta));
                    $store(&mut saved[id], ($zig)(delta));
                }
                w = cur;
                nw = n;
            }
            let totals = costs.map($sum_cost);
            let id = super::super::encode::best_predictor(&totals);
            for (dst, saved) in dst.iter_mut().zip(saved) {
                *dst = saved[id];
            }
            id as u8
        }
    };
}

#[cfg(feature = "encode")]
spatial_select!(
    predict8,
    select8,
    u8,
    __m128i,
    _mm_loadu_si128,
    _mm_storeu_si128,
    _mm_setzero_si128,
    _mm_set1_epi8(1),
    _mm_add_epi8,
    _mm_sub_epi8,
    _mm_and_si128,
    _mm_xor_si128,
    _mm_blendv_epi8,
    _mm_avg_epu8,
    _mm_min_epu8,
    _mm_max_epu8,
    _mm_min_epi8,
    _mm_max_epi8,
    _mm_subs_epi8,
    |delta| delta,
    _mm_abs_epi8,
    |cost: Option<__m128i>, delta| _mm_add_epi64(
        cost.unwrap_or_else(|| _mm_setzero_si128()),
        _mm_sad_epu8(delta, _mm_setzero_si128())
    ),
    |cost| {
        let mut sums = [0u64; 2];
        _mm_storeu_si128(&mut sums, cost);
        (sums[0] + sums[1]) as u32
    }
);

#[cfg(feature = "encode")]
spatial_select!(
    predict16,
    select16,
    u16,
    __m256i,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    _mm256_setzero_si256,
    _mm256_set1_epi16(1),
    _mm256_add_epi16,
    _mm256_sub_epi16,
    _mm256_and_si256,
    _mm256_xor_si256,
    _mm256_blendv_epi8,
    _mm256_avg_epu16,
    _mm256_min_epu16,
    _mm256_max_epu16,
    _mm256_min_epi16,
    _mm256_max_epi16,
    _mm256_subs_epi16,
    |delta| _mm256_xor_si256(
        _mm256_slli_epi16::<1>(delta),
        _mm256_srai_epi16::<15>(delta)
    ),
    _mm256_abs_epi16,
    |cost: Option<__m256i>, delta| {
        let cost = cost.unwrap_or_else(|| _mm256_setzero_si256());
        let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(delta));
        let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(delta));
        _mm256_add_epi32(cost, _mm256_add_epi32(lo, hi))
    },
    |cost| {
        let mut sums = [0u32; 8];
        _mm256_storeu_si256(&mut sums, cost);
        sums.into_iter().sum::<u32>()
    }
);

#[attune(wrap, import_intrinsics)]
pub(super) fn write_rgb16<const SUB: bool>(
    t: X64V3Token,
    [g, r, b]: [&[[u16; LANES]]; 3],
    widths: &[u32; LANES],
    dst: &mut [u8],
) {
    let steps = g.len();
    let masks = crate::recon::RGB16_SHUF.map(|part| part.map(|v| _mm_loadu_si128(&v)));
    for start in (0..steps).step_by(LANES) {
        let n = (steps - start).min(LANES);
        let mut gg = [_mm256_setzero_si256(); LANES];
        let mut rr = gg;
        let mut bb = gg;
        for x in 0..n {
            gg[x] = _mm256_loadu_si256(&g[start + x]);
            if SUB {
                rr[x] = _mm256_add_epi16(_mm256_loadu_si256(&r[start + x]), gg[x]);
                bb[x] = _mm256_add_epi16(_mm256_loadu_si256(&b[start + x]), gg[x]);
            } else {
                rr[x] = _mm256_loadu_si256(&r[start + x]);
                bb[x] = _mm256_loadu_si256(&b[start + x]);
            }
        }
        let gg = crate::recon::out_avx2::transpose16(t, &gg);
        let rr = crate::recon::out_avx2::transpose16(t, &rr);
        let bb = crate::recon::out_avx2::transpose16(t, &bb);
        for (lane, &width) in widths.iter().enumerate() {
            let count = (width as usize).saturating_sub(start).min(LANES);
            if count == 0 {
                continue;
            }
            let [g, r, b] = [gg[lane], rr[lane], bb[lane]];
            let halves = [
                [g, r, b].map(|v| _mm256_castsi256_si128(v)),
                [g, r, b].map(|v| _mm256_extracti128_si256::<1>(v)),
            ];
            let offset = 6 * (lane * steps + start);
            let mut tail = [0u8; 96];
            let packed = if count == LANES {
                dst[offset..][..96].as_chunks_mut::<16>().0
            } else {
                tail.as_chunks_mut::<16>().0
            };
            for (half, [g, r, b]) in halves.into_iter().enumerate() {
                for (chunk, [rm, gm, bm]) in packed[half * 3..][..3].iter_mut().zip(masks) {
                    let v = _mm_or_si128(
                        _mm_or_si128(_mm_shuffle_epi8(r, rm), _mm_shuffle_epi8(g, gm)),
                        _mm_shuffle_epi8(b, bm),
                    );
                    _mm_storeu_si128(chunk, v);
                }
            }
            if count != LANES {
                dst[offset..][..count * 6].copy_from_slice(&tail[..count * 6]);
            }
        }
    }
}
