use super::*;
use archmage::prelude::*;

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn refill8(_t: X64V3Token, state: __m256i, coded: &mut Coded<'_>) -> Result<__m256i, Error> {
    let need = _mm256_cmpgt_epi32(
        _mm256_set1_epi32((LOWER ^ (1 << 31)) as i32),
        _mm256_xor_si256(state, _mm256_set1_epi32(i32::MIN)),
    );
    let mask = _mm256_movemask_ps(_mm256_castsi256_ps(need)) as usize;
    if mask == 0 {
        return Ok(state);
    }
    let mut tail = core::mem::MaybeUninit::uninit();
    let words = coded.pop_block::<16>(mask.count_ones() as usize, &mut tail)?;
    let packed = _mm_shuffle_epi8(_mm_loadu_si128(words), _mm_loadu_si128(&EXPAND8[mask]));
    Ok(_mm256_blendv_epi8(
        state,
        _mm256_or_si256(
            _mm256_slli_epi32::<16>(state),
            _mm256_cvtepu16_epi32(packed),
        ),
        need,
    ))
}

static EXPAND8: [[u8; 16]; 256] = {
    let mut table = [[0x80; 16]; 256];
    let mut mask = 0usize;
    while mask < table.len() {
        let mut word = 0;
        let mut lane = 0;
        while lane < 8 {
            if (mask & (1 << lane)) != 0 {
                table[mask][2 * lane] = word;
                table[mask][2 * lane + 1] = word + 1;
                word += 2;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

#[attune(wrap, import_intrinsics)]
pub(super) fn decode_avx2<T: Sample>(
    t: X64V3Token,
    coded: &mut Coded<'_>,
    table: &[u32; TABLE_SIZE],
    ctx: &[[u16; LANES]],
    dst: &mut [[T; LANES]],
) -> Result<(), Error> {
    let halves = bytemuck::cast_ref::<_, [[u32; 8]; 2]>(&coded.states);
    let mut state = [
        _mm256_loadu_si256(&halves[0]),
        _mm256_loadu_si256(&halves[1]),
    ];
    let mut invalid = _mm256_setzero_si256();
    for (ctx, dst) in ctx.iter().zip(dst) {
        let co = bytemuck::cast_ref::<_, [[u16; 8]; 2]>(ctx);
        let mut symbol = [_mm256_setzero_si256(); 2];
        let mut nbits = symbol;
        for half in 0..2 {
            let index = _mm256_or_si256(
                _mm256_and_si256(state[half], _mm256_set1_epi32(511)),
                _mm256_cvtepu16_epi32(_mm_loadu_si128(&co[half])),
            );
            let mut indices = [0u64; 4];
            _mm256_storeu_si256(&mut indices, index);
            let pairs = indices.map(|pair| {
                let lo = table[(pair as usize) & (TABLE_SIZE - 1)];
                let hi = table[((pair >> 32) as usize) & (TABLE_SIZE - 1)];
                u64::from(lo) | (u64::from(hi) << 32)
            });
            let e = _mm256_loadu_si256(&pairs);
            invalid = _mm256_or_si256(invalid, e);
            let freq = _mm256_add_epi32(
                _mm256_and_si256(e, _mm256_set1_epi32(1023)),
                _mm256_set1_epi32(1),
            );
            let bias = _mm256_and_si256(_mm256_srli_epi32::<10>(e), _mm256_set1_epi32(1023));
            let next = _mm256_add_epi32(
                _mm256_mullo_epi32(freq, _mm256_srli_epi32::<9>(state[half])),
                bias,
            );
            state[half] = refill8(t, next, coded)?;
            symbol[half] = _mm256_srli_epi32::<20>(e);
            if T::WIDE {
                nbits[half] = _mm256_and_si256(_mm256_srli_epi32::<26>(e), _mm256_set1_epi32(15));
            }
        }
        if T::WIDE {
            for half in 0..2 {
                let one = _mm256_set1_epi32(1);
                let bits = nbits[half];
                let mask = _mm256_sub_epi32(_mm256_sllv_epi32(one, bits), one);
                let extra = _mm256_and_si256(state[half], mask);
                state[half] = refill8(t, _mm256_srlv_epi32(state[half], bits), coded)?;
                let token = _mm256_and_si256(symbol[half], _mm256_set1_epi32(63));
                let base = _mm256_sllv_epi32(
                    _mm256_or_si256(
                        _mm256_set1_epi32(4),
                        _mm256_and_si256(token, _mm256_set1_epi32(3)),
                    ),
                    bits,
                );
                let direct = _mm256_cmpgt_epi32(_mm256_set1_epi32(16), token);
                symbol[half] = _mm256_add_epi32(extra, _mm256_blendv_epi8(base, token, direct));
            }
        }
        // Bit 31 is only set by a missing table. Detect it before narrowing symbols.
        let narrowed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(symbol[0], symbol[1]));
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
    if _mm256_movemask_ps(_mm256_castsi256_ps(invalid)) != 0 {
        return Err(BAD);
    }
    for (dst, v) in bytemuck::cast_mut::<_, [[u32; 8]; 2]>(&mut coded.states)
        .iter_mut()
        .zip(state)
    {
        _mm256_storeu_si256(dst, v);
    }
    Ok(())
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn refill16(_t: X64V4Token, state: __m512i, coded: &mut Coded<'_>) -> Result<__m512i, Error> {
    let mask = _mm512_cmplt_epu32_mask(state, _mm512_set1_epi32(LOWER as i32));
    if mask == 0 {
        return Ok(state);
    }
    let mut tail = core::mem::MaybeUninit::uninit();
    let words = coded.pop_block::<32>(mask.count_ones() as usize, &mut tail)?;
    let w = _mm512_maskz_expand_epi32(mask, _mm512_cvtepu16_epi32(_mm256_loadu_si256(words)));
    Ok(_mm512_mask_mov_epi32(
        state,
        mask,
        _mm512_or_si512(_mm512_slli_epi32::<16>(state), w),
    ))
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn decode_avx512<T: Sample, const K: usize>(
    t: X64V4Token,
    rows: [EntropyRow<'_, '_, T>; K],
) -> Result<(), Error> {
    let mut rows = rows;
    use magetypes::simd::generic::u32x16;
    let mut states =
        core::array::from_fn::<_, K, _>(|ch| _mm512_loadu_si512(&rows[ch].coded.states));
    let mut invalid = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let prefix = _mm512_set1_epi32(511);
    let field = _mm512_set1_epi32(1023);
    let mut entries = [_mm512_setzero_si512(); K];
    for col in 0..rows[0].dst.len() {
        for (ch, row) in rows.iter().enumerate() {
            let ctx = _mm512_cvtepu16_epi32(_mm256_loadu_si256(&row.ctx[col]));
            let index = _mm512_or_si512(_mm512_and_si512(states[ch], prefix), ctx);
            entries[ch] = u32x16::<X64V4Token>::gather_wrapping(
                row.table,
                u32x16::<X64V4Token>::from_raw_t(t, index),
            )
            .raw();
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
            let state = refill16(t, next, row.coded)?;
            let dst = &mut row.dst[col];
            if T::WIDE {
                let bits = _mm512_and_si512(_mm512_srli_epi32::<26>(e), _mm512_set1_epi32(15));
                let token = _mm512_and_si512(_mm512_srli_epi32::<20>(e), _mm512_set1_epi32(63));
                let base = _mm512_sllv_epi32(
                    _mm512_or_si512(
                        _mm512_set1_epi32(4),
                        _mm512_and_si512(token, _mm512_set1_epi32(3)),
                    ),
                    bits,
                );
                let direct = _mm512_cmplt_epu32_mask(token, _mm512_set1_epi32(16));
                let extra =
                    _mm512_and_si512(state, _mm512_sub_epi32(_mm512_sllv_epi32(one, bits), one));
                let value = _mm512_add_epi32(extra, _mm512_mask_mov_epi32(base, direct, token));
                states[ch] = refill16(t, _mm512_srlv_epi32(state, bits), row.coded)?;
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
    if _mm512_movepi32_mask(invalid) != 0 {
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

macro_rules! spatial {
    ($predict:ident, $restore:ident, $select:ident, $ty:ty, $vec:ident,
     $load:ident, $store:ident, $zero:ident, $one:expr, $minus_one:expr,
     $add:ident, $sub:ident, $and:ident, $xor:ident, $blend:ident,
     $avg:ident, $minu:ident, $maxu:ident, $mins:ident, $maxs:ident, $subs:ident,
     $unzig:expr, $zig:expr, $abs:ident, $add_cost:expr, $sum_cost:expr) => {
        #[attune(wrap, import_intrinsics)]
        #[inline(always)]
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
        pub(super) fn $restore(
            t: X64V3Token,
            id: u8,
            first: bool,
            widths: &[usize; LANES],
            res: &[[$ty; LANES]],
            north: &[[$ty; LANES]],
            dst: &mut [[$ty; LANES]],
        ) {
            let mut w = if first { $zero() } else { $load(&north[0]) };
            let mut nw = w;
            let (edge, full, active) = lane_masks::<$ty>(widths);
            let (full, active) = ($load(&full), $load(&active));
            let last = res.len() - 1;
            macro_rules! restore {
                ($pred:expr) => {{
                    for (x, (out, delta)) in dst.iter_mut().zip(res).enumerate() {
                        let n = $load(&north[x]);
                        let ne = if $pred == pixels::CLAMPED && x < last {
                            $blend(
                                n,
                                $load(&north[x + 1]),
                                if x + 1 < edge { active } else { full },
                            )
                        } else {
                            n
                        };
                        let value = $add($predict(t, $pred, w, n, nw, ne), ($unzig)($load(delta)));
                        $store(out, value);
                        w = value;
                        nw = n;
                    }
                }};
            }
            match id {
                pixels::W => restore!(pixels::W),
                pixels::N => restore!(pixels::N),
                pixels::AVG => restore!(pixels::AVG),
                pixels::MED => restore!(pixels::MED),
                _ => restore!(pixels::CLAMPED),
            }
        }

        #[cfg(feature = "encode")]
        #[attune(wrap, import_intrinsics)]
        pub(super) fn $select(
            t: X64V3Token,
            row: &[[$ty; LANES]],
            north: &[[$ty; LANES]],
            widths: &[usize; LANES],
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

spatial!(
    predict8,
    restore8,
    select8,
    u8,
    __m128i,
    _mm_loadu_si128,
    _mm_storeu_si128,
    _mm_setzero_si128,
    _mm_set1_epi8(1),
    _mm_set1_epi8(-1),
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

spatial!(
    predict16,
    restore16,
    select16,
    u16,
    __m256i,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    _mm256_setzero_si256,
    _mm256_set1_epi16(1),
    _mm256_set1_epi16(-1),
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
        _mm256_srli_epi16::<1>(delta),
        _mm256_sub_epi16(
            _mm256_setzero_si256(),
            _mm256_and_si256(delta, _mm256_set1_epi16(1))
        )
    ),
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
fn transpose8(_t: X64V3Token, rows: [__m128i; LANES]) -> [__m128i; LANES] {
    let mut a = [_mm_setzero_si128(); LANES];
    let mut b = a;
    for i in 0..8 {
        a[i] = _mm_unpacklo_epi8(rows[2 * i], rows[2 * i + 1]);
        a[8 + i] = _mm_unpackhi_epi8(rows[2 * i], rows[2 * i + 1]);
    }
    for half in [0, 8] {
        for i in 0..4 {
            b[half + i] = _mm_unpacklo_epi16(a[half + 2 * i], a[half + 2 * i + 1]);
            b[half + 4 + i] = _mm_unpackhi_epi16(a[half + 2 * i], a[half + 2 * i + 1]);
        }
    }
    for quarter in [0, 4, 8, 12] {
        for i in 0..2 {
            a[quarter + i] = _mm_unpacklo_epi32(b[quarter + 2 * i], b[quarter + 2 * i + 1]);
            a[quarter + 2 + i] = _mm_unpackhi_epi32(b[quarter + 2 * i], b[quarter + 2 * i + 1]);
        }
    }
    for i in (0..LANES).step_by(2) {
        b[i] = _mm_unpacklo_epi64(a[i], a[i + 1]);
        b[i + 1] = _mm_unpackhi_epi64(a[i], a[i + 1]);
    }
    b
}

#[attune(wrap, import_intrinsics)]
pub(super) fn write_rgb8(
    t: X64V3Token,
    [g, r, b]: [&[[u8; LANES]]; 3],
    widths: &[usize; LANES],
    dst: &mut [u8],
) {
    let steps = g.len();
    let masks = crate::recon::RGB8_SHUF.map(|part| part.map(|v| _mm_loadu_si128(&v)));
    for start in (0..steps).step_by(LANES) {
        let n = (steps - start).min(LANES);
        let mut gg = [_mm_setzero_si128(); LANES];
        let mut rr = gg;
        let mut bb = gg;
        for x in 0..n {
            gg[x] = _mm_loadu_si128(&g[start + x]);
            rr[x] = _mm_add_epi8(_mm_loadu_si128(&r[start + x]), gg[x]);
            bb[x] = _mm_add_epi8(_mm_loadu_si128(&b[start + x]), gg[x]);
        }
        let gg = transpose8(t, gg);
        let rr = transpose8(t, rr);
        let bb = transpose8(t, bb);
        for (lane, &width) in widths.iter().enumerate() {
            let count = width.saturating_sub(start).min(LANES);
            if count == 0 {
                continue;
            }
            let offset = 3 * (lane * steps + start);
            let mut tail = [0u8; 48];
            let packed = if count == LANES {
                dst[offset..][..48].as_chunks_mut::<16>().0
            } else {
                tail.as_chunks_mut::<16>().0
            };
            for (chunk, [r, g, b]) in packed.iter_mut().zip(masks) {
                let v = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(rr[lane], r), _mm_shuffle_epi8(gg[lane], g)),
                    _mm_shuffle_epi8(bb[lane], b),
                );
                _mm_storeu_si128(chunk, v);
            }
            if count != LANES {
                dst[offset..][..count * 3].copy_from_slice(&tail[..count * 3]);
            }
        }
    }
}

#[attune(wrap, import_intrinsics)]
pub(super) fn write_rgb16(
    t: X64V3Token,
    [g, r, b]: [&[[u16; LANES]]; 3],
    widths: &[usize; LANES],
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
            rr[x] = _mm256_add_epi16(_mm256_loadu_si256(&r[start + x]), gg[x]);
            bb[x] = _mm256_add_epi16(_mm256_loadu_si256(&b[start + x]), gg[x]);
        }
        let gg = crate::recon::out_avx2::transpose16(t, &gg);
        let rr = crate::recon::out_avx2::transpose16(t, &rr);
        let bb = crate::recon::out_avx2::transpose16(t, &bb);
        for (lane, &width) in widths.iter().enumerate() {
            let count = width.saturating_sub(start).min(LANES);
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
