use super::*;

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn refill16(
    _t: NeonToken,
    next: [uint32x4_t; 4],
    coded: &mut Coded<'_>,
) -> Result<[uint32x4_t; 4], Error> {
    let need = next.map(|v| vcltq_u32(v, vdupq_n_u32(LOWER)));
    let lo = vmovn_high_u32(vmovn_u32(need[0]), need[1]);
    let hi = vmovn_high_u32(vmovn_u32(need[2]), need[3]);
    let flags = vmovn_high_u16(vmovn_u16(lo), hi);
    let bits = vandq_u8(
        flags,
        vld1q_u8(&[1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8]),
    );
    let pair = vpaddq_u8(bits, bits);
    let masks = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vpaddq_u8(pair, pair)));
    // Each byte holds one four-bit mask. Compute the byte offsets for
    // the four packed word groups with a single prefix sum.
    let pairs = masks - ((masks >> 1) & 0x5555_5555);
    let counts = (pairs & 0x3333_3333) + ((pairs >> 2) & 0x3333_3333);
    let running_bytes = (counts * 2).wrapping_mul(0x0101_0101).to_le_bytes();
    let masks = masks.to_le_bytes();
    let mut tail = core::mem::MaybeUninit::uninit();
    let block = coded.pop_block::<32>(usize::from(running_bytes[3]) / 2, &mut tail)?;
    let [lo, hi] = bytemuck::cast_ref::<_, [[u8; 16]; 2]>(block);
    let bytes = uint8x16x2_t(vld1q_u8(lo), vld1q_u8(hi));
    Ok(core::array::from_fn(|q| {
        let shuffle = vaddq_u8(
            vld1q_u8(&EXPAND4[usize::from(masks[q] & 15)]),
            vdupq_n_u8(if q == 0 { 0 } else { running_bytes[q - 1] }),
        );
        let w = vreinterpretq_u32_u8(vqtbl2q_u8(bytes, shuffle));
        vbslq_u32(need[q], vsliq_n_u32::<16>(w, next[q]), next[q])
    }))
}

#[attune(wrap, import_intrinsics)]
pub(super) fn decode_neon<T: Sample, const K: usize>(
    t: NeonToken,
    rows: [EntropyRow<'_, '_, T>; K],
) -> Result<(), Error> {
    let mut rows = rows;
    let mut state = rows.each_ref().map(|row| {
        bytemuck::cast_ref::<_, [[u32; 4]; 4]>(&row.coded.states)
            .each_ref()
            .map(|q| vld1q_u32(q))
    });
    let zero = vdupq_n_u32(0);
    let mut invalid = zero;
    let mut entries = [[zero; 4]; K];
    for col in 0..rows[0].dst.len() {
        for (ch, row) in rows.iter().enumerate() {
            let ctx = &row.ctx[col];
            let table = row.table;
            for q in 0..4 {
                let raw = vreinterpretq_u64_u32(state[ch][q]);
                let idx01 = vgetq_lane_u64::<0>(raw);
                let idx23 = vgetq_lane_u64::<1>(raw);
                let b = q * 4;
                let item = |offset: usize, index: u64| {
                    let pos = usize::from(ctx[b + offset]) | (index as usize & (SCALE - 1));
                    u64::from(table[pos & (TABLE_SIZE - 1)])
                };
                let lo = item(0, idx01) | (item(1, idx01 >> 32) << 32);
                let hi = item(2, idx23) | (item(3, idx23 >> 32) << 32);
                entries[ch][q] =
                    vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
            }
        }
        for (ch, row) in rows.iter_mut().enumerate() {
            let es = entries[ch];
            let next = core::array::from_fn(|q| {
                let e = es[q];
                invalid = vorrq_u32(invalid, e);
                let f = vaddq_u32(vandq_u32(e, vdupq_n_u32(1023)), vdupq_n_u32(1));
                let bias = vandq_u32(vshrq_n_u32::<10>(e), vdupq_n_u32(1023));
                vmlaq_u32(bias, f, vshrq_n_u32::<9>(state[ch][q]))
            });
            let normalized = refill16(t, next, row.coded)?;
            let dst = &mut row.dst[col];
            let values = if T::WIDE {
                let mut out = [zero; 4];
                let mut next = [zero; 4];
                for q in 0..4 {
                    let e = es[q];
                    let width = vandq_u32(vshrq_n_u32::<26>(e), vdupq_n_u32(15));
                    let width = vreinterpretq_s32_u32(width);
                    let mask = vsubq_u32(vshlq_u32(vdupq_n_u32(1), width), vdupq_n_u32(1));
                    let extra = vandq_u32(normalized[q], mask);
                    let token = vandq_u32(vshrq_n_u32::<20>(e), vdupq_n_u32(63));
                    let direct = vcltq_u32(token, vdupq_n_u32(16));
                    let base = vshlq_u32(
                        vorrq_u32(vandq_u32(token, vdupq_n_u32(3)), vdupq_n_u32(4)),
                        width,
                    );
                    out[q] = vaddq_u32(extra, vbslq_u32(direct, token, base));
                    next[q] = vshlq_u32(normalized[q], vnegq_s32(width));
                }
                state[ch] = refill16(t, next, row.coded)?;
                out
            } else {
                state[ch] = normalized;
                es.map(|e| vshrq_n_u32::<20>(e))
            };
            let lo = vmovn_high_u32(vmovn_u32(values[0]), values[1]);
            let hi = vmovn_high_u32(vmovn_u32(values[2]), values[3]);
            if T::WIDE {
                let [low, high] = bytemuck::cast_mut::<_, [[u16; 8]; 2]>(dst);
                vst1q_u16(low, lo);
                vst1q_u16(high, hi);
            } else {
                vst1q_u8(
                    bytemuck::cast_mut::<_, [u8; LANES]>(dst),
                    vmovn_high_u16(vmovn_u16(lo), hi),
                );
            }
        }
    }
    if vmaxvq_u32(invalid) >> 31 != 0 {
        return Err(BAD);
    }
    for (row, states) in rows.iter_mut().zip(state) {
        for (dst, value) in bytemuck::cast_mut::<_, [[u32; 4]; 4]>(&mut row.coded.states)
            .iter_mut()
            .zip(states)
        {
            vst1q_u32(dst, value);
        }
    }
    Ok(())
}

#[attune(wrap, import_intrinsics)]
pub(super) fn contexts8(_t: NeonToken, north: &[[u8; LANES]], dst: &mut [[u16; LANES]]) {
    let mut center = vreinterpretq_u8_s8(vabsq_s8(vreinterpretq_s8_u8(vld1q_u8(&north[0]))));
    let mut left = center;
    for (x, dst) in dst.iter_mut().enumerate() {
        let right = north.get(x + 1).map_or(center, |row| {
            vreinterpretq_u8_s8(vabsq_s8(vreinterpretq_s8_u8(vld1q_u8(row))))
        });
        let act = vqaddq_u8(vqaddq_u8(center, center), vqaddq_u8(left, right));
        let mut ctx = vdupq_n_u8(0);
        for threshold in <u8 as Sample>::THRESHOLDS {
            ctx = vsubq_u8(ctx, vcgtq_u8(act, vdupq_n_u8(threshold as u8)));
        }
        let [lo, hi] = bytemuck::cast_mut::<_, [[u16; 8]; 2]>(dst);
        vst1q_u16(lo, vshll_n_u8::<7>(vget_low_u8(vshlq_n_u8::<2>(ctx))));
        vst1q_u16(hi, vshll_high_n_u8::<7>(vshlq_n_u8::<2>(ctx)));
        left = center;
        center = right;
    }
}

#[attune(wrap, import_intrinsics)]
pub(super) fn contexts16(_t: NeonToken, north: &[[u16; LANES]], dst: &mut [[u16; LANES]]) {
    let load = |row: &[u16; LANES]| {
        let [lo, hi] = bytemuck::cast_ref::<_, [[u16; 8]; 2]>(row);
        [vld1q_u16(lo), vld1q_u16(hi)]
    };
    let mut center = load(&north[0]);
    let mut left = center;
    for (x, dst) in dst.iter_mut().enumerate() {
        let right = north.get(x + 1).map_or(center, load);
        for (part, dst) in bytemuck::cast_mut::<_, [[u16; 8]; 2]>(dst)
            .iter_mut()
            .enumerate()
        {
            let act = vqaddq_u16(
                vqaddq_u16(center[part], center[part]),
                vqaddq_u16(left[part], right[part]),
            );
            let mut ctx = vdupq_n_u16(0);
            for threshold in <u16 as Sample>::THRESHOLDS {
                ctx = vsubq_u16(ctx, vcgtq_u16(act, vdupq_n_u16(threshold)));
            }
            vst1q_u16(dst, vshlq_n_u16::<9>(ctx));
        }
        left = center;
        center = right;
    }
}

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn predict8(
    _t: NeonToken,
    id: u8,
    w: uint8x16_t,
    n: uint8x16_t,
    nw: uint8x16_t,
    ne: uint8x16_t,
) -> uint8x16_t {
    match id {
        pixels::W => w,
        pixels::N => n,
        pixels::AVG => vhaddq_u8(w, n),
        pixels::MED => vsubq_u8(
            vaddq_u8(w, n),
            vminq_u8(vmaxq_u8(w, n), vmaxq_u8(vminq_u8(w, n), nw)),
        ),
        _ => {
            let dn = vreinterpretq_s8_u8(vsubq_u8(n, w));
            let dne = vreinterpretq_s8_u8(vsubq_u8(ne, w));
            let dnw = vreinterpretq_s8_u8(vsubq_u8(nw, w));
            let lo = vminq_s8(vminq_s8(dn, dne), vdupq_n_s8(0));
            let hi = vmaxq_s8(vmaxq_s8(dn, dne), vdupq_n_s8(0));
            let d = vminq_s8(vmaxq_s8(vqsubq_s8(dn, dnw), lo), hi);
            vaddq_u8(w, vreinterpretq_u8_s8(d))
        }
    }
}

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn predict16(
    _t: NeonToken,
    id: u8,
    w: uint16x8_t,
    n: uint16x8_t,
    nw: uint16x8_t,
    ne: uint16x8_t,
) -> uint16x8_t {
    match id {
        pixels::W => w,
        pixels::N => n,
        pixels::AVG => vhaddq_u16(w, n),
        pixels::MED => vsubq_u16(
            vaddq_u16(w, n),
            vminq_u16(vmaxq_u16(w, n), vmaxq_u16(vminq_u16(w, n), nw)),
        ),
        _ => {
            let dn = vreinterpretq_s16_u16(vsubq_u16(n, w));
            let dne = vreinterpretq_s16_u16(vsubq_u16(ne, w));
            let dnw = vreinterpretq_s16_u16(vsubq_u16(nw, w));
            let lo = vminq_s16(vminq_s16(dn, dne), vdupq_n_s16(0));
            let hi = vmaxq_s16(vmaxq_s16(dn, dne), vdupq_n_s16(0));
            let d = vminq_s16(vmaxq_s16(vqsubq_s16(dn, dnw), lo), hi);
            vaddq_u16(w, vreinterpretq_u16_s16(d))
        }
    }
}

macro_rules! spatial {
    ($restore:ident, $select:ident, $predict:ident, $ty:ty, $sub:ident, $add:ident,
     $and:ident, $blend:ident, $load:ident, $store:ident, $pack:expr, $unpack:expr, $abs_cost:expr) => {
        #[attune(wrap, import_intrinsics)]
        pub(super) fn $restore(
            t: NeonToken,
            id: u8,
            first: bool,
            widths: &[usize; LANES],
            res: &[[$ty; LANES]],
            north: &[[$ty; LANES]],
            dst: &mut [[$ty; LANES]],
        ) {
            let (edge, full, active) = lane_masks::<$ty>(widths);
            let full = ($load)(t, &full);
            let active = ($load)(t, &active);
            let mut west = ($load)(t, if first { &[0; LANES] } else { &north[0] });
            let mut nw = west;
            let last = res.len() - 1;
            macro_rules! restore {
                ($id:expr) => {{
                    for (x, (out, res)) in dst.iter_mut().zip(res).enumerate() {
                        let n = ($load)(t, &north[x]);
                        let allow_east = $id == pixels::CLAMPED && x < last;
                        let east = if allow_east {
                            ($load)(t, &north[x + 1])
                        } else {
                            n
                        };
                        let mask = if x + 1 < edge { active } else { full };
                        let delta = ($load)(t, res);
                        for part in 0..west.len() {
                            let ne = if allow_east {
                                $blend(mask[part], east[part], n[part])
                            } else {
                                n[part]
                            };
                            west[part] = $add(
                                $predict(t, $id, west[part], n[part], nw[part], ne),
                                ($unpack)(delta[part]),
                            );
                        }
                        nw = n;
                        ($store)(t, out, west);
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
            t: NeonToken,
            row: &[[$ty; LANES]],
            north: &[[$ty; LANES]],
            widths: &[usize; LANES],
            dst: &mut [[$ty; LANES]],
            saved: &mut [[[$ty; LANES]; 5]],
        ) -> u8 {
            let (edge, full, active) = lane_masks::<$ty>(widths);
            let full = ($load)(t, &full);
            let active = ($load)(t, &active);
            let mut west = ($load)(t, &north[0]);
            let mut nw = west;
            let mut costs = [0u32; 5];
            let last = row.len() - 1;
            for (x, ((cur, n), saved)) in row.iter().zip(north).zip(saved.iter_mut()).enumerate() {
                let n = ($load)(t, n);
                let cur = ($load)(t, cur);
                let east = if x < last {
                    ($load)(t, &north[x + 1])
                } else {
                    n
                };
                let valid = if x < edge { active } else { full };
                let ne_mask = if x + 1 < edge { active } else { full };
                for id in 0..5 {
                    let mut delta = cur;
                    for part in 0..cur.len() {
                        let ne = $blend(ne_mask[part], east[part], n[part]);
                        let pred = $predict(t, id as u8, west[part], n[part], nw[part], ne);
                        let d = $and(valid[part], $sub(cur[part], pred));
                        costs[id] += ($abs_cost)(d);
                        delta[part] = ($pack)(d);
                    }
                    ($store)(t, &mut saved[id], delta);
                }
                west = cur;
                nw = n;
            }
            let id = super::super::encode::best_predictor(&costs);
            for (dst, saved) in dst.iter_mut().zip(saved) {
                *dst = saved[id];
            }
            id as u8
        }
    };
}

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn load8(_t: NeonToken, v: &[u8; LANES]) -> [uint8x16_t; 1] {
    [vld1q_u8(v)]
}

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn store8(_t: NeonToken, dst: &mut [u8; LANES], [v]: [uint8x16_t; 1]) {
    vst1q_u8(dst, v);
}

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn load16(_t: NeonToken, v: &[u16; LANES]) -> [uint16x8_t; 2] {
    let [lo, hi] = bytemuck::cast_ref::<_, [[u16; 8]; 2]>(v);
    [vld1q_u16(lo), vld1q_u16(hi)]
}

#[attune(wrap, import_intrinsics)]
#[inline(always)]
fn store16(_t: NeonToken, dst: &mut [u16; LANES], [lo, hi]: [uint16x8_t; 2]) {
    let [dlo, dhi] = bytemuck::cast_mut::<_, [[u16; 8]; 2]>(dst);
    vst1q_u16(dlo, lo);
    vst1q_u16(dhi, hi);
}

spatial!(
    restore8,
    select8,
    predict8,
    u8,
    vsubq_u8,
    vaddq_u8,
    vandq_u8,
    vbslq_u8,
    load8,
    store8,
    |d| d,
    |d| d,
    |d| u32::from(vaddlvq_u8(vreinterpretq_u8_s8(vabsq_s8(
        vreinterpretq_s8_u8(d)
    ))))
);

spatial!(
    restore16,
    select16,
    predict16,
    u16,
    vsubq_u16,
    vaddq_u16,
    vandq_u16,
    vbslq_u16,
    load16,
    store16,
    |d| veorq_u16(
        vshlq_n_u16::<1>(d),
        vreinterpretq_u16_s16(vshrq_n_s16::<15>(vreinterpretq_s16_u16(d)))
    ),
    |d| veorq_u16(
        vshrq_n_u16::<1>(d),
        vsubq_u16(vdupq_n_u16(0), vandq_u16(d, vdupq_n_u16(1)))
    ),
    |d| vaddlvq_u16(vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(d))))
);

#[attune(wrap, import_intrinsics)]
pub(super) fn write_rgb8(
    t: NeonToken,
    [g, r, b]: [&[[u8; LANES]]; 3],
    widths: &[usize; LANES],
    dst: &mut [u8],
) {
    use magetypes::simd::u8x16;
    let steps = g.len();
    let masks = crate::recon::out_neon::rgb8_tables(t);
    for start in (0..steps).step_by(LANES) {
        let n = (steps - start).min(LANES);
        let mut gg = [u8x16::zero_t(t); LANES];
        let mut rr = gg;
        let mut bb = gg;
        for x in 0..n {
            gg[x] = u8x16::load_t(t, &g[start + x]);
            rr[x] = u8x16::load_t(t, &r[start + x]) + gg[x];
            bb[x] = u8x16::load_t(t, &b[start + x]) + gg[x];
        }
        let gg = crate::recon::out_neon::transpose16_u8(t, &gg);
        let rr = crate::recon::out_neon::transpose16_u8(t, &rr);
        let bb = crate::recon::out_neon::transpose16_u8(t, &bb);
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
            let r = rr[lane].raw();
            let g = gg[lane].raw();
            let b = bb[lane].raw();
            for (chunk, [rm, gm, bm]) in packed.iter_mut().zip(masks) {
                let v = vorrq_u8(
                    vorrq_u8(vqtbl1q_u8(r, rm), vqtbl1q_u8(g, gm)),
                    vqtbl1q_u8(b, bm),
                );
                vst1q_u8(chunk, v);
            }
            if count != LANES {
                dst[offset..][..count * 3].copy_from_slice(&tail[..count * 3]);
            }
        }
    }
}

#[attune(wrap, import_intrinsics)]
pub(super) fn write_rgb16(
    t: NeonToken,
    [g, r, b]: [&[[u16; LANES]]; 3],
    widths: &[usize; LANES],
    dst: &mut [u8],
) {
    use magetypes::simd::u16x16;
    let steps = g.len();
    let masks = crate::recon::RGB16_SHUF.map(|part| part.map(|v| vld1q_u8(&v.map(|k| k as u8))));
    for start in (0..steps).step_by(LANES) {
        let n = (steps - start).min(LANES);
        let mut gg = [u16x16::zero_t(t); LANES];
        let mut rr = gg;
        let mut bb = gg;
        for x in 0..n {
            gg[x] = u16x16::load_t(t, &g[start + x]);
            rr[x] = u16x16::load_t(t, &r[start + x]) + gg[x];
            bb[x] = u16x16::load_t(t, &b[start + x]) + gg[x];
        }
        let gg = crate::recon::out_neon::transpose16(t, &gg);
        let rr = crate::recon::out_neon::transpose16(t, &rr);
        let bb = crate::recon::out_neon::transpose16(t, &bb);
        for (lane, &width) in widths.iter().enumerate() {
            let count = width.saturating_sub(start).min(LANES);
            if count == 0 {
                continue;
            }
            let offset = 6 * (lane * steps + start);
            let mut tail = [0u8; 96];
            let packed = if count == LANES {
                dst[offset..][..96].as_chunks_mut::<16>().0
            } else {
                tail.as_chunks_mut::<16>().0
            };
            let [rl, rh] = rr[lane].into_repr();
            let [gl, gh] = gg[lane].into_repr();
            let [bl, bh] = bb[lane].into_repr();
            let halves = [[rl, gl, bl], [rh, gh, bh]];
            for (half, [r, g, b]) in halves.into_iter().enumerate() {
                let r = vreinterpretq_u8_u16(r);
                let g = vreinterpretq_u8_u16(g);
                let b = vreinterpretq_u8_u16(b);
                for (chunk, [rm, gm, bm]) in packed[half * 3..][..3].iter_mut().zip(masks) {
                    let v = vorrq_u8(
                        vorrq_u8(vqtbl1q_u8(r, rm), vqtbl1q_u8(g, gm)),
                        vqtbl1q_u8(b, bm),
                    );
                    vst1q_u8(chunk, v);
                }
            }
            if count != LANES {
                dst[offset..][..count * 6].copy_from_slice(&tail[..count * 6]);
            }
        }
    }
}
