use super::*;
use crate::rans::core_neon::{
    M1248_BYTES, gather_quarter_ctx, is_all_zero_u32, ld16_u32, no_extra_bits, refill4, st16_u32,
    token_update_all4,
};

#[attune(wrap, import_intrinsics)]
pub(super) fn decode_neon<T: Sample, const K: usize>(
    t: NeonToken,
    rows: [EntropyRow<'_, '_, T>; K],
) -> Result<(), Error> {
    let mut rows = rows;
    let mut state = rows.each_ref().map(|row| ld16_u32(t, &row.coded.states));
    let mut wp = rows.each_ref().map(|row| row.coded.wp);
    let zero = vdupq_n_u32(0);
    let m1248 = vld1q_u8(&M1248_BYTES);
    let rans_l = vdupq_n_u32(LOWER);
    let mut invalid = zero;
    let mut entries = [[zero; 4]; K];
    for col in 0..rows[0].dst.len() {
        for (ch, row) in rows.iter().enumerate() {
            let ctx = bytemuck::cast_ref::<[u16; LANES], [[u16; 4]; 4]>(&row.ctx[col]);
            for q in 0..4 {
                entries[ch][q] = gather_quarter_ctx::<{ SCALE - 1 }, TABLE_SIZE>(
                    t,
                    row.table,
                    state[ch][q],
                    &ctx[q],
                );
            }
        }
        for (ch, row) in rows.iter_mut().enumerate() {
            let es = entries[ch];
            invalid = vorrq_u32(
                invalid,
                vorrq_u32(vorrq_u32(es[0], es[1]), vorrq_u32(es[2], es[3])),
            );
            token_update_all4::<9>(
                t,
                m1248,
                rans_l,
                &es,
                &row.coded.words,
                &mut wp[ch],
                &mut state[ch],
            );
            let dst = &mut row.dst[col];
            let values = if T::WIDE {
                let any_e = vorrq_u32(vorrq_u32(es[0], es[1]), vorrq_u32(es[2], es[3]));
                if no_extra_bits(t, any_e) {
                    let mask63 = vdupq_n_u32(63);
                    es.map(|e| vandq_u32(vshrq_n_u32::<20>(e), mask63))
                } else {
                    let normalized = state[ch];
                    let mut out = [zero; 4];
                    let mut next = [zero; 4];
                    let mut need = [zero; 4];
                    for q in 0..4 {
                        let e = es[q];
                        let width = vreinterpretq_s32_u32(vshrq_n_u32::<28>(e));
                        let mask = vsubq_u32(vshlq_u32(vdupq_n_u32(1), width), vdupq_n_u32(1));
                        let extra = vandq_u32(normalized[q], mask);
                        let token = vandq_u32(vshrq_n_u32::<20>(e), vdupq_n_u32(63));
                        let direct = vcltq_u32(token, vdupq_n_u32(16));
                        let base = vshlq_u32(
                            vorrq_u32(vandq_u32(token, vdupq_n_u32(3)), vdupq_n_u32(4)),
                            width,
                        );
                        out[q] = vaddq_u32(extra, vbslq_u32(direct, token, base));
                        let shifted = vshlq_u32(normalized[q], vnegq_s32(width));
                        next[q] = shifted;
                        need[q] = vcltq_u32(shifted, rans_l);
                    }
                    refill4(
                        t,
                        &next,
                        &need,
                        m1248,
                        &row.coded.words,
                        &mut wp[ch],
                        &mut state[ch],
                    );
                    out
                }
            } else {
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
    if !is_all_zero_u32(t, vandq_u32(invalid, vdupq_n_u32(MISSING_ENTRY)))
        || rows.iter().zip(wp).any(|(r, p)| p > r.coded.words.len)
    {
        return Err(BAD);
    }
    for (ch, row) in rows.iter_mut().enumerate() {
        row.coded.wp = wp[ch];
        st16_u32(t, &mut row.coded.states, &state[ch]);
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

#[cfg(feature = "encode")]
#[attune(neon, import_intrinsics)]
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

#[cfg(feature = "encode")]
#[attune(neon, import_intrinsics)]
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

#[cfg(feature = "encode")]
macro_rules! spatial_select {
    ($select:ident, $predict:ident, $ty:ty, $sub:ident, $and:ident, $blend:ident,
     $load:ident, $store:ident, $pack:expr, $abs_cost:expr) => {
        #[attune(wrap, import_intrinsics)]
        pub(super) fn $select(
            t: NeonToken,
            row: &[[$ty; LANES]],
            north: &[[$ty; LANES]],
            widths: &[u32; LANES],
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

#[cfg(feature = "encode")]
#[attune(neon, import_intrinsics)]
fn load8(_t: NeonToken, v: &[u8; LANES]) -> [uint8x16_t; 1] {
    [vld1q_u8(v)]
}

#[cfg(feature = "encode")]
#[attune(neon, import_intrinsics)]
fn store8(_t: NeonToken, dst: &mut [u8; LANES], [v]: [uint8x16_t; 1]) {
    vst1q_u8(dst, v);
}

#[cfg(feature = "encode")]
#[attune(neon, import_intrinsics)]
fn load16(_t: NeonToken, v: &[u16; LANES]) -> [uint16x8_t; 2] {
    let [lo, hi] = bytemuck::cast_ref::<_, [[u16; 8]; 2]>(v);
    [vld1q_u16(lo), vld1q_u16(hi)]
}

#[cfg(feature = "encode")]
#[attune(neon, import_intrinsics)]
fn store16(_t: NeonToken, dst: &mut [u16; LANES], [lo, hi]: [uint16x8_t; 2]) {
    let [dlo, dhi] = bytemuck::cast_mut::<_, [[u16; 8]; 2]>(dst);
    vst1q_u16(dlo, lo);
    vst1q_u16(dhi, hi);
}

#[cfg(feature = "encode")]
spatial_select!(
    select8,
    predict8,
    u8,
    vsubq_u8,
    vandq_u8,
    vbslq_u8,
    load8,
    store8,
    |d| d,
    |d| u32::from(vaddlvq_u8(vreinterpretq_u8_s8(vabsq_s8(
        vreinterpretq_s8_u8(d)
    ))))
);

#[cfg(feature = "encode")]
spatial_select!(
    select16,
    predict16,
    u16,
    vsubq_u16,
    vandq_u16,
    vbslq_u16,
    load16,
    store16,
    |d| veorq_u16(
        vshlq_n_u16::<1>(d),
        vreinterpretq_u16_s16(vshrq_n_s16::<15>(vreinterpretq_s16_u16(d)))
    ),
    |d| vaddlvq_u16(vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(d))))
);

#[attune(wrap, import_intrinsics)]
pub(super) fn write_rgb16<const SUB: bool>(
    t: NeonToken,
    [g, r, b]: [&[[u16; LANES]]; 3],
    widths: &[u32; LANES],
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
            if SUB {
                rr[x] = u16x16::load_t(t, &r[start + x]) + gg[x];
                bb[x] = u16x16::load_t(t, &b[start + x]) + gg[x];
            } else {
                rr[x] = u16x16::load_t(t, &r[start + x]);
                bb[x] = u16x16::load_t(t, &b[start + x]);
            }
        }
        let gg = crate::recon::out_neon::transpose16(t, &gg);
        let rr = crate::recon::out_neon::transpose16(t, &rr);
        let bb = crate::recon::out_neon::transpose16(t, &bb);
        for (lane, &width) in widths.iter().enumerate() {
            let count = (width as usize).saturating_sub(start).min(LANES);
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
