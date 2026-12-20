//! `P_NSUM_STD` (`NeighbourSum` + `Base7` + `SetupImmutable`, `log_m = 10`, `nctx = 4`)
//! model parsing, encoding, and group decoding.
//!
//! Reuses Tag 0's existing `crate::rans::DecModel` and `crate::v1::NumericCore`
//! SIMD/scalar row kernels with zero duplicated SIMD code, adding mandatory
//! strict terminal-state validation (`wp == word_count`, `run == 0`,
//! `x == [RANS_L; 16]`) and strict `Feature::AdaptiveColor` gating for `decor == 4`.

#[cfg(feature = "encode")]
use alloc::vec;
use alloc::vec::Vec;

use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::coding_layout::{Layout, MAX_SLOTS, NUM_DECOR};
use crate::predict;
#[cfg(feature = "encode")]
use crate::put_varint;
use crate::rans::{CLASSES, DecModel, LOG_M, LaneState, M, NCTX, RANS_L, Words};
use crate::tokens::TokenCfg;
use crate::v1::{NumericCore, OutMap, active_lanes, lane_widths};
use crate::{ByteReader, Error, ImageInfo};

use super::freq;
use super::{BAD_ADAPTIVE, PredSet};
#[cfg(feature = "encode")]
use super::{CtxModel, TableScope, write_model_select};

/// Decoded `P_NSUM_STD` model: one `DecModel` per coded slot.
#[allow(dead_code)]
pub(crate) struct NsumModel {
    pub(crate) slots: Vec<DecModel>,
    pub(crate) cross_channel: bool,
    pub(crate) ctx_shift: u8,
    pub(crate) k: u8,
    pub(crate) m: u8,
    pub(crate) rk: u8,
    pub(crate) rm: u8,
}

/// Normative wire LUT bytes for one `P_NSUM_STD` model across `num_slots` slots.
#[inline]
pub(crate) fn wire_lut_bytes(num_slots: usize) -> u128 {
    (num_slots as u128) * (NCTX as u128) * (1u128 << LOG_M) * 4
}

/// Retained memory charge (expanded LUTs + per-slot `DecModel` metadata).
#[inline]
pub(crate) fn retained_bytes(num_slots: usize) -> u128 {
    wire_lut_bytes(num_slots) + (num_slots as u128) * (256 * 12 + 128)
}

/// Per-slot `TokenCfg` for `P_NSUM_STD`, matching V1/Tag 0 (`TokenCfg::v1`).
#[inline]
pub(crate) fn slot_token_cfg(k: u8, m: u8, slot_bits: u32) -> TokenCfg {
    TokenCfg::v1(u32::from(k), u32::from(m), slot_bits)
}

/// Validate a 4-byte 2-bit packed `NeighbourSum` (`nctx == 4`) context map and
/// unpack it into `[u8; 16]`.
pub(crate) fn read_ctx_map_n4(r: &mut ByteReader<'_>) -> Result<[u8; CLASSES], Error> {
    let raw = r.bytes(4)?;
    let mut map = [0u8; CLASSES];
    for (i, &b) in raw.iter().enumerate() {
        map[4 * i] = b & 3;
        map[4 * i + 1] = (b >> 2) & 3;
        map[4 * i + 2] = (b >> 4) & 3;
        map[4 * i + 3] = (b >> 6) & 3;
    }
    Ok(map)
}

/// Pack a `[u8; 16]` 4-context map into 4 bytes (2 bits per class, low bits first).
#[cfg(feature = "encode")]
pub(crate) fn write_ctx_map_n4(map: &[u8; CLASSES], out: &mut Vec<u8>) -> Result<(), Error> {
    for chunk in map.as_chunks::<4>().0 {
        if chunk.iter().any(|&c| c >= NCTX as u8) {
            return Err(Error::InvalidInput("V4 adaptive ctx_map entry >= 4"));
        }
        out.push(chunk[0] | (chunk[1] << 2) | (chunk[2] << 4) | (chunk[3] << 6));
    }
    Ok(())
}

/// Pass-1 validation of `P_NSUM_STD` `slot_tables` without allocating any LUTs.
pub(crate) fn validate_slot_tables(
    r: &mut ByteReader<'_>,
    layout: &Layout,
    k: u8,
    m: u8,
) -> Result<(), Error> {
    for &bits in &layout.slot_bits {
        let tc = slot_token_cfg(k, m, bits);
        let asz = tc.alphabet() as usize;
        let run_cap_end = crate::rans::run_cap_end(&tc);
        let _ = read_ctx_map_n4(r)?;
        for _ in 0..NCTX {
            freq::validate_freq_table(r, asz, M, false, Some(run_cap_end))?;
        }
    }
    Ok(())
}

/// Pass-2 fallible allocation and parsing of `P_NSUM_STD` `slot_tables`.
pub(crate) fn parse_slot_tables(
    r: &mut ByteReader<'_>,
    layout: &Layout,
    k: u8,
    m: u8,
    rk: u8,
    rm: u8,
    cross_channel: bool,
    ctx_shift: u8,
) -> Result<NsumModel, Error> {
    let ns = layout.slot_bits.len();
    let mut slots = Vec::new();
    slots.try_reserve_exact(ns).map_err(|_| Error::TooLarge)?;
    let mut freqs = [[0u32; 256]; NCTX];
    for (s, &bits) in layout.slot_bits.iter().enumerate() {
        let tc = slot_token_cfg(k, m, bits);
        let asz = tc.alphabet() as usize;
        let run_cap_end = crate::rans::run_cap_end(&tc);
        let ctx_map = read_ctx_map_n4(r)?;
        for f_row in &mut freqs {
            freq::read_freq_table(r, asz, M, false, Some(run_cap_end), f_row)?;
        }
        let cross = cross_channel && s >= 1 && s < layout.color_slots;
        let shift = if bits > 16 { u32::from(ctx_shift) } else { 0 };
        slots.push(DecModel::from_freqs(tc, ctx_map, &freqs, shift, cross)?);
    }
    Ok(NsumModel {
        slots,
        cross_channel,
        ctx_shift,
        k,
        m,
        rk,
        rm,
    })
}

/// Decode one `P_NSUM_STD` group body (after `model_select` has already been
/// consumed from `r` and resolved into per-slot `DecModel` references).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group_after_select(
    r: &mut ByteReader<'_>,
    info: &ImageInfo,
    layout: &Layout,
    om: &OutMap,
    lanes: usize,
    adaptive_color_allowed: bool,
    slot_models: &[&DecModel],
    (width, rows): (usize, usize),
    output: &mut [u8],
    stride: usize,
    inter: bool,
    check_row: &dyn Fn() -> Result<(), Error>,
    core: &mut NumericCore,
) -> Result<(), Error> {
    let ns = layout.slot_channel.len();
    if ns == 0 || ns > MAX_SLOTS || slot_models.len() != ns || width == 0 || rows == 0 {
        return Err(BAD_ADAPTIVE);
    }
    let lw = width.div_ceil(lanes);
    let widths = lane_widths(width, lw);
    let active = active_lanes(&widths);

    // 2. decor
    let decor = r.u8()?;
    let adapt_pix = match decor {
        0 => None,
        1..NUM_DECOR => {
            if !layout.decor_ok {
                return Err(Error::Corrupt("bad decorrelation mode"));
            }
            None
        }
        DECOR_ADAPT_PIX => {
            if !adaptive_color_allowed {
                return Err(Error::Corrupt(
                    "adaptive color stripe without the feature adaptive_color",
                ));
            }
            if !layout.adapt_pix_ok() || inter {
                return Err(Error::Corrupt("adaptive color stripe on ineligible layout"));
            }
            Some(AdaptWeights::read_from(r, active)?)
        }
        _ => return Err(Error::Corrupt("bad decorrelation mode")),
    };

    // 4. Shared per-row predictors (`per_slot_predictors == 0`, Tag 0 style).
    let pred_bytes = rows.div_ceil(2);
    let pb = r.bytes(pred_bytes)?;
    if (rows & 1) != 0 && (pb[pred_bytes - 1] & 0xf0) != 0 {
        return Err(Error::Corrupt("nonzero unused predictor nibble"));
    }
    let inter_ok = inter && adapt_pix.is_none() && info.sample.words() == 1 && !layout.is_near();
    let mut preds = Vec::new();
    preds.try_reserve_exact(rows).map_err(|_| Error::TooLarge)?;
    for i in 0..rows {
        let nib = if i & 1 == 0 {
            pb[i >> 1] & 0x0f
        } else {
            pb[i >> 1] >> 4
        };
        if !PredSet::Base7.admits(nib, inter_ok) {
            return Err(Error::Corrupt("bad predictor"));
        }
        preds.push(nib);
    }
    let first_ok = preds[0] == predict::P_W || (inter_ok && preds[0] == predict::P_REF);
    if !first_ok {
        return Err(Error::Corrupt("bad predictor"));
    }

    // 5. Per-slot rANS streams: `active` LE u32 states, `word_count: uvarint`, `[u16 LE; word_count]`.
    let mut words = [Words::EMPTY; MAX_SLOTS];
    let mut init_states: [LaneState; MAX_SLOTS] = core::array::from_fn(|_| LaneState::new());
    for s in 0..ns {
        let init_raw = r.bytes(active * 4)?;
        for l in 0..active {
            let v = u32::from_le_bytes(init_raw[l * 4..l * 4 + 4].try_into().unwrap());
            if v < RANS_L {
                return Err(Error::Corrupt("bad initial state"));
            }
            init_states[s].x[l] = v;
        }
        let word_count = r.var_usize()?;
        let word_bytes = word_count
            .checked_mul(2)
            .ok_or(Error::Corrupt("V4 adaptive word count overflow"))?;
        let wb = r.bytes(word_bytes)?;
        words[s] = Words::from_body(wb)?;
    }

    if r.remaining() != 0 {
        return Err(Error::Corrupt("V4 adaptive group trailing bytes"));
    }

    core.decode_adaptive_nsum(
        info,
        layout,
        om,
        lanes,
        slot_models,
        width,
        rows,
        decor,
        adapt_pix,
        &preds,
        &words[..ns],
        &init_states[..ns],
        output,
        stride,
        check_row,
    )
}

/// Serialize one `P_NSUM_STD` `AdaptiveModelDef` from per-slot `crate::rans::Model`s.
///
/// All slot models must share `(k, m, rk, rm)` matching `TokenCfg::v1(k, m, max_depth)`,
/// shared `cross_channel` (`slot >= 1 && slot < color_slots`), and shared `ctx_shift`
/// for slots with `slot_bits > 16`.
#[cfg(feature = "encode")]
pub(crate) fn write_nsum_model_def(
    layout: &Layout,
    models: &[crate::rans::Model],
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let ns = layout.slot_bits.len();
    if ns == 0 || models.len() != ns {
        return Err(Error::InvalidInput("P_NSUM_STD slot model count mismatch"));
    }
    let max_depth = layout.slot_bits.iter().copied().max().unwrap_or(0);
    // Pick `(k, m)` from the deepest slot so `TokenCfg::v1(k, m, slot_bits[s])` reproduces every slot.
    let deepest_idx = layout
        .slot_bits
        .iter()
        .enumerate()
        .max_by_key(|&(_, &b)| b)
        .map_or(0, |(i, _)| i);
    let k = models[deepest_idx].tc.k as u8;
    let m = models[deepest_idx].tc.m as u8;
    let tc_max = TokenCfg::v1(u32::from(k), u32::from(m), max_depth);
    let rk = tc_max.rk as u8;
    let rm = tc_max.rm as u8;
    let cross_channel = (1..layout.color_slots.min(ns)).any(|s| models[s].cross);
    let ctx_shift = if max_depth > 16 {
        models
            .iter()
            .zip(&layout.slot_bits)
            .find(|&(_, &b)| b > 16)
            .map_or(0u8, |(md, _)| md.ctx_shift as u8)
    } else {
        0
    };
    for (s, md) in models.iter().enumerate() {
        let expected_tc = slot_token_cfg(k, m, layout.slot_bits[s]);
        if md.tc != expected_tc {
            return Err(Error::InvalidInput("P_NSUM_STD slot TokenCfg mismatch"));
        }
        let expected_cross = cross_channel && s >= 1 && s < layout.color_slots;
        if md.cross != expected_cross {
            return Err(Error::InvalidInput("P_NSUM_STD slot cross flag mismatch"));
        }
        let expected_shift = if layout.slot_bits[s] > 16 {
            u32::from(ctx_shift)
        } else {
            0
        };
        if md.ctx_shift != expected_shift {
            return Err(Error::InvalidInput("P_NSUM_STD slot ctx_shift mismatch"));
        }
    }

    // header_0: ctx_model=0 (NeighbourSum), scale_code=2 (log_m=10), pred_set=0 (Base7), table_scope=0 (SetupImmutable)
    let header_0 = (CtxModel::NeighbourSum as u8)
        | (2u8 << 3)
        | ((PredSet::Base7 as u8) << 5)
        | ((TableScope::SetupImmutable as u8) << 7);
    // header_1: nctx_code=0 (4), allow_runs=1, cross_channel, direct_u8=0, per_slot_predictors=0
    let header_1 = (1u8 << 2) | (u8::from(cross_channel) << 3);
    out.push(header_0);
    out.push(header_1);
    // token_params: k, m, rk, rm
    out.push(k);
    out.push(m);
    out.push(rk);
    out.push(rm);
    // ctx_params: ctx_shift present iff max_slot_bits > 16
    if max_depth > 16 {
        out.push(ctx_shift);
    }
    // slot_tables
    for md in models {
        write_ctx_map_n4(&md.ctx_map, out)?;
        for c in 0..NCTX {
            freq::write_freq_table(&md.freq[c], M, false, out)?;
        }
    }
    Ok(())
}

/// Repack a legacy Tag 0 normal stripe payload (`decor`, optional `adapt_weights`,
/// `preds`, `lens`, `streams`) into a `P_NSUM_STD` adaptive group body.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn repack_legacy_stripe_to_group(
    legacy_stripe: &[u8],
    num_slots: usize,
    width: usize,
    rows: usize,
    lanes: usize,
    model_count: usize,
    per_slot_select: bool,
    slot_model_ids: &[u8],
) -> Result<Vec<u8>, Error> {
    let lw = width.div_ceil(lanes);
    let widths = lane_widths(width, lw);
    let active = active_lanes(&widths);
    let mut r = ByteReader::new(legacy_stripe);
    let decor = r.u8()?;
    if decor > DECOR_ADAPT_PIX {
        return Err(Error::InvalidInput(
            "cannot repack special stripe into P_NSUM_STD",
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(legacy_stripe.len() + 16)
        .map_err(|_| Error::TooLarge)?;
    write_model_select(
        model_count,
        per_slot_select,
        num_slots,
        slot_model_ids,
        &mut out,
    )?;
    out.push(decor);
    if decor == DECOR_ADAPT_PIX {
        let aw = AdaptWeights::read_from(&mut r, active)?;
        aw.write_to(&mut out, active);
    }
    let pred_bytes = rows.div_ceil(2);
    let pb = r.bytes(pred_bytes)?;
    out.extend_from_slice(pb);
    let mut lens = Vec::with_capacity(num_slots);
    for _ in 0..num_slots {
        lens.push(r.var_usize()?);
    }
    for &len in &lens {
        let st = r.bytes(len)?;
        if st.len() < active * 4 || !(st.len() - active * 4).is_multiple_of(2) {
            return Err(Error::Corrupt("bad legacy lane stream"));
        }
        let init = &st[..active * 4];
        let words = &st[active * 4..];
        let word_count = words.len() / 2;
        out.extend_from_slice(init);
        put_varint(&mut out, word_count as u64);
        out.extend_from_slice(words);
    }
    if r.remaining() != 0 {
        return Err(Error::Corrupt("legacy stripe trailing bytes"));
    }
    Ok(out)
}

/// Exact entropy bit cost of coding a unit's 16-class token histogram `hist`
/// with `model`, or `None` if any observed symbol has zero frequency in `model`.
#[cfg(feature = "encode")]
pub(crate) fn unit_model_bits(hist: &[Vec<u64>], model: &crate::rans::Model) -> Option<f64> {
    let m_f = f64::from(M);
    let mut bits = 0.0f64;
    for (c, row) in hist.iter().enumerate().take(CLASSES) {
        let ctx = usize::from(model.ctx_map[c]);
        let freq = &model.freq[ctx];
        for (t, &cnt) in row.iter().enumerate() {
            if cnt > 0 {
                let f = freq[t];
                if f == 0 {
                    return None;
                }
                bits += (cnt as f64) * libm::log2(m_f / f64::from(f));
            }
        }
    }
    Some(bits)
}

/// Cluster per-unit 16-class token histograms for one slot into `nb` buckets
/// (`2..=4`), returning `(unit_bucket, bucket_models, total_bits)`.
///
/// Uses deterministic mean-token quantile initialization, 3 iterations of
/// smoothed 16-class cross-entropy k-means, and 1 exact refit against the
/// quantized `Model` tables returned by `build_model`.
#[cfg(feature = "encode")]
pub(crate) fn cluster_slot_buckets<F>(
    unit_hists: &[&[Vec<u64>]],
    asz: usize,
    nb: usize,
    pulse: &dyn how_far::Pulse,
    mut build_model: F,
) -> Result<(Vec<usize>, Vec<crate::rans::Model>, f64), Error>
where
    F: FnMut(&[Vec<u64>]) -> crate::rans::Model,
{
    let n = unit_hists.len();
    debug_assert!(nb >= 1 && nb <= n);
    let n_classes = unit_hists.first().map_or(CLASSES, |h| h.len());
    let mut assign = vec![0usize; n];
    if nb > 1 {
        let order: Vec<(f64, usize)> = unit_hists
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let mut tot = 0u64;
                let mut weighted = 0u64;
                for row in h.iter().take(CLASSES) {
                    for (t, &cnt) in row.iter().enumerate() {
                        tot += cnt;
                        weighted += cnt * (t as u64);
                    }
                }
                let mean = if tot > 0 {
                    weighted as f64 / tot as f64
                } else {
                    0.0
                };
                (mean, i)
            })
            .collect();
        let mut idx_order: Vec<usize> = (0..order.len()).collect();
        crate::util_sort::sort_usize_by(&mut idx_order, &mut |a, b| {
            order[a]
                .0
                .total_cmp(&order[b].0)
                .then_with(|| order[a].1.cmp(&order[b].1))
        });
        for (rank, &oi) in idx_order.iter().enumerate() {
            assign[order[oi].1] = (rank * nb) / n;
        }
        // 3 iterations of 16-class smoothed cross-entropy k-means.
        let mut b_hist = vec![vec![vec![0u64; asz]; CLASSES]; nb];
        let mut b_cost = vec![vec![vec![0.0f64; asz]; CLASSES]; nb];
        for _ in 0..3 {
            pulse.check().map_err(|_| Error::Cancelled)?;
            for bh in &mut b_hist {
                for row in bh.iter_mut() {
                    row.fill(0);
                }
            }
            for (i, h) in unit_hists.iter().enumerate() {
                let bh = &mut b_hist[assign[i]];
                for (c, row) in h.iter().enumerate().take(CLASSES) {
                    for (t, &cnt) in row.iter().enumerate() {
                        bh[c][t] += cnt;
                    }
                }
            }
            for b in 0..nb {
                for c in 0..CLASSES {
                    let tot: u64 = b_hist[b][c].iter().sum();
                    if tot == 0 {
                        b_cost[b][c].fill(f64::INFINITY);
                        continue;
                    }
                    let denom = tot as f64 + 0.5 * asz as f64;
                    for t in 0..asz {
                        b_cost[b][c][t] = libm::log2(denom / (b_hist[b][c][t] as f64 + 0.5));
                    }
                }
            }
            let mut changed = false;
            for (i, h) in unit_hists.iter().enumerate() {
                let mut best_b = assign[i];
                let mut best_c = f64::INFINITY;
                for (b, bc) in b_cost.iter().enumerate() {
                    let mut cost = 0.0f64;
                    for (c, row) in h.iter().enumerate().take(CLASSES) {
                        for (t, &cnt) in row.iter().enumerate() {
                            if cnt > 0 {
                                cost += (cnt as f64) * bc[c][t];
                            }
                        }
                    }
                    if cost < best_c {
                        best_c = cost;
                        best_b = b;
                    }
                }
                if best_b != assign[i] {
                    assign[i] = best_b;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    let fit_models = |assign: &[usize],
                      build_model: &mut F,
                      pulse: &dyn how_far::Pulse|
     -> Result<Vec<crate::rans::Model>, Error> {
        let mut models = Vec::with_capacity(nb);
        let mut h_sum = vec![vec![0u64; asz]; n_classes];
        for b in 0..nb {
            pulse.check().map_err(|_| Error::Cancelled)?;
            for row in &mut h_sum {
                row.fill(0);
            }
            for (i, h) in unit_hists.iter().enumerate() {
                if assign[i] == b {
                    for (c, row) in h.iter().enumerate().take(n_classes) {
                        for (t, &cnt) in row.iter().enumerate() {
                            h_sum[c][t] += cnt;
                        }
                    }
                }
            }
            models.push(build_model(&h_sum));
        }
        Ok(models)
    };

    let mut models = fit_models(&assign, &mut build_model, pulse)?;
    if nb > 1 {
        // One exact reassignment pass using the quantized frequency tables.
        let mut changed = false;
        for (i, h) in unit_hists.iter().enumerate() {
            let mut best_b = assign[i];
            let mut best_bits = unit_model_bits(h, &models[best_b]).unwrap_or(f64::INFINITY);
            for (b, md) in models.iter().enumerate() {
                if b == assign[i] {
                    continue;
                }
                if let Some(bits) = unit_model_bits(h, md)
                    && bits < best_bits
                {
                    best_bits = bits;
                    best_b = b;
                }
            }
            if best_b != assign[i] {
                assign[i] = best_b;
                changed = true;
            }
        }
        if changed {
            models = fit_models(&assign, &mut build_model, pulse)?;
        }
    }

    let mut total_bits = 0.0f64;
    for (i, h) in unit_hists.iter().enumerate() {
        total_bits += unit_model_bits(h, &models[assign[i]]).unwrap_or(f64::INFINITY);
    }
    Ok((assign, models, total_bits))
}
