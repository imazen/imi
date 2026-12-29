use super::*;
use crate::v4::adaptive::{TABLE_FLAG_PER_SLOT_SELECT, write_model_select};
use alloc::vec;

#[path = "analysis.rs"]
mod analysis;
#[path = "payload.rs"]
mod payload;
use analysis::{
    AnalyzedStripe, analyze_stripe, analyze_stripe_u16, build_stripe_hists, select_ctx_shift_u16,
};
use payload::encode_stripe_body_after_select;

fn check_cancel(pulse: &dyn Pulse) -> Result<(), Error> {
    pulse.check().map_err(|_| Error::Cancelled)
}

use crate::rans::{
    EncSymbol, enc_advance_bits, enc_advance_sym_dyn, enc_renorm_bits, enc_renorm_sym_dyn,
};

struct EncTable {
    ctx_map: [u8; RAW_CLASSES],
    asz: usize,
    syms: Vec<EncSymbol>,
    log_m: u8,
}

impl EncTable {
    fn new(ctx_map: [u8; RAW_CLASSES], freqs: &[Vec<u32>], log_m: u8) -> Self {
        let asz = freqs[0].len();
        let mut syms = Vec::with_capacity(freqs.len() * asz);
        for f_row in freqs {
            let mut cum = 0u32;
            for &f in f_row {
                syms.push(EncSymbol::new(f, cum));
                cum += f;
            }
        }
        Self {
            ctx_map,
            asz,
            syms,
            log_m,
        }
    }

    #[inline(always)]
    fn encode_sym(&self, x: &mut u32, raw_ctx: usize, tok: usize, out_words: &mut Vec<u16>) {
        let ctx = self.ctx_map[raw_ctx] as usize;
        let s = self.syms[ctx * self.asz + tok];
        let lm = u32::from(self.log_m);
        if let Some(w) = enc_renorm_sym_dyn(x, s, lm) {
            out_words.push(w);
        }
        enc_advance_sym_dyn(x, s, lm);
    }
}

#[inline(always)]
fn encode_extra(x: &mut u32, val: u32, nb: u32, out_words: &mut Vec<u16>) {
    if nb == 0 {
        return;
    }
    if let Some(w) = enc_renorm_bits(x, nb) {
        out_words.push(w);
    }
    enc_advance_bits(x, val, nb);
}

/// Precomputed `log2(n)` for `n in 0..=513` (exact to IEEE `f64` precision),
/// replacing millions of `libm::log2` calls during `quantize_freq` and `rans_bits`.
const LOG2_LUT: [f64; 514] = {
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    let mut t = [0.0f64; 514];
    let mut n = 1usize;
    while n < 514 {
        let e = (usize::BITS - 1 - n.leading_zeros()) as i32;
        let m = (n as f64) / ((1u64 << e) as f64);
        // ln(m) = 2 * (y + y^3/3 + y^5/5 + ...) where y = (m-1)/(m+1) in [0, 1/3).
        let y = (m - 1.0) / (m + 1.0);
        let y2 = y * y;
        let mut term = y;
        let mut sum = 0.0;
        let mut k = 1usize;
        while k <= 25 {
            sum += term / (k as f64);
            term *= y2;
            k += 2;
        }
        t[n] = (e as f64) + (2.0 * sum) * INV_LN2;
        n += 1;
    }
    t
};

#[inline(always)]
fn fast_log2_u32(n: u32) -> f64 {
    if (n as usize) < LOG2_LUT.len() {
        LOG2_LUT[n as usize]
    } else {
        libm::log2(f64::from(n))
    }
}

fn quantize_freq(counts: &[u64], m_total: u32) -> (Vec<u32>, u64) {
    let asz = counts.len();
    let total: u64 = counts.iter().sum();
    let mut freq = vec![0u32; asz];
    if total == 0 {
        freq[0] = m_total;
        return (freq, 16);
    }
    let nz: Vec<usize> = (0..asz).filter(|&i| counts[i] > 0).collect();
    if nz.len() == 1 {
        freq[nz[0]] = m_total;
        return (freq, 16);
    }
    let mut sum = 0u32;
    for &i in &nz {
        let f = ((u128::from(counts[i]) * u128::from(m_total) + u128::from(total / 2))
            / u128::from(total)) as u32;
        freq[i] = f.max(1);
        sum += freq[i];
    }
    while sum > m_total {
        let mut best_i = nz[0];
        let mut best_cost = f64::MAX;
        for &i in &nz {
            let fi = freq[i];
            if fi > 1 {
                let c = counts[i] as f64 * (fast_log2_u32(fi) - fast_log2_u32(fi - 1));
                if c < best_cost {
                    best_cost = c;
                    best_i = i;
                }
            }
        }
        freq[best_i] -= 1;
        sum -= 1;
    }
    while sum < m_total {
        let mut best_i = nz[0];
        let mut best_gain = -1.0f64;
        for &i in &nz {
            let fi = freq[i];
            let g = counts[i] as f64 * (fast_log2_u32(fi + 1) - fast_log2_u32(fi));
            if g > best_gain {
                best_gain = g;
                best_i = i;
            }
        }
        freq[best_i] += 1;
        sum += 1;
    }
    (freq, 8 + (nz.len() as u64) * 16)
}

fn rans_bits(counts: &[u64], freq: &[u32], log_m: u8) -> f64 {
    let lm = f64::from(log_m);
    let mut bits = 0.0;
    for (&c, &f) in counts.iter().zip(freq) {
        if c > 0 {
            bits += (c as f64) * (lm - fast_log2_u32(f));
        }
    }
    bits
}

fn cluster_contexts(
    raw_hists: &[Vec<u64>],
    nctx: usize,
    log_m: u8,
    pulse: &dyn Pulse,
) -> Result<([u8; RAW_CLASSES], Vec<Vec<u32>>), Error> {
    let asz = raw_hists[0].len();
    let m_total = 1u32 << log_m;
    let mut groups: Vec<(Vec<usize>, Vec<u64>, f64)> = Vec::new();
    for (idx, h) in raw_hists.iter().enumerate() {
        check_cancel(pulse)?;
        if h.iter().all(|&v| v == 0) {
            continue;
        }
        let (f, hdr) = quantize_freq(h, m_total);
        let cost = rans_bits(h, &f, log_m) + hdr as f64;
        groups.push((vec![idx], h.clone(), cost));
    }
    if groups.is_empty() {
        let mut freqs = vec![vec![0u32; asz]; nctx];
        for f in &mut freqs {
            f[0] = m_total;
        }
        return Ok(([0u8; RAW_CLASSES], freqs));
    }
    // Incremental O(G^2) upper-triangle cache of `(delta, merged_cost)` indexed
    // by stable group slot IDs so each merge only recomputes the G-2 pairs
    // touching the merged group instead of all G*(G-1)/2 pairs.
    let g0 = groups.len();
    let mut active: Vec<usize> = (0..g0).collect();
    let mut merged_buf = vec![0u64; asz];
    let mut pair_delta = vec![f64::INFINITY; g0 * g0];
    let mut pair_mc = vec![0.0f64; g0 * g0];
    let eval_pair = |hi: &[u64], ci: f64, hj: &[u64], cj: f64, buf: &mut [u64]| -> (f64, f64) {
        for k in 0..asz {
            buf[k] = hi[k] + hj[k];
        }
        let (f, hdr) = quantize_freq(buf, m_total);
        let mc = rans_bits(buf, &f, log_m) + hdr as f64;
        (mc - ci - cj, mc)
    };
    for ai in 0..g0 {
        check_cancel(pulse)?;
        for aj in (ai + 1)..g0 {
            let (d, mc) = eval_pair(
                &groups[ai].1,
                groups[ai].2,
                &groups[aj].1,
                groups[aj].2,
                &mut merged_buf,
            );
            pair_delta[ai * g0 + aj] = d;
            pair_mc[ai * g0 + aj] = mc;
        }
    }
    while active.len() > 1 {
        check_cancel(pulse)?;
        let mut best_delta = f64::INFINITY;
        let mut best_pos = (0usize, 1usize);
        let mut best_mc = 0.0f64;
        let alen = active.len();
        for pi in 0..alen {
            let si = active[pi];
            let row = si * g0;
            for pj in (pi + 1)..alen {
                let sj = active[pj];
                let d = pair_delta[row + sj];
                if d < best_delta {
                    best_delta = d;
                    best_pos = (pi, pj);
                    best_mc = pair_mc[row + sj];
                }
            }
        }
        if best_delta > 0.0 && alen <= nctx {
            break;
        }
        let (pi, pj) = best_pos;
        let si = active[pi];
        let sj = active[pj];
        let idxs_j = core::mem::take(&mut groups[sj].0);
        let hist_j = core::mem::take(&mut groups[sj].1);
        groups[si].0.extend_from_slice(&idxs_j);
        for k in 0..asz {
            groups[si].1[k] += hist_j[k];
        }
        groups[si].2 = best_mc;
        active.remove(pj);
        // Recompute only pairs involving `si`.
        for &sk in &active {
            if sk == si {
                continue;
            }
            let (lo, hi) = if si < sk { (si, sk) } else { (sk, si) };
            let (d, mc) = eval_pair(
                &groups[lo].1,
                groups[lo].2,
                &groups[hi].1,
                groups[hi].2,
                &mut merged_buf,
            );
            pair_delta[lo * g0 + hi] = d;
            pair_mc[lo * g0 + hi] = mc;
        }
    }
    let mut ctx_map = [0u8; RAW_CLASSES];
    let mut freqs = Vec::with_capacity(nctx);
    for (gi, &si) in active.iter().enumerate() {
        for &r in &groups[si].0 {
            ctx_map[r] = gi as u8;
        }
        freqs.push(quantize_freq(&groups[si].1, m_total).0);
    }
    while freqs.len() < nctx {
        let mut dummy = vec![0u32; asz];
        dummy[0] = m_total;
        freqs.push(dummy);
    }
    Ok((ctx_map, freqs))
}

/// Encoded `P_CRES_*` models and stripe bodies (after `model_select`), ready
/// to emit either as a pure `P_CRES_*` `AdaptiveModelTable` or combined with
/// `P_NSUM_STD` in one unified `AdaptiveModelTable`.
pub(crate) struct CresEncoded {
    pub(crate) eff_cfg: CresConfig,
    pub(crate) nch: usize,
    pub(crate) depth: u8,
    pub(crate) ctx_shift: u8,
    /// `raw_models[slot][bucket] = (ctx_map, freqs[nctx])`.
    pub(crate) raw_models: Vec<Vec<([u8; RAW_CLASSES], Vec<Vec<u32>>)>>,
    /// `stripe_buckets[stripe][slot] = bucket_id in 0..eff_cfg.buckets`.
    pub(crate) stripe_buckets: Vec<Vec<usize>>,
    /// Per-stripe flag: true iff the stripe selected `decor == DECOR_ADAPT_PIX`.
    pub(crate) used_adapt: Vec<bool>,
    /// Per-stripe payload bodies AFTER `model_select`.
    pub(crate) bodies: Vec<Vec<u8>>,
}

impl CresEncoded {
    /// Number of bucket models (`1..=4`).
    #[inline]
    pub(crate) fn bucket_count(&self) -> usize {
        usize::from(self.eff_cfg.buckets)
    }

    /// Serialize `bucket_count()` `P_CRES_*` `AdaptiveModelDef` records into `out`.
    pub(crate) fn write_model_defs(
        &self,
        out: &mut Vec<u8>,
        pulse: &dyn Pulse,
    ) -> Result<(), Error> {
        let nb = self.bucket_count();
        for b in 0..nb {
            check_cancel(pulse)?;
            let mut slot_refs = Vec::with_capacity(self.nch);
            for s in 0..self.nch {
                let (ref cmap, ref freqs) = self.raw_models[s][b];
                slot_refs.push((cmap, freqs.as_slice()));
            }
            write_cres_model_def(
                self.eff_cfg,
                self.nch,
                self.depth,
                self.ctx_shift,
                &slot_refs,
                out,
            )?;
        }
        Ok(())
    }

    /// Build a framed `adaptive_table_len + adaptive_table` blob containing ONLY
    /// this `P_CRES_*` model bundle (`model_count = eff_cfg.buckets`).
    pub(crate) fn encode_pure_table(&self, pulse: &dyn Pulse) -> Result<Vec<u8>, Error> {
        let nb = self.bucket_count();
        let table_flags = if nb > 1 {
            TABLE_FLAG_PER_SLOT_SELECT
        } else {
            0
        };
        let mut body = Vec::with_capacity(2048);
        body.push(table_flags);
        body.push(nb as u8);
        self.write_model_defs(&mut body, pulse)?;
        let mut framed = Vec::with_capacity(body.len() + 8);
        put_varint(&mut framed, body.len() as u64);
        framed.extend_from_slice(&body);
        Ok(framed)
    }

    /// Build one full group body (including `model_select`) for stripe `si` when
    /// these `P_CRES_*` models sit at `model_offset..model_offset + bucket_count`
    /// inside an `AdaptiveModelTable` of `model_count` total models.
    pub(crate) fn group_unit(
        &self,
        si: usize,
        model_count: usize,
        per_slot_select: bool,
        model_offset: u8,
    ) -> Result<Vec<u8>, Error> {
        let mut ids = [0u8; 4];
        for s in 0..self.nch {
            ids[s] = model_offset + self.stripe_buckets[si][s] as u8;
        }
        let body = &self.bodies[si];
        let mut out = Vec::with_capacity(body.len() + 4);
        write_model_select(
            model_count,
            per_slot_select,
            self.nch,
            &ids[..self.nch],
            &mut out,
        )?;
        out.extend_from_slice(body);
        Ok(out)
    }

    /// Exact byte length of stripe `si` under a pure `P_CRES_*` table.
    #[inline]
    pub(crate) fn pure_unit_len(&self, si: usize) -> usize {
        let sel_bytes = if self.bucket_count() == 1 { 0 } else { 1 };
        sel_bytes + self.bodies[si].len()
    }
}

pub(crate) fn encode_parts_rects(
    image: ImageRef<'_>,
    cfg: CresConfig,
    rects: &[(usize, usize, usize, usize)],
    const_alpha: Option<u16>,
    threads: usize,
    pulse: &dyn Pulse,
) -> Result<CresEncoded, Error> {
    check_cancel(pulse)?;
    cfg.validate()?;
    let info = image.info;
    if !matches!(
        info.channels,
        Channels::Gray | Channels::Rgb | Channels::Rgba
    ) || !matches!(
        info.sample,
        SampleType::U8 | SampleType::U16 | SampleType::F16
    ) {
        return Err(Error::InvalidInput(
            "P_CRES expects Gray/Rgb/Rgba in U8/U16/F16",
        ));
    }
    let depth = info.sample.word_depth() as u8;
    if depth == 16 && cfg.log_m != 9 {
        return Err(Error::InvalidInput("P_CRES U16/F16 requires log_m = 9"));
    }
    info.validate_precision()?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("P_CRES image layout"))?;
    if image.pixels.len() < extent || info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput("P_CRES source extent"));
    }
    let out_ch = info.channels.count();
    let bpp = info.bytes_per_pixel();
    let nch = if info.channels == Channels::Rgba && const_alpha.is_some() {
        3
    } else {
        out_ch
    };
    let n_stripes = rects.len();
    let tc = token_cfg_for_depth(cfg.k_low, depth);
    let (analyzed, ctx_shift) = if depth == 8 {
        let a = crate::par::par_map(rects.to_vec(), threads, |_, (x0, y0, gw, gh)| {
            analyze_stripe(
                &image.pixels[y0 * image.stride + x0 * bpp..],
                image.stride,
                gw,
                gh,
                info.channels,
                nch,
                cfg,
                pulse,
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        (a, 0u8)
    } else {
        let is_f16 = info.sample == SampleType::F16;
        let mut a = crate::par::par_map(rects.to_vec(), threads, |_, (x0, y0, gw, gh)| {
            analyze_stripe_u16(
                &image.pixels[y0 * image.stride + x0 * bpp..],
                image.stride,
                gw,
                gh,
                info.channels,
                is_f16,
                nch,
                pulse,
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let sh = select_ctx_shift_u16(&a, rects, nch, tc, pulse)?;
        let a_ref = &a;
        let ids: Vec<usize> = (0..n_stripes).collect();
        let all_hists = crate::par::par_map(ids, threads, |_, si| {
            let (_, _, gw, gh) = rects[si];
            build_stripe_hists(&a_ref[si].res_zz, gw, gh, nch, tc, sh, pulse)
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        for (st, h) in a.iter_mut().zip(all_hists) {
            st.hists = h;
        }
        (a, sh)
    };

    let used_adapt: Vec<bool> = analyzed
        .iter()
        .map(|st| st.decor == DECOR_ADAPT_PIX)
        .collect();

    let asz = active_alphabet(tc);
    let eff_buckets = (cfg.buckets as usize).min(n_stripes.max(1));
    let mut eff_cfg = cfg;
    eff_cfg.buckets = eff_buckets as u8;

    // Per-slot KL stripe clustering + context clustering
    let mut raw_models: Vec<Vec<([u8; RAW_CLASSES], Vec<Vec<u32>>)>> = Vec::with_capacity(nch);
    let mut enc_tables: Vec<Vec<EncTable>> = Vec::with_capacity(nch);
    let mut stripe_buckets = vec![vec![0usize; nch]; n_stripes];

    for s in 0..nch {
        check_cancel(pulse)?;
        let mut assign = vec![0usize; n_stripes];
        if eff_buckets > 1 && n_stripes >= eff_buckets * 2 {
            let stripe_ent: Vec<(f64, usize)> = (0..n_stripes)
                .map(|si| {
                    let mut tot = 0u64;
                    let mut weighted = 0u64;
                    for r in 0..RAW_CLASSES {
                        for t in 0..asz {
                            let c = analyzed[si].hists[s][r][t];
                            tot += c;
                            weighted += c * (t as u64);
                        }
                    }
                    let e = if tot > 0 {
                        weighted as f64 / tot as f64
                    } else {
                        0.0
                    };
                    (e, si)
                })
                .collect();
            let mut stripe_ord: Vec<usize> = (0..n_stripes).collect();
            crate::util_sort::sort_usize_by(&mut stripe_ord, &mut |a, b| {
                stripe_ent[a].0.total_cmp(&stripe_ent[b].0).then(a.cmp(&b))
            });
            let chunk = n_stripes.div_ceil(eff_buckets);
            for (rank, &idx) in stripe_ord.iter().enumerate() {
                assign[stripe_ent[idx].1] = (rank / chunk).min(eff_buckets - 1);
            }
            for _ in 0..2 {
                let mut b_prob = vec![vec![0.0f64; asz]; eff_buckets];
                for b in 0..eff_buckets {
                    let mut flat = vec![0u64; asz];
                    for si in 0..n_stripes {
                        if assign[si] == b {
                            for r in 0..RAW_CLASSES {
                                for t in 0..asz {
                                    flat[t] += analyzed[si].hists[s][r][t];
                                }
                            }
                        }
                    }
                    let tot = flat.iter().sum::<u64>() as f64 + asz as f64;
                    for t in 0..asz {
                        b_prob[b][t] = libm::log2(tot / (flat[t] as f64 + 1.0));
                    }
                }
                for si in 0..n_stripes {
                    check_cancel(pulse)?;
                    let mut best_b = 0;
                    let mut best_c = f64::MAX;
                    for b in 0..eff_buckets {
                        let mut c = 0.0;
                        for r in 0..RAW_CLASSES {
                            for t in 0..asz {
                                let cnt = analyzed[si].hists[s][r][t];
                                if cnt > 0 {
                                    c += cnt as f64 * b_prob[b][t];
                                }
                            }
                        }
                        if c < best_c {
                            best_c = c;
                            best_b = b;
                        }
                    }
                    assign[si] = best_b;
                }
            }
        }
        for si in 0..n_stripes {
            stripe_buckets[si][s] = assign[si];
        }

        let mut slot_raw = Vec::with_capacity(eff_buckets);
        let mut slot_enc = Vec::with_capacity(eff_buckets);
        for b in 0..eff_buckets {
            check_cancel(pulse)?;
            let mut sub = vec![vec![0u64; asz]; RAW_CLASSES];
            for si in 0..n_stripes {
                if assign[si] == b {
                    for r in 0..RAW_CLASSES {
                        for t in 0..asz {
                            sub[r][t] += analyzed[si].hists[s][r][t];
                        }
                    }
                }
            }
            let (cmap, freqs) =
                cluster_contexts(&sub, eff_cfg.nctx as usize, eff_cfg.log_m, pulse)?;
            slot_enc.push(EncTable::new(cmap, &freqs, eff_cfg.log_m));
            slot_raw.push((cmap, freqs));
        }
        raw_models.push(slot_raw);
        enc_tables.push(slot_enc);
    }

    let enc_ref = &enc_tables;
    let analyzed_ref = &analyzed;
    let sb_ref = &stripe_buckets;
    let stripe_ids: Vec<usize> = (0..n_stripes).collect();
    let bodies = crate::par::par_map(stripe_ids, threads, |_, si| {
        let (_, _, gw, gh) = rects[si];
        encode_stripe_body_after_select(
            &analyzed_ref[si],
            gw,
            gh,
            nch,
            eff_cfg,
            depth,
            ctx_shift,
            &sb_ref[si],
            enc_ref,
            pulse,
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    Ok(CresEncoded {
        eff_cfg,
        nch,
        depth,
        ctx_shift,
        raw_models,
        stripe_buckets,
        used_adapt,
        bodies,
    })
}

/// Write a complete V4 image using `H_ADAPTIVE_MODELS` with `P_CRES_L8` / `P_CRES_L9`
/// (0-byte coder tag).
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
pub fn encode_lossless_rans_v2(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: CresConfig,
    threads: usize,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let width = image.info.width as usize;
    let height = image.info.height as usize;
    let stripe_rows = if cfg.stripe_rows == 0 {
        64
    } else {
        cfg.stripe_rows as usize
    }
    .min(height)
    .max(1);
    let rects: Vec<(usize, usize, usize, usize)> = (0..height)
        .step_by(stripe_rows)
        .map(|y0| (0, y0, width, stripe_rows.min(height - y0)))
        .collect();
    let enc = encode_parts_rects(image, cfg, &rects, None, threads, pulse)?;
    let nb = enc.bucket_count();
    let per_slot = nb > 1;
    let adaptive_blob = enc.encode_pure_table(pulse)?;
    let mut units = Vec::with_capacity(rects.len());
    for si in 0..rects.len() {
        units.push(enc.group_unit(si, nb, per_slot, 0)?);
    }
    let head = crate::v4::adaptive::build_adaptive_identity_head(
        image.info,
        crate::v1::H_ADAPTIVE_MODELS,
        NL as u8,
        stripe_rows,
        0,
        None,
        None,
        None,
        &adaptive_blob,
        None,
    );
    let mut features = crate::v1::head_features(image.info, &head);
    if enc.used_adapt.iter().any(|&a| a) {
        features = features.with(crate::Feature::AdaptiveColor);
    }
    crate::v4::emit::encode_numeric_v4_file(
        image.info,
        meta,
        &head,
        &units,
        features,
        &[],
        None,
        pulse,
    )
}

/// Write a complete hybrid V4 image combining unified Adaptive rANS
/// (`P_NSUM_STD` / `P_CRES_*`) and direct-Zstd filter groups (`H_ZSTD_GROUPS` +
/// optional `H_ZSTD_DICT`) plus whole-image single/coarse direct-Zstd fallback.
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
#[allow(clippy::too_many_arguments)]
pub fn encode_lossless_hybrid_rans_v2_zstd(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: CresConfig,
    threads: usize,
    filter: crate::v4::zstd_filter::ZstdFilterProfile,
    level: i32,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    check_cancel(pulse)?;
    cfg.validate()?;
    let info = image.info;
    if !matches!(
        info.channels,
        Channels::Gray | Channels::Rgb | Channels::Rgba
    ) || !matches!(
        info.sample,
        SampleType::U8 | SampleType::U16 | SampleType::F16
    ) {
        return Err(Error::InvalidInput(
            "P_CRES expects Gray/Rgb/Rgba in U8/U16/F16",
        ));
    }
    info.validate_precision()?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("P_CRES image layout"))?;
    if image.pixels.len() < extent || info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput("P_CRES source extent"));
    }
    let lowered = crate::ImiEncoderConfig::lossless()
        .with_threads(threads)
        .lossless_config();
    let baseline = crate::v4::zstd_filter::BaselineGroups::new(image, &lowered, pulse)?;
    crate::v4::tier1::select_from_baseline(
        image,
        meta,
        &baseline,
        None,
        crate::v4::inter_delta::InterProbeMode::Video,
        Some(crate::v4::tier1::RansPlan::Cres(cfg)),
        Some((filter, level, true)),
        true,
        threads,
        None,
        &[],
        None,
        pulse,
    )
}
