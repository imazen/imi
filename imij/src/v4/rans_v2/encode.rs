use super::*;

#[path = "analysis.rs"]
mod analysis;
#[path = "payload.rs"]
mod payload;
use analysis::{AnalyzedStripe, analyze_stripe};
use payload::encode_stripe_payload;

fn check_cancel(pulse: &dyn Pulse) -> Result<(), Error> {
    pulse.check().map_err(|_| Error::Cancelled)
}

struct EncSym {
    freq: u32,
    cum: u32,
    recip: u64,
}

struct EncTable {
    ctx_map: [u8; RAW_CLASSES],
    asz: usize,
    syms: Vec<EncSym>,
    log_m: u8,
}

impl EncTable {
    fn new(ctx_map: [u8; RAW_CLASSES], freqs: &[Vec<u32>], log_m: u8) -> Self {
        let asz = freqs[0].len();
        let mut syms = Vec::with_capacity(freqs.len() * asz);
        for f_row in freqs {
            let mut cum = 0u32;
            for &f in f_row {
                let recip = if f > 0 {
                    ((1u128 << 64).div_ceil(u128::from(f))) as u64
                } else {
                    0
                };
                syms.push(EncSym {
                    freq: f,
                    cum,
                    recip,
                });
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
        let s = &self.syms[ctx * self.asz + tok];
        let max_x = (u64::from(RANS_L >> self.log_m) << 16) * u64::from(s.freq);
        if u64::from(*x) >= max_x {
            out_words.push(*x as u16);
            *x >>= 16;
        }
        let (q, r) = if s.freq == 1 {
            (*x, 0)
        } else {
            let mut q = ((u128::from(*x) * u128::from(s.recip)) >> 64) as u32;
            if u64::from(q) * u64::from(s.freq) > u64::from(*x) {
                q -= 1;
            }
            (q, *x - q * s.freq)
        };
        *x = (q << self.log_m) + s.cum + r;
    }
}

#[inline(always)]
fn encode_extra(x: &mut u32, val: u32, nb: u32, out_words: &mut Vec<u16>) {
    if nb == 0 {
        return;
    }
    let max_x = u64::from(RANS_L >> nb) << 16;
    if u64::from(*x) >= max_x {
        out_words.push(*x as u16);
        *x >>= 16;
    }
    *x = (*x << nb) | val;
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
            if freq[i] > 1 {
                let c = counts[i] as f64 * libm::log2(f64::from(freq[i]) / f64::from(freq[i] - 1));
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
            let g = counts[i] as f64 * libm::log2(f64::from(freq[i] + 1) / f64::from(freq[i]));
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
    let m = f64::from(1u32 << log_m);
    let mut bits = 0.0;
    for (&c, &f) in counts.iter().zip(freq) {
        if c > 0 {
            bits += (c as f64) * libm::log2(m / f64::from(f));
        }
    }
    bits
}

fn cluster_contexts(
    raw_hists: &[Vec<u64>],
    nctx: usize,
    log_m: u8,
) -> ([u8; RAW_CLASSES], Vec<Vec<u32>>) {
    let asz = raw_hists[0].len();
    let m_total = 1u32 << log_m;
    let mut groups: Vec<(Vec<usize>, Vec<u64>, f64)> = Vec::new();
    for (idx, h) in raw_hists.iter().enumerate() {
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
        return ([0u8; RAW_CLASSES], freqs);
    }
    while groups.len() > 1 {
        let mut best: Option<(f64, usize, usize, Vec<u64>, f64)> = None;
        for i in 0..groups.len() {
            for j in (i + 1)..groups.len() {
                let merged: Vec<u64> = groups[i]
                    .1
                    .iter()
                    .zip(&groups[j].1)
                    .map(|(a, b)| a + b)
                    .collect();
                let (f, hdr) = quantize_freq(&merged, m_total);
                let mc = rans_bits(&merged, &f, log_m) + hdr as f64;
                let delta = mc - groups[i].2 - groups[j].2;
                if best.as_ref().is_none_or(|b| delta < b.0) {
                    best = Some((delta, i, j, merged, mc));
                }
            }
        }
        let (delta, i, j, merged, mc) = best.unwrap();
        if delta > 0.0 && groups.len() <= nctx {
            break;
        }
        let mut idxs = groups[i].0.clone();
        idxs.extend_from_slice(&groups[j].0);
        groups[i] = (idxs, merged, mc);
        groups.remove(j);
    }
    let mut ctx_map = [0u8; RAW_CLASSES];
    let mut freqs = Vec::with_capacity(nctx);
    for (gi, (idxs, h, _)) in groups.into_iter().enumerate() {
        for r in idxs {
            ctx_map[r] = gi as u8;
        }
        freqs.push(quantize_freq(&h, m_total).0);
    }
    while freqs.len() < nctx {
        let mut dummy = vec![0u32; asz];
        dummy[0] = m_total;
        freqs.push(dummy);
    }
    (ctx_map, freqs)
}

pub(crate) fn encode_parts_rects(
    image: ImageRef<'_>,
    cfg: RansV2Config,
    rects: &[(usize, usize, usize, usize)],
    threads: usize,
    pulse: &dyn Pulse,
) -> Result<(Vec<u8>, Vec<Vec<u8>>), Error> {
    check_cancel(pulse)?;
    cfg.validate()?;
    let info = image.info;
    if !matches!(
        info.channels,
        Channels::Gray | Channels::Rgb | Channels::Rgba
    ) || info.sample != SampleType::U8
    {
        return Err(Error::InvalidInput("rANS V2 expects Gray8/Rgb8/Rgba8"));
    }
    info.validate_precision()?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("rANS V2 image layout"))?;
    if image.pixels.len() < extent || info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput("rANS V2 source extent"));
    }
    let nch = info.channels.count();
    let n_stripes = rects.len();
    let analyzed = crate::par::par_map(rects.to_vec(), threads, |_, (x0, y0, gw, gh)| {
        analyze_stripe(
            &image.pixels[y0 * image.stride + x0 * nch..],
            image.stride,
            gw,
            gh,
            info.channels,
            cfg,
            pulse,
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    let tc = token_cfg(cfg.k_low);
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
            let mut stripe_ent: Vec<(f64, usize)> = (0..n_stripes)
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
            stripe_ent.sort_by(|a, b| a.0.total_cmp(&b.0));
            let chunk = n_stripes.div_ceil(eff_buckets);
            for (rank, &(_, si)) in stripe_ent.iter().enumerate() {
                assign[si] = (rank / chunk).min(eff_buckets - 1);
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
            let (cmap, freqs) = cluster_contexts(&sub, eff_cfg.nctx as usize, eff_cfg.log_m);
            slot_enc.push(EncTable::new(cmap, &freqs, eff_cfg.log_m));
            slot_raw.push((cmap, freqs));
        }
        raw_models.push(slot_raw);
        enc_tables.push(slot_enc);
    }

    let header_blob = RansV2Header::encode_from_raw(eff_cfg, &raw_models, pulse)?;
    let enc_ref = &enc_tables;
    let analyzed_ref = &analyzed;
    let sb_ref = &stripe_buckets;
    let stripe_ids: Vec<usize> = (0..n_stripes).collect();
    let units = crate::par::par_map(stripe_ids, threads, |_, si| {
        let (_, _, gw, gh) = rects[si];
        encode_stripe_payload(
            &analyzed_ref[si],
            gw,
            gh,
            nch,
            eff_cfg,
            &sb_ref[si],
            enc_ref,
            pulse,
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    Ok((header_blob, units))
}

#[cfg(any(feature = "lab", test))]
pub(super) fn encode_parts(
    image: ImageRef<'_>,
    cfg: RansV2Config,
    threads: usize,
    pulse: &dyn Pulse,
) -> Result<(Vec<u8>, Vec<Vec<u8>>, usize), Error> {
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
    let (header_blob, units) = encode_parts_rects(image, cfg, &rects, threads, pulse)?;
    Ok((header_blob, units, stripe_rows))
}

/// Write a complete V4 image using L1-tight 16-lane rANS V2 context
/// modeling (`H_RANS_V2`, 0-byte group tag).
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
pub fn encode_lossless_rans_v2(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: RansV2Config,
    threads: usize,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let (header_blob, units, stripe_rows) = encode_parts(image, cfg, threads, pulse)?;
    let mut head = Vec::with_capacity(16 + header_blob.len());
    let present = crate::v1::H_QUICK | crate::v1::H_RANS_V2;
    put_varint(&mut head, present);
    head.push(1);
    put_varint(&mut head, stripe_rows as u64);
    put_varint(&mut head, 0);
    head.extend_from_slice(&header_blob);
    let features = crate::v1::head_features(image.info, &head);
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

/// Write a complete 3-way hybrid V4 image combining:
/// 1. Standard IMI V4 lossless stripes (palette, template, bilevel, 2D-pred)
/// 2. L1-tight 16-lane rANS V2 context modeling (`H_RANS_V2`)
/// 3. Direct-Zstd filter groups (`H_ZSTD_GROUPS` + optional `H_ZSTD_DICT`)
///    plus whole-image single/coarse direct-Zstd fallback.
///
/// Automatically prunes unused model headers and picks the strictly smallest
/// valid V4 container across 3-way, 2-way (rANS V2 + Zstd), 2-way (IMI + Zstd),
/// compact single-coder, and single/coarse direct-Zstd candidates.
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
#[allow(clippy::too_many_arguments)]
pub fn encode_lossless_hybrid_rans_v2_zstd(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: RansV2Config,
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
    ) || info.sample != SampleType::U8
    {
        return Err(Error::InvalidInput("rANS V2 expects Gray8/Rgb8/Rgba8"));
    }
    info.validate_precision()?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("rANS V2 image layout"))?;
    if image.pixels.len() < extent || info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput("rANS V2 source extent"));
    }
    let lowered = crate::ImiEncoderConfig::lossless()
        .with_threads(threads)
        .lossless_config();
    let baseline = crate::v4::zstd_filter::BaselineGroups::new(image, &lowered, pulse)?;
    crate::v4::tier1::select_from_baseline(
        image,
        meta,
        &baseline,
        Some(cfg),
        Some((filter, level, true)),
        true,
        threads,
        None,
        &[],
        None,
        pulse,
    )
}
