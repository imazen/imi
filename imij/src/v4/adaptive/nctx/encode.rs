use super::super::freq::write_freq_table;
use super::pixels::{self, Sample};
use super::wire;
use super::*;
use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::mapping::MapMode;
use crate::rans::{EncSymbol, enc_advance_bits, enc_advance_sym, enc_renorm_bits, enc_renorm_sym};
use crate::v1::{EncodeConfig, H_ADAPTIVE_MODELS};
use crate::{ImageInfo, ImageRef, Metadata, put_varint};
use how_far::Pulse;

/// Write one `P_NCTX_U8` (`is_u8 == true`) or `P_NCTX_U16` (`is_u8 == false`)
/// `AdaptiveModelDef` record into `out`.
pub(crate) fn write_nctx_model_def(is_u8: bool, out: &mut Vec<u8>) {
    // h0: ctx_model=2 (NorthOnly, bits 0..2), scale_code=1 (log_m=9, bits 3..4),
    //     pred_set=2 (Nctx5, bits 5..6), table_scope=1 (InlinePerGroup, bit 7) = 0xCA.
    let h0 = 2 | (1 << 3) | (2 << 5) | (1 << 7);
    out.push(h0);
    if is_u8 {
        // h1: nctx_code=0 (4), allow_runs=0, cross_channel=0, direct_u8=1, per_slot_predictors=1 = 0x30.
        out.push((1 << 4) | (1 << 5));
        // thresh_mode = 0 (default [0, 6, 24])
        out.push(0);
    } else {
        // h1: nctx_code=0 (4), allow_runs=0, cross_channel=0, direct_u8=0, per_slot_predictors=1 = 0x20.
        out.push(1 << 5);
        // token_params: k=4, m=2 (64 tokens matching wire::hybrid / TokenCfg::new(4, 2, 16, ...))
        out.push(4);
        out.push(2);
        // thresh_mode = 0 (default [16, 128, 1024])
        out.push(0);
    }
}

/// Build a V4 `H_ADAPTIVE_MODELS` lossless setup head with a single `P_NCTX_U8`
/// or `P_NCTX_U16` model and optional extra presence bits (e.g. `H_FAST_LZ`).
pub(crate) fn build_nctx_head(
    info: &ImageInfo,
    rows: usize,
    gcols: usize,
    extra_present: u64,
) -> Vec<u8> {
    let nch = info.channels.count();
    let depth = info.sample.word_depth() as u8;
    let is_u8 = info.sample == SampleType::U8;
    let mut head = Vec::with_capacity(16 + nch * 4 + 12);
    put_varint(&mut head, H_ADAPTIVE_MODELS | extra_present);
    head.push(LANES as u8);
    put_varint(&mut head, rows as u64);
    put_varint(&mut head, gcols as u64);
    for _ in 0..nch {
        head.push(MapMode::Lsb as u8);
        head.push(depth);
        head.extend_from_slice(&0u16.to_le_bytes());
    }
    let mut tbl = Vec::with_capacity(10);
    // table_flags: allow_const_slot = 1 (0x02), per_slot_select = 0.
    tbl.push(super::super::TABLE_FLAG_ALLOW_CONST_SLOT);
    tbl.push(1); // model_count = 1
    write_nctx_model_def(is_u8, &mut tbl);
    put_varint(&mut head, tbl.len() as u64);
    head.extend_from_slice(&tbl);
    head
}

pub(crate) fn encode_direct(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: &EncodeConfig,
    previews: &[Vec<u8>],
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    encode_direct_with_checksum(image, meta, cfg, previews, None, pulse)
}

pub(crate) fn encode_direct_with_checksum(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: &EncodeConfig,
    previews: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    use super::super::super::emit::encode_numeric_v4_file;

    let info = image.info;
    info.validate_precision()?;
    let width = info.width as usize;
    let height = info.height as usize;
    let channels = info.channels.count();
    let bps = info.sample.bytes();
    let bpp = channels * bps;
    let row_bytes = width.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let extent = height
        .checked_sub(1)
        .and_then(|n| n.checked_mul(image.stride))
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or(Error::InvalidInput("V4 north-context rANS image extent"))?;
    if width == 0 || image.stride < row_bytes || image.pixels.len() < extent {
        return Err(Error::InvalidInput("V4 north-context rANS image extent"));
    }
    let group_w = cfg
        .column_groups
        .map_or(width, |w| (w as usize).max(1))
        .min(width)
        .min(MAX_GROUP_WIDTH);
    let mut rows = cfg
        .stripe_rows
        .map_or(if height <= 512 { 64 } else { 128 }, |r| {
            (r as usize).max(1)
        })
        .min(height)
        .min(max_group_rows(group_w, channels));
    let across = width.div_ceil(group_w);
    if let Some(limit) = cfg.decoder_memory_limit {
        loop {
            let (worker_bytes, _) = execution_cost(group_w as u128, rows as u128, channels, bps)?;
            let units = (across as u128) * (height.div_ceil(rows) as u128);
            let workers = units.min(limit.threads.max(1) as u128);
            let scheduling = 64 * (height as u128) * (across as u128) + 544 * units;
            if scheduling + workers * worker_bytes <= u128::from(limit.max_bytes) {
                break;
            }
            if rows == 1 {
                return Err(Error::InvalidInput(
                    "V4 north-context rANS exceeds decoder memory limit",
                ));
            }
            rows /= 2;
        }
    }
    let units = across
        .checked_mul(height.div_ceil(rows))
        .ok_or(Error::TooLarge)?;
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(units).map_err(|_| Error::TooLarge)?;
    jobs.extend(0..units);
    let body = crate::par::par_map(jobs, cfg.threads.max(1), |_, id| {
        let x = id % across * group_w;
        let y = id / across * rows;
        let pixels = &image.pixels[y * image.stride + x * bpp..];
        encode_group(
            pixels,
            image.stride,
            (group_w.min(width - x), rows.min(height - y)),
            info.channels,
            info.sample,
            cfg.rans_nctx_adaptive_color,
            pulse,
        )
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    let gcols = if across == 1 { 0 } else { group_w };
    let head = build_nctx_head(info, rows, gcols, 0);
    let mut features = crate::v1::head_features(info, &head);
    if body.iter().any(|u| u.first() == Some(&DECOR_ADAPT_PIX)) {
        features = features.with(crate::Feature::AdaptiveColor);
    }
    encode_numeric_v4_file(
        info, meta, &head, &body, features, previews, checksum, pulse,
    )
}

/// Exact `NorthOnly` group body after `model_select` (and before any coder tag).
pub(crate) fn encode_group(
    src: &[u8],
    stride: usize,
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    adaptive_color: bool,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    encode_group_with_const_slot(
        src,
        stride,
        (width, rows),
        channels,
        sample,
        adaptive_color,
        true,
        None,
        pulse,
    )
}

/// Exact `NorthOnly` group body after `model_select` with configurable
/// `allow_const_slot` (`false` when sharing an `AdaptiveModelTable` with
/// non-`NorthOnly` profiles such as `P_NSUM_STD`) and optional setup-level
/// `const_alpha` (`Some(a)` omits the alpha slot for opaque/constant-alpha RGBA).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_group_with_const_slot(
    src: &[u8],
    stride: usize,
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    adaptive_color: bool,
    allow_const_slot: bool,
    const_alpha: Option<u16>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    pulse.check().map_err(|_| Error::Cancelled)?;
    if !supports_format(channels, sample) {
        return Err(Error::InvalidInput("V4 north-context rANS sample format"));
    }
    let n = channels.count();
    let bps = sample.bytes();
    execution_cost(width as u128, rows as u128, n, bps)?;
    let row_bytes = width * n * bps;
    if stride < row_bytes
        || (rows - 1)
            .checked_mul(stride)
            .and_then(|before| before.checked_add(row_bytes))
            .is_none_or(|end| end > src.len())
    {
        return Err(Error::InvalidInput("V4 north-context rANS group extent"));
    }
    let coded_slots = if n == 4 && const_alpha.is_some() {
        3
    } else {
        n
    };
    let is_f16 = sample == SampleType::F16;
    if bps == 1 {
        let base = encode::<u8, 256>(
            src,
            stride,
            (width, rows),
            n,
            coded_slots,
            false,
            None,
            allow_const_slot,
            pulse,
        )?;
        if !adaptive_color || n < 3 {
            return Ok(base);
        }
        let weights = fit_color(src, stride, width, rows, n, pulse)?;
        let candidate = encode::<u8, 256>(
            src,
            stride,
            (width, rows),
            n,
            coded_slots,
            false,
            Some(&weights),
            allow_const_slot,
            pulse,
        )?;
        Ok(if candidate.len() < base.len() {
            candidate
        } else {
            base
        })
    } else {
        encode::<u16, 64>(
            src,
            stride,
            (width, rows),
            n,
            coded_slots,
            is_f16,
            None,
            allow_const_slot,
            pulse,
        )
    }
}

#[cfg(test)]
pub(crate) fn encode_group_no_const_slot(
    src: &[u8],
    stride: usize,
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let n = channels.count();
    let is_f16 = sample == SampleType::F16;
    if sample.bytes() == 1 {
        encode::<u8, 256>(src, stride, (width, rows), n, n, false, None, false, pulse)
    } else {
        encode::<u16, 64>(src, stride, (width, rows), n, n, is_f16, None, false, pulse)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode<T: Sample, const ALPHABET: usize>(
    src: &[u8],
    stride: usize,
    (width, rows): (usize, usize),
    n: usize,
    coded_slots: usize,
    is_f16: bool,
    adapt: Option<&AdaptWeights>,
    allow_const_slot: bool,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let (steps, widths, active) = lane_widths(width);
    let count = rows * steps;
    let bps = core::mem::size_of::<T>();
    let bpp = bps * n;
    let mut planes: [Vec<[T; LANES]>; 4] = core::array::from_fn(|_| Vec::new());
    for plane in &mut planes[..coded_slots] {
        resize(plane, count, [T::default(); LANES])?;
    }
    for y in 0..rows {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let src = &src[y * stride..][..width * bpp];
        let offset = y * steps;
        for (lane, &slots) in widths.iter().enumerate() {
            for x in 0..slots as usize {
                let px = &src[(lane * steps + x) * bpp..];
                let sample = |ch: usize| {
                    let raw = T::read(&px[ch * bps..]);
                    if is_f16 {
                        T::from_u16(crate::mapping::f16_order(raw.to_u16()))
                    } else {
                        raw
                    }
                };
                if n == 1 {
                    planes[0][offset + x][lane] = sample(0);
                } else {
                    let g = sample(1);
                    planes[0][offset + x][lane] = g;
                    let r = sample(0);
                    let b = sample(2);
                    let (r, b) = if let Some(adapt) = adapt {
                        let gs = i32::from(g.to_u16()) - 128;
                        let rs = i32::from(r.to_u16()) - 128;
                        let gr = (i32::from(adapt.gr[lane]) * gs) >> 5;
                        let gb =
                            (i32::from(adapt.gb[lane]) * gs + i32::from(adapt.rb[lane]) * rs) >> 5;
                        (r.sub(T::from_u16(gr as u16)), b.sub(T::from_u16(gb as u16)))
                    } else {
                        (r.sub(g), b.sub(g))
                    };
                    planes[1][offset + x][lane] = r;
                    planes[2][offset + x][lane] = b;
                    if coded_slots == 4 {
                        planes[3][offset + x][lane] = sample(3);
                    }
                }
            }
        }
    }

    let pred_bytes = rows.saturating_sub(1).div_ceil(2);
    let mut out = Vec::new();
    let max_bytes = 1
        + adapt.map_or(0, |w| w.byte_len(active))
        + coded_slots
            * (1 + pred_bytes + 4 * (1 + ALPHABET * 2) + 64 + 5 + count * LANES * (bps * 2));
    out.try_reserve_exact(max_bytes)
        .map_err(|_| Error::TooLarge)?;
    if let Some(weights) = adapt {
        out.push(DECOR_ADAPT_PIX);
        weights.write_to(&mut out, active);
    } else {
        out.push(if n == 1 { 0 } else { SUB_GREEN });
    }

    let mut residuals = Vec::new();
    let mut candidates = Vec::new();
    let mut contexts = Vec::new();
    let mut words = Vec::new();

    for plane in &planes[..coded_slots] {
        if allow_const_slot {
            let first = plane[0][0];
            let is_const = plane.chunks_exact(steps).all(|row| {
                widths
                    .iter()
                    .enumerate()
                    .all(|(lane, &w)| row[..w as usize].iter().all(|cell| cell[lane] == first))
            });
            if is_const {
                out.push(0); // slot_mode = 0 (Constant sample value)
                let val = first.to_u16().to_le_bytes();
                out.extend_from_slice(&val[..bps]);
                continue;
            }
            out.push(1); // slot_mode = 1 (Coded)
        }
        if residuals.is_empty() {
            resize(&mut residuals, count, [T::default(); LANES])?;
            resize(&mut candidates, steps, [[T::default(); LANES]; 5])?;
            resize(&mut contexts, count, [0; LANES])?;
            words
                .try_reserve_exact(count * LANES * bps)
                .map_err(|_| Error::TooLarge)?;
        }
        // Reserve per-slot 4-bit predictor nibble slice right before this slot's inline tables.
        let pred_start = out.len();
        out.resize(pred_start + pred_bytes, 0);
        for (y, row) in plane.chunks_exact(steps).enumerate() {
            pulse.check().map_err(|_| Error::Cancelled)?;
            let dst = &mut residuals[y * steps..][..steps];
            if y == 0 {
                let mut prev = [T::default(); LANES];
                for (dst, &current) in dst.iter_mut().zip(row) {
                    *dst =
                        core::array::from_fn(|lane| current[lane].sub(prev[lane]).encode_delta());
                    prev = current;
                }
                // Padding samples are zero residual, including at the end of the first row.
                clear_padding(dst, &widths);
            } else {
                let north = &plane[(y - 1) * steps..][..steps];
                let local_pred = simd::select_predictor(row, north, &widths, dst, &mut candidates);
                let wire_id = pixels::to_predict_id(local_pred);
                let idx = y - 1;
                if idx & 1 == 0 {
                    out[pred_start + (idx >> 1)] |= wire_id;
                } else {
                    out[pred_start + (idx >> 1)] |= wire_id << 4;
                }
            }
        }
        encode_channel::<T, ALPHABET>(
            &residuals,
            &mut contexts,
            steps,
            &mut words,
            &mut out,
            pulse,
        )?;
    }
    Ok(out)
}

// Fit a contiguous central band so the existing color estimator sees
// genuine neighboring rows. Always compare the resulting full group bytes.
fn fit_color(
    src: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: usize,
    pulse: &dyn Pulse,
) -> Result<AdaptWeights, Error> {
    let count = rows.min(4);
    let start = (rows - count) / 2;
    let mut planes: [Vec<u32>; 3] = core::array::from_fn(|_| Vec::new());
    for plane in &mut planes {
        plane
            .try_reserve_exact(width * count)
            .map_err(|_| Error::TooLarge)?;
    }
    for y in start..start + count {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let line = &src[y * stride..][..width * channels];
        for px in line.chunks_exact(channels) {
            planes[0].push(u32::from(px[1]));
            planes[1].push(u32::from(px[0]));
            planes[2].push(u32::from(px[2]));
        }
    }
    let slots = planes.each_ref().map(Vec::as_slice);
    let (weights, _) = crate::adapt_color::fit_and_transform_stripe_pixel(
        &slots,
        width,
        width.div_ceil(LANES),
        0,
        count,
    )?;
    pulse.check().map_err(|_| Error::Cancelled)?;
    Ok(weights)
}

fn clear_padding<T: Sample>(dst: &mut [[T; LANES]], widths: &[u32; LANES]) {
    for (lane, &width) in widths.iter().enumerate() {
        for cells in &mut dst[width as usize..] {
            cells[lane] = T::default();
        }
    }
}

pub(super) fn select_scalar<T: Sample>(
    row: &[[T; LANES]],
    north: &[[T; LANES]],
    widths: &[u32; LANES],
    dst: &mut [[T; LANES]],
    candidates: &mut [[[T; LANES]; 5]],
) -> u8 {
    let mut costs = [0u32; 5];
    let mut west = north[0];
    let mut nw = west;
    for (x, (&cur, &n)) in row.iter().zip(north).enumerate() {
        let ne = north[(x + 1).min(north.len() - 1)];
        for lane in 0..LANES {
            let active = x < widths[lane] as usize;
            let ne = if x + 1 < widths[lane] as usize {
                ne[lane]
            } else {
                n[lane]
            };
            for (id, cost) in costs.iter_mut().enumerate() {
                let delta = if active {
                    cur[lane].sub(T::predict(id as u8, west[lane], n[lane], nw[lane], ne))
                } else {
                    T::default()
                };
                *cost += u32::from(if T::WIDE {
                    (delta.to_u16() as i16).unsigned_abs()
                } else {
                    delta.activity()
                });
                candidates[x][id][lane] = delta.encode_delta();
            }
        }
        west = cur;
        nw = n;
    }
    let id = best_predictor(&costs);
    for (dst, saved) in dst.iter_mut().zip(candidates) {
        *dst = saved[id];
    }
    id as u8
}

pub(super) fn best_predictor(costs: &[u32; 5]) -> usize {
    costs
        .iter()
        .enumerate()
        .min_by_key(|&(_, cost)| cost)
        .unwrap()
        .0
}

fn encode_channel<T: Sample, const ALPHABET: usize>(
    residuals: &[[T; LANES]],
    contexts: &mut [[u16; LANES]],
    steps: usize,
    words: &mut Vec<u16>,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    contexts[..steps].fill([0; LANES]);
    let mut counts = [[0u32; ALPHABET]; CONTEXTS];
    for (y, row) in residuals.chunks_exact(steps).enumerate() {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let ctx = &mut contexts[y * steps..][..steps];
        if y > 0 {
            simd::contexts(&residuals[(y - 1) * steps..][..steps], ctx);
        }
        for (cells, ctx) in row.iter().zip(ctx) {
            for (&cell, &offset) in cells.iter().zip(ctx.iter()) {
                let (sym, _, _) = symbol(cell);
                counts[usize::from(offset >> SCALE_BITS)][sym] += 1;
            }
        }
    }
    let mut codes = [[EncSymbol::default(); ALPHABET]; CONTEXTS];
    for (c, counts) in counts.iter().enumerate() {
        let total = counts.iter().copied().sum::<u32>();
        if total == 0 {
            let zeros = [0u32; ALPHABET];
            write_freq_table(&zeros, SCALE as u32, true, out)?;
            continue;
        }
        let freq = normalize(counts, total);
        write_freq_table(&freq, SCALE as u32, c > 0, out)?;
        let mut start = 0u32;
        for (&f, slot) in freq.iter().zip(&mut codes[c]) {
            if f != 0 {
                *slot = EncSymbol::new(f, start);
                start += f;
            }
        }
    }
    words.clear();
    let mut x = [LOWER; LANES];
    for (row, ctx) in residuals
        .chunks_exact(steps)
        .zip(contexts.chunks_exact(steps))
        .rev()
    {
        pulse.check().map_err(|_| Error::Cancelled)?;
        for (cells, ctx) in row.iter().zip(ctx).rev() {
            let mut tokens = [0; LANES];
            for lane in (0..LANES).rev() {
                let (sym, extra, nbits) = symbol(cells[lane]);
                tokens[lane] = sym;
                if T::WIDE && nbits > 0 {
                    if let Some(w) = enc_renorm_bits(&mut x[lane], nbits) {
                        words.push(w);
                    }
                    enc_advance_bits(&mut x[lane], extra, nbits);
                }
            }
            for lane in (0..LANES).rev() {
                let c = usize::from(ctx[lane] >> SCALE_BITS);
                let sym = codes[c][tokens[lane]];
                if let Some(w) = enc_renorm_sym::<SCALE_BITS>(&mut x[lane], sym) {
                    words.push(w);
                }
                enc_advance_sym::<SCALE_BITS>(&mut x[lane], sym);
            }
        }
    }
    for state in x {
        out.extend_from_slice(&state.to_le_bytes());
    }
    put_varint(out, words.len() as u64);
    for word in words.iter().rev() {
        out.extend_from_slice(&word.to_le_bytes());
    }
    Ok(())
}

#[inline(always)]
fn symbol<T: Sample>(cell: T) -> (usize, u32, u32) {
    if T::WIDE {
        wire::hybrid(cell.to_u16())
    } else {
        (usize::from(cell.to_u16()), 0, 0)
    }
}

fn normalize<const N: usize>(counts: &[u32; N], total: u32) -> [u32; N] {
    let mut freq = counts.map(|count| {
        if count == 0 {
            0
        } else {
            ((u64::from(count) * SCALE as u64 + u64::from(total) / 2) / u64::from(total)).max(1)
                as u32
        }
    });
    let mut sum = freq.iter().map(|&f| f as usize).sum::<usize>();
    if sum < SCALE {
        let best = counts
            .iter()
            .enumerate()
            .max_by_key(|&(i, n)| (n, core::cmp::Reverse(i)))
            .unwrap()
            .0;
        freq[best] += (SCALE - sum) as u32;
    }
    while sum > SCALE {
        let best = freq
            .iter()
            .enumerate()
            .max_by_key(|&(i, n)| (n, core::cmp::Reverse(i)))
            .unwrap()
            .0;
        freq[best] -= 1;
        sum -= 1;
    }
    freq
}
