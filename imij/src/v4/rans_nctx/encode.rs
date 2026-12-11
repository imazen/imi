use super::pixels::Sample;
use super::wire;
use super::*;
use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::v1::{EncodeConfig, H_QUICK, H_RANS_NCTX};
use crate::{ImageRef, Metadata, put_varint};
use how_far::Pulse;

pub(crate) fn encode_direct(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: &EncodeConfig,
    previews: &[Vec<u8>],
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    use super::super::emit::encode_numeric_v4_file;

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
    let max_columns = MAX_GROUP_WIDTH as usize;
    let group_w = cfg
        .column_groups
        .map_or(width, |w| (w as usize).max(1))
        .min(width)
        .min(max_columns);
    let padded = group_w.div_ceil(LANES) * LANES * channels;
    let mut rows = cfg
        .stripe_rows
        .map_or(if height <= 512 { 64 } else { 128 }, |r| {
            (r as usize).max(1)
        })
        .min(height)
        .min(MAX_PADDED_SAMPLES as usize / padded);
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

    let mut head = Vec::new();
    put_varint(&mut head, H_QUICK | H_RANS_NCTX);
    head.push(1);
    put_varint(&mut head, rows as u64);
    put_varint(&mut head, if across == 1 { 0 } else { group_w as u64 });
    let mut features = crate::v1::head_features(info, &head);
    if cfg.rans_nctx_adaptive_color && info.sample == SampleType::U8 && channels >= 3 {
        features = features.with(crate::Feature::AdaptiveColor);
    }
    encode_numeric_v4_file(info, meta, &head, &body, features, previews, None, pulse)
}

/// Exact group candidate, independent of the enclosing setup and group tag.
pub(crate) fn encode_group(
    src: &[u8],
    stride: usize,
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    adaptive_color: bool,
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
    if bps == 1 {
        let base = encode::<u8, 256>(src, stride, (width, rows), n, None, pulse)?;
        if !adaptive_color || n < 3 {
            return Ok(base);
        }
        let weights = fit_color(src, stride, width, rows, n, pulse)?;
        let candidate = encode::<u8, 256>(src, stride, (width, rows), n, Some(&weights), pulse)?;
        Ok(if candidate.len() < base.len() {
            candidate
        } else {
            base
        })
    } else {
        encode::<u16, 64>(src, stride, (width, rows), n, None, pulse)
    }
}

fn encode<T: Sample, const ALPHABET: usize>(
    src: &[u8],
    stride: usize,
    (width, rows): (usize, usize),
    n: usize,
    adapt: Option<&AdaptWeights>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let (steps, widths, active) = lane_widths(width);
    let count = rows * steps;
    let bps = core::mem::size_of::<T>();
    let bpp = bps * n;
    let mut planes: [Vec<[T; LANES]>; 4] = core::array::from_fn(|_| Vec::new());
    for plane in &mut planes[..n] {
        resize(plane, count, [T::default(); LANES])?;
    }
    for y in 0..rows {
        pulse.check().map_err(|_| Error::Cancelled)?;
        let src = &src[y * stride..][..width * bpp];
        let offset = y * steps;
        for (lane, &slots) in widths.iter().enumerate() {
            for x in 0..slots {
                let px = &src[(lane * steps + x) * bpp..];
                let sample = |ch: usize| T::read(&px[ch * bps..]);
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
                    if n == 4 {
                        planes[3][offset + x][lane] = sample(3);
                    }
                }
            }
        }
    }

    let pred_bytes = (3 * rows * n).div_ceil(8);
    let mut out = Vec::new();
    let max_bytes = pred_bytes
        + 1
        + adapt.map_or(0, |w| w.byte_len(active))
        + n * (2 + 4 * (ALPHABET * 2) + 68 + count * LANES * (bps * 2));
    out.try_reserve_exact(max_bytes)
        .map_err(|_| Error::TooLarge)?;
    out.resize(pred_bytes, 0);
    if let Some(weights) = adapt {
        out.push(DECOR_ADAPT_PIX);
        weights.write_to(&mut out, active);
    } else {
        out.push(if n == 1 { 0 } else { SUB_GREEN });
    }
    let mut residuals = Vec::new();
    resize(&mut residuals, count, [T::default(); LANES])?;
    let mut candidates = Vec::new();
    resize(&mut candidates, steps, [[T::default(); LANES]; 5])?;
    let mut contexts = Vec::new();
    resize(&mut contexts, count, [0; LANES])?;
    let mut words = Vec::new();
    words
        .try_reserve_exact(count * LANES * bps)
        .map_err(|_| Error::TooLarge)?;
    for (ch, plane) in planes[..n].iter().enumerate() {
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
                let pred = simd::select_predictor(row, north, &widths, dst, &mut candidates);
                put_predictor(&mut out[..pred_bytes], ch * rows + y, pred);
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

fn clear_padding<T: Sample>(dst: &mut [[T; LANES]], widths: &[usize; LANES]) {
    for (lane, &width) in widths.iter().enumerate() {
        for cells in &mut dst[width..] {
            cells[lane] = T::default();
        }
    }
}

fn put_predictor(bytes: &mut [u8], index: usize, id: u8) {
    let bit = index * 3;
    let shift = bit % 8;
    let pos = bit / 8;
    bytes[pos] |= id << shift;
    if shift > 5 {
        bytes[pos + 1] |= id >> (8 - shift);
    }
}

pub(super) fn select_scalar<T: Sample>(
    row: &[[T; LANES]],
    north: &[[T; LANES]],
    widths: &[usize; LANES],
    dst: &mut [[T; LANES]],
    candidates: &mut [[[T; LANES]; 5]],
) -> u8 {
    let mut costs = [0u32; 5];
    let mut west = north[0];
    let mut nw = west;
    for (x, (&cur, &n)) in row.iter().zip(north).enumerate() {
        let ne = north[(x + 1).min(north.len() - 1)];
        for lane in 0..LANES {
            let active = x < widths[lane];
            let ne = if x + 1 < widths[lane] {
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

#[derive(Clone, Copy, Default)]
struct Symbol {
    freq: u32,
    start: u32,
    reciprocal: u64,
}

impl Symbol {
    #[inline(always)]
    fn push(self, x: u32, words: &mut Vec<u16>) -> u32 {
        debug_assert!(self.freq > 0);
        let x = renorm(x, u64::from(self.freq) << (32 - SCALE_BITS), words);
        let q = ((u64::from(x) * self.reciprocal) >> 32) as u32;
        let r = x - q * self.freq;
        let correction = u32::from(r >= self.freq);
        ((q + correction) << SCALE_BITS) + (r - correction * self.freq) + self.start
    }
}

#[inline(always)]
fn renorm(x: u32, max: u64, words: &mut Vec<u16>) -> u32 {
    if u64::from(x) >= max {
        words.push(x as u16);
        x >> 16
    } else {
        x
    }
}

fn encode_channel<T: Sample, const ALPHABET: usize>(
    residuals: &[[T; LANES]],
    contexts: &mut [[u16; LANES]],
    steps: usize,
    words: &mut Vec<u16>,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    let first = residuals[0][0];
    if residuals.iter().all(|cells| *cells == [first; LANES]) {
        out.push(1);
        let value = first.to_u16().to_le_bytes();
        out.extend_from_slice(&value[..core::mem::size_of::<T>()]);
        return Ok(());
    }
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
    out.push(2);
    let mask_pos = out.len();
    out.push(0);
    let mut codes = [[Symbol::default(); ALPHABET]; CONTEXTS];
    for (c, counts) in counts.iter().enumerate() {
        let total = counts.iter().copied().sum::<u32>();
        if total == 0 {
            continue;
        }
        out[mask_pos] |= 1 << c;
        let freq = normalize(counts, total);
        write_frequencies(&freq, out);
        let mut start = 0;
        for (&f, slot) in freq.iter().zip(&mut codes[c]) {
            if f != 0 {
                let f = u32::from(f);
                *slot = Symbol {
                    freq: f,
                    start,
                    reciprocal: (1u64 << 32) / u64::from(f),
                };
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
                    let renormalized = renorm(x[lane], 1u64 << (32 - nbits), words);
                    x[lane] = (renormalized << nbits) | extra;
                }
            }
            for lane in (0..LANES).rev() {
                let c = usize::from(ctx[lane] >> SCALE_BITS);
                x[lane] = codes[c][tokens[lane]].push(x[lane], words);
            }
        }
    }
    for state in x {
        out.extend_from_slice(&state.to_le_bytes());
    }
    out.extend_from_slice(&(words.len() as u32).to_le_bytes());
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

fn normalize<const N: usize>(counts: &[u32; N], total: u32) -> [u16; N] {
    let mut freq = counts.map(|count| {
        if count == 0 {
            0
        } else {
            ((count * SCALE as u32 + total / 2) / total).max(1) as u16
        }
    });
    let mut sum = freq.iter().map(|&f| usize::from(f)).sum::<usize>();
    if sum < SCALE {
        let best = counts
            .iter()
            .enumerate()
            .max_by_key(|&(i, n)| (n, core::cmp::Reverse(i)))
            .unwrap()
            .0;
        freq[best] += (SCALE - sum) as u16;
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

fn write_frequencies(freq: &[u16], out: &mut Vec<u8>) {
    let mut pos = 0;
    while pos < freq.len() {
        match freq[pos] {
            0 => {
                let zeros = freq[pos..]
                    .iter()
                    .take(255)
                    .take_while(|&&f| f == 0)
                    .count();
                out.extend_from_slice(&[0, zeros as u8]);
                pos += zeros;
            }
            f @ 1..=127 => {
                out.push(f as u8);
                pos += 1;
            }
            f => {
                out.extend_from_slice(&[(f as u8 & 127) | 128, (f >> 7) as u8]);
                pos += 1;
            }
        }
    }
}
