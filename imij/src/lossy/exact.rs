//! Exact blocks: 8x8 blocks of an 8-bit RGB or RGBA image coded losslessly
//! next to the lossy stream (lossy head record 5; docs/LOSSY.md "Exact
//! blocks").
//!
//! The DC image gets a fourth channel of block codes, 1 = exact and 0 =
//! lossy. An exact block's AC are coded as EOBs and its DC normally; the
//! decoder does not reconstruct it. The exact blocks' source pixels form a
//! list in decode order (unit by unit, raster order inside a unit), packed
//! left to right into rows of B blocks of a nested lossless RGB8 image. The
//! exact head locates everything: every unit's exact block count (so its
//! first list entry) and every nested stripe's size. A nested stripe sits in
//! the exact record of the unit holding its first block, so a streaming
//! decoder has it before it needs it, and a region reader finds the stripes
//! a unit needs, in whichever unit's record, from the head alone.
//!
//! Measurements: benchmarks/lossless_over_lossy_2026-10-07 (the feature),
//! benchmarks/exact_blocks_per_unit_2026-10-11 (the locator).

use alloc::vec::Vec;
use core::ops::Range;

use super::Geom;
#[cfg(feature = "encode")]
use super::coef::Tables;
#[cfg(feature = "encode")]
use super::coef::{self, ZIGZAG, ac_ctx, eob_ctx, rl_token};
#[cfg(feature = "encode")]
use super::{Group, NCH, StripeCoefs};
use crate::Error;
#[cfg(feature = "encode")]
use crate::rans::M;
#[cfg(feature = "encode")]
use crate::rans::NL;

/// Most blocks per packed row of the nested image.
pub(crate) const ROW_BLOCKS: usize = 64;

// ---- encoder ------------------------------------------------------------------

/// Encoder choice of exact blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(feature = "encode")]
pub(crate) struct Policy {
    /// Blocks whose estimated lossless bits are at most `ratio` times their
    /// run-level AC bits qualify.
    pub(crate) ratio: f32,
    /// Nested stripe height in pixel rows (a multiple of 8).
    pub(crate) stripe_rows: usize,
}

/// Validated default ratio (VALIDATE tuning, benchmarks/lossless_over_lossy_2026-10-07).
#[cfg(feature = "encode")]
pub(crate) const RATIO: f32 = 1.5;

/// Exact blocks for this encode, or None. Eligible images: 8-bit RGB or
/// RGBA, full-range code values, no AQ, keep blocks or per-channel layouts.
/// `cfg.exact_blocks`: Some(k > 0) = ratio k on any tier, Some(<= 0) = off,
/// None = the tier's default: Compact on (ratio [`RATIO`]); every other tier
/// and no tier off, since their decode budgets do not hold on ARM
/// (benchmarks/lossless_over_lossy_2026-10-07). Nested stripes: 64 rows for
/// Compact, 16 otherwise.
#[cfg(feature = "encode")]
pub(crate) fn policy(
    cfg: &super::LossyConfig,
    info: &crate::ImageInfo,
    eligible: bool,
) -> Option<Policy> {
    use crate::DecodeSpeed;
    if !eligible
        || !matches!(info.channels, crate::Channels::Rgb | crate::Channels::Rgba)
        || info.sample != crate::SampleType::U8
        || info.has_custom_precision()
    {
        return None;
    }
    let compact = cfg.decode_speed == Some(DecodeSpeed::Compact);
    let stripe_rows = if compact { 64 } else { 16 };
    #[cfg(all(feature = "lab", feature = "std"))]
    if let Some(k) = super::block_lab::exact_ratio() {
        return Some(Policy {
            ratio: k,
            stripe_rows: super::block_lab::exact_stripe_rows().unwrap_or(stripe_rows),
        });
    }
    let ratio = match cfg.exact_blocks {
        Some(k) if k > 0.0 && k.is_finite() => k,
        Some(_) => return None,
        None if compact => {
            // At trellis efforts (9+), auto exact blocks add a 4th DC channel
            // and inhibit superblock merges; below scale 60 they consistently
            // regress low/mid-quality BD-rate while winning strongly at q60+.
            // Explicit `cfg.exact_blocks = Some(r)` and efforts < 9 keep
            // existing behavior unchanged.
            if cfg.effort >= crate::effort::TRELLIS_ONE_PASS
                && cfg.scale_for(cfg.color, info.width, info.height) < 60.0
            {
                return None;
            }
            RATIO
        }
        None => return None,
    };
    Some(Policy { ratio, stripe_rows })
}

/// The policy an encode with `cfg` may use on a still image like `info`
/// (exact blocks still depend on its content), for memory planning. Declared
/// precision does not matter here: the plan stays conservative.
#[cfg(feature = "encode")]
pub(crate) fn planned(cfg: &super::LossyConfig, info: &crate::ImageInfo) -> Option<Policy> {
    let mut full = crate::ImageInfo::new(info.width, info.height, info.channels, info.sample);
    full.cicp = info.cicp;
    policy(cfg, &full, true)
}

/// The exact-block mask (raster order) of 8-bit RGB(A) pixels (`bpp` bytes
/// each): blocks whose estimated lossless bits ([`proxy_bits`]) are at most
/// `p.ratio` times their estimated run-level AC bits `bits`. A block stops
/// summing once it passes that limit, so the mask is the one the full sums
/// give at a fraction of their cost.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "encode")]
pub(crate) fn select_mask(
    px: &[u8],
    stride: usize,
    bpp: usize,
    w: usize,
    h: usize,
    bits: &[f32],
    p: &Policy,
    threads: usize,
) -> Vec<bool> {
    let cost = proxy_costs(px, stride, bpp, w, h, threads);
    select_with(px, stride, bpp, w, h, bits, &cost, p, threads)
}

/// [`select_mask`] under given residual costs ([`proxy_costs_of`]): rows
/// `px` of `h` pixel rows, whose last block row is clipped at `h`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "encode")]
pub(super) fn select_with(
    px: &[u8],
    stride: usize,
    bpp: usize,
    w: usize,
    h: usize,
    bits: &[f32],
    cost: &[[f32; 1024]],
    p: &Policy,
    threads: usize,
) -> Vec<bool> {
    let bw = w.div_ceil(8);
    let rows = crate::par::par_map((0..h.div_ceil(8)).collect(), threads, |_, by| {
        let mut mask = alloc::vec![false; bw];
        let mut acc = [0.0f32; 4];
        block_residuals(px, stride, bpp, w, h, by, |b, c, res| {
            if c == 0 {
                acc = [0.0; 4];
            }
            for (i, &v) in res.iter().enumerate() {
                acc[i & 3] += cost[c][v as usize];
            }
            let sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            let limit = p.ratio * bits[b];
            if c == 2 {
                mask[b % bw] = sum <= limit;
            }
            sum <= limit
        });
        mask
    });
    rows.concat()
}

/// Estimated lossless bits per 8x8 block (raster order) of 8-bit RGB(A)
/// pixels (`bpp` bytes each): G, R - G, B - G, MED prediction inside the
/// block (as in the packed nested image, where neighbours are unrelated),
/// -log2 p under the image's residual histograms (add-one smoothing).
#[cfg(all(test, feature = "encode"))]
pub(crate) fn proxy_bits(px: &[u8], stride: usize, bpp: usize, w: usize, h: usize) -> Vec<f32> {
    let cost = proxy_costs(px, stride, bpp, w, h, 1);
    let mut out = alloc::vec![0.0f32; w.div_ceil(8) * h.div_ceil(8)];
    let mut acc = [0.0f32; 4];
    for by in 0..h.div_ceil(8) {
        block_residuals(px, stride, bpp, w, h, by, |b, c, res| {
            if c == 0 {
                acc = [0.0; 4];
            }
            for (i, &v) in res.iter().enumerate() {
                acc[i & 3] += cost[c][v as usize];
            }
            out[b] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            true
        });
    }
    out
}

/// -log2 p of every residual + 512 per channel under the image's residual
/// histograms (add-one smoothing).
#[cfg(feature = "encode")]
fn proxy_costs(
    px: &[u8],
    stride: usize,
    bpp: usize,
    w: usize,
    h: usize,
    threads: usize,
) -> Vec<[f32; 1024]> {
    let mut hist = alloc::vec![[0u64; 1024]; 3];
    proxy_hist(px, stride, bpp, w, h, threads, &mut hist);
    proxy_costs_of(&hist)
}

/// Adds the in-block residual counts of rows `px` (`h` pixel rows, the last
/// block row clipped at `h`) to `hist` (one histogram per channel).
#[cfg(feature = "encode")]
pub(super) fn proxy_hist(
    px: &[u8],
    stride: usize,
    bpp: usize,
    w: usize,
    h: usize,
    threads: usize,
    hist: &mut [[u64; 1024]],
) {
    // Four interleaved histogram copies per channel: flat images repeat
    // one residual, and one counter would serialize the increments.
    let rows: Vec<usize> = (0..h.div_ceil(8)).collect();
    let parts = crate::par::par_fold(
        &rows,
        threads,
        || alloc::vec![[0u32; 1024]; 12],
        |hist, &by| {
            block_residuals(px, stride, bpp, w, h, by, |_, c, res| {
                for (i, &v) in res.iter().enumerate() {
                    hist[c * 4 + (i & 3)][v as usize] += 1;
                }
                true
            })
        },
    );
    for part in parts {
        for (i, p) in part.iter().enumerate() {
            for (a, &b) in hist[i / 4].iter_mut().zip(p) {
                *a += b as u64;
            }
        }
    }
}

/// -log2 p of every residual + 512 per channel under residual histograms
/// `hist` ([`proxy_hist`]; add-one smoothing).
#[cfg(feature = "encode")]
pub(super) fn proxy_costs_of(hist: &[[u64; 1024]]) -> Vec<[f32; 1024]> {
    (0..3)
        .map(|c| {
            let n: [u64; 1024] = core::array::from_fn(|v| 1 + hist[c][v]);
            let tot = n.iter().sum::<u64>() as f64;
            core::array::from_fn(|v| crate::mathx::log2(tot / n[v] as f64) as f32)
        })
        .collect()
}

/// Calls `f(block, channel, residuals)` for every 8x8 block of block row
/// `by` in order and channel G, R - G, B - G in turn, with the channel's in-block MED
/// residuals + 512 (raster order inside the block, clipped at the image
/// edge; left and upper neighbours only inside the block; G starts from
/// 128, the differences from 0). `f` returning false skips the block's
/// remaining channels.
#[cfg(feature = "encode")]
fn block_residuals(
    px: &[u8],
    stride: usize,
    bpp: usize,
    w: usize,
    h: usize,
    by: usize,
    mut f: impl FnMut(usize, usize, &[u16]) -> bool,
) {
    let bw = w.div_ceil(8);
    let mut ch = [[[0i32; 8]; 8]; 3];
    let mut res = [0u16; 64];
    {
        let (y0, bh) = (by * 8, (h - by * 8).min(8));
        for bx in 0..bw {
            let (x0, bwd) = (bx * 8, (w - bx * 8).min(8));
            if bh == 8 && bwd == 8 {
                if bpp == 3 {
                    for dy in 0..8 {
                        let row = &px[(y0 + dy) * stride + x0 * 3..][..24];
                        for (dx, p) in row.as_chunks::<3>().0.iter().enumerate() {
                            let g = p[1] as i32;
                            ch[0][dy][dx] = g;
                            ch[1][dy][dx] = p[0] as i32 - g;
                            ch[2][dy][dx] = p[2] as i32 - g;
                        }
                    }
                } else {
                    for dy in 0..8 {
                        let row = &px[(y0 + dy) * stride + x0 * 4..][..32];
                        for (dx, p) in row.as_chunks::<4>().0.iter().enumerate() {
                            let g = p[1] as i32;
                            ch[0][dy][dx] = g;
                            ch[1][dy][dx] = p[0] as i32 - g;
                            ch[2][dy][dx] = p[2] as i32 - g;
                        }
                    }
                }
                for (c, v) in ch.iter().enumerate() {
                    let start = if c == 0 { 128 } else { 0 };
                    res[0] = (v[0][0] - start + 512) as u16;
                    for dx in 1..8 {
                        res[dx] = (v[0][dx] - v[0][dx - 1] + 512) as u16;
                    }
                    for dy in 1..8 {
                        let cur = &v[dy];
                        let prev = &v[dy - 1];
                        let base = dy * 8;
                        res[base] = (cur[0] - prev[0] + 512) as u16;
                        for dx in 1..8 {
                            let a = cur[dx - 1];
                            let b = prev[dx];
                            let d = prev[dx - 1];
                            let pred = (a + b - d).clamp(a.min(b), a.max(b));
                            res[base + dx] = (cur[dx] - pred + 512) as u16;
                        }
                    }
                    if !f(by * bw + bx, c, &res) {
                        break;
                    }
                }
                continue;
            }
            for dy in 0..bh {
                let row = &px[(y0 + dy) * stride + x0 * bpp..][..bwd * bpp];
                for (dx, p) in row.chunks_exact(bpp).enumerate() {
                    let g = p[1] as i32;
                    ch[0][dy][dx] = g;
                    ch[1][dy][dx] = p[0] as i32 - g;
                    ch[2][dy][dx] = p[2] as i32 - g;
                }
            }
            for (c, v) in ch.iter().enumerate() {
                let start = if c == 0 { 128 } else { 0 };
                let mut k = 0;
                for dy in 0..bh {
                    for dx in 0..bwd {
                        // MED: a + b - d clamped to [min(a, b), max(a, b)],
                        // branch-free (photos make its branches random).
                        let pred = match (dx > 0, dy > 0) {
                            (true, true) => {
                                let (a, b, d) = (v[dy][dx - 1], v[dy - 1][dx], v[dy - 1][dx - 1]);
                                (a + b - d).clamp(a.min(b), a.max(b))
                            }
                            (true, false) => v[dy][dx - 1],
                            (false, true) => v[dy - 1][dx],
                            (false, false) => start,
                        };
                        res[k] = (v[dy][dx] - pred + 512) as u16;
                        k += 1;
                    }
                }
                if !f(by * bw + bx, c, &res[..k]) {
                    break;
                }
            }
        }
    }
}

/// Each block's estimated run-level AC bits (raster order) for choosing
/// exact blocks: the image coded as one stripe (each lane's luma EOB context
/// carried down the whole image) under run-level tables built from that
/// coding at effort 0 with the default 16 AC tables. It depends only on the
/// quantized coefficients, so stripe height, column groups, effort and table
/// limits never change which blocks are exact (they never change decoded
/// pixels). Full-width stripes.
#[cfg(feature = "encode")]
pub(super) fn estimate_bits(stripes: &[StripeCoefs], threads: usize) -> Vec<f32> {
    let bw = stripes.first().map_or(0, |s| s.bw);
    let bh = stripes.iter().map(|s| s.by0 + s.nby).max().unwrap_or(0);
    let mode = super::LossyEntropy::RunLevel;
    let lanes: Vec<usize> = (0..NL.min(bw)).collect();
    // Lanes are independent context chains: histogram and bits per lane.
    let hists = crate::par::par_fold(
        &lanes,
        threads,
        || alloc::vec![0u64; mode.nraw() * coef::ALPHA],
        |hist, &l| {
            walk(stripes, l, |_, ctx, tok, _| {
                hist[ctx * coef::ALPHA + tok as usize] += 1
            })
        },
    );
    let mut hist = alloc::vec![alloc::vec![0u64; coef::ALPHA]; mode.nraw()];
    for h in hists {
        for (i, n) in h.into_iter().enumerate() {
            hist[i / coef::ALPHA][i % coef::ALPHA] += n;
        }
    }
    let cost = token_costs(&hist);
    let per_lane = crate::par::par_map(lanes, threads, |_, l| lane_bits(stripes, l, &mut 0, &cost));
    let mut bits = alloc::vec![0.0f32; bw * bh];
    for v in per_lane {
        for (b, sum) in v {
            bits[b as usize] = sum;
        }
    }
    bits
}

/// Token costs of the run-level histograms `hist` of the one-stripe coding
/// ([`walk`]): `log2(M / freq)` under the tables effort 0 builds with the
/// default 16 AC tables.
#[cfg(feature = "encode")]
pub(super) fn token_costs(hist: &[Vec<u64>]) -> Vec<[f32; coef::ALPHA]> {
    let mode = super::LossyEntropy::RunLevel;
    let effort = crate::effort::Effort::new(0.0).expect("effort 0 is valid");
    let tables = Tables::build_with_effort(hist, 4, 16, mode, effort);
    (0..mode.nraw())
        .map(|ctx| {
            let t = tables.ctx_map[ctx] as usize;
            core::array::from_fn(|tok| {
                let f = tables.freq[t][tok].max(1);
                crate::mathx::log2(M as f64 / f as f64) as f32
            })
        })
        .collect()
}

/// Every block's bits of lane `l` of full-width `stripes` under `cost`, as
/// (image block, bits) in coding order, the lane's luma EOB context starting
/// from `prev_luma` and left there.
#[cfg(feature = "encode")]
pub(super) fn lane_bits(
    stripes: &[StripeCoefs],
    l: usize,
    prev_luma: &mut u32,
    cost: &[[f32; coef::ALPHA]],
) -> Vec<(u32, f32)> {
    let mut v: Vec<(u32, f32)> = Vec::new();
    walk_from(stripes, l, prev_luma, |b, ctx, tok, raw| {
        let c = cost[ctx][tok as usize] + raw as f32;
        match v.last_mut() {
            Some((lb, sum)) if *lb as usize == b => *sum += c,
            _ => v.push((b as u32, c)),
        }
    });
    v
}

/// Adds lane `l`'s run-level token counts of full-width `stripes` to `hist`
/// (`nraw * ALPHA`, context-major), its luma EOB context starting from
/// `prev_luma` and left there.
#[cfg(feature = "encode")]
pub(super) fn lane_hist(stripes: &[StripeCoefs], l: usize, prev_luma: &mut u32, hist: &mut [u64]) {
    walk_from(stripes, l, prev_luma, |_, ctx, tok, _| {
        hist[ctx * coef::ALPHA + tok as usize] += 1
    });
}

/// Calls `f(block, ctx, token, raw bits)` for every run-level EOB and AC
/// token of lane `l` (block columns bx = l mod 16) of full-width stripes,
/// coded as one stripe: block rows top to bottom, the lane's luma EOB
/// context continuing across stripes.
#[cfg(feature = "encode")]
fn walk(stripes: &[StripeCoefs], l: usize, f: impl FnMut(usize, usize, u32, u32)) {
    walk_from(stripes, l, &mut 0, f)
}

/// [`walk`] with the lane's luma EOB context starting from `prev_luma` and
/// left there, for stripes coded band by band.
#[cfg(feature = "encode")]
fn walk_from(
    stripes: &[StripeCoefs],
    l: usize,
    prev_luma: &mut u32,
    mut f: impl FnMut(usize, usize, u32, u32),
) {
    let grp = Group::ALL;
    let bw = stripes.first().map_or(0, |s| s.bw);
    for sc in stripes {
        for r in 0..sc.nby {
            for bx in (l..bw).step_by(NL) {
                let b = r * bw + bx;
                let gb = (sc.by0 + r) * bw + bx;
                let mut luma = 0u32;
                for c in 0..grp.nch {
                    let ch = grp.ch0 + c;
                    let q: &[i32; 64] = sc.q[(b * NCH + c) * 64..][..64].try_into().unwrap();
                    let ac = sc.nz[b * NCH + c] & !1;
                    let eob = if ac == 0 { 0 } else { 63 - ac.leading_zeros() };
                    f(
                        gb,
                        eob_ctx(ch, if c == 0 { *prev_luma } else { luma }),
                        eob,
                        0,
                    );
                    if c == 0 {
                        luma = eob;
                        *prev_luma = eob;
                    }
                    let mut start = 1u32;
                    let mut nzb = ac;
                    while nzb != 0 {
                        let k = nzb.trailing_zeros();
                        nzb &= nzb - 1;
                        let v = q[ZIGZAG[k as usize] as usize];
                        let mut run = k - start;
                        while run > coef::MAX_RUN {
                            f(gb, ac_ctx(ch, start, eob), coef::ZRL, 0);
                            start += 4;
                            run -= 4;
                        }
                        let (t, _, n) = rl_token(run, v);
                        f(gb, ac_ctx(ch, start, eob), t, n);
                        start = k + 1;
                    }
                }
            }
        }
    }
}

/// Each block's run-level bits under `tables` (raster order): every EOB and
/// AC token's `log2(M / freq)` plus its raw bits, three planes. The DC lives
/// in the nested DC image and is not counted. Full-width stripes only.
#[cfg(all(feature = "lab", feature = "std"))]
pub(super) fn block_bits(stripes: &[StripeCoefs], tables: &Tables) -> Vec<f32> {
    let bw = stripes.first().map_or(0, |s| s.bw);
    let bh = stripes.iter().map(|s| s.by0 + s.nby).max().unwrap_or(0);
    let mut out = alloc::vec![0.0f32; bw * bh];
    let cost = |ctx: usize, tok: u32| -> f64 {
        let t = tables.ctx_map[ctx] as usize;
        let f = tables.freq[t][tok as usize].max(1);
        crate::mathx::log2(M as f64 / f as f64)
    };
    let grp = Group::ALL;
    for sc in stripes {
        debug_assert_eq!(sc.bw, bw);
        for l in 0..NL {
            let mut prev_luma = 0u32;
            for r in 0..sc.nby {
                for bx in (l..bw).step_by(NL) {
                    let b = r * bw + bx;
                    let mut bits = 0f64;
                    let mut luma = 0u32;
                    for c in 0..grp.nch {
                        let ch = grp.ch0 + c;
                        let q: &[i32; 64] = sc.q[(b * NCH + c) * 64..][..64].try_into().unwrap();
                        let ac = sc.nz[b * NCH + c] & !1;
                        let eob = if ac == 0 { 0 } else { 63 - ac.leading_zeros() };
                        bits += cost(eob_ctx(ch, if c == 0 { prev_luma } else { luma }), eob);
                        if c == 0 {
                            luma = eob;
                            prev_luma = eob;
                        }
                        let mut start = 1u32;
                        let mut nzb = ac;
                        while nzb != 0 {
                            let k = nzb.trailing_zeros();
                            nzb &= nzb - 1;
                            let v = q[ZIGZAG[k as usize] as usize];
                            let mut run = k - start;
                            while run > coef::MAX_RUN {
                                bits += cost(ac_ctx(ch, start, eob), coef::ZRL);
                                start += 4;
                                run -= 4;
                            }
                            let (t, _, n) = rl_token(run, v);
                            bits += cost(ac_ctx(ch, start, eob), t) + n as f64;
                            start = k + 1;
                        }
                    }
                    out[(sc.by0 + r) * bw + bx] = bits as f32;
                }
            }
        }
    }
    out
}

/// Drops the AC coefficients of `mask`ed blocks (full-width stripes, raster
/// block order), keeping their DC, and sets the stripes' block codes (1 =
/// exact, 0 = lossy).
#[cfg(feature = "encode")]
pub(super) fn mark(stripes: &mut [StripeCoefs], mask: &[bool]) {
    mark_from(stripes, mask, 0)
}

/// [`mark`] with `mask` starting at block row `by0`.
#[cfg(feature = "encode")]
pub(super) fn mark_from(stripes: &mut [StripeCoefs], mask: &[bool], by0: usize) {
    for sc in stripes.iter_mut() {
        let b0 = (sc.by0 - by0) * sc.bw;
        for (b, &m) in mask[b0..b0 + sc.nby * sc.bw].iter().enumerate() {
            if m {
                for c in 0..NCH {
                    let o = (b * NCH + c) * 64;
                    sc.q[o + 1..o + 64].fill(0);
                    sc.nz[b * NCH + c] &= 1;
                }
            }
        }
        sc.bypass = mask[b0..b0 + sc.nby * sc.bw]
            .iter()
            .map(|&m| m as u8)
            .collect();
    }
}

/// The nested block-list image of the `mask`ed blocks of 8-bit RGB(A)
/// pixels (`bpp` bytes each), in unit order (`sb` block rows per stripe,
/// column groups of `gcols` pixels, 0 = none): returns the exact head (with
/// every unit's count and every nested stripe's size) and one record per
/// Encoded exact-block payload ready for either direct V4 or legacy V3 assembly.
#[cfg(feature = "encode")]
#[derive(Clone)]
pub(crate) struct Encoded {
    pub(crate) row_blocks: usize,
    pub(crate) stripe_rows: usize,
    pub(crate) counts: Vec<usize>,
    pub(crate) nested_head: Vec<u8>,
    pub(crate) nested_stripes: Vec<Vec<u8>>,
}

#[cfg(feature = "encode")]
impl Encoded {
    pub(crate) fn per_stripe(&self) -> usize {
        self.stripe_rows / 8 * self.row_blocks
    }

    pub(crate) fn carried_by(&self, start: usize, count: usize) -> Range<usize> {
        let per = self.per_stripe();
        start.div_ceil(per)..(start + count).div_ceil(per)
    }
}

/// unit (see the module docs). Partial edge blocks repeat
/// the image edge; the last packed row is zero padded.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "encode")]
pub(super) fn encode(
    px: &[u8],
    stride: usize,
    bpp: usize,
    geom: &Geom,
    gcols: usize,
    mask: &[bool],
    stripe_rows: usize,
    effort: f32,
    threads: usize,
) -> Result<Encoded, Error> {
    let (w, h, bw, bh, sb) = (geom.w, geom.h, geom.bw, geom.bh, geom.sb);
    let gb = if gcols == 0 { bw } else { gcols / 8 };
    let ng = bw.div_ceil(gb);
    let nst = bh.div_ceil(sb);
    // List order: unit by unit, raster order inside a unit.
    let mut list = Vec::new();
    let mut counts = Vec::with_capacity(nst * ng);
    for s in 0..nst {
        for gi in 0..ng {
            let before = list.len();
            for by in s * sb..((s + 1) * sb).min(bh) {
                for bx in gi * gb..((gi + 1) * gb).min(bw) {
                    if mask[by * bw + bx] {
                        list.push((bx, by));
                    }
                }
            }
            counts.push(list.len() - before);
        }
    }
    let b = bw.min(ROW_BLOCKS);
    if list.is_empty() {
        return Ok(Encoded {
            row_blocks: b,
            stripe_rows,
            counts,
            nested_head: Vec::new(),
            nested_stripes: Vec::new(),
        });
    }
    let (pw, ph) = (8 * b, 8 * list.len().div_ceil(b));
    let mut img = alloc::vec![0u8; pw * ph * 3];
    for (i, &(bx, by)) in list.iter().enumerate() {
        let (ox, oy) = ((i % b) * 8, (i / b) * 8);
        for dy in 0..8 {
            let y = (by * 8 + dy).min(h - 1);
            for dx in 0..8 {
                let x = (bx * 8 + dx).min(w - 1);
                let o = ((oy + dy) * pw + ox + dx) * 3;
                img[o..o + 3].copy_from_slice(&px[y * stride + x * bpp..][..3]);
            }
        }
    }
    let info = crate::ImageInfo::new(
        pw as u32,
        ph as u32,
        crate::Channels::Rgb,
        crate::SampleType::U8,
    );
    let cfg = crate::EncodeConfig {
        effort,
        stripe_rows: Some(stripe_rows as u32),
        threads,
        column_groups: Some(0),
        ..Default::default()
    };
    // Explicit tables: the seed byte has no selector bit for this image.
    let (head, parts, _) = crate::seeds::with_role(crate::seeds::Role::Exact, || {
        crate::v1::encode_parts_seeded(&img, pw * 3, &info, &cfg, None)
    })?;
    Ok(Encoded {
        row_blocks: b,
        stripe_rows,
        counts,
        nested_head: head,
        nested_stripes: parts,
    })
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    /// The per-pixel reference of [`proxy_bits`].
    fn proxy_reference(px: &[u8], stride: usize, bpp: usize, w: usize, h: usize) -> Vec<f64> {
        let bw = w.div_ceil(8);
        let chan = |x: usize, y: usize, c: usize| -> i32 {
            let p = &px[y * stride + x * bpp..][..3];
            let g = p[1] as i32;
            [g, p[0] as i32 - g, p[2] as i32 - g][c]
        };
        let mut res = Vec::new();
        let mut hist = alloc::vec![[1u64; 1024]; 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let (inl, inu) = (x % 8 != 0, y % 8 != 0);
                    let a = if inl { chan(x - 1, y, c) } else { 0 };
                    let b = if inu { chan(x, y - 1, c) } else { 0 };
                    let d = if inl && inu { chan(x - 1, y - 1, c) } else { 0 };
                    let pred = match (inl, inu) {
                        (true, true) if d >= a.max(b) => a.min(b),
                        (true, true) if d <= a.min(b) => a.max(b),
                        (true, true) => a + b - d,
                        (true, false) => a,
                        (false, true) => b,
                        _ if c == 0 => 128,
                        _ => 0,
                    };
                    let e = (chan(x, y, c) - pred + 512) as usize;
                    hist[c][e] += 1;
                    res.push(((y / 8) * bw + x / 8, c, e));
                }
            }
        }
        let tot: Vec<f64> = hist.iter().map(|h| h.iter().sum::<u64>() as f64).collect();
        let mut out = alloc::vec![0.0; bw * h.div_ceil(8)];
        for (b, c, e) in res {
            out[b] += crate::mathx::log2(tot[c] / hist[c][e] as f64);
        }
        out
    }

    #[test]
    fn proxy_matches_the_per_pixel_reference() {
        let mut s = 0x1234_5678u32;
        for (w, h, bpp) in [
            (1usize, 1usize, 3usize),
            (13, 9, 3),
            (40, 21, 4),
            (64, 64, 3),
        ] {
            let stride = w * bpp + 5;
            let px: Vec<u8> = (0..stride * h)
                .map(|i| {
                    s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    // Flat runs and noise.
                    if (i / 17) % 3 == 0 {
                        200
                    } else {
                        (s >> 24) as u8
                    }
                })
                .collect();
            let fast = proxy_bits(&px, stride, bpp, w, h);
            let reference = proxy_reference(&px, stride, bpp, w, h);
            assert_eq!(fast.len(), reference.len());
            for (a, b) in fast.iter().zip(&reference) {
                assert!(
                    (*a as f64 - b).abs() <= 1e-3 * b.max(1.0),
                    "{w}x{h}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn early_exit_mask_equals_the_full_sums() {
        let mut s = 0x9E37_79B9u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for (w, h, bpp) in [(13usize, 9usize, 3usize), (64, 40, 4), (100, 64, 3)] {
            let stride = w * bpp + 3;
            let px: Vec<u8> = (0..stride * h)
                .map(|i| if (i / 24) % 4 == 0 { 30 } else { rnd() as u8 })
                .collect();
            let full = proxy_bits(&px, stride, bpp, w, h);
            let bits: Vec<f32> = full
                .iter()
                .map(|&p| p * (rnd() % 300) as f32 / 200.0)
                .collect();
            for ratio in [0.5f32, 1.0, 1.5, 3.0] {
                let p = Policy {
                    ratio,
                    stripe_rows: 16,
                };
                let want: Vec<bool> = full
                    .iter()
                    .zip(&bits)
                    .map(|(&x, &a)| x <= ratio * a)
                    .collect();
                for threads in [1, 3, 8] {
                    assert_eq!(
                        select_mask(&px, stride, bpp, w, h, &bits, &p, threads),
                        want,
                        "{w}x{h} k{ratio} {threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    fn exact_codes_other_than_zero_and_one_are_corrupt() {
        // One block of an RGBA U16 DC image: DCs + control code.
        for (code, ok) in [(0u16, Some(0u8)), (1, Some(1)), (2, None), (64, None)] {
            let px: Vec<u8> = [32768u16, 32768, 32768, code]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect();
            let (mut dc, mut skip) = (Vec::new(), Vec::new());
            let r = super::super::dc_values(crate::SampleType::U16, true, &px, &mut dc, &mut skip);
            match ok {
                Some(s) => {
                    r.unwrap();
                    assert_eq!(skip, [s]);
                }
                None => assert!(matches!(r, Err(Error::Corrupt(_)))),
            }
        }
    }
}
