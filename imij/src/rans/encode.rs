//! Tag 0 adaptive rANS lane scanning, histogramming, and encoding built on
//! the shared [`super::core`] reciprocal encoder primitives.

use alloc::vec::Vec;

use super::core::{
    EncSymbol, NL, RANS_L, enc_advance_bits, enc_advance_sym, enc_renorm_bits, enc_renorm_sym,
};
use super::{LOG_M, Model, RUN_CAP, class_of, ctx_sum, ctx_term};
use crate::tokens::TokenCfg;

/// `Sym::ctx` of a bits-only entry: `tok` is its pull phase, `nb` (1..=16)
/// bits of `extra` are pulled after the step's symbol.
pub(crate) const RAW_CTX: u16 = u16::MAX;

/// One coded symbol of a lane.
#[derive(Clone, Copy)]
pub(crate) struct Sym {
    pub step: u32,
    pub ctx: u16,
    pub tok: u8,
    pub nb: u8,
    pub extra: u32,
}

/// One forward scan of lane `l` of a step-major or row-strided residual plane:
/// context classes plus run/value tokens, emitted through `emit` as
/// `(step, ctx, tok, nb, extra)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn lane_scan<const STEP_MAJOR: bool, const CONTEXT: bool>(
    u: &[u32],
    row_stride: usize,
    cross: Option<&[u32]>,
    lw: usize,
    rows: usize,
    width: usize,
    l: usize,
    tc: &TokenCfg,
    run_min: u32,
    ctx_shift: u32,
    emit: &mut impl FnMut(u32, u16, u8, u8, u32),
) {
    if width == 0 {
        return;
    }
    let n = rows * width;
    let row = if STEP_MAJOR { lw * NL } else { row_stride };
    let element = if STEP_MAJOR { NL } else { 1 };
    let start = if STEP_MAJOR { l } else { l * lw };
    let wrap = row - width * element;
    let mut j = 0usize;
    let (mut r, mut x) = (0usize, 0usize);
    let mut at = start;
    let mut step = 0u32;
    let mut zleft = 0u32;
    let want_runs = run_min > 0 && run_min <= RUN_CAP;
    while j < n {
        let val = u[at];
        let mut len = zleft;
        if val == 0 && len == 0 && want_runs {
            let cap = (n - j).min(RUN_CAP as usize) as u32;
            let (mut x2, mut a2) = (x, at);
            loop {
                len += 1;
                if len == cap {
                    break;
                }
                x2 += 1;
                a2 += element;
                if x2 == width {
                    x2 = 0;
                    a2 += wrap;
                }
                if u[a2] != 0 {
                    break;
                }
            }
        }
        let cls = if CONTEXT {
            let uw = if x > 0 {
                ctx_term(u[at - element], ctx_shift)
            } else {
                0
            };
            let un = if r > 0 {
                ctx_term(u[at - row], ctx_shift)
            } else {
                0
            };
            let mut sum = ctx_sum(uw, un, x, r);
            if let Some(cr) = cross {
                sum += ctx_term(cr[at], ctx_shift);
            }
            class_of(sum) as u8
        } else {
            0
        };
        if run_min > 0 && len >= run_min {
            let (t, e, nb) = tc.run(len);
            emit(step, cls as u16, t as u8, nb as u8, e);
            j += len as usize;
            x += len as usize;
            at += len as usize * element;
            step += len;
            zleft = 0;
            if x >= width {
                let q = x / width;
                r += q;
                x -= q * width;
                step += q as u32 * (lw - width) as u32;
                at = r * row + x * element + start;
            }
            continue;
        }
        let (t, e, nb) = tc.value(val);
        emit(step, cls as u16, t as u8, nb as u8, e);
        j += 1;
        x += 1;
        at += element;
        step += 1;
        zleft = len.saturating_sub(1);
        if x == width {
            x = 0;
            r += 1;
            step += (lw - width) as u32;
            at += wrap;
        }
    }
}

/// Builds the symbol list of lane `l` from a step-major residual plane.
#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "lab"))]
pub(crate) fn lane_symbols(
    u: &[u32],
    cross: Option<&[u32]>,
    lw: usize,
    rows: usize,
    width: usize,
    l: usize,
    tc: &TokenCfg,
    run_min: u32,
    ctx_shift: u32,
    out: &mut Vec<Sym>,
) {
    lane_scan::<true, true>(
        u,
        0,
        cross,
        lw,
        rows,
        width,
        l,
        tc,
        run_min,
        ctx_shift,
        &mut |step, ctx, tok, nb, extra| {
            out.push(Sym {
                step,
                ctx,
                tok,
                nb,
                extra,
            });
        },
    );
}

/// Row-strided residual scan with full neighbor/cross context classes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lane_symbols_rows(
    u: &[u32],
    row_stride: usize,
    cross: Option<&[u32]>,
    lw: usize,
    rows: usize,
    width: usize,
    l: usize,
    tc: &TokenCfg,
    run_min: u32,
    ctx_shift: u32,
    out: &mut Vec<Sym>,
) {
    lane_scan::<false, true>(
        u,
        row_stride,
        cross,
        lw,
        rows,
        width,
        l,
        tc,
        run_min,
        ctx_shift,
        &mut |step, ctx, tok, nb, extra| {
            out.push(Sym {
                step,
                ctx,
                tok,
                nb,
                extra,
            });
        },
    );
}

/// Row-strided residual scan for a model whose classes all select one table.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn lane_symbols_rows_flat(
    u: &[u32],
    row_stride: usize,
    lw: usize,
    rows: usize,
    width: usize,
    l: usize,
    tc: &TokenCfg,
    run_min: u32,
    out: &mut Vec<Sym>,
) {
    lane_scan::<false, false>(
        u,
        row_stride,
        None,
        lw,
        rows,
        width,
        l,
        tc,
        run_min,
        0,
        &mut |step, ctx, tok, nb, extra| {
            out.push(Sym {
                step,
                ctx,
                tok,
                nb,
                extra,
            })
        },
    );
}

/// Same walk as [`lane_symbols`] but only counts `(ctx, tok)` occurrences.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn lane_hist(
    u: &[u32],
    cross: Option<&[u32]>,
    lw: usize,
    rows: usize,
    width: usize,
    l: usize,
    tc: &TokenCfg,
    run_min: u32,
    ctx_shift: u32,
    hist: &mut [Vec<u64>],
) {
    lane_scan::<true, true>(
        u,
        0,
        cross,
        lw,
        rows,
        width,
        l,
        tc,
        run_min,
        ctx_shift,
        &mut |_step, ctx, tok, _nb, _extra| {
            hist[ctx as usize][tok as usize] += 1;
        },
    );
}

/// Row-strided equivalent of [`lane_hist`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn lane_hist_rows(
    u: &[u32],
    row_stride: usize,
    cross: Option<&[u32]>,
    lw: usize,
    rows: usize,
    width: usize,
    l: usize,
    tc: &TokenCfg,
    run_min: u32,
    ctx_shift: u32,
    hist: &mut [Vec<u64>],
) {
    lane_scan::<false, true>(
        u,
        row_stride,
        cross,
        lw,
        rows,
        width,
        l,
        tc,
        run_min,
        ctx_shift,
        &mut |_step, ctx, tok, _nb, _extra| {
            hist[ctx as usize][tok as usize] += 1;
        },
    );
}

/// Encoder-only reciprocal tables shared by every stripe using the same model.
pub(crate) struct EncodeTables<'a> {
    ctx_map: Option<&'a [u8]>,
    alphabet: usize,
    symbols: Vec<EncSymbol>,
}

impl<'a> EncodeTables<'a> {
    pub(crate) fn new(freq: &[Vec<u32>], ctx_map: &'a [u8]) -> Self {
        Self::with_map(freq, Some(ctx_map))
    }

    /// Tables indexed by the symbols' contexts themselves (bilevel stripes).
    pub(crate) fn direct(freq: &[Vec<u32>]) -> Self {
        Self::with_map(freq, None)
    }

    /// `model`'s tables indexed by class, owning no references.
    pub(crate) fn per_class(model: &Model) -> EncodeTables<'static> {
        let freq: Vec<Vec<u32>> = model
            .ctx_map
            .iter()
            .map(|&ctx| model.freq[ctx as usize].clone())
            .collect();
        EncodeTables::direct(&freq)
    }

    /// Lab selector: exact states and byte count without collecting/sorting words.
    pub(crate) fn encoded_size(
        &self,
        lanes: &[Vec<Sym>; NL],
        active: usize,
    ) -> Option<([u32; NL], usize)> {
        let mut states = [RANS_L; NL];
        let mut words = 0usize;
        for (l, lane) in lanes.iter().enumerate() {
            let mut x = RANS_L;
            for y in lane.iter().rev() {
                if y.ctx == RAW_CTX {
                    let n = y.nb as u32;
                    if enc_renorm_bits(&mut x, n).is_some() {
                        words += 1;
                    }
                    enc_advance_bits(&mut x, y.extra, n);
                    continue;
                }
                let nb = y.nb as u32;
                let n2 = nb.saturating_sub(16);
                if n2 > 0 {
                    if enc_renorm_bits(&mut x, n2).is_some() {
                        words += 1;
                    }
                    enc_advance_bits(&mut x, y.extra >> 16, n2);
                }
                let n1 = nb.min(16);
                if n1 > 0 {
                    if enc_renorm_bits(&mut x, n1).is_some() {
                        words += 1;
                    }
                    enc_advance_bits(&mut x, y.extra & crate::mask_of(n1), n1);
                }
                let ctx = self
                    .ctx_map
                    .map_or(y.ctx as usize, |m| m[y.ctx as usize] as usize);
                let symbol = self.symbols[ctx * self.alphabet + y.tok as usize];
                if symbol.freq == 0 {
                    return None;
                }
                if enc_renorm_sym::<LOG_M>(&mut x, symbol).is_some() {
                    words += 1;
                }
                enc_advance_sym::<LOG_M>(&mut x, symbol);
            }
            states[l] = x;
        }
        Some((states, 4 * active + 2 * words))
    }

    fn with_map(freq: &[Vec<u32>], ctx_map: Option<&'a [u8]>) -> Self {
        let alphabet = freq.first().map_or(0, |t| t.len());
        let mut symbols = Vec::with_capacity(freq.len() * alphabet);
        for table in freq {
            assert!(table.len() == alphabet);
            let mut cum = 0;
            symbols.extend(table.iter().map(|&freq| {
                let symbol = EncSymbol::new(freq, cum);
                cum += freq;
                symbol
            }));
        }
        Self {
            ctx_map,
            alphabet,
            symbols,
        }
    }
}

/// Reusable per-lane renormalization buffer across [`encode_lanes_tables_scratch`] calls.
#[derive(Default)]
pub(crate) struct RansScratch {
    lane_words: [Vec<(u32, u8, u16)>; NL],
}

/// Encodes the 16 lanes of one stripe slot: active initial states followed
/// by renormalization words in decoder consumption order `(step, phase, lane)`.
pub(crate) fn encode_lanes_tables(
    tables: &EncodeTables<'_>,
    lanes: &[Vec<Sym>; NL],
    active: usize,
    out: &mut Vec<u8>,
) {
    let mut scratch = RansScratch::default();
    encode_lanes_tables_scratch(tables, lanes, active, out, &mut scratch);
}

/// [`encode_lanes_tables`] reusing caller-owned renormalization buffers across calls.
pub(crate) fn encode_lanes_tables_scratch(
    tables: &EncodeTables<'_>,
    lanes: &[Vec<Sym>; NL],
    active: usize,
    out: &mut Vec<u8>,
    scratch: &mut RansScratch,
) {
    let mut states = [0u32; NL];
    let lane_words = &mut scratch.lane_words;
    for lw in lane_words.iter_mut() {
        lw.clear();
    }
    let key =
        |st: u32, ph: u8, l: usize| -> u64 { ((((st as u64) << 4) | ph as u64) << 4) | l as u64 };
    let mut ordered = true;
    for l in 0..NL {
        let lw = &mut lane_words[l];
        let mut x = RANS_L;
        let mut last = (u32::MAX, u8::MAX);
        for y in lanes[l].iter().rev() {
            if y.ctx == RAW_CTX {
                let n = y.nb as u32;
                if let Some(w) = enc_renorm_bits(&mut x, n) {
                    ordered &= y.tok < 16 && (y.step, y.tok) < last;
                    last = (y.step, y.tok);
                    lw.push((y.step, y.tok, w));
                }
                enc_advance_bits(&mut x, y.extra, n);
                continue;
            }
            let nb = y.nb as u32;
            let n2 = nb.saturating_sub(16);
            if n2 > 0 {
                if let Some(w) = enc_renorm_bits(&mut x, n2) {
                    ordered &= (y.step, 2) < last;
                    last = (y.step, 2);
                    lw.push((y.step, 2, w));
                }
                enc_advance_bits(&mut x, y.extra >> 16, n2);
            }
            let n1 = nb.min(16);
            if n1 > 0 {
                if let Some(w) = enc_renorm_bits(&mut x, n1) {
                    ordered &= (y.step, 1) < last;
                    last = (y.step, 1);
                    lw.push((y.step, 1, w));
                }
                enc_advance_bits(&mut x, y.extra & crate::mask_of(n1), n1);
            }
            let ctx = tables
                .ctx_map
                .map_or(y.ctx as usize, |m| m[y.ctx as usize] as usize);
            let symbol = tables.symbols[ctx * tables.alphabet + y.tok as usize];
            if let Some(w) = enc_renorm_sym::<LOG_M>(&mut x, symbol) {
                ordered &= (y.step, 0) < last;
                last = (y.step, 0);
                lw.push((y.step, 0, w));
            }
            enc_advance_sym::<LOG_M>(&mut x, symbol);
        }
        states[l] = x;
    }
    let total: usize = lane_words.iter().map(|v| v.len()).sum();
    out.reserve(4 * active + 2 * total);
    for (l, &x) in states.iter().enumerate() {
        if l < active {
            out.extend_from_slice(&x.to_le_bytes());
        } else {
            debug_assert_eq!(x, RANS_L);
        }
    }
    if ordered {
        let mut pos: [usize; NL] = core::array::from_fn(|l| lane_words[l].len());
        let mut leaf = [u64::MAX; NL];
        for l in 0..NL {
            if pos[l] > 0 {
                let &(st, ph, _) = &lane_words[l][pos[l] - 1];
                leaf[l] = key(st, ph, l);
            }
        }
        let mut tree = [0usize; 32];
        for (l, slot) in tree[16..32].iter_mut().enumerate() {
            *slot = l;
        }
        for i in (1..16).rev() {
            tree[i] = if leaf[tree[2 * i]] <= leaf[tree[2 * i + 1]] {
                tree[2 * i]
            } else {
                tree[2 * i + 1]
            };
        }
        for _ in 0..total {
            let l = tree[1];
            pos[l] -= 1;
            let (_, _, w) = lane_words[l][pos[l]];
            out.extend_from_slice(&w.to_le_bytes());
            leaf[l] = if pos[l] > 0 {
                let &(st, ph, _) = &lane_words[l][pos[l] - 1];
                key(st, ph, l)
            } else {
                u64::MAX
            };
            let mut i = (16 + l) / 2;
            while i > 0 {
                tree[i] = if leaf[tree[2 * i]] <= leaf[tree[2 * i + 1]] {
                    tree[2 * i]
                } else {
                    tree[2 * i + 1]
                };
                i /= 2;
            }
        }
        return;
    }
    let mut all: Vec<(u64, u16)> = Vec::with_capacity(total);
    for (l, lw) in lane_words.iter().enumerate() {
        for &(st, ph, w) in lw {
            all.push((key(st, ph, l), w));
        }
    }
    all.sort_unstable_by_key(|e| e.0);
    for (_, w) in all {
        out.extend_from_slice(&w.to_le_bytes());
    }
}
