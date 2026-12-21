//! Shared 16-lane interleaved rANS core and Tag 0 adaptive model layer.
//!
//! All three lossless rANS coders (Tag 0 adaptive, Tag 1 rANS V2, Tag 4
//! North-context rANS) share:
//! - [`core`]: lane layout, [`Words`], [`LaneState`], unified 32-bit LUT entry
//!   packing, and exact reciprocal encoder primitives
//! - [`core_scalar`], [`core_avx2`], [`core_avx512`], [`core_neon`], [`core_wasm`]:
//!   per-ISA interleaved refill, gather, state advance, and hybrid-uint decode.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::Error;
use crate::bits::{BitReader, get_gamma};
#[cfg(feature = "encode")]
use crate::bits::{BitWriter, put_gamma};
use crate::tokens::{TokenCfg, hybrid_base};

pub(crate) mod core;
pub(crate) mod core_scalar;

#[cfg(target_arch = "x86_64")]
pub(crate) mod core_avx2;
#[cfg(target_arch = "x86_64")]
pub(crate) mod core_avx512;
#[cfg(target_arch = "aarch64")]
pub(crate) mod core_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod core_wasm;

#[cfg(target_arch = "aarch64")]
pub(crate) mod adaptive_neon;
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(test, feature = "encode")
))]
pub(crate) mod adaptive_portable;
#[cfg(target_arch = "x86_64")]
mod adaptive_x86;
#[cfg(feature = "encode")]
mod encode;

#[cfg(target_arch = "x86_64")]
pub(crate) use adaptive_x86::{avx2, avx512};
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use core::HybridUintSpec;
#[cfg(feature = "encode")]
pub(crate) use core::{
    EncSymbol, enc_advance_bits, enc_advance_sym, enc_advance_sym_dyn, enc_renorm_bits,
    enc_renorm_sym, enc_renorm_sym_dyn,
};
pub(crate) use core::{
    LaneState, MISSING_ENTRY, NL, RANS_L, Words, fill_context_lut, lane_widths, pack_entry,
    renorm_one,
};
pub(crate) use core_scalar::decode_row_scalar;
#[cfg(all(any(test, feature = "lab"), feature = "encode"))]
pub(crate) use encode::lane_symbols;
#[cfg(feature = "encode")]
pub(crate) use encode::{
    EncodeTables, RAW_CTX, RansScratch, Sym, encode_lanes_tables, encode_lanes_tables_scratch,
    lane_hist_rows, lane_symbols_rows,
};
#[cfg(all(test, feature = "encode"))]
pub(crate) use encode::{lane_hist, lane_symbols_rows_flat};

pub(crate) const NCTX: usize = 4;
pub(crate) const LOG_M: u32 = 10;
pub(crate) const M: u32 = 1 << LOG_M;
pub(crate) const CLASSES: usize = 16;
/// Longest run coded by one token (keeps extra bits <= 14). Normative
/// (SPEC 3.2): a model that gives weight to a run token whose shortest run
/// is longer is `Corrupt`, so every decoder tier sees runs of at most this
/// length (the narrow SIMD tables hold 4-bit extra-bit widths).
pub(crate) const RUN_CAP: u32 = 1 << 15;
pub(crate) const TABLE: usize = NCTX << LOG_M;

#[inline(always)]
pub(crate) fn class_of(sum: u32) -> usize {
    ((32 - sum.leading_zeros()) as usize).min(CLASSES - 1)
}

/// Context term: a neighbor's residual after the model's shift, clamped to 2^16.
#[inline(always)]
pub(crate) fn ctx_term(u: u32, shift: u32) -> u32 {
    (u >> shift).min(1 << 16)
}

/// Context sum of (clamped) terms for lane column `x`, stripe row `row`.
#[inline(always)]
pub(crate) fn ctx_sum(uw: u32, un: u32, x: usize, row: usize) -> u32 {
    match (x > 0, row > 0) {
        (true, true) => uw + un,
        (true, false) => 2 * uw,
        (false, true) => 2 * un,
        (false, false) => 0,
    }
}

/// The first symbol of scheme `tc` past the run cap.
pub(crate) fn run_cap_end(tc: &TokenCfg) -> usize {
    tc.run(RUN_CAP).0 as usize + 1
}

fn check_run_cap(tc: &TokenCfg, wt: &[u32]) -> Result<(), Error> {
    if wt[run_cap_end(tc).min(wt.len())..].iter().any(|&w| w != 0) {
        return Err(Error::Corrupt("run token past the run cap"));
    }
    Ok(())
}

/// Zero out encoder-side weights past the run cap so the written model
/// passes the decoder's `check_run_cap`.
#[cfg(feature = "encode")]
pub(crate) fn enforce_run_cap(tc: &TokenCfg, wt: &mut [u32]) {
    let end = run_cap_end(tc).min(wt.len());
    for w in &mut wt[end..] {
        *w = 0;
    }
}

/// Per-slot Tag 0 adaptive entropy model.
#[derive(Clone)]
pub(crate) struct Model {
    pub tc: TokenCfg,
    pub ctx_map: [u8; CLASSES],
    /// Normalized frequencies `[ctx][sym]`, each context sums to `M`.
    pub freq: Vec<Vec<u32>>,
    #[cfg_attr(not(feature = "encode"), allow(dead_code))]
    pub weights: Vec<Vec<u32>>,
    #[cfg_attr(not(feature = "encode"), allow(dead_code))]
    pub prec: Vec<u32>,
    pub cross: bool,
    pub ctx_shift: u32,
    #[cfg_attr(not(feature = "encode"), allow(dead_code))]
    pub seeds: [Option<u8>; NCTX],
}

pub(crate) struct DecModel {
    /// Entry: `(freq-1) | bias << 10 | sym << 20 | min(nb, 15) << 28`.
    pub dec: Box<[u32; TABLE]>,
    /// Per symbol `(base, extra bits, is_run)` for the scalar path.
    pub tok: Vec<(u32, u32, bool)>,
    pub ctx_shift: u32,
    pub ctx_map: [u8; CLASSES],
    #[cfg_attr(
        all(not(target_arch = "x86_64"), not(target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub k: u32,
    #[cfg_attr(
        all(not(target_arch = "x86_64"), not(target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub kr: u32,
    #[cfg_attr(
        all(not(target_arch = "x86_64"), not(target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub m: u32,
    #[cfg_attr(
        all(not(target_arch = "x86_64"), not(target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub vt: u32,
    pub cross: bool,
}

impl DecModel {
    /// Fallibly build a 4-context `LOG_M = 10` (`NeighbourSum`) decode model
    /// from already-validated normalized frequency tables (`sum == M` per ctx).
    pub(crate) fn from_freqs(
        tc: TokenCfg,
        ctx_map: [u8; CLASSES],
        freqs: &[[u32; 256]; NCTX],
        ctx_shift: u32,
        cross: bool,
    ) -> Result<Self, Error> {
        let asz = tc.alphabet() as usize;
        if asz == 0 || asz > 256 {
            return Err(Error::Corrupt("bad token alphabet"));
        }
        if ctx_map.iter().any(|&c| c as usize >= NCTX) {
            return Err(Error::Corrupt("bad context map"));
        }
        let raw = bytemuck::allocation::try_zeroed_slice_box::<u32>(TABLE)
            .map_err(|_| Error::TooLarge)?;
        let mut dec: Box<[u32; TABLE]> = raw
            .try_into()
            .ok()
            .ok_or(Error::Corrupt("bad decode table"))?;
        let vt = tc.value_tokens();
        let mut tok = Vec::new();
        tok.try_reserve_exact(asz).map_err(|_| Error::TooLarge)?;
        for t in 0..asz as u32 {
            tok.push(token_base(t, &tc, vt));
        }
        for (c, f_row) in freqs.iter().enumerate() {
            let slice = &f_row[..asz];
            let sum = slice
                .iter()
                .try_fold(0u32, |acc, &f| acc.checked_add(f))
                .ok_or(Error::Corrupt("bad frequency table"))?;
            if sum != M {
                return Err(Error::Corrupt("unnormalized frequency table"));
            }
            let dst = &mut dec[c << LOG_M..(c + 1) << LOG_M];
            fill_context_lut(dst, slice, |sym| tok[sym].1);
        }
        Ok(Self {
            dec,
            tok,
            ctx_shift,
            ctx_map,
            k: tc.k,
            kr: tc.rk,
            m: tc.m,
            vt,
            cross,
        })
    }
}

impl Model {
    pub(crate) fn alphabet(&self) -> usize {
        self.tc.alphabet() as usize
    }

    pub(crate) fn dec_model(&self) -> DecModel {
        let mut dec: Box<[u32; TABLE]> = vec![0u32; TABLE]
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap();
        let vt = self.tc.value_tokens();
        let tok: Vec<(u32, u32, bool)> = (0..self.alphabet() as u32)
            .map(|t| token_base(t, &self.tc, vt))
            .collect();
        for c in 0..NCTX {
            let dst = &mut dec[c << LOG_M..(c + 1) << LOG_M];
            fill_context_lut(dst, &self.freq[c], |sym| tok[sym].1);
        }
        DecModel {
            dec,
            tok,
            ctx_shift: self.ctx_shift,
            ctx_map: self.ctx_map,
            k: self.tc.k,
            kr: self.tc.rk,
            m: self.tc.m,
            vt,
            cross: self.cross,
        }
    }

    #[cfg(feature = "encode")]
    pub(crate) fn seed_key(&self) -> [u8; 3] {
        [self.tc.k as u8, self.tc.m as u8, self.tc.depth as u8]
    }

    #[cfg(feature = "encode")]
    pub(crate) fn write(&self, w: &mut BitWriter, bank: Option<&'static crate::seeds::Bank>) {
        w.put(self.tc.k, 5);
        w.put(self.tc.m, 3);
        w.put(self.cross as u32, 1);
        if self.tc.depth > 16 {
            w.put(self.ctx_shift, 5);
        }
        for &c in &self.ctx_map {
            w.put(c as u32, 2);
        }
        let used_ctx = self.ctx_map.iter().copied().max().unwrap_or(0) as usize + 1;
        let seeds = bank.and_then(|b| b.kind(crate::seeds::Kind::Lossless, self.seed_key()));
        for c in 0..used_ctx {
            if bank.is_some() {
                crate::seeds::write_selector(w, seeds, self.seeds[c]);
                if self.seeds[c].is_some() {
                    continue;
                }
            }
            write_weights(w, &self.weights[c], self.prec[c]);
        }
    }

    pub(crate) fn read(
        r: &mut BitReader<'_>,
        depth: u32,
        bank: Option<&'static crate::seeds::Bank>,
    ) -> Result<Self, Error> {
        let k = r.read_refill(5);
        let m = r.read_refill(3);
        let cross = r.read_refill(1) != 0;
        if m > 4 || k > 16 {
            return Err(Error::Corrupt("bad token params"));
        }
        let tc = TokenCfg::v1(k, m, depth);
        if tc.k != k || tc.alphabet() > 256 {
            return Err(Error::Corrupt("bad token params"));
        }
        let ctx_shift = if depth > 16 { r.read_refill(5) } else { 0 };
        let mut ctx_map = [0u8; CLASSES];
        for c in ctx_map.iter_mut() {
            *c = r.read_refill(2) as u8;
        }
        let used_ctx = ctx_map.iter().copied().max().unwrap_or(0) as usize + 1;
        let a = tc.alphabet() as usize;
        let mut freq = vec![vec![0u32; a]; NCTX];
        let mut weights = vec![vec![0u32; a]; NCTX];
        let mut prec = vec![0u32; NCTX];
        let mut seeds = [None; NCTX];
        let key = [tc.k as u8, tc.m as u8, tc.depth as u8];
        let kind_seeds = bank.and_then(|b| b.kind(crate::seeds::Kind::Lossless, key));
        for c in 0..used_ctx {
            if bank.is_some()
                && let Some(i) = crate::seeds::read_selector(r, kind_seeds)?
            {
                let (wt, p) = kind_seeds.unwrap().weights(i, a)?;
                check_run_cap(&tc, &wt)?;
                freq[c] = weights_to_freq(&wt).ok_or(Error::Corrupt("empty table"))?;
                weights[c] = wt;
                prec[c] = p;
                seeds[c] = Some(i as u8);
                continue;
            }
            let (wt, p) = read_weights(r, a)?;
            check_run_cap(&tc, &wt)?;
            freq[c] = weights_to_freq(&wt).ok_or(Error::Corrupt("empty table"))?;
            weights[c] = wt;
            prec[c] = p;
        }
        for c in used_ctx..NCTX {
            freq[c][0] = M;
            weights[c][0] = 1;
        }
        Ok(Self {
            tc,
            ctx_map,
            freq,
            weights,
            prec,
            cross,
            ctx_shift,
            seeds,
        })
    }
}

/// Quantizes a count to `prec` significant bits (0 stays 0).
#[cfg(feature = "encode")]
pub(crate) fn quantize_weight(c: u64, prec: u32) -> u32 {
    if c == 0 {
        return 0;
    }
    let c = c.min(u32::MAX as u64) as u32;
    let e = 32 - c.leading_zeros();
    if e <= prec {
        return c;
    }
    let sh = e - prec;
    let r = ((c >> (sh - 1)) + 1) >> 1;
    if r >> prec != 0 {
        (r >> 1) << (sh + 1)
    } else {
        r << sh
    }
}

/// Deterministic integer normalization of weights to sum `M`.
pub(crate) fn weights_to_freq(wt: &[u32]) -> Option<Vec<u32>> {
    let mut f = vec![0u32; wt.len()];
    weights_to_freq_into(wt, &mut f, &mut Vec::new()).then_some(f)
}

/// [`weights_to_freq`] into `f`, using `order` as scratch.
pub(crate) fn weights_to_freq_into(wt: &[u32], f: &mut [u32], order: &mut Vec<usize>) -> bool {
    order.clear();
    order.extend((0..wt.len()).filter(|&i| wt[i] > 0));
    if order.is_empty() || order.len() > M as usize {
        return false;
    }
    let total: u64 = wt.iter().map(|&v| v as u64).sum();
    for (fi, &v) in f.iter_mut().zip(wt) {
        *fi = if v == 0 {
            0
        } else {
            ((v as u64 * M as u64 / total) as u32).max(1)
        };
    }
    let mut sum: i64 = f.iter().map(|&v| v as i64).sum();
    if sum == M as i64 {
        return true;
    }
    crate::util_sort::sort_usize_by(order, &mut |a, b| wt[b].cmp(&wt[a]).then(a.cmp(&b)));
    let mut i = 0;
    while sum < M as i64 {
        f[order[i % order.len()]] += 1;
        sum += 1;
        i += 1;
    }
    let mut i = 0;
    let mut guard = 0;
    while sum > M as i64 {
        let s = order[i % order.len()];
        if f[s] > 1 {
            f[s] -= 1;
            sum -= 1;
        }
        i += 1;
        guard += 1;
        if guard > 4 * M as usize * order.len() {
            return false;
        }
    }
    true
}

#[cfg(feature = "encode")]
pub(crate) fn write_weights(w: &mut BitWriter, wt: &[u32], prec: u32) {
    let last = wt.iter().rposition(|&v| v > 0).unwrap_or(0);
    w.put(last as u32, 8);
    w.put(prec - 1, 3);
    let mut prev_e = 0u32;
    for &v in &wt[..=last] {
        let e = if v == 0 { 0 } else { 32 - v.leading_zeros() };
        let d = e as i32 - prev_e as i32;
        let z = if d >= 0 {
            2 * d as u32
        } else {
            2 * (-d) as u32 - 1
        };
        put_gamma(w, z + 1);
        if e > 1 {
            let nb = (e - 1).min(prec - 1);
            w.put((v >> (e - 1 - nb)) & ((1 << nb) - 1), nb);
        }
        prev_e = e;
    }
}

pub(crate) fn read_weights(r: &mut BitReader<'_>, a: usize) -> Result<(Vec<u32>, u32), Error> {
    let mut wt = vec![0u32; a];
    let prec = read_weights_into(r, &mut wt)?;
    Ok((wt, prec))
}

pub(crate) fn read_weights_into(r: &mut BitReader<'_>, wt: &mut [u32]) -> Result<u32, Error> {
    let a = wt.len();
    wt.fill(0);
    let last = r.read_refill(8) as usize;
    let prec = r.read_refill(3) + 1;
    if last >= a {
        return Err(Error::Corrupt("table too long"));
    }
    let mut prev_e = 0i32;
    for v in wt[..=last].iter_mut() {
        let z = get_gamma(r)? - 1;
        let d = if z & 1 == 0 {
            (z / 2) as i32
        } else {
            -(z.div_ceil(2) as i32)
        };
        let e = prev_e + d;
        if !(0..=32).contains(&e) {
            return Err(Error::Corrupt("bad weight exponent"));
        }
        let e = e as u32;
        *v = if e == 0 {
            0
        } else if e == 1 {
            1
        } else {
            let nb = (e - 1).min(prec - 1);
            let mant = r.read_refill(nb);
            ((1u32 << nb) | mant) << (e - 1 - nb)
        };
        prev_e = e as i32;
    }
    Ok(prec)
}

#[cfg(feature = "encode")]
pub(crate) fn gamma_len(v: u32) -> u32 {
    2 * (31 - v.leading_zeros()) + 1
}

/// Bits [`write_weights`] would use.
#[cfg(feature = "encode")]
pub(crate) fn weights_cost(wt: &[u32], prec: u32) -> u64 {
    let last = wt.iter().rposition(|&v| v > 0).unwrap_or(0);
    let mut bits = 11u64;
    let mut prev_e = 0u32;
    for &v in &wt[..=last] {
        let e = if v == 0 { 0 } else { 32 - v.leading_zeros() };
        let d = e as i32 - prev_e as i32;
        let z = if d >= 0 {
            2 * d as u32
        } else {
            2 * (-d) as u32 - 1
        };
        bits += gamma_len(z + 1) as u64;
        if e > 1 {
            bits += (e - 1).min(prec - 1) as u64;
        }
        prev_e = e;
    }
    bits
}

/// Picks the weight precision minimizing table + data bits for `counts`.
#[cfg(feature = "encode")]
pub(crate) fn choose_table(counts: &[u64]) -> (Vec<u32>, Vec<u32>, u32) {
    let mut best: Option<(f64, Vec<u32>, Vec<u32>, u32)> = None;
    for prec in 1..=8u32 {
        let wt: Vec<u32> = counts.iter().map(|&c| quantize_weight(c, prec)).collect();
        let Some(f) = weights_to_freq(&wt) else {
            continue;
        };
        let data: f64 = counts
            .iter()
            .zip(&f)
            .filter(|(c, _)| **c > 0)
            .map(|(&c, &q)| c as f64 * (LOG_M as f64 - crate::mathx::log2(q as f64)))
            .sum();
        let total = data + weights_cost(&wt, prec) as f64;
        if best.as_ref().is_none_or(|b| total < b.0) {
            best = Some((total, wt, f, prec));
        }
    }
    let (_, wt, f, p) = best.unwrap();
    (wt, f, p)
}

/// Token -> `(base, extra bits, is_run)`.
#[inline(always)]
pub(crate) fn token_base(sym: u32, tc: &TokenCfg, vt: u32) -> (u32, u32, bool) {
    if sym < vt {
        let (b, nb) = hybrid_base(sym, tc.k, tc.m);
        (b, nb, false)
    } else {
        let (b, nb) = hybrid_base(sym - vt, tc.rk, tc.rm);
        (b, nb, true)
    }
}

#[cfg(all(test, feature = "encode"))]
mod scan_tests {
    use super::*;
    use crate::tokens::TokenCfg;

    fn plane(
        width: usize,
        lw: usize,
        rows: usize,
        lane: usize,
        marks: &[(usize, u32)],
    ) -> Vec<u32> {
        let mut u = vec![0u32; rows * lw * NL];
        for &(j, v) in marks {
            let (r, x) = (j / width, j % width);
            u[r * lw * NL + x * NL + lane] = v;
        }
        u
    }

    fn syms(u: &[u32], lw: usize, rows: usize, width: usize, run_min: u32) -> Vec<Sym> {
        let mut out = Vec::new();
        lane_symbols(
            u,
            None,
            lw,
            rows,
            width,
            0,
            &TokenCfg::v1(5, 2, 8),
            run_min,
            0,
            &mut out,
        );
        out
    }

    fn hist_matches_syms(
        u: &[u32],
        lw: usize,
        rows: usize,
        width: usize,
        tc: &TokenCfg,
        run_min: u32,
        got: &[Sym],
    ) {
        let mut hist = vec![vec![0u64; tc.alphabet() as usize]; CLASSES];
        lane_hist(u, None, lw, rows, width, 0, tc, run_min, 0, &mut hist);
        let mut want = vec![vec![0u64; tc.alphabet() as usize]; CLASSES];
        for y in got {
            want[y.ctx as usize][y.tok as usize] += 1;
        }
        assert_eq!(hist, want);
    }

    fn is_run(tc: &TokenCfg, tok: u8) -> bool {
        tok as u32 >= tc.value_tokens()
    }

    #[test]
    fn zero_runs_spanning_run_cap() {
        let (w, lw, rows) = (32, 32, 2048);
        let n = w * rows;
        let tc = TokenCfg::v1(5, 2, 8);
        let u = plane(w, lw, rows, 0, &[]);
        for run_min in [0u32, 1, 4, RUN_CAP - 1, RUN_CAP, RUN_CAP + 1] {
            let got = syms(&u, lw, rows, w, run_min);
            hist_matches_syms(&u, lw, rows, w, &tc, run_min, &got);
            let runs: Vec<_> = got.iter().filter(|y| is_run(&tc, y.tok)).collect();
            if run_min == 0 || run_min > RUN_CAP {
                assert!(runs.is_empty(), "runs emitted at run_min={run_min}");
                assert_eq!(got.len(), n);
            } else {
                for pair in runs.windows(2) {
                    assert!(pair[1].step > pair[0].step);
                }
                assert_eq!(got.len() - runs.len(), 0, "non-run symbols in flat lane");
                assert!(!got.is_empty());
            }
            for y in &got {
                assert!((y.step as usize) < n);
            }
        }
    }

    #[test]
    fn below_threshold_suffix() {
        let (w, lw, rows) = (64, 64, 4);
        let tc = TokenCfg::v1(5, 2, 8);
        let marks = [(3, 9u32), (14, 9), (20, 9)];
        let u = plane(w, lw, rows, 0, &marks);
        let got = syms(&u, lw, rows, w, 4);
        hist_matches_syms(&u, lw, rows, w, &tc, 4, &got);
        let n_runs = got.iter().filter(|y| is_run(&tc, y.tok)).count();
        assert_eq!(got[0].step, 0);
        assert_eq!(n_runs, 3, "run syms: {n_runs}");
        assert!(got[..3].iter().all(|y| !is_run(&tc, y.tok)));
    }

    #[test]
    fn threshold_edge_lengths() {
        let tc = TokenCfg::v1(5, 2, 8);
        let expect = |run_min: u32, l_: u32| (1..=RUN_CAP).contains(&run_min) && l_ >= run_min;
        for run_min in [1u32, 4] {
            let (w, lw, rows) = (64, 64, 8);
            for l_ in [run_min.saturating_sub(1), run_min, run_min + 1] {
                let u = plane(w, lw, rows, 0, &[(l_ as usize, 7)]);
                let got = syms(&u, lw, rows, w, run_min);
                hist_matches_syms(&u, lw, rows, w, &tc, run_min, &got);
                let coded_run = got.first().is_some_and(|y| is_run(&tc, y.tok));
                assert_eq!(coded_run, expect(run_min, l_), "run_min={run_min} L={l_}");
            }
        }
        for run_min in [RUN_CAP, RUN_CAP + 1] {
            let (w, lw, rows) = (32, 32, 2048);
            for l_ in [run_min - 1, run_min, run_min + 1] {
                let u = plane(w, lw, rows, 0, &[(l_ as usize, 7)]);
                let got = syms(&u, lw, rows, w, run_min);
                hist_matches_syms(&u, lw, rows, w, &tc, run_min, &got);
                let coded_run = got.first().is_some_and(|y| is_run(&tc, y.tok));
                assert_eq!(coded_run, expect(run_min, l_), "run_min={run_min} L={l_}");
            }
        }
    }
}

#[cfg(all(test, feature = "encode"))]
mod run_cap_tests {
    use super::*;
    use crate::bits::{BitReader, BitWriter};

    fn round_trip(tc: TokenCfg, sym: usize) -> Result<Model, Error> {
        let mut wt = vec![0u32; tc.alphabet() as usize];
        wt[0] = 1;
        wt[sym] = 1;
        let md = Model {
            tc,
            ctx_map: [0; CLASSES],
            freq: vec![weights_to_freq(&wt).unwrap(); NCTX],
            weights: vec![wt; NCTX],
            prec: vec![1; NCTX],
            cross: false,
            ctx_shift: 0,
            seeds: [None; NCTX],
        };
        let mut w = BitWriter::new();
        md.write(&mut w, None);
        let b = w.finish();
        Model::read(&mut BitReader::new(&b), tc.depth, None)
    }

    #[test]
    fn models_weighting_runs_past_the_cap_are_corrupt() {
        let mut schemes = 0;
        for depth in [0, 1, 5, 8, 12, 16, 17, 24, 32] {
            for m in 0..=4 {
                for k in 0..=16 {
                    let tc = TokenCfg::v1(k, m, depth);
                    if tc.k != k || tc.alphabet() > 256 {
                        continue;
                    }
                    schemes += 1;
                    let vt = tc.value_tokens();
                    let end = run_cap_end(&tc);
                    assert!(end < tc.alphabet() as usize, "{tc:?}");
                    let (b, nb) = hybrid_base(end as u32 - 1 - vt, tc.rk, tc.rm);
                    assert_eq!(b + (1 << nb), RUN_CAP, "{tc:?}: the longest allowed run");
                    let (b, _) = hybrid_base(end as u32 - vt, tc.rk, tc.rm);
                    assert_eq!(
                        b, RUN_CAP,
                        "{tc:?}: the shortest run past the cap, minus one"
                    );
                    assert!(round_trip(tc, end - 1).is_ok(), "{tc:?}");
                    for sym in [end, tc.alphabet() as usize - 1] {
                        assert!(
                            matches!(
                                round_trip(tc, sym),
                                Err(Error::Corrupt("run token past the run cap"))
                            ),
                            "{tc:?} symbol {sym}"
                        );
                    }
                }
            }
        }
        assert!(schemes > 100);
    }
}

#[cfg(all(test, feature = "encode"))]
mod row_scan_tests;
