//! Ternary + 4-stream static Huffman AC entropy (`ac_coder = 2`,
//! [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf)).
//!
//! Keeps [`LossyEntropy::SplitHuf`](super::coef::LossyEntropy::SplitHuf)'s 16
//! fixed 4-coefficient zigzag groups (`15 × 4 + 3 = 63`), 4-stream interleaved
//! canonical Huffman framing, and 108 group contexts, but replaces the shared
//! per-group bit-width with a base-3 ternary state mask `tri ∈ 0..81`:
//!
//! - digit `0`: `v == 0` (0 magnitude bits, 0 sign bits)
//! - digit `1`: `|v| == 1` (0 magnitude bits, 1 sign bit)
//! - digit `2`: `|v| >= 2` (`w2` residual magnitude bits for `|v| - 2`, 1 sign bit)
//!
//! Groups containing only `{-1, 0, +1}` emit no width symbol and zero raw
//! magnitude bits. Groups with at least one `|v| >= 2` emit one residual width
//! `w2 ∈ 0..=22` (bit-length of `max(|v| - 2)` across only the `|v| >= 2` lanes)
//! and pack `w2` raw bits strictly for those lanes.
//!
//! For group 15 (3 coefficients, zigzag `61..=63`), lane 3 is normatively
//! forced to ternary state `0` (`tri % 27`) before extracting widths,
//! magnitudes, and signs so SIMD and scalar decoders agree on all inputs.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "encode")]
use super::coef;
use super::coef::{NCH, PK_BAND, PK_GROUPS, ZIGZAG};
use super::huf::{self, CHROMA_CTX, CLASSES, CNT_ALPHA, LUMA_CTX, STREAMS, WID_ALPHA};
use super::rawbits;
#[cfg(feature = "encode")]
use super::rawbits::RawWriter;
use crate::Error;
use crate::bits::BitReader;
#[cfg(feature = "encode")]
use crate::bits::BitWriter;

/// Max code length for count and residual-width tables (`1 << 9 = 512`).
pub(crate) const LOG: u32 = 9;
const TSIZE: usize = 1 << LOG;
const PER_REFILL: usize = 56 / LOG as usize;

/// Max code length for ternary mask tables (`1 << 10 = 1024`).
pub(crate) const LOG_TRI: u32 = 10;
const TSIZE_TRI: usize = 1 << LOG_TRI;
const PER_REFILL_TRI: usize = 56 / LOG_TRI as usize;

/// Maximum tables per group.
pub(crate) const MAX_CNT_TABLES: usize = 8;
pub(crate) const MAX_TRI_TABLES: usize = 24;
/// Power-of-two table-slot count for branchless masked LUT indexing (`>= MAX_TRI_TABLES`).
const TRI_DEC_SLOTS: usize = 32;
pub(crate) const MAX_WID_TABLES: usize = 8;
const MAX_CW_TABLES: usize = MAX_CNT_TABLES + MAX_WID_TABLES;

/// Ternary mask alphabet (`3^4 = 81`).
pub(crate) const TRI_ALPHA: usize = 81;
/// Ternary mask contexts (identical to SplitHuf's 108 width contexts).
pub(crate) const TRI_CTX: usize = huf::WID_CTX;
/// Residual-width contexts (`channel × band = 3 × 6 = 18`).
pub(crate) const WID_CTX: usize = NCH * 6;

/// Decode LUTs for all tables of a [`TernaryTables`] model.
pub(crate) struct TernaryDec {
    /// Count tables `0..n_cnt` and residual-width tables `n_cnt..n_cnt+n_wid`.
    pub(crate) cw: Box<[u16; MAX_CW_TABLES << LOG]>,
    /// Ternary mask tables `0..n_tri` (padded to power-of-two [`TRI_DEC_SLOTS`] for masked indexing).
    pub(crate) tri: Box<[u16; TRI_DEC_SLOTS << LOG_TRI]>,
}

/// Precomputed context-to-table lookup rows.
pub(crate) struct TernaryRows {
    /// `tri_rows[c][l][gi]` -> ternary table ID in `0..n_tri`.
    pub(crate) tri: [[[u8; PK_GROUPS]; PK_GROUPS + 1]; NCH],
    /// `wid_rows[c][gi]` -> global cw table ID in `n_cnt..n_cnt+n_wid`.
    pub(crate) wid: [[u8; PK_GROUPS]; NCH],
}

impl TernaryRows {
    pub(crate) fn new(t: &TernaryTables) -> Self {
        let tri = core::array::from_fn(|c| {
            core::array::from_fn(|l| {
                core::array::from_fn(|gi| t.tri_map[huf::wid_ctx(c, gi, l as u32)])
            })
        });
        let wid = core::array::from_fn(|c| {
            core::array::from_fn(|gi| t.wid_map[c * 6 + PK_BAND[gi] as usize])
        });
        Self { tri, wid }
    }
}

/// 128-byte LUT: `LUT_MASK[tri]` packs `one4` (`|v| == 1`) in bits `0..4` and
/// `gt1` (`|v| >= 2`) in bits `4..8`. Padded to 128 bytes for AVX-512 VBMI
/// `vpermt2b`.
pub(crate) const LUT_MASK: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut s = 0usize;
    while s < TRI_ALPHA {
        let mut x = s;
        let mut one4 = 0u8;
        let mut gt1 = 0u8;
        let mut j = 0usize;
        while j < 4 {
            let d = x % 3;
            x /= 3;
            if d == 1 {
                one4 |= 1 << j;
            } else if d == 2 {
                gt1 |= 1 << j;
            }
            j += 1;
        }
        t[s] = one4 | (gt1 << 4);
        s += 1;
    }
    t
};

/// 128-byte LUT: `LUT_SH[tri]` packs four 2-bit ranks (`bits[2*j..2*j+2]` is
/// the compact index `0..3` of lane `j` among the `gt1` lanes).
pub(crate) const LUT_SH: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut s = 0usize;
    while s < TRI_ALPHA {
        let mut x = s;
        let mut idx = 0u8;
        let mut packed = 0u8;
        let mut j = 0usize;
        while j < 4 {
            let d = x % 3;
            x /= 3;
            if d == 2 {
                packed |= idx << (2 * j);
                idx += 1;
            }
            j += 1;
        }
        t[s] = packed;
        s += 1;
    }
    t
};

/// 128-byte LUT: `LUT_CNT[tri]` = number of `|v| >= 2` lanes (`0..=4`).
pub(crate) const LUT_CNT: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut s = 0usize;
    while s < TRI_ALPHA {
        let mut x = s;
        let mut c = 0u8;
        let mut j = 0usize;
        while j < 4 {
            if x % 3 == 2 {
                c += 1;
            }
            x /= 3;
            j += 1;
        }
        t[s] = c;
        s += 1;
    }
    t
};

/// Popcount of 4-bit masks `0..16`.
const LUT_POP4: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// 1 KiB branchless LUT for pure-ternary `{0, ±1}` groups (`gt1 == 0`):
/// indexed by `(one4 << 4) | s4`, returning the 4 signed coefficients in
/// zigzag order (`0`, `+1`, or `-1`).
const ONE_ONLY_VALS: [[i8; 4]; 256] = {
    let mut t = [[0i8; 4]; 256];
    let mut one4 = 0usize;
    while one4 < 16 {
        let mut s4 = 0usize;
        while s4 < 16 {
            let mut sb = 0usize;
            let mut j = 0usize;
            while j < 4 {
                if (one4 >> j) & 1 != 0 {
                    let neg = (s4 >> sb) & 1 != 0;
                    t[(one4 << 4) | s4][j] = if neg { -1 } else { 1 };
                    sb += 1;
                }
                j += 1;
            }
            s4 += 1;
        }
        one4 += 1;
    }
    t
};

/// Sanitize a ternary symbol for group `gi`: force lane 3 to state `0` on
/// group 15 (zigzag `61..=63`) and clamp to `< TRI_ALPHA`.
#[inline(always)]
pub(crate) fn sanitize_tri(tri: u8, gi: usize) -> usize {
    let s = (tri as usize).min(TRI_ALPHA - 1);
    if gi == PK_GROUPS - 1 && s >= 27 {
        s % 27
    } else {
        s
    }
}

/// Residual width context for `(channel, group)`.
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn w2_ctx(ch: usize, gi: usize) -> usize {
    ch * 6 + PK_BAND[gi] as usize
}

/// Canonical codes, bit-reversed for LSB-first emission.
fn codes(len: &[u8]) -> Vec<u32> {
    let mut code = vec![0u32; len.len()];
    let max_len = len.iter().copied().max().unwrap_or(0);
    let (mut c, mut prev) = (0u32, 0u8);
    for l in 1..=max_len {
        for (s, &ls) in len.iter().enumerate() {
            if ls == l {
                c <<= l - prev;
                prev = l;
                code[s] = c.reverse_bits() >> (32 - l as u32);
                c += 1;
            }
        }
    }
    code
}

/// Length-limited canonical code lengths for `freq` (`<= max_log` bits).
#[cfg(feature = "encode")]
pub(crate) fn lengths_max(freq: &[u64], max_log: u32) -> Vec<u8> {
    let na = freq.len();
    let tsize = 1u64 << max_log;
    let mut len = vec![0u8; na];
    let mut syms: Vec<usize> = (0..na).filter(|&s| freq[s] > 0).collect();
    match syms.len() {
        0 => {
            len[0] = 1;
            return len;
        }
        1 => {
            len[syms[0]] = 1;
            return len;
        }
        _ => {}
    }
    crate::util_sort::sort_usize_by(&mut syms, &mut |a, b| (freq[a], a).cmp(&(freq[b], b)));
    let nl = syms.len();
    let mut w: Vec<u64> = syms.iter().map(|&s| freq[s]).collect();
    let mut parent = vec![0usize; 2 * nl - 1];
    let (mut li, mut ii) = (0usize, nl);
    for k in nl..2 * nl - 1 {
        let mut pick = || {
            if li < nl && (ii >= k || w[li] <= w[ii]) {
                li += 1;
                li - 1
            } else {
                ii += 1;
                ii - 1
            }
        };
        let (a, b) = (pick(), pick());
        w.push(w[a] + w[b]);
        parent[a] = k;
        parent[b] = k;
    }
    let mut depth = vec![0u32; 2 * nl - 1];
    for k in (0..2 * nl - 2).rev() {
        depth[k] = depth[parent[k]] + 1;
    }
    for (i, &s) in syms.iter().enumerate() {
        len[s] = depth[i].min(max_log) as u8;
    }
    let kraft = |len: &[u8]| -> u64 {
        len.iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u64 << (max_log - l as u32))
            .sum()
    };
    while kraft(&len) > tsize {
        let s = (0..na)
            .filter(|&s| len[s] > 0 && (len[s] as u32) < max_log)
            .max_by_key(|&s| (len[s], u64::MAX - freq[s]))
            .unwrap();
        len[s] += 1;
    }
    loop {
        let k = kraft(&len);
        let Some(s) = (0..na)
            .filter(|&s| len[s] > 1 && k + (1u64 << (max_log - len[s] as u32)) <= tsize)
            .max_by_key(|&s| freq[s])
        else {
            break;
        };
        len[s] -= 1;
    }
    len
}

/// Huffman tables and context maps for [`LossyEntropy::TernaryHuf`].
#[derive(Clone)]
pub(crate) struct TernaryTables {
    /// Count tables (`0..n_cnt`, 17 symbols, max 9b).
    pub cnt_lens: Vec<Vec<u8>>,
    /// Ternary mask tables (`0..n_tri`, 81 symbols, max 10b).
    pub tri_lens: Vec<Vec<u8>>,
    /// Residual-width tables (`0..n_wid`, 23 symbols, max 9b).
    pub wid_lens: Vec<Vec<u8>>,
    /// Optional seed selectors for count tables when `bank_id != 0`.
    #[cfg_attr(not(feature = "encode"), allow(dead_code))]
    pub seeds: Option<(&'static crate::seeds::Bank, Vec<Option<u8>>)>,
    /// Context -> table ID in `0..n_cnt`.
    pub luma_map: [u8; LUMA_CTX],
    pub chroma_map: [u8; CHROMA_CTX],
    /// Context -> table ID in `0..n_tri`.
    pub tri_map: [u8; TRI_CTX],
    /// Context -> global cw table ID in `n_cnt..n_cnt+n_wid`.
    pub wid_map: [u8; WID_CTX],
}

impl TernaryTables {
    /// Build tables from per-context histograms.
    #[cfg(feature = "encode")]
    pub(crate) fn build(
        luma: &[Vec<u64>],
        chroma: &[Vec<u64>],
        tri: &[Vec<u64>],
        wid: &[Vec<u64>],
        effort: crate::effort::Effort,
        bank: Option<&'static crate::seeds::Bank>,
    ) -> (TernaryTables, Option<TernaryTables>) {
        let effort = effort.table_search();
        let passes = effort.budget(8);
        let kc = effort.budget(MAX_CNT_TABLES).clamp(1, MAX_CNT_TABLES);
        let kt = effort.budget(MAX_TRI_TABLES).clamp(1, MAX_TRI_TABLES);
        let kw = effort.budget(MAX_WID_TABLES).clamp(1, MAX_WID_TABLES);

        let group_hists = |hists: &[Vec<u64>], k: usize| -> (Vec<u8>, Vec<Vec<u64>>) {
            let alpha = hists[0].len();
            let raw = coef::ClusterSet::new(hists).run(k, passes);
            let max_id = raw.iter().copied().max().unwrap_or(0);
            let mut merged = vec![vec![0u64; alpha]; max_id + 1];
            for (h, &g) in hists.iter().zip(&raw) {
                for (d, &s) in merged[g].iter_mut().zip(h) {
                    *d += s;
                }
            }
            let map: Vec<u8> = raw.into_iter().map(|g| g as u8).collect();
            (map, merged)
        };

        // Pick compact table counts for small images by comparing total header + data bits.
        let pick_group = |hists: &[Vec<u64>],
                          max_k: usize,
                          max_log: u32,
                          alpha: usize,
                          candidates: &[usize]|
         -> (Vec<u8>, Vec<Vec<u8>>) {
            let mut best: Option<(u64, Vec<u8>, Vec<Vec<u8>>)> = None;
            let mut ks: Vec<usize> = candidates.iter().copied().filter(|&k| k < max_k).collect();
            ks.push(max_k);
            for k in ks {
                let (m, merged) = group_hists(hists, k);
                let lens: Vec<Vec<u8>> = merged.iter().map(|h| lengths_max(h, max_log)).collect();
                let header = 4u64 * alpha as u64 * lens.len() as u64;
                let data: u64 = merged
                    .iter()
                    .zip(&lens)
                    .map(|(h, l)| h.iter().zip(l).map(|(&c, &n)| c * n as u64).sum::<u64>())
                    .sum();
                let total = header + data;
                if best.as_ref().is_none_or(|b| total < b.0) {
                    best = Some((total, m, lens));
                }
            }
            let (_, m, l) = best.unwrap();
            (m, l)
        };

        let cnt: Vec<Vec<u64>> = luma.iter().chain(chroma).cloned().collect();
        let cnt_total: u64 = cnt.iter().flat_map(|h| h.iter()).sum();
        let (cmap, cnt_lens) = if cnt_total < 4096 {
            pick_group(&cnt, kc, LOG, CNT_ALPHA, &[1, 2, 4])
        } else {
            let (m, merged) = group_hists(&cnt, kc);
            let l: Vec<Vec<u8>> = merged.iter().map(|h| lengths_max(h, LOG)).collect();
            (m, l)
        };
        let tri_total: u64 = tri.iter().flat_map(|h| h.iter()).sum();
        let (tmap, tri_lens) = if tri_total < 65536 {
            pick_group(tri, kt, LOG_TRI, TRI_ALPHA, &[1, 2, 4, 8, 12, 16])
        } else {
            let (m, merged) = group_hists(tri, kt);
            let l: Vec<Vec<u8>> = merged.iter().map(|h| lengths_max(h, LOG_TRI)).collect();
            (m, l)
        };
        let wid_total: u64 = wid.iter().flat_map(|h| h.iter()).sum();
        let (wmap, wid_lens) = if wid_total < 16384 {
            pick_group(wid, kw, LOG, WID_ALPHA, &[1, 2, 4])
        } else {
            let (m, merged) = group_hists(wid, kw);
            let l: Vec<Vec<u8>> = merged.iter().map(|h| lengths_max(h, LOG)).collect();
            (m, l)
        };
        let n_cnt = cnt_lens.len();
        let t = TernaryTables {
            cnt_lens,
            tri_lens,
            wid_lens,
            seeds: None,
            luma_map: core::array::from_fn(|i| cmap[i]),
            chroma_map: core::array::from_fn(|i| cmap[LUMA_CTX + i]),
            tri_map: core::array::from_fn(|i| tmap[i]),
            wid_map: core::array::from_fn(|i| wmap[i] + n_cnt as u8),
        };
        let _ = bank;
        (t, None)
    }

    #[cfg(feature = "encode")]
    pub(crate) fn write(&self, w: &mut BitWriter) {
        w.put(self.cnt_lens.len() as u32, 8);
        w.put(self.tri_lens.len() as u32, 8);
        w.put(self.wid_lens.len() as u32, 8);
        for (t, l) in self.cnt_lens.iter().enumerate() {
            if let Some((bank, sel)) = &self.seeds {
                crate::seeds::write_selector(
                    w,
                    bank.kind(crate::seeds::Kind::HufCount, [0; 3]),
                    sel[t],
                );
                if sel[t].is_some() {
                    continue;
                }
            }
            for &v in l {
                w.put(v as u32, 4);
            }
        }
        for l in &self.tri_lens {
            for &v in l {
                w.put(v as u32, 4);
            }
        }
        for l in &self.wid_lens {
            for &v in l {
                w.put(v as u32, 4);
            }
        }
        for &t in self.luma_map.iter().chain(&self.chroma_map) {
            w.put(t as u32, 5);
        }
        for &t in &self.tri_map {
            w.put(t as u32, 5);
        }
        let n_cnt = self.cnt_lens.len() as u32;
        for &t in &self.wid_map {
            w.put(t as u32 - n_cnt, 5);
        }
    }

    /// Parse model definition blob.
    pub(crate) fn read(
        r: &mut BitReader<'_>,
        bank: Option<&'static crate::seeds::Bank>,
    ) -> Result<TernaryTables, Error> {
        let n_cnt = r.read_refill(8) as usize;
        let n_tri = r.read_refill(8) as usize;
        let n_wid = r.read_refill(8) as usize;
        if n_cnt == 0
            || n_tri == 0
            || n_wid == 0
            || n_cnt > MAX_CNT_TABLES
            || n_tri > MAX_TRI_TABLES
            || n_wid > MAX_WID_TABLES
        {
            return Err(Error::Corrupt("bad ternary Huffman table count"));
        }
        let check_lens = |l: &[u8], max_log: u32| -> Result<(), Error> {
            let tsize = 1u64 << max_log;
            let kraft: u64 = l
                .iter()
                .filter(|&&v| v > 0)
                .map(|&v| tsize >> v.min(max_log as u8 + 1))
                .sum();
            if l.iter().any(|&v| v as u32 > max_log) || kraft == 0 || kraft > tsize {
                return Err(Error::Corrupt("bad ternary Huffman code lengths"));
            }
            Ok(())
        };
        let mut cnt_lens = Vec::with_capacity(n_cnt);
        let mut sel = Vec::new();
        for _ in 0..n_cnt {
            let mut seeded = None;
            if let Some(bank) = bank {
                let ks = bank.kind(crate::seeds::Kind::HufCount, [0; 3]);
                let seed = crate::seeds::read_selector(r, ks)?;
                sel.push(seed.map(|i| i as u8));
                if let (Some(i), Some(ks)) = (seed, ks) {
                    seeded = Some(ks.lengths(i, CNT_ALPHA)?);
                }
            }
            let l: Vec<u8> = match seeded {
                Some(l) => l,
                None => (0..CNT_ALPHA).map(|_| r.read_refill(4) as u8).collect(),
            };
            check_lens(&l, LOG)?;
            cnt_lens.push(l);
        }
        let mut tri_lens = Vec::with_capacity(n_tri);
        for _ in 0..n_tri {
            let l: Vec<u8> = (0..TRI_ALPHA).map(|_| r.read_refill(4) as u8).collect();
            check_lens(&l, LOG_TRI)?;
            tri_lens.push(l);
        }
        let mut wid_lens = Vec::with_capacity(n_wid);
        for _ in 0..n_wid {
            let l: Vec<u8> = (0..WID_ALPHA).map(|_| r.read_refill(4) as u8).collect();
            check_lens(&l, LOG)?;
            wid_lens.push(l);
        }
        let mut cmap = [0u8; LUMA_CTX + CHROMA_CTX];
        for v in cmap.iter_mut() {
            *v = r.read_refill(5) as u8;
            if *v as usize >= n_cnt {
                return Err(Error::Corrupt("bad ternary count context map"));
            }
        }
        let mut tri_map = [0u8; TRI_CTX];
        for v in tri_map.iter_mut() {
            *v = r.read_refill(5) as u8;
            if *v as usize >= n_tri {
                return Err(Error::Corrupt("bad ternary mask context map"));
            }
        }
        let mut wid_map = [0u8; WID_CTX];
        for v in wid_map.iter_mut() {
            let t = r.read_refill(5) as usize;
            if t >= n_wid {
                return Err(Error::Corrupt("bad ternary width context map"));
            }
            *v = (t + n_cnt) as u8;
        }
        if r.overrun() {
            return Err(Error::Corrupt("truncated ternary Huffman tables"));
        }
        Ok(TernaryTables {
            cnt_lens,
            tri_lens,
            wid_lens,
            seeds: bank.map(|b| (b, sel)),
            luma_map: core::array::from_fn(|i| cmap[i]),
            chroma_map: core::array::from_fn(|i| cmap[LUMA_CTX + i]),
            tri_map,
            wid_map,
        })
    }

    /// Build canonical decode lookup tables.
    pub(crate) fn dec(&self) -> TernaryDec {
        let mut cw: Box<[u16; MAX_CW_TABLES << LOG]> = vec![LOG as u16; MAX_CW_TABLES << LOG]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        for (t, len) in self.cnt_lens.iter().chain(&self.wid_lens).enumerate() {
            let code = codes(len);
            for (s, &l) in len.iter().enumerate() {
                let l = l as u32;
                if l == 0 {
                    continue;
                }
                for k in 0..1usize << (LOG - l) {
                    cw[(t << LOG) | code[s] as usize | (k << l)] = l as u16 | (s as u16) << 8;
                }
            }
        }
        let mut tri: Box<[u16; TRI_DEC_SLOTS << LOG_TRI]> =
            vec![LOG_TRI as u16; TRI_DEC_SLOTS << LOG_TRI]
                .into_boxed_slice()
                .try_into()
                .unwrap();
        for (t, len) in self.tri_lens.iter().enumerate() {
            let code = codes(len);
            for (s, &l) in len.iter().enumerate() {
                let l = l as u32;
                if l == 0 {
                    continue;
                }
                for k in 0..1usize << (LOG_TRI - l) {
                    tri[(t << LOG_TRI) | code[s] as usize | (k << l)] = l as u16 | (s as u16) << 8;
                }
            }
        }
        TernaryDec { cw, tri }
    }

    #[cfg(feature = "encode")]
    pub(crate) fn encoder(&self) -> Encoder<'_> {
        let cw_lens: Vec<Vec<u8>> = self
            .cnt_lens
            .iter()
            .chain(&self.wid_lens)
            .cloned()
            .collect();
        let cw_codes = cw_lens.iter().map(|l| codes(l)).collect();
        let tri_codes = self.tri_lens.iter().map(|l| codes(l)).collect();
        Encoder {
            tables: self,
            cw_lens,
            cw_codes,
            tri_codes,
        }
    }
}

// ---- encoder --------------------------------------------------------------

#[cfg(feature = "encode")]
#[derive(Default)]
pub(crate) struct TernarySyms {
    pub luma: Vec<(u8, u8)>,
    pub chroma: Vec<(u8, u8)>,
    pub tri: Vec<(u8, u8)>,
    pub wid: Vec<(u8, u8)>,
}

#[cfg(feature = "encode")]
pub(crate) struct TernaryStripe {
    pub symbols: TernarySyms,
    pub magnitudes: Vec<u8>,
    pub signs: Vec<u8>,
}

/// Collects TernaryHuf symbols, raw residual magnitudes (`|v| - 2`), and sign
/// bits for one stripe in a single pass.
#[cfg(feature = "encode")]
pub(crate) fn collect_stripe(q: &[i32], nblocks: usize) -> TernaryStripe {
    let nbc = nblocks * NCH;
    let mut counts = vec![0u8; nbc];
    let mut syms = TernarySyms {
        luma: Vec::with_capacity(nblocks),
        chroma: Vec::with_capacity(2 * nblocks),
        tri: Vec::with_capacity(nblocks * 8),
        wid: Vec::with_capacity(nblocks * 4),
    };
    let mut mag_w = RawWriter::default();
    let mut sgn_w = RawWriter::default();

    // First pass: per block-channel counts (last nonzero group + 1).
    for bc in 0..nbc {
        let qb = &q[bc * 64..bc * 64 + 64];
        let mut last = 0usize;
        for gi in (0..PK_GROUPS).rev() {
            let len = coef::pk_len(gi);
            let mut any = false;
            for j in 0..len {
                if qb[ZIGZAG[1 + 4 * gi + j] as usize] != 0 {
                    any = true;
                    break;
                }
            }
            if any {
                last = gi + 1;
                break;
            }
        }
        counts[bc] = last as u8;
    }

    // Luma counts (4 independent chains, matching decoder).
    let ql = huf::slice_len(nblocks);
    let mut prev = 0u8;
    for b in 0..nblocks {
        if b % ql == 0 {
            prev = 0;
        }
        let n = counts[b * NCH];
        syms.luma.push((huf::class(prev as u32) as u8, n));
        prev = n;
    }
    // Chroma counts.
    for b in 0..nblocks {
        let cl = huf::class(counts[b * NCH] as u32);
        for c in 1..NCH {
            syms.chroma
                .push((((c - 1) * CLASSES + cl) as u8, counts[b * NCH + c]));
        }
    }
    // Ternary masks, residual widths, raw magnitudes, and signs.
    for b in 0..nblocks {
        let ln = counts[b * NCH] as u32;
        for c in 0..NCH {
            let bc = b * NCH + c;
            let n = counts[bc] as usize;
            let l = if c == 0 { n as u32 } else { ln };
            let qb = &q[bc * 64..bc * 64 + 64];
            for gi in 0..n {
                let len = coef::pk_len(gi);
                let mut tri = 0u8;
                let mut mul = 1u8;
                let mut gt1_rem = [0u32; 4];
                let mut gt1_cnt = 0usize;
                let mut rem_or = 0u32;
                let mut sgn_bits = 0u32;
                let mut nz_cnt = 0u32;
                for j in 0..len {
                    let v = qb[ZIGZAG[1 + 4 * gi + j] as usize];
                    if v != 0 {
                        let a = v.unsigned_abs();
                        if a == 1 {
                            tri += mul;
                        } else {
                            tri += 2 * mul;
                            let rem = a - 2;
                            gt1_rem[gt1_cnt] = rem;
                            gt1_cnt += 1;
                            rem_or |= rem;
                        }
                        if v < 0 {
                            sgn_bits |= 1 << nz_cnt;
                        }
                        nz_cnt += 1;
                    }
                    mul *= 3;
                }
                syms.tri.push((huf::wid_ctx(c, gi, l) as u8, tri));
                if gt1_cnt > 0 {
                    let w2 = 32 - rem_or.leading_zeros();
                    syms.wid.push((w2_ctx(c, gi) as u8, w2 as u8));
                    if w2 > 0 {
                        for &rem in &gt1_rem[..gt1_cnt] {
                            mag_w.put(rem, w2);
                        }
                    }
                }
                if nz_cnt > 0 {
                    sgn_w.put(sgn_bits, nz_cnt);
                }
            }
        }
    }

    TernaryStripe {
        symbols: syms,
        magnitudes: mag_w.finish(),
        signs: sgn_w.finish(),
    }
}

#[cfg(feature = "encode")]
pub(crate) struct Encoder<'a> {
    tables: &'a TernaryTables,
    cw_lens: Vec<Vec<u8>>,
    cw_codes: Vec<Vec<u32>>,
    tri_codes: Vec<Vec<u32>>,
}

#[cfg(feature = "encode")]
impl Encoder<'_> {
    fn encode_section_with(
        syms: &[(u8, u8)],
        map: &[u8],
        lens: &[Vec<u8>],
        codes: &[Vec<u32>],
        out: &mut Vec<u8>,
    ) {
        let q = huf::slice_len(syms.len());
        let mut parts: Vec<Vec<u8>> = syms
            .chunks(q)
            .map(|part| {
                let mut w = RawWriter::default();
                for &(ctx, s) in part {
                    let t = map[ctx as usize] as usize;
                    w.put(codes[t][s as usize], lens[t][s as usize] as u32);
                }
                w.finish()
            })
            .collect();
        parts.resize(STREAMS, Vec::new());
        for p in &parts[..STREAMS - 1] {
            crate::put_varint(out, p.len() as u64);
        }
        for p in &parts {
            out.extend_from_slice(p);
        }
    }

    /// Encode one stripe's 4 Huffman sections + magnitude + sign streams.
    pub(crate) fn encode_stripe(&self, stripe: &TernaryStripe) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            stripe.magnitudes.len() + stripe.signs.len() + stripe.symbols.tri.len() + 64,
        );
        let mut sec = Vec::with_capacity(stripe.symbols.tri.len() / 2 + 32);

        // sec0: luma counts (9b)
        sec.clear();
        Self::encode_section_with(
            &stripe.symbols.luma,
            &self.tables.luma_map,
            &self.cw_lens,
            &self.cw_codes,
            &mut sec,
        );
        crate::put_varint(&mut out, sec.len() as u64);
        out.extend_from_slice(&sec);

        // sec1: chroma counts (9b)
        sec.clear();
        Self::encode_section_with(
            &stripe.symbols.chroma,
            &self.tables.chroma_map,
            &self.cw_lens,
            &self.cw_codes,
            &mut sec,
        );
        crate::put_varint(&mut out, sec.len() as u64);
        out.extend_from_slice(&sec);

        // sec2: ternary masks (10b)
        sec.clear();
        Self::encode_section_with(
            &stripe.symbols.tri,
            &self.tables.tri_map,
            &self.tables.tri_lens,
            &self.tri_codes,
            &mut sec,
        );
        crate::put_varint(&mut out, sec.len() as u64);
        out.extend_from_slice(&sec);

        // sec3: residual widths (9b)
        sec.clear();
        Self::encode_section_with(
            &stripe.symbols.wid,
            &self.tables.wid_map,
            &self.cw_lens,
            &self.cw_codes,
            &mut sec,
        );
        crate::put_varint(&mut out, sec.len() as u64);
        out.extend_from_slice(&sec);

        // mag + sgn
        crate::put_varint(&mut out, stripe.magnitudes.len() as u64);
        out.extend_from_slice(&stripe.magnitudes);
        out.extend_from_slice(&stripe.signs);
        out
    }
}

// ---- decoder --------------------------------------------------------------

fn section_streams(sec: &[u8]) -> Result<[&[u8]; STREAMS], Error> {
    let mut r = crate::ByteReader::new(sec);
    let mut lens = [0usize; STREAMS - 1];
    for l in lens.iter_mut() {
        *l = r.var_usize()?;
    }
    let mut out = [&[][..]; STREAMS];
    for (i, &l) in lens.iter().enumerate() {
        out[i] = r.bytes(l)?;
    }
    out[STREAMS - 1] = r.bytes(r.remaining())?;
    Ok(out)
}

#[inline(always)]
fn refill(buf: &[u8], c: &mut u64, p: &mut usize) {
    let n = 63 - c.leading_zeros();
    let w = match buf.get(*p..*p + 8) {
        Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
        None => rawbits::window(buf, *p),
    };
    let n2 = n | 56;
    let v = (*c ^ (1u64 << n)) | (w << n);
    *c = (v & ((1u64 << n2) - 1)) | (1u64 << n2);
    *p += ((63 - n) >> 3) as usize;
}

#[inline(always)]
fn sym9(dec: &[u16; MAX_CW_TABLES << LOG], t: usize, c: &mut u64) -> u8 {
    let e = dec[((t << LOG) | (*c as usize & (TSIZE - 1))) & ((MAX_CW_TABLES << LOG) - 1)];
    *c = c.wrapping_shr(e as u32 & 15);
    (e >> 8) as u8
}

#[inline(always)]
fn sym10(dec: &[u16; TRI_DEC_SLOTS << LOG_TRI], t: usize, c: &mut u64) -> u8 {
    let e =
        dec[((t << LOG_TRI) | (*c as usize & (TSIZE_TRI - 1))) & ((TRI_DEC_SLOTS << LOG_TRI) - 1)];
    *c = c.wrapping_shr(e as u32 & 15);
    (e >> 8) as u8
}

fn check_end(buf: &[u8], c: u64, p: usize) -> Result<(), Error> {
    let held = 63 - c.leading_zeros() as u64;
    if p as u64 * 8 > buf.len() as u64 * 8 + held {
        return Err(Error::Corrupt("ternary Huffman stream overrun"));
    }
    Ok(())
}

#[archmage::autoversion]
fn decode_static9(
    dec: &[u16; MAX_CW_TABLES << LOG],
    tids: &[u8],
    streams: [&[u8]; STREAMS],
    out: &mut [u8],
) -> [(u64, usize); STREAMS] {
    let q = huf::slice_len(out.len());
    let mut c = [1u64; STREAMS];
    let mut p = [0usize; STREAMS];
    let mut parts: [&mut [u8]; STREAMS] = {
        let mut it = out.chunks_mut(q);
        core::array::from_fn(|_| it.next().unwrap_or(&mut []))
    };
    let tparts: [&[u8]; STREAMS] = core::array::from_fn(|i| {
        let a = (i * q).min(tids.len());
        &tids[a..(a + q).min(tids.len())]
    });
    let m = parts[STREAMS - 1].len() / PER_REFILL * PER_REFILL;
    {
        let mut its = parts
            .each_mut()
            .map(|x| x[..m].as_chunks_mut::<PER_REFILL>().0.iter_mut());
        let mut tis = tparts.map(|x| x[..m].as_chunks::<PER_REFILL>().0.iter());
        for _ in 0..m / PER_REFILL {
            for i in 0..STREAMS {
                refill(streams[i], &mut c[i], &mut p[i]);
            }
            let d: [&mut [u8; PER_REFILL]; STREAMS] =
                core::array::from_fn(|i| its[i].next().unwrap());
            let t: [&[u8; PER_REFILL]; STREAMS] = core::array::from_fn(|i| tis[i].next().unwrap());
            for k in 0..PER_REFILL {
                for i in 0..STREAMS {
                    d[i][k] = sym9(dec, t[i][k] as usize, &mut c[i]);
                }
            }
        }
    }
    for i in 0..STREAMS {
        for j in m..parts[i].len() {
            refill(streams[i], &mut c[i], &mut p[i]);
            parts[i][j] = sym9(dec, tparts[i][j] as usize, &mut c[i]);
        }
    }
    core::array::from_fn(|i| (c[i], p[i]))
}

#[archmage::autoversion]
fn decode_static10(
    dec: &[u16; TRI_DEC_SLOTS << LOG_TRI],
    tids: &[u8],
    streams: [&[u8]; STREAMS],
    out: &mut [u8],
) -> [(u64, usize); STREAMS] {
    let q = huf::slice_len(out.len());
    let mut c = [1u64; STREAMS];
    let mut p = [0usize; STREAMS];
    let mut parts: [&mut [u8]; STREAMS] = {
        let mut it = out.chunks_mut(q);
        core::array::from_fn(|_| it.next().unwrap_or(&mut []))
    };
    let tparts: [&[u8]; STREAMS] = core::array::from_fn(|i| {
        let a = (i * q).min(tids.len());
        &tids[a..(a + q).min(tids.len())]
    });
    let m = parts[STREAMS - 1].len() / PER_REFILL_TRI * PER_REFILL_TRI;
    {
        let mut its = parts
            .each_mut()
            .map(|x| x[..m].as_chunks_mut::<PER_REFILL_TRI>().0.iter_mut());
        let mut tis = tparts.map(|x| x[..m].as_chunks::<PER_REFILL_TRI>().0.iter());
        for _ in 0..m / PER_REFILL_TRI {
            for i in 0..STREAMS {
                refill(streams[i], &mut c[i], &mut p[i]);
            }
            let d: [&mut [u8; PER_REFILL_TRI]; STREAMS] =
                core::array::from_fn(|i| its[i].next().unwrap());
            let t: [&[u8; PER_REFILL_TRI]; STREAMS] =
                core::array::from_fn(|i| tis[i].next().unwrap());
            for k in 0..PER_REFILL_TRI {
                for i in 0..STREAMS {
                    d[i][k] = sym10(dec, t[i][k] as usize, &mut c[i]);
                }
            }
        }
    }
    for i in 0..STREAMS {
        for j in m..parts[i].len() {
            refill(streams[i], &mut c[i], &mut p[i]);
            parts[i][j] = sym10(dec, tparts[i][j] as usize, &mut c[i]);
        }
    }
    core::array::from_fn(|i| (c[i], p[i]))
}

#[archmage::autoversion]
fn decode_luma(
    dec: &[u16; MAX_CW_TABLES << LOG],
    map: &[u8; LUMA_CTX],
    streams: [&[u8]; STREAMS],
    out: &mut [u8],
) -> [(u64, usize); STREAMS] {
    let tab: [u8; 8] = core::array::from_fn(|i| map[i.min(LUMA_CTX - 1)]);
    let q = huf::slice_len(out.len());
    let mut c = [1u64; STREAMS];
    let mut p = [0usize; STREAMS];
    let mut prev = [0u8; STREAMS];
    let mut parts: [&mut [u8]; STREAMS] = {
        let mut it = out.chunks_mut(q);
        core::array::from_fn(|_| it.next().unwrap_or(&mut []))
    };
    let m = parts[STREAMS - 1].len() / PER_REFILL * PER_REFILL;
    {
        let mut its = parts
            .each_mut()
            .map(|x| x[..m].as_chunks_mut::<PER_REFILL>().0.iter_mut());
        for _ in 0..m / PER_REFILL {
            for i in 0..STREAMS {
                refill(streams[i], &mut c[i], &mut p[i]);
            }
            let d: [&mut [u8; PER_REFILL]; STREAMS] =
                core::array::from_fn(|i| its[i].next().unwrap());
            for k in 0..PER_REFILL {
                for i in 0..STREAMS {
                    let t = tab[huf::class(prev[i] as u32) & 7] as usize;
                    prev[i] = sym9(dec, t, &mut c[i]);
                    d[i][k] = prev[i];
                }
            }
        }
    }
    for i in 0..STREAMS {
        for j in m..parts[i].len() {
            refill(streams[i], &mut c[i], &mut p[i]);
            let t = tab[huf::class(prev[i] as u32) & 7] as usize;
            prev[i] = sym9(dec, t, &mut c[i]);
            parts[i][j] = prev[i];
        }
    }
    core::array::from_fn(|i| (c[i], p[i]))
}

/// Reusable side-stream scratch buffers for [`LossyEntropy::TernaryHuf`].
#[derive(Default)]
pub(crate) struct Scratch {
    luma: Vec<u8>,
    chroma: Vec<u8>,
    tids: Vec<u8>,
    pub(crate) tris: Vec<u8>,
}

impl Scratch {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.luma
            .capacity()
            .saturating_add(self.chroma.capacity())
            .saturating_add(self.tids.capacity())
            .saturating_add(self.tris.capacity())
    }
}

/// Decodes the four Huffman sections of a [`LossyEntropy::TernaryHuf`] unit
/// into `counts[..nblocks*3]`, flat packed `sc.tris` (`sum(counts) + 16` padded),
/// and flat packed `w2` (`n_gt1 + 16` padded) — zero grid scatter!
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_side(
    t: &TernaryTables,
    dec: &TernaryDec,
    rows: &TernaryRows,
    sections: [&[u8]; 4],
    nblocks: usize,
    counts: &mut [u8],
    w2: &mut Vec<u8>,
    sc: &mut Scratch,
) -> Result<(), Error> {
    let check = |s: &[&[u8]; STREAMS], st: &[(u64, usize); STREAMS]| -> Result<(), Error> {
        for i in 0..STREAMS {
            check_end(s[i], st[i].0, st[i].1)?;
        }
        Ok(())
    };
    // 1. Luma counts.
    let s = section_streams(sections[0])?;
    sc.luma.clear();
    sc.luma.resize(nblocks, 0);
    let st = decode_luma(&dec.cw, &t.luma_map, s, &mut sc.luma);
    check(&s, &st)?;
    // 2. Chroma counts.
    sc.tids.clear();
    for &n in &sc.luma {
        let cl = huf::class(n as u32);
        sc.tids
            .extend_from_slice(&[t.chroma_map[cl], t.chroma_map[CLASSES + cl]]);
    }
    let s = section_streams(sections[1])?;
    sc.chroma.clear();
    sc.chroma.resize(2 * nblocks, 0);
    let st = decode_static9(&dec.cw, &sc.tids, s, &mut sc.chroma);
    check(&s, &st)?;
    for b in 0..nblocks {
        counts[b * NCH] = sc.luma[b];
        counts[b * NCH + 1] = sc.chroma[2 * b];
        counts[b * NCH + 2] = sc.chroma[2 * b + 1];
    }
    // 3. Ternary masks (10-bit Huf4).
    let nbc = nblocks * NCH;
    let total: usize = counts[..nbc].iter().map(|&n| n as usize).sum();
    sc.tids.clear();
    sc.tids.resize(total + PK_GROUPS, 0);
    let mut off = 0;
    for b in 0..nblocks {
        let ln = counts[b * NCH] as usize;
        for c in 0..NCH {
            let n = counts[b * NCH + c] as usize;
            let l = if c == 0 { n } else { ln };
            let dst: &mut [u8; PK_GROUPS] =
                (&mut sc.tids[off..off + PK_GROUPS]).try_into().unwrap();
            *dst = rows.tri[c][l];
            off += n;
        }
    }
    let s = section_streams(sections[2])?;
    let tlen = total + PK_GROUPS;
    if sc.tris.len() < tlen {
        super::decode::recon::resize_fallible(&mut sc.tris, tlen, 0)?;
    }
    sc.tris[total..tlen].fill(0);
    let st = decode_static10(&dec.tri, &sc.tids, s, &mut sc.tris[..total]);
    check(&s, &st)?;

    // 4. Residual widths w2 (9-bit Huf4) for groups with gt1 != 0.
    // Sanitize group-15 lane 3 in place so all downstream unpack tiers agree.
    if sc.tids.len() < total + PK_GROUPS {
        super::decode::recon::resize_fallible(&mut sc.tids, total + PK_GROUPS, 0)?;
    }
    let n_w2 = {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let v4x = if !crate::v1::force_scalar() && !crate::v1::force_avx2() {
            <archmage::X64V4xToken as archmage::SimdToken>::summon().map(|tok| {
                super::ternary_avx512::build_wid_tids(
                    tok,
                    counts,
                    nblocks,
                    &mut sc.tris,
                    &rows.wid,
                    &mut sc.tids,
                )
            })
        } else {
            None
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let v4x: Option<usize> = None;

        #[cfg(target_arch = "aarch64")]
        let neon = if v4x.is_none() && !crate::v1::force_scalar() {
            <archmage::NeonToken as archmage::SimdToken>::summon().map(|tok| {
                super::ternary_neon::build_wid_tids(
                    tok,
                    counts,
                    nblocks,
                    &mut sc.tris,
                    &rows.wid,
                    &mut sc.tids,
                )
            })
        } else {
            None
        };
        #[cfg(not(target_arch = "aarch64"))]
        let neon: Option<usize> = None;

        if let Some(n) = v4x.or(neon) {
            n
        } else {
            let mut ti = 0usize;
            let mut wi = 0usize;
            let tids = &mut sc.tids[..total + PK_GROUPS];
            let mut c = 0usize;
            for &cnt in &counts[..nbc] {
                let n = (cnt as usize).min(PK_GROUPS);
                if n != 0 {
                    if n == PK_GROUPS {
                        let idx = ti + PK_GROUPS - 1;
                        let v = sc.tris[idx];
                        if v >= 27 {
                            sc.tris[idx] = sanitize_tri(v, PK_GROUPS - 1) as u8;
                        }
                    }
                    let wrow = &rows.wid[c];
                    for gi in 0..n {
                        let tri = (sc.tris[ti + gi] as usize).min(TRI_ALPHA - 1);
                        tids[wi] = wrow[gi];
                        wi += usize::from(LUT_MASK[tri] >= 16);
                    }
                    ti += n;
                }
                c += 1;
                if c == NCH {
                    c = 0;
                }
            }
            wi
        }
    };
    let s = section_streams(sections[3])?;
    let wlen = n_w2 + PK_GROUPS;
    if w2.len() < wlen {
        super::decode::recon::resize_fallible(w2, wlen, 0)?;
    }
    w2[n_w2..wlen].fill(0);
    let st = decode_static9(&dec.cw, &sc.tids[..n_w2], s, &mut w2[..n_w2]);
    check(&s, &st)?;
    Ok(())
}

/// Scalar/reference unpack of one block-channel (`n <= 16` groups) from flat
/// `tris[..n]` and `w2[wi..]`. Returns updated `(om, os, wi_used)`.
/// Requires `qb` to start zeroed.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_bc(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    tris: &[u8],
    w2: &[u8],
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
) -> (u64, u64, usize) {
    let mut wi = 0usize;
    for gi in 0..n {
        let tri_s = sanitize_tri(tris[gi], gi);
        let mk = LUT_MASK[tri_s];
        let one4 = (mk & 15) as u32;
        let gt1 = (mk >> 4) as u32;
        let nz4 = one4 | gt1;
        if nz4 == 0 {
            continue;
        }
        let w = if gt1 != 0 {
            let v = w2[wi] as u32;
            wi += 1;
            v
        } else {
            0
        };
        let len = if gi == PK_GROUPS - 1 { 3 } else { 4 };
        for j in 0..len {
            if (nz4 >> j) & 1 != 0 {
                let m = if (gt1 >> j) & 1 != 0 {
                    let rem = if w == 0 {
                        0
                    } else {
                        let v = rawbits::get(mag, om, w) as i32;
                        om += w as u64;
                        v
                    };
                    rem + 2
                } else {
                    1
                };
                let neg = rawbits::get(sgn, os, 1) as i32;
                os += 1;
                qb[ZIGZAG[1 + 4 * gi + j] as usize & 63] = if neg != 0 { -m } else { m };
            }
        }
    }
    (om, os, wi)
}

/// Fast hoisted-window portable unpack of one block-channel when `mag` has at
/// least 128 bytes of headroom (`om < mag_safe`) and `sgn` has at least 16
/// bytes of headroom (`os < sgn_safe`). Uses branchless `ONE_ONLY_VALS` LUT
/// for pure-ternary `{0, ±1}` groups (`gt1 == 0`) and a single 128-bit sign
/// window (max 63 signs/block < 121 available bits). Bit-identical to [`unpack_bc`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_bc_fast<const FULL: bool>(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    tris: &[u8],
    w2: &[u8],
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
) -> (u64, u64, usize) {
    let mut wi = 0usize;
    let mut mwin =
        u64::from_le_bytes(mag[(om >> 3) as usize..][..8].try_into().unwrap()) >> (om & 7);
    let mut mrem = 64 - (om & 7) as u32;
    let swin = u128::from_le_bytes(sgn[(os >> 3) as usize..][..16].try_into().unwrap()) >> (os & 7);
    let mut sbit = 0u32;

    for gi in 0..n {
        let tri_s = if FULL && gi == PK_GROUPS - 1 {
            sanitize_tri(tris[gi], gi)
        } else {
            (tris[gi] as usize).min(TRI_ALPHA - 1)
        };
        let mk = LUT_MASK[tri_s];
        if mk == 0 {
            continue;
        }
        let one4 = (mk & 15) as usize;
        let gt1 = (mk >> 4) as u32;
        if gt1 == 0 {
            let s4 = ((swin >> sbit) as usize) & 15;
            sbit += LUT_POP4[one4] as u32;
            let vals = ONE_ONLY_VALS[(one4 << 4) | s4];
            let base = 1 + 4 * gi;
            qb[ZIGZAG[base] as usize] = vals[0] as i32;
            qb[ZIGZAG[base + 1] as usize] = vals[1] as i32;
            qb[ZIGZAG[base + 2] as usize] = vals[2] as i32;
            if !FULL || gi != PK_GROUPS - 1 {
                qb[ZIGZAG[base + 3] as usize] = vals[3] as i32;
            }
            continue;
        }
        let w = w2[wi] as u32;
        wi += 1;
        let need = (LUT_CNT[tri_s] as u32) * w;
        if need > 57 {
            om += (64 - (om & 7) as u32 - mrem) as u64;
            os += sbit as u64;
            wi -= 1;
            return unpack_bc_from(mag, sgn, gi, n, tris, w2, wi, qb, om, os);
        }
        if need > mrem {
            om += (64 - (om & 7) as u32 - mrem) as u64;
            mwin =
                u64::from_le_bytes(mag[(om >> 3) as usize..][..8].try_into().unwrap()) >> (om & 7);
            mrem = 64 - (om & 7) as u32;
        }
        let mask = if w == 0 { 0 } else { (1u64 << w) - 1 };
        let nz4 = one4 | (gt1 as usize);
        let s4 = ((swin >> sbit) as usize) & 15;
        sbit += LUT_POP4[nz4] as u32;
        let dep = super::split_tables::DEP4[(nz4 << 4) | s4];
        let sh = LUT_SH[tri_s];
        let zz = super::split_tables::ZZG[gi];
        let m0 = if (gt1 & 1) != 0 {
            ((mwin & mask) as i32) + 2
        } else {
            (one4 & 1) as i32
        };
        let m1 = if (gt1 & 2) != 0 {
            (((mwin >> (w * ((sh >> 2) & 3) as u32)) & mask) as i32) + 2
        } else {
            ((one4 >> 1) & 1) as i32
        };
        let m2 = if (gt1 & 4) != 0 {
            (((mwin >> (w * ((sh >> 4) & 3) as u32)) & mask) as i32) + 2
        } else {
            ((one4 >> 2) & 1) as i32
        };
        let m3 = if (gt1 & 8) != 0 {
            (((mwin >> (w * ((sh >> 6) & 3) as u32)) & mask) as i32) + 2
        } else {
            ((one4 >> 3) & 1) as i32
        };
        mwin >>= need;
        mrem -= need;
        qb[zz[0] as usize & 63] = if (dep & 1) != 0 { -m0 } else { m0 };
        qb[zz[1] as usize & 63] = if (dep & 2) != 0 { -m1 } else { m1 };
        qb[zz[2] as usize & 63] = if (dep & 4) != 0 { -m2 } else { m2 };
        if !FULL || gi != PK_GROUPS - 1 {
            qb[zz[3] as usize & 63] = if (dep & 8) != 0 { -m3 } else { m3 };
        }
    }
    om += (64 - (om & 7) as u32 - mrem) as u64;
    os += sbit as u64;
    (om, os, wi)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn unpack_bc_from(
    mag: &[u8],
    sgn: &[u8],
    gi_start: usize,
    n: usize,
    tris: &[u8],
    w2: &[u8],
    mut wi: usize,
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
) -> (u64, u64, usize) {
    for gi in gi_start..n {
        let tri_s = sanitize_tri(tris[gi], gi);
        let mk = LUT_MASK[tri_s];
        let one4 = (mk & 15) as u32;
        let gt1 = (mk >> 4) as u32;
        let nz4 = one4 | gt1;
        if nz4 == 0 {
            continue;
        }
        let w = if gt1 != 0 {
            let v = w2[wi] as u32;
            wi += 1;
            v
        } else {
            0
        };
        let len = if gi == PK_GROUPS - 1 { 3 } else { 4 };
        for j in 0..len {
            if (nz4 >> j) & 1 != 0 {
                let m = if (gt1 >> j) & 1 != 0 {
                    let rem = if w == 0 {
                        0
                    } else {
                        let v = rawbits::get(mag, om, w) as i32;
                        om += w as u64;
                        v
                    };
                    rem + 2
                } else {
                    1
                };
                let neg = rawbits::get(sgn, os, 1) as i32;
                os += 1;
                qb[ZIGZAG[1 + 4 * gi + j] as usize & 63] = if neg != 0 { -m } else { m };
            }
        }
    }
    (om, os, wi)
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat `tris` and
/// `w2` into `q[..nbc * 64]` (must start zeroed). Returns `(om, os, ti_used, wi_used)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    tris: &[u8],
    w2: &[u8],
    q: &mut [i32],
    simd: bool,
    mut om: u64,
    mut os: u64,
) -> (u64, u64, usize, usize) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if simd
        && !crate::v1::force_scalar()
        && !crate::v1::force_avx2()
        && let Some(t) = <archmage::X64V4xToken as archmage::SimdToken>::summon()
    {
        return super::ternary_avx512::unpack_range(t, mag, sgn, nbc, counts, tris, w2, q, om, os);
    }
    #[cfg(target_arch = "x86_64")]
    if simd
        && !crate::v1::force_scalar()
        && let Some(t) = <archmage::X64V3Token as archmage::SimdToken>::summon()
    {
        return super::ternary_avx2::unpack_range(t, mag, sgn, nbc, counts, tris, w2, q, om, os);
    }
    #[cfg(target_arch = "aarch64")]
    if simd
        && !crate::v1::force_scalar()
        && let Some(t) = <archmage::NeonToken as archmage::SimdToken>::summon()
    {
        return super::ternary_neon::unpack_range(t, mag, sgn, nbc, counts, tris, w2, q, om, os);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if simd
        && !crate::v1::force_scalar()
        && let Some(t) = <archmage::Wasm128Token as archmage::SimdToken>::summon()
    {
        return super::ternary_wasm::unpack_range(t, mag, sgn, nbc, counts, tris, w2, q, om, os);
    }

    let mut ti = 0usize;
    let mut wi = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;
    let fast = simd && !crate::v1::force_scalar();
    for (bc, qb) in q[..nbc * 64].as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        let wi_used;
        if fast && om < mag_safe && os < sgn_safe {
            if n < PK_GROUPS {
                (om, os, wi_used) =
                    unpack_bc_fast::<false>(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            } else {
                (om, os, wi_used) =
                    unpack_bc_fast::<true>(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
            }
        } else {
            (om, os, wi_used) = unpack_bc(mag, sgn, n, &tris[ti..], &w2[wi..], qb, om, os);
        }
        ti += n;
        wi += wi_used;
    }
    (om, os, ti, wi)
}

/// Unpacks an entire stripe of `nblocks` blocks into zeroed `q`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack(
    mag: &[u8],
    sgn: &[u8],
    nblocks: usize,
    counts: &[u8],
    tris: &[u8],
    w2: &[u8],
    q: &mut [i32],
    simd: bool,
) -> Result<(), Error> {
    let nbc = nblocks * NCH;
    let (om, os, _, _) = unpack_range(mag, sgn, nbc, counts, tris, w2, q, simd, 0, 0);
    if om > mag.len() as u64 * 8 || os > sgn.len() as u64 * 8 {
        return Err(Error::Corrupt("ternary bit stream overrun"));
    }
    Ok(())
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    #[test]
    fn ternary_lengths_are_prefix_free_and_within_log10() {
        let mut s = 0x9E37_79B9u32;
        for case in 0..100 {
            let na = if case % 2 == 0 { TRI_ALPHA } else { WID_ALPHA };
            let max_log = if na == TRI_ALPHA { LOG_TRI } else { LOG };
            let tsize = 1u64 << max_log;
            let freq: Vec<u64> = (0..na)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    if s.is_multiple_of(5) {
                        0
                    } else {
                        (s >> (s % 22)) as u64
                    }
                })
                .collect();
            let l = lengths_max(&freq, max_log);
            assert!(l.iter().all(|&v| v as u32 <= max_log));
            let k: u64 = l
                .iter()
                .filter(|&&v| v > 0)
                .map(|&v| 1u64 << (max_log - v as u32))
                .sum();
            assert!(k > 0 && k <= tsize);
            for (i, &f) in freq.iter().enumerate() {
                if f > 0 {
                    assert!(l[i] > 0, "used symbol without code");
                }
            }
        }
    }

    #[test]
    fn ternary_unpack_matches_reference_across_widths_alignments_and_tiers() {
        let mut rng = 0xCAFE_BABE_1337_4242u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let nblocks = 128;
        let nbc = nblocks * NCH;
        let mut counts = vec![0u8; nbc];
        let mut tris = Vec::new();
        let mut w2 = Vec::new();
        let mut mag = vec![0u8; 65536];
        let mut sgn = vec![0u8; 8192];
        for b in &mut mag {
            *b = next() as u8;
        }
        for b in &mut sgn {
            *b = next() as u8;
        }

        // Cover counts 0..=17 (clamped to 16), all 81 tri values (including
        // corrupt tri >= 27 on gi == 15), and all residual widths 0..=22.
        for bc in 0..nbc {
            let c = match bc % 20 {
                0 => 0,
                1 => 1,
                2 => 16,
                3 => 17,
                k => (k % 16) as u8 + 1,
            };
            counts[bc] = c;
            let n = (c as usize).min(PK_GROUPS);
            for gi in 0..n {
                let raw_tri = if bc < 81 {
                    ((bc + gi * 7) % TRI_ALPHA) as u8
                } else {
                    (next() % TRI_ALPHA as u64) as u8
                };
                tris.push(raw_tri);
                let tri_s = sanitize_tri(raw_tri, gi);
                if (LUT_MASK[tri_s] >> 4) != 0 {
                    let w = if bc < 23 {
                        bc as u8
                    } else if bc < 46 {
                        ((bc + gi) % WID_ALPHA) as u8
                    } else {
                        match next() % 10 {
                            0..=3 => 0,
                            4..=6 => (1 + next() % 4) as u8,
                            7 | 8 => (5 + next() % 9) as u8,
                            _ => (14 + next() % 9) as u8,
                        }
                    };
                    w2.push(w);
                }
            }
        }
        let raw_tris_len = tris.len();
        let raw_w2_len = w2.len();
        tris.resize(raw_tris_len + PK_GROUPS, 0);
        w2.resize(raw_w2_len + PK_GROUPS, 0);

        // Reference scalar unpack.
        let mut expected = vec![0i32; nbc * 64];
        let (exp_om, exp_os, exp_ti, exp_wi) = unpack_range(
            &mag,
            &sgn,
            nbc,
            &counts,
            &tris,
            &w2,
            &mut expected,
            false,
            0,
            0,
        );
        assert_eq!(exp_ti, raw_tris_len);
        assert_eq!(exp_wi, raw_w2_len);

        let mag_exact = &mag[..(exp_om as usize).div_ceil(8)];
        let sgn_exact = &sgn[..(exp_os as usize).div_ceil(8)];

        // Scalar exact-length unpack.
        let mut q_scalar = vec![0i32; nbc * 64];
        unpack(
            mag_exact,
            sgn_exact,
            nblocks,
            &counts,
            &tris,
            &w2,
            &mut q_scalar,
            false,
        )
        .unwrap();
        assert_eq!(q_scalar, expected, "scalar ternary unpack mismatch");

        // Active SIMD dispatch.
        let mut q_simd = vec![0i32; nbc * 64];
        unpack(
            mag_exact,
            sgn_exact,
            nblocks,
            &counts,
            &tris,
            &w2,
            &mut q_simd,
            true,
        )
        .unwrap();
        assert_eq!(q_simd, expected, "SIMD ternary unpack mismatch");

        // Verify DC slot qb[0] is never overwritten.
        for bc in 0..nbc {
            assert_eq!(q_scalar[bc * 64], 0);
            assert_eq!(q_simd[bc * 64], 0);
        }

        // Chunked range unpack (fused stripe cursor).
        let mut q_chunked = vec![0i32; nbc * 64];
        let (mut om, mut os, mut ti, mut wi) = (0u64, 0u64, 0usize, 0usize);
        for chunk_start in (0..nbc).step_by(9) {
            let chunk_n = (nbc - chunk_start).min(9);
            let (ti_u, wi_u);
            (om, os, ti_u, wi_u) = unpack_range(
                mag_exact,
                sgn_exact,
                chunk_n,
                &counts[chunk_start..chunk_start + chunk_n],
                &tris[ti..],
                &w2[wi..],
                &mut q_chunked[chunk_start * 64..(chunk_start + chunk_n) * 64],
                true,
                om,
                os,
            );
            ti += ti_u;
            wi += wi_u;
        }
        assert_eq!((om, os, ti, wi), (exp_om, exp_os, raw_tris_len, raw_w2_len));
        assert_eq!(q_chunked, expected, "chunked ternary unpack mismatch");

        // Direct AVX-512 VBMI verification.
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(t) = <archmage::X64V4xToken as archmage::SimdToken>::summon() {
            let mut q_v4x = vec![0i32; nbc * 64];
            let (v_om, v_os, v_ti, v_wi) = super::super::ternary_avx512::unpack_range(
                t, mag_exact, sgn_exact, nbc, &counts, &tris, &w2, &mut q_v4x, 0, 0,
            );
            assert_eq!(
                (v_om, v_os, v_ti, v_wi),
                (exp_om, exp_os, raw_tris_len, raw_w2_len)
            );
            assert_eq!(q_v4x, expected, "avx512 ternary unpack mismatch");
        }

        // Overrun checks: truncating either stream by 1 byte must error.
        if !mag_exact.is_empty() {
            let mut q_err = vec![0i32; nbc * 64];
            assert!(
                unpack(
                    &mag_exact[..mag_exact.len() - 1],
                    sgn_exact,
                    nblocks,
                    &counts,
                    &tris,
                    &w2,
                    &mut q_err,
                    true,
                )
                .is_err()
            );
        }
        if !sgn_exact.is_empty() {
            let mut q_err = vec![0i32; nbc * 64];
            assert!(
                unpack(
                    mag_exact,
                    &sgn_exact[..sgn_exact.len() - 1],
                    nblocks,
                    &counts,
                    &tris,
                    &w2,
                    &mut q_err,
                    true,
                )
                .is_err()
            );
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn ternary_huf_end_to_end_matches_split_huf_across_modes_and_formats() {
        use crate::{
            Channels, Cicp, ImageInfo, ImageRef, ImiEncoderConfig, LossyColor, Metadata, SampleType,
        };

        // Textured odd-sized image (131x129) exercising edge blocks, gradients,
        // sharp edges (4x4), smooth sky (superblocks), and exact-block candidates.
        let (w, h) = (131usize, 129usize);
        let mut rgb8 = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let edge = ((x / 11 + y / 13) % 2 == 0) as u8 * 90;
                rgb8[i] = ((x * 3 + y) % 256) as u8 ^ edge;
                rgb8[i + 1] = ((x + y * 5) % 256) as u8;
                rgb8[i + 2] = ((x * 7 + y * 3) % 256) as u8;
            }
        }
        let info_rgb8 = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);

        // 1. Plain 8x8 XYB + QYbr, superblocks + 4x4 + exact blocks, column groups,
        //    and Display P3 U8: TernaryHuf decodes bit-identically to SplitHuf!
        let cases: &[(&str, ImageInfo, LossyColor, f32, Option<u32>)] = &[
            ("xyb-8x8", info_rgb8.clone(), LossyColor::Xyb, 5.0, None),
            ("qybr-8x8", info_rgb8.clone(), LossyColor::QYbr, 5.0, None),
            ("xyb-e7.5", info_rgb8.clone(), LossyColor::Xyb, 7.5, None),
            (
                "xyb-cols",
                info_rgb8.clone(),
                LossyColor::Xyb,
                7.5,
                Some(64),
            ),
            (
                "p3-u8",
                info_rgb8.clone().with_cicp(Cicp {
                    color_primaries: 12,
                    transfer_characteristics: 13,
                    matrix_coefficients: 0,
                    full_range: true,
                }),
                LossyColor::Xyb,
                7.5,
                None,
            ),
        ];
        for (label, info, color, effort, cols) in cases {
            let make = |entropy| {
                ImiEncoderConfig::lossy(72.0)
                    .with_effort(*effort)
                    .with_column_groups(*cols)
                    .tune_lossy(|t| {
                        t.color = *color;
                        t.entropy = entropy;
                        t.small_transforms = false;
                        t.adaptive_partitions = false;
                        t.exact_blocks = Some(0.0);
                    })
            };
            let split_bytes = make(coef::LossyEntropy::SplitHuf)
                .encode_samples(ImageRef::new(&rgb8, w * 3, info), &Metadata::default())
                .unwrap();
            let tern_bytes = make(coef::LossyEntropy::TernaryHuf)
                .encode_samples(ImageRef::new(&rgb8, w * 3, info), &Metadata::default())
                .unwrap();
            let mut dec_split = vec![0u8; rgb8.len()];
            let mut dec_tern = vec![0u8; rgb8.len()];
            crate::decode_into(&split_bytes, &mut dec_split, w * 3).unwrap();
            crate::decode_into(&tern_bytes, &mut dec_tern, w * 3).unwrap();
            assert_eq!(
                dec_tern, dec_split,
                "{label}: TernaryHuf pixels diverged from SplitHuf"
            );
            if *label == "xyb-8x8" {
                assert!(
                    tern_bytes.len() < split_bytes.len(),
                    "expected TernaryHuf ({}) < SplitHuf ({})",
                    tern_bytes.len(),
                    split_bytes.len()
                );
            }
        }

        // 2. HDR 16-bit PQ (Display P3 PQ16) roundtrip parity.
        let mut rgb16 = vec![0u8; w * h * 6];
        for (i, px) in rgb8.iter().enumerate() {
            let v = ((*px as u16) << 8) | (*px as u16);
            rgb16[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        let info_pq16 = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
            .with_cicp(Cicp {
                color_primaries: 12,
                transfer_characteristics: 16,
                matrix_coefficients: 0,
                full_range: true,
            });
        let make16 = |entropy| {
            ImiEncoderConfig::lossy(75.0)
                .with_effort(7.5)
                .tune_lossy(|t| {
                    t.color = LossyColor::Xyb;
                    t.entropy = entropy;
                    t.small_transforms = false;
                    t.adaptive_partitions = false;
                })
        };
        let s16 = make16(coef::LossyEntropy::SplitHuf)
            .encode_samples(
                ImageRef::new(&rgb16, w * 6, &info_pq16),
                &Metadata::default(),
            )
            .unwrap();
        let t16 = make16(coef::LossyEntropy::TernaryHuf)
            .encode_samples(
                ImageRef::new(&rgb16, w * 6, &info_pq16),
                &Metadata::default(),
            )
            .unwrap();
        let mut d_s16 = vec![0u8; rgb16.len()];
        let mut d_t16 = vec![0u8; rgb16.len()];
        crate::decode_into(&s16, &mut d_s16, w * 6).unwrap();
        crate::decode_into(&t16, &mut d_t16, w * 6).unwrap();
        assert_eq!(
            d_t16, d_s16,
            "HDR16-P3-PQ TernaryHuf pixels diverged from SplitHuf"
        );

        // 3. Corrupt table / truncated file never panics and returns Err.
        for cut in [0usize, 1, t16.len() / 2, t16.len() - 1] {
            let mut out = vec![0u8; rgb16.len()];
            assert!(crate::decode_into(&t16[..cut], &mut out, w * 6).is_err());
        }
        let bad_hdr = [0u8; 4];
        let mut br = BitReader::new(&bad_hdr);
        assert!(TernaryTables::read(&mut br, None).is_err());
    }
}
