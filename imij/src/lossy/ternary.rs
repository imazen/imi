//! Single-pass Quinary-Sparse Split-Huffman AC entropy (`ac_coder = 2`,
//! [`LossyEntropy::TernaryHuf`](super::coef::LossyEntropy::TernaryHuf), `QSH-144`).
//!
//! Uses 16 fixed 4-coefficient zigzag groups (`15 × 4 + 3 = 63`), 3 four-stream
//! interleaved 9-bit canonical Huffman sections (luma counts, chroma counts,
//! group symbols), and 108 group contexts mapped to at most 16 L1D-resident
//! 9-bit tables (`16 KiB`).
//!
//! Every coded group emits ONE symbol `s ∈ 0..144` whose magnitude bit-length
//! is 100% statically determined by `s` alone (enabling zero-fallback whole-block
//! SIMD across AVX-512 and NEON):
//! - `0..81`: exact quinary `{0, ±1, ±2}` (`base-3` digits -> `0` mag bits,
//!   `popcount(nz4)` sign bits). On group 15 (`len = 3`), lane 3 is forced `0` (`s % 27`).
//! - `81..102`: dense `SplitHuf`, `w = (s - 81) + 2 ∈ 2..=22` (`len * w` mag bits
//!   for `|v_j|`, `popcount(nz4)` sign bits).
//! - `102..123`: sparse-1 (`nz == 1`), `w = (s - 102) + 2 ∈ 2..=22` (`2 + w` mag bits:
//!   `2`-bit lane index `j` + `w`-bit `|v_j| - 1`, `1` sign bit; on group 15, `j == 3`
//!   emits zero and consumes `0` sign bits).
//! - `123..144`: sparse-2 (`nz == 2`), `w = (s - 123) + 2 ∈ 2..=22` (`len + 2 * w` mag
//!   bits: `len`-bit mask `nz4` + `2 * w` bits for `|v_j| - 1`; if `popcount(nz4) != 2`
//!   in a corrupt stream, emits zeros and consumes `0` sign bits).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "encode")]
use super::coef;
use super::coef::{NCH, PK_GROUPS};
use super::huf::{self, CHROMA_CTX, CLASSES, CNT_ALPHA, LUMA_CTX, STREAMS};
use super::rawbits;
#[cfg(feature = "encode")]
use super::rawbits::RawWriter;
use super::split_tables::{DEP4, ZZG};
use crate::Error;
use crate::bits::BitReader;
#[cfg(feature = "encode")]
use crate::bits::BitWriter;

/// Max code length for all QSH-144 Huffman tables (`1 << 9 = 512`).
pub(crate) const LOG: u32 = 9;
const TSIZE: usize = 1 << LOG;
const PER_REFILL: usize = 56 / LOG as usize;

/// Maximum tables per group (both exact powers of two for masked indexing).
pub(crate) const MAX_CNT_TABLES: usize = 8;
pub(crate) const MAX_SYM_TABLES: usize = 16;

/// Symbol ranges within the 144-symbol group alphabet.
pub(crate) const QUINARY_COUNT: usize = 81;
pub(crate) const DENSE_BASE: usize = 81;
pub(crate) const SPARSE1_BASE: usize = 102;
pub(crate) const SPARSE2_BASE: usize = 123;
pub(crate) const SYM_ALPHA: usize = 144;
/// Group symbol contexts (identical to SplitHuf's 108 width contexts).
pub(crate) const SYM_CTX: usize = huf::WID_CTX;

/// Decode LUTs for a [`TernaryTables`] model (`8 KiB` counts + `16 KiB` symbols).
pub(crate) struct TernaryDec {
    /// Count tables `0..n_cnt` (`8 × 512 × 2 B = 8 KiB`).
    pub(crate) cnt: Box<[u16; MAX_CNT_TABLES << LOG]>,
    /// Group symbol tables `0..n_sym` (`16 × 512 × 2 B = 16 KiB`, L1D-resident).
    pub(crate) sym: Box<[u16; MAX_SYM_TABLES << LOG]>,
}

/// Precomputed context-to-table lookup rows.
pub(crate) struct TernaryRows {
    /// `sym[c][l][gi]` -> group symbol table ID in `0..n_sym`.
    pub(crate) sym: [[[u8; PK_GROUPS]; PK_GROUPS + 1]; NCH],
}

impl TernaryRows {
    pub(crate) fn new(t: &TernaryTables) -> Self {
        let sym = core::array::from_fn(|c| {
            core::array::from_fn(|l| {
                core::array::from_fn(|gi| t.sym_map[huf::wid_ctx(c, gi, l as u32)])
            })
        });
        Self { sym }
    }
}

/// 128-byte LUT: for `s ∈ 0..81`, packs four 2-bit magnitudes (`d_j ∈ {0,1,2}`)
/// into one byte (`d0 | (d1 << 2) | (d2 << 4) | (d3 << 6)`). Entries `81..128`
/// are `0` so SIMD byte permutes naturally zero non-quinary lanes.
#[cfg(any(
    all(target_arch = "x86_64", feature = "avx512"),
    target_arch = "aarch64"
))]
pub(crate) const LUT_QPACK: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut s = 0usize;
    while s < QUINARY_COUNT {
        let d0 = (s % 3) as u8;
        let d1 = ((s / 3) % 3) as u8;
        let d2 = ((s / 9) % 3) as u8;
        let d3 = ((s / 27) % 3) as u8;
        t[s] = d0 | (d1 << 2) | (d2 << 4) | (d3 << 6);
        s += 1;
    }
    t
};

/// 16-byte LUT: first set lane index (`0..3`) for 4-bit masks with popcount == 2;
/// `0xFF` for all other masks.
pub(crate) const NZ2_J0: [u8; 16] = {
    let mut t = [0xFFu8; 16];
    let mut m = 0usize;
    while m < 16 {
        if (m as u32).count_ones() == 2 {
            t[m] = (m as u32).trailing_zeros() as u8;
        }
        m += 1;
    }
    t
};

/// 16-byte LUT: second set lane index (`0..3`) for 4-bit masks with popcount == 2;
/// `0xFF` for all other masks.
pub(crate) const NZ2_J1: [u8; 16] = {
    let mut t = [0xFFu8; 16];
    let mut m = 0usize;
    while m < 16 {
        if (m as u32).count_ones() == 2 {
            let m2 = m & (m - 1);
            t[m] = (m2 as u32).trailing_zeros() as u8;
        }
        m += 1;
    }
    t
};

/// 128-byte LUT: for `s ∈ 0..81`, 4-bit nonzero lane mask (`bit j` iff `d_j != 0`).
pub(crate) const LUT_NZ4: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut s = 0usize;
    while s < QUINARY_COUNT {
        let mut x = s;
        let mut nz = 0u8;
        let mut j = 0usize;
        while j < 4 {
            if x % 3 != 0 {
                nz |= 1 << j;
            }
            x /= 3;
            j += 1;
        }
        t[s] = nz;
        s += 1;
    }
    t
};

/// 324-byte LUT: for `s ∈ 0..81`, the four unsigned magnitudes `[|v0|..|v3|] ∈ {0,1,2}`.
pub(crate) const LUT_MAG4: [[i8; 4]; QUINARY_COUNT] = {
    let mut t = [[0i8; 4]; QUINARY_COUNT];
    let mut s = 0usize;
    while s < QUINARY_COUNT {
        t[s] = [
            (s % 3) as i8,
            ((s / 3) % 3) as i8,
            ((s / 9) % 3) as i8,
            ((s / 27) % 3) as i8,
        ];
        s += 1;
    }
    t
};

/// 81-byte LUT: for `s ∈ 0..81`, number of nonzero lanes (`0..=4`).
pub(crate) const LUT_NZCNT: [u8; QUINARY_COUNT] = {
    let mut t = [0u8; QUINARY_COUNT];
    let mut s = 0usize;
    while s < QUINARY_COUNT {
        let mut x = s;
        let mut c = 0u8;
        let mut j = 0usize;
        while j < 4 {
            if x % 3 != 0 {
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

/// 5 KiB branchless LUT for quinary `{0, ±1, ±2}` groups (`s < 81`):
/// `QUINARY_VALS[(s << 4) | s4]` directly returns the four signed coefficients
/// in zigzag order with zero `DEP4` or conditional negation.
static QUINARY_VALS: [[i8; 4]; QUINARY_COUNT * 16] = {
    let mut t = [[0i8; 4]; QUINARY_COUNT * 16];
    let mut s = 0usize;
    while s < QUINARY_COUNT {
        let m = [
            (s % 3) as i8,
            ((s / 3) % 3) as i8,
            ((s / 9) % 3) as i8,
            ((s / 27) % 3) as i8,
        ];
        let mut s4 = 0usize;
        while s4 < 16 {
            let mut sb = 0usize;
            let mut j = 0usize;
            while j < 4 {
                if m[j] != 0 {
                    let neg = (s4 >> sb) & 1 != 0;
                    t[(s << 4) | s4][j] = if neg { -m[j] } else { m[j] };
                    sb += 1;
                }
                j += 1;
            }
            s4 += 1;
        }
        s += 1;
    }
    t
};

/// Popcount of 4-bit masks `0..16`.
const LUT_POP4: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// Sanitize a group symbol for group `gi`: clamp to `< SYM_ALPHA` and force
/// lane 3 to `0` for quinary symbols (`s < 81`) on group 15 (`gi == 15`).
#[inline(always)]
pub(crate) fn sanitize_sym(sym: u8, gi: usize) -> usize {
    let s = (sym as usize).min(SYM_ALPHA - 1);
    if gi == PK_GROUPS - 1 && (27..QUINARY_COUNT).contains(&s) {
        s % 27
    } else {
        s
    }
}

/// Deterministic QSH-144 group symbol classifier matching `collect_stripe`:
/// returns `(sym, nz_count, mag_bits)`.
#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn classify_group(q: &[i32], gi: usize) -> (u8, u32, u32) {
    let len = coef::pk_len(gi) as u32;
    let mut max_v = 0u32;
    let mut max_m1 = 0u32;
    let mut nz = 0u32;
    let mut tri = 0u8;
    let mut mul = 1u8;
    let zz = ZZG[gi];
    for j in 0..len as usize {
        let a = q[zz[j] as usize].unsigned_abs();
        if a != 0 {
            nz += 1;
            if a > max_v {
                max_v = a;
            }
            let m1 = a - 1;
            if m1 > max_m1 {
                max_m1 = m1;
            }
            if a <= 2 {
                tri += (a as u8) * mul;
            }
        }
        mul *= 3;
    }
    if max_v <= 2 {
        return (tri, nz, 0);
    }
    let w_d = (32 - max_v.leading_zeros()).clamp(2, 22);
    let bits_d = len * w_d;
    if nz == 1 {
        let w_s = (32 - max_m1.leading_zeros()).clamp(2, 22);
        let bits_s1 = 2 + w_s;
        if bits_s1 < bits_d {
            return ((SPARSE1_BASE as u32 + (w_s - 2)) as u8, 1, bits_s1);
        }
    } else if nz == 2 {
        let w_s = (32 - max_m1.leading_zeros()).clamp(2, 22);
        let bits_s2 = len + 2 * w_s;
        if bits_s2 < bits_d {
            return ((SPARSE2_BASE as u32 + (w_s - 2)) as u8, 2, bits_s2);
        }
    }
    ((DENSE_BASE as u32 + (w_d - 2)) as u8, nz, bits_d)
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

/// Huffman tables and context maps for [`LossyEntropy::TernaryHuf`] (`QSH-144`).
#[derive(Clone)]
pub(crate) struct TernaryTables {
    /// Count tables (`0..n_cnt`, 17 symbols, max 9b).
    pub cnt_lens: Vec<Vec<u8>>,
    /// Group symbol tables (`0..n_sym`, 144 symbols, max 9b).
    pub sym_lens: Vec<Vec<u8>>,
    /// Optional seed selectors for count tables when `bank_id != 0`.
    #[cfg_attr(not(feature = "encode"), allow(dead_code))]
    pub seeds: Option<(&'static crate::seeds::Bank, Vec<Option<u8>>)>,
    /// Context -> count table ID in `0..n_cnt`.
    pub luma_map: [u8; LUMA_CTX],
    pub chroma_map: [u8; CHROMA_CTX],
    /// Context -> symbol table ID in `0..n_sym`.
    pub sym_map: [u8; SYM_CTX],
}

impl TernaryTables {
    /// Build tables from per-context histograms.
    #[cfg(feature = "encode")]
    pub(crate) fn build(
        luma: &[Vec<u64>],
        chroma: &[Vec<u64>],
        sym: &[Vec<u64>],
        effort: crate::effort::Effort,
        bank: Option<&'static crate::seeds::Bank>,
    ) -> (TernaryTables, Option<TernaryTables>) {
        let effort = effort.table_search();
        let passes = effort.budget(8);
        let kc = effort.budget(MAX_CNT_TABLES).clamp(1, MAX_CNT_TABLES);
        let ks = effort.budget(MAX_SYM_TABLES).clamp(1, MAX_SYM_TABLES);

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

        let pick_group = |hists: &[Vec<u64>],
                          max_k: usize,
                          alpha: usize,
                          candidates: &[usize]|
         -> (Vec<u8>, Vec<Vec<u8>>) {
            let mut best: Option<(u64, Vec<u8>, Vec<Vec<u8>>)> = None;
            let mut cands: Vec<usize> = candidates.iter().copied().filter(|&k| k < max_k).collect();
            cands.push(max_k);
            for k in cands {
                let (m, merged) = group_hists(hists, k);
                let lens: Vec<Vec<u8>> = merged.iter().map(|h| lengths_max(h, LOG)).collect();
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
            pick_group(&cnt, kc, CNT_ALPHA, &[1, 2, 4])
        } else {
            let (m, merged) = group_hists(&cnt, kc);
            let l: Vec<Vec<u8>> = merged.iter().map(|h| lengths_max(h, LOG)).collect();
            (m, l)
        };
        let sym_total: u64 = sym.iter().flat_map(|h| h.iter()).sum();
        let (smap, sym_lens) = if sym_total < 65536 {
            pick_group(sym, ks, SYM_ALPHA, &[1, 2, 4, 8, 12])
        } else {
            let (m, merged) = group_hists(sym, ks);
            let l: Vec<Vec<u8>> = merged.iter().map(|h| lengths_max(h, LOG)).collect();
            (m, l)
        };

        let t = TernaryTables {
            cnt_lens,
            sym_lens,
            seeds: None,
            luma_map: core::array::from_fn(|i| cmap[i]),
            chroma_map: core::array::from_fn(|i| cmap[LUMA_CTX + i]),
            sym_map: core::array::from_fn(|i| smap[i]),
        };
        let _ = bank;
        (t, None)
    }

    #[cfg(feature = "encode")]
    pub(crate) fn write(&self, w: &mut BitWriter) {
        w.put(self.cnt_lens.len() as u32, 8);
        w.put(self.sym_lens.len() as u32, 8);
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
        for l in &self.sym_lens {
            for &v in l {
                w.put(v as u32, 4);
            }
        }
        for &t in self.luma_map.iter().chain(&self.chroma_map) {
            w.put(t as u32, 4);
        }
        for &t in &self.sym_map {
            w.put(t as u32, 4);
        }
    }

    /// Parse model definition blob.
    pub(crate) fn read(
        r: &mut BitReader<'_>,
        bank: Option<&'static crate::seeds::Bank>,
    ) -> Result<TernaryTables, Error> {
        let n_cnt = r.read_refill(8) as usize;
        let n_sym = r.read_refill(8) as usize;
        if n_cnt == 0 || n_sym == 0 || n_cnt > MAX_CNT_TABLES || n_sym > MAX_SYM_TABLES {
            return Err(Error::Corrupt("bad ternary Huffman table count"));
        }
        let check_lens = |l: &[u8]| -> Result<(), Error> {
            let tsize = 1u64 << LOG;
            let kraft: u64 = l
                .iter()
                .filter(|&&v| v > 0)
                .map(|&v| tsize >> v.min(LOG as u8 + 1))
                .sum();
            if l.iter().any(|&v| v as u32 > LOG) || kraft == 0 || kraft > tsize {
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
            check_lens(&l)?;
            cnt_lens.push(l);
        }
        let mut sym_lens = Vec::with_capacity(n_sym);
        for _ in 0..n_sym {
            let l: Vec<u8> = (0..SYM_ALPHA).map(|_| r.read_refill(4) as u8).collect();
            check_lens(&l)?;
            sym_lens.push(l);
        }
        let mut cmap = [0u8; LUMA_CTX + CHROMA_CTX];
        for v in cmap.iter_mut() {
            *v = r.read_refill(4) as u8;
            if *v as usize >= n_cnt {
                return Err(Error::Corrupt("bad ternary count context map"));
            }
        }
        let mut sym_map = [0u8; SYM_CTX];
        for v in sym_map.iter_mut() {
            *v = r.read_refill(4) as u8;
            if *v as usize >= n_sym {
                return Err(Error::Corrupt("bad ternary symbol context map"));
            }
        }
        if r.overrun() {
            return Err(Error::Corrupt("truncated ternary Huffman tables"));
        }
        Ok(TernaryTables {
            cnt_lens,
            sym_lens,
            seeds: bank.map(|b| (b, sel)),
            luma_map: core::array::from_fn(|i| cmap[i]),
            chroma_map: core::array::from_fn(|i| cmap[LUMA_CTX + i]),
            sym_map,
        })
    }

    /// Build canonical decode lookup tables (`8 KiB` counts + `16 KiB` symbols).
    pub(crate) fn dec(&self) -> TernaryDec {
        let mut cnt: Box<[u16; MAX_CNT_TABLES << LOG]> = vec![LOG as u16; MAX_CNT_TABLES << LOG]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        for (t, len) in self.cnt_lens.iter().enumerate() {
            let code = codes(len);
            for (s, &l) in len.iter().enumerate() {
                let l = l as u32;
                if l == 0 {
                    continue;
                }
                for k in 0..1usize << (LOG - l) {
                    cnt[(t << LOG) | code[s] as usize | (k << l)] = l as u16 | (s as u16) << 8;
                }
            }
        }
        let mut sym: Box<[u16; MAX_SYM_TABLES << LOG]> = vec![LOG as u16; MAX_SYM_TABLES << LOG]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        for (t, len) in self.sym_lens.iter().enumerate() {
            let code = codes(len);
            for (s, &l) in len.iter().enumerate() {
                let l = l as u32;
                if l == 0 {
                    continue;
                }
                for k in 0..1usize << (LOG - l) {
                    sym[(t << LOG) | code[s] as usize | (k << l)] = l as u16 | (s as u16) << 8;
                }
            }
        }
        TernaryDec { cnt, sym }
    }

    #[cfg(feature = "encode")]
    pub(crate) fn encoder(&self) -> Encoder<'_> {
        let cnt_codes = self.cnt_lens.iter().map(|l| codes(l)).collect();
        let sym_codes = self.sym_lens.iter().map(|l| codes(l)).collect();
        Encoder {
            tables: self,
            cnt_codes,
            sym_codes,
        }
    }
}

// ---- encoder --------------------------------------------------------------

#[cfg(feature = "encode")]
#[derive(Default)]
pub(crate) struct TernarySyms {
    pub luma: Vec<(u8, u8)>,
    pub chroma: Vec<(u8, u8)>,
    pub sym: Vec<(u8, u8)>,
}

#[cfg(feature = "encode")]
pub(crate) struct TernaryStripe {
    pub symbols: TernarySyms,
    pub magnitudes: Vec<u8>,
    pub signs: Vec<u8>,
}

/// Collects QSH-144 symbols, raw magnitudes, and sign bits for one stripe in a
/// single pass.
#[cfg(feature = "encode")]
pub(crate) fn collect_stripe(q: &[i32], nblocks: usize) -> TernaryStripe {
    let nbc = nblocks * NCH;
    let mut counts = vec![0u8; nbc];
    let mut syms = TernarySyms {
        luma: Vec::with_capacity(nblocks),
        chroma: Vec::with_capacity(2 * nblocks),
        sym: Vec::with_capacity(nblocks * 8),
    };
    let mut mag_w = RawWriter::default();
    let mut sgn_w = RawWriter::default();

    for bc in 0..nbc {
        let qb = &q[bc * 64..bc * 64 + 64];
        let mut last = 0usize;
        for gi in (0..PK_GROUPS).rev() {
            let len = coef::pk_len(gi);
            let zz = ZZG[gi];
            let mut any = false;
            for j in 0..len {
                if qb[zz[j] as usize] != 0 {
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
    for b in 0..nblocks {
        let cl = huf::class(counts[b * NCH] as u32);
        for c in 1..NCH {
            syms.chroma
                .push((((c - 1) * CLASSES + cl) as u8, counts[b * NCH + c]));
        }
    }

    for b in 0..nblocks {
        let ln = counts[b * NCH] as u32;
        for c in 0..NCH {
            let bc = b * NCH + c;
            let n = counts[bc] as usize;
            let l = if c == 0 { n as u32 } else { ln };
            let qb = &q[bc * 64..bc * 64 + 64];
            for gi in 0..n {
                let len = coef::pk_len(gi);
                let zz = ZZG[gi];
                let mut av = [0u32; 4];
                let mut max_v = 0u32;
                let mut max_m1 = 0u32;
                let mut nz_mask = 0u32;
                let mut nz_cnt = 0u32;
                let mut sgn_bits = 0u32;
                let mut tri = 0u8;
                let mut mul = 1u8;
                let mut only_j = 0u32;
                for j in 0..len {
                    let v = qb[zz[j] as usize];
                    if v != 0 {
                        let a = v.unsigned_abs();
                        av[j] = a;
                        only_j = j as u32;
                        if a > max_v {
                            max_v = a;
                        }
                        let m1 = a - 1;
                        if m1 > max_m1 {
                            max_m1 = m1;
                        }
                        nz_mask |= 1 << j;
                        if v < 0 {
                            sgn_bits |= 1 << nz_cnt;
                        }
                        nz_cnt += 1;
                        if a <= 2 {
                            tri += (a as u8) * mul;
                        }
                    }
                    mul *= 3;
                }
                let ctx = huf::wid_ctx(c, gi, l) as u8;
                if max_v <= 2 {
                    syms.sym.push((ctx, tri));
                } else {
                    let w_d = (32 - max_v.leading_zeros()).clamp(2, 22);
                    let len_u32 = len as u32;
                    let bits_d = len_u32 * w_d;
                    if nz_cnt == 1 {
                        let w_s = (32 - max_m1.leading_zeros()).clamp(2, 22);
                        if 2 + w_s < bits_d {
                            syms.sym
                                .push((ctx, (SPARSE1_BASE as u32 + (w_s - 2)) as u8));
                            mag_w.put(only_j, 2);
                            mag_w.put(av[only_j as usize] - 1, w_s);
                        } else {
                            syms.sym.push((ctx, (DENSE_BASE as u32 + (w_d - 2)) as u8));
                            for j in 0..len {
                                mag_w.put(av[j], w_d);
                            }
                        }
                    } else if nz_cnt == 2 {
                        let w_s = (32 - max_m1.leading_zeros()).clamp(2, 22);
                        if len_u32 + 2 * w_s < bits_d {
                            syms.sym
                                .push((ctx, (SPARSE2_BASE as u32 + (w_s - 2)) as u8));
                            mag_w.put(nz_mask, len_u32);
                            for j in 0..len {
                                if av[j] != 0 {
                                    mag_w.put(av[j] - 1, w_s);
                                }
                            }
                        } else {
                            syms.sym.push((ctx, (DENSE_BASE as u32 + (w_d - 2)) as u8));
                            for j in 0..len {
                                mag_w.put(av[j], w_d);
                            }
                        }
                    } else {
                        syms.sym.push((ctx, (DENSE_BASE as u32 + (w_d - 2)) as u8));
                        for j in 0..len {
                            mag_w.put(av[j], w_d);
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
    cnt_codes: Vec<Vec<u32>>,
    sym_codes: Vec<Vec<u32>>,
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

    /// Encode one stripe's 3 Huffman sections + magnitude + sign streams.
    pub(crate) fn encode_stripe(&self, stripe: &TernaryStripe) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            stripe.magnitudes.len() + stripe.signs.len() + stripe.symbols.sym.len() + 64,
        );
        let mut sec = Vec::with_capacity(stripe.symbols.sym.len() / 2 + 32);

        sec.clear();
        Self::encode_section_with(
            &stripe.symbols.luma,
            &self.tables.luma_map,
            &self.tables.cnt_lens,
            &self.cnt_codes,
            &mut sec,
        );
        crate::put_varint(&mut out, sec.len() as u64);
        out.extend_from_slice(&sec);

        sec.clear();
        Self::encode_section_with(
            &stripe.symbols.chroma,
            &self.tables.chroma_map,
            &self.tables.cnt_lens,
            &self.cnt_codes,
            &mut sec,
        );
        crate::put_varint(&mut out, sec.len() as u64);
        out.extend_from_slice(&sec);

        sec.clear();
        Self::encode_section_with(
            &stripe.symbols.sym,
            &self.tables.sym_map,
            &self.tables.sym_lens,
            &self.sym_codes,
            &mut sec,
        );
        crate::put_varint(&mut out, sec.len() as u64);
        out.extend_from_slice(&sec);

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
fn sym_cnt(dec: &[u16; MAX_CNT_TABLES << LOG], t: usize, c: &mut u64) -> u8 {
    let e = dec[((t << LOG) | (*c as usize & (TSIZE - 1))) & ((MAX_CNT_TABLES << LOG) - 1)];
    *c = c.wrapping_shr(e as u32 & 15);
    (e >> 8) as u8
}

#[inline(always)]
fn sym_grp(dec: &[u16; MAX_SYM_TABLES << LOG], t: usize, c: &mut u64) -> u8 {
    let e = dec[((t << LOG) | (*c as usize & (TSIZE - 1))) & ((MAX_SYM_TABLES << LOG) - 1)];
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
fn decode_static_cnt(
    dec: &[u16; MAX_CNT_TABLES << LOG],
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
                    d[i][k] = sym_cnt(dec, t[i][k] as usize, &mut c[i]);
                }
            }
        }
    }
    for i in 0..STREAMS {
        for j in m..parts[i].len() {
            refill(streams[i], &mut c[i], &mut p[i]);
            parts[i][j] = sym_cnt(dec, tparts[i][j] as usize, &mut c[i]);
        }
    }
    core::array::from_fn(|i| (c[i], p[i]))
}

#[archmage::autoversion]
fn decode_static_sym(
    dec: &[u16; MAX_SYM_TABLES << LOG],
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
                    d[i][k] = sym_grp(dec, t[i][k] as usize, &mut c[i]);
                }
            }
        }
    }
    for i in 0..STREAMS {
        for j in m..parts[i].len() {
            refill(streams[i], &mut c[i], &mut p[i]);
            parts[i][j] = sym_grp(dec, tparts[i][j] as usize, &mut c[i]);
        }
    }
    core::array::from_fn(|i| (c[i], p[i]))
}

#[archmage::autoversion]
fn decode_luma(
    dec: &[u16; MAX_CNT_TABLES << LOG],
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
                    prev[i] = sym_cnt(dec, t, &mut c[i]);
                    d[i][k] = prev[i];
                }
            }
        }
    }
    for i in 0..STREAMS {
        for j in m..parts[i].len() {
            refill(streams[i], &mut c[i], &mut p[i]);
            let t = tab[huf::class(prev[i] as u32) & 7] as usize;
            prev[i] = sym_cnt(dec, t, &mut c[i]);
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
    pub(crate) syms: Vec<u8>,
}

impl Scratch {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.luma
            .capacity()
            .saturating_add(self.chroma.capacity())
            .saturating_add(self.tids.capacity())
            .saturating_add(self.syms.capacity())
    }
}

/// Decodes the three 9-bit Huffman sections of a [`LossyEntropy::TernaryHuf`]
/// (`QSH-144`) unit into `counts[..nblocks*3]` and flat packed `sc.syms`
/// (`sum(counts) + 16` zero-padded). Single pass, zero `w2` stream.
pub(crate) fn decode_side(
    t: &TernaryTables,
    dec: &TernaryDec,
    rows: &TernaryRows,
    sections: [&[u8]; 3],
    nblocks: usize,
    counts: &mut [u8],
    sc: &mut Scratch,
) -> Result<(), Error> {
    let check = |s: &[&[u8]; STREAMS], st: &[(u64, usize); STREAMS]| -> Result<(), Error> {
        for i in 0..STREAMS {
            check_end(s[i], st[i].0, st[i].1)?;
        }
        Ok(())
    };
    let s = section_streams(sections[0])?;
    sc.luma.clear();
    sc.luma.resize(nblocks, 0);
    let st = decode_luma(&dec.cnt, &t.luma_map, s, &mut sc.luma);
    check(&s, &st)?;

    sc.tids.clear();
    for &n in &sc.luma {
        let cl = huf::class(n as u32);
        sc.tids
            .extend_from_slice(&[t.chroma_map[cl], t.chroma_map[CLASSES + cl]]);
    }
    let s = section_streams(sections[1])?;
    sc.chroma.clear();
    sc.chroma.resize(2 * nblocks, 0);
    let st = decode_static_cnt(&dec.cnt, &sc.tids, s, &mut sc.chroma);
    check(&s, &st)?;
    for b in 0..nblocks {
        counts[b * NCH] = sc.luma[b];
        counts[b * NCH + 1] = sc.chroma[2 * b];
        counts[b * NCH + 2] = sc.chroma[2 * b + 1];
    }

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
            *dst = rows.sym[c][l];
            off += n;
        }
    }
    let s = section_streams(sections[2])?;
    let slen = total + PK_GROUPS;
    if sc.syms.len() < slen {
        super::decode::recon::resize_fallible(&mut sc.syms, slen, 0)?;
    }
    sc.syms[total..slen].fill(0);
    let st = decode_static_sym(&dec.sym, &sc.tids, s, &mut sc.syms[..total]);
    check(&s, &st)?;
    Ok(())
}

/// Scalar/reference unpack of one block-channel (`n <= 16` groups) from flat
/// `syms[..n]`. Returns updated `(om, os)`. Requires `qb` to start zeroed.
#[inline(always)]
pub(crate) fn unpack_bc(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    syms: &[u8],
    qb: &mut [i32; 64],
    om: u64,
    os: u64,
) -> (u64, u64) {
    unpack_bc_from(mag, sgn, 0, n, syms, qb, om, os)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_bc_from(
    mag: &[u8],
    sgn: &[u8],
    gi_start: usize,
    n: usize,
    syms: &[u8],
    qb: &mut [i32; 64],
    mut om: u64,
    mut os: u64,
) -> (u64, u64) {
    for gi in gi_start..n {
        let s = sanitize_sym(syms[gi], gi);
        let last = gi == PK_GROUPS - 1;
        let len = if last { 3usize } else { 4usize };
        let zz = ZZG[gi];
        if s < QUINARY_COUNT {
            let nz4 = LUT_NZ4[s] as u32;
            if nz4 == 0 {
                continue;
            }
            let mags = LUT_MAG4[s];
            for j in 0..len {
                let m = mags[j] as i32;
                if m != 0 {
                    let neg = rawbits::get(sgn, os, 1) as i32;
                    os += 1;
                    qb[zz[j] as usize & 63] = if neg != 0 { -m } else { m };
                }
            }
        } else if s < SPARSE1_BASE {
            let w = (s - DENSE_BASE + 2) as u32;
            let field = len as u32 * w;
            let mask = (1u64 << w) - 1;
            let m: [u32; 4] = if field <= 57 {
                let f = rawbits::get(mag, om, field);
                core::array::from_fn(|j| {
                    if j < len {
                        ((f >> (j as u32 * w)) & mask) as u32
                    } else {
                        0
                    }
                })
            } else {
                core::array::from_fn(|j| {
                    if j < len {
                        rawbits::get(mag, om + (j as u32 * w) as u64, w) as u32
                    } else {
                        0
                    }
                })
            };
            om += field as u64;
            for j in 0..len {
                let v = m[j] as i32;
                if v != 0 {
                    let neg = rawbits::get(sgn, os, 1) as i32;
                    os += 1;
                    qb[zz[j] as usize & 63] = if neg != 0 { -v } else { v };
                }
            }
        } else if s < SPARSE2_BASE {
            let w = (s - SPARSE1_BASE + 2) as u32;
            let j = rawbits::get(mag, om, 2) as usize;
            let m = (rawbits::get(mag, om + 2, w) as i32) + 1;
            om += (2 + w) as u64;
            if j < len {
                let neg = rawbits::get(sgn, os, 1) as i32;
                os += 1;
                qb[zz[j] as usize & 63] = if neg != 0 { -m } else { m };
            }
        } else {
            let w = (s - SPARSE2_BASE + 2) as u32;
            let nz4 = rawbits::get(mag, om, len as u32) as usize;
            let m0 = (rawbits::get(mag, om + len as u64, w) as i32) + 1;
            let m1 = (rawbits::get(mag, om + len as u64 + w as u64, w) as i32) + 1;
            om += (len as u32 + 2 * w) as u64;
            let j0 = NZ2_J0[nz4 & 15] as usize;
            let j1 = NZ2_J1[nz4 & 15] as usize;
            if j0 < len && j1 < len {
                let neg0 = rawbits::get(sgn, os, 1) as i32;
                let neg1 = rawbits::get(sgn, os + 1, 1) as i32;
                os += 2;
                qb[zz[j0] as usize & 63] = if neg0 != 0 { -m0 } else { m0 };
                qb[zz[j1] as usize & 63] = if neg1 != 0 { -m1 } else { m1 };
            }
        }
    }
    (om, os)
}

/// Fast hoisted-window portable unpack of one block-channel when `mag` has at
/// least 128 bytes of headroom (`om < mag_safe`) and `sgn` has at least 16
/// bytes of headroom (`os < sgn_safe`). Bit-identical to [`unpack_bc`].
#[inline(always)]
pub(crate) fn unpack_bc_fast<const FULL: bool>(
    mag: &[u8],
    sgn: &[u8],
    n: usize,
    syms: &[u8],
    qb: &mut [i32; 64],
    mut om: u64,
    os: u64,
) -> (u64, u64) {
    let sb = (os >> 3) as usize;
    let mut sbits = (u128::from_le_bytes(sgn[sb..sb + 16].try_into().unwrap()) >> (os & 7)) as u64;
    let mut nz_total = 0u64;

    for gi in 0..n {
        let raw = syms[gi];
        if raw == 0 {
            continue;
        }
        let last = FULL && gi == PK_GROUPS - 1;
        let zz = ZZG[gi];
        let s = if last && (27..QUINARY_COUNT).contains(&(raw as usize)) {
            (raw as usize) % 27
        } else {
            (raw as usize).min(SYM_ALPHA - 1)
        };

        if s < QUINARY_COUNT {
            let nz = LUT_NZCNT[s] as u64;
            if nz == 0 {
                continue;
            }
            let v = QUINARY_VALS[(s << 4) | ((sbits as usize) & 15)];
            sbits >>= nz;
            nz_total += nz;
            qb[zz[0] as usize & 63] = v[0] as i32;
            qb[zz[1] as usize & 63] = v[1] as i32;
            qb[zz[2] as usize & 63] = v[2] as i32;
            if !last {
                qb[zz[3] as usize & 63] = v[3] as i32;
            }
            continue;
        }

        let len = if last { 3u32 } else { 4u32 };
        let mb = (om >> 3) as usize;
        let win = u64::from_le_bytes(mag[mb..mb + 8].try_into().unwrap()) >> (om & 7);

        if s < SPARSE1_BASE {
            let w = (s - DENSE_BASE + 2) as u32;
            let field = len * w;
            if field > 57 {
                return unpack_bc_from(mag, sgn, gi, n, syms, qb, om, os + nz_total);
            }
            om += field as u64;
            let mask = (1u64 << w) - 1;
            let m0 = (win & mask) as u32;
            let m1 = ((win >> w) & mask) as u32;
            let m2 = ((win >> (2 * w)) & mask) as u32;
            let m3 = if last {
                0
            } else {
                ((win >> (3 * w)) & mask) as u32
            };
            let nzm = (usize::from(m0 != 0))
                | (usize::from(m1 != 0) << 1)
                | (usize::from(m2 != 0) << 2)
                | (usize::from(m3 != 0) << 3);
            let nz = LUT_POP4[nzm] as u64;
            let dep = DEP4[(nzm << 4) | ((sbits as usize) & 15)];
            sbits >>= nz;
            nz_total += nz;
            qb[zz[0] as usize & 63] = if (dep & 1) != 0 {
                -(m0 as i32)
            } else {
                m0 as i32
            };
            qb[zz[1] as usize & 63] = if (dep & 2) != 0 {
                -(m1 as i32)
            } else {
                m1 as i32
            };
            qb[zz[2] as usize & 63] = if (dep & 4) != 0 {
                -(m2 as i32)
            } else {
                m2 as i32
            };
            if !last {
                qb[zz[3] as usize & 63] = if (dep & 8) != 0 {
                    -(m3 as i32)
                } else {
                    m3 as i32
                };
            }
        } else if s < SPARSE2_BASE {
            let w = (s - SPARSE1_BASE + 2) as u32;
            om += (2 + w) as u64;
            let j = (win & 3) as usize;
            if !last || j < 3 {
                let m = (((win >> 2) & ((1u64 << w) - 1)) as i32) + 1;
                let neg = (sbits & 1) as i32;
                sbits >>= 1;
                nz_total += 1;
                qb[zz[j] as usize & 63] = if neg != 0 { -m } else { m };
            }
        } else {
            let w = (s - SPARSE2_BASE + 2) as u32;
            om += (len + 2 * w) as u64;
            let nz4 = (win as usize) & if last { 7 } else { 15 };
            let j0 = NZ2_J0[nz4] as usize;
            let j1 = NZ2_J1[nz4] as usize;
            if j0 < 4 {
                let mask = (1u64 << w) - 1;
                let cur = win >> len;
                let m0 = ((cur & mask) as i32) + 1;
                let m1 = (((cur >> w) & mask) as i32) + 1;
                let neg0 = (sbits & 1) as i32;
                let neg1 = ((sbits >> 1) & 1) as i32;
                sbits >>= 2;
                nz_total += 2;
                qb[zz[j0] as usize & 63] = if neg0 != 0 { -m0 } else { m0 };
                qb[zz[j1] as usize & 63] = if neg1 != 0 { -m1 } else { m1 };
            }
        }
    }
    (om, os + nz_total)
}

/// Unpacks `nbc` block-channels starting at `(om, os)` from flat `syms` into
/// `q[..nbc * 64]` (must start zeroed). Returns `(om, os, si_used)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_range(
    mag: &[u8],
    sgn: &[u8],
    nbc: usize,
    counts: &[u8],
    syms: &[u8],
    q: &mut [i32],
    simd: bool,
    mut om: u64,
    mut os: u64,
) -> (u64, u64, usize) {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if simd
        && !crate::v1::force_scalar()
        && !crate::v1::force_avx2()
        && let Some(t) = <archmage::X64V4xToken as archmage::SimdToken>::summon()
    {
        return super::ternary_avx512::unpack_range(t, mag, sgn, nbc, counts, syms, q, om, os);
    }
    #[cfg(target_arch = "x86_64")]
    if simd
        && !crate::v1::force_scalar()
        && let Some(t) = <archmage::X64V3Token as archmage::SimdToken>::summon()
    {
        return super::ternary_avx2::unpack_range(t, mag, sgn, nbc, counts, syms, q, om, os);
    }
    #[cfg(target_arch = "aarch64")]
    if simd
        && !crate::v1::force_scalar()
        && let Some(t) = <archmage::NeonToken as archmage::SimdToken>::summon()
    {
        return super::ternary_neon::unpack_range(t, mag, sgn, nbc, counts, syms, q, om, os);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if simd
        && !crate::v1::force_scalar()
        && let Some(t) = <archmage::Wasm128Token as archmage::SimdToken>::summon()
    {
        return super::ternary_wasm::unpack_range(t, mag, sgn, nbc, counts, syms, q, om, os);
    }

    let mut si = 0usize;
    let mag_safe = mag.len().saturating_sub(128) as u64 * 8;
    let sgn_safe = sgn.len().saturating_sub(16) as u64 * 8;
    let fast = simd && !crate::v1::force_scalar();
    for (bc, qb) in q[..nbc * 64].as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let n = (counts[bc] as usize).min(PK_GROUPS);
        if n == 0 {
            continue;
        }
        if fast && om < mag_safe && os < sgn_safe {
            if n < PK_GROUPS {
                (om, os) = unpack_bc_fast::<false>(mag, sgn, n, &syms[si..], qb, om, os);
            } else {
                (om, os) = unpack_bc_fast::<true>(mag, sgn, n, &syms[si..], qb, om, os);
            }
        } else {
            (om, os) = unpack_bc(mag, sgn, n, &syms[si..], qb, om, os);
        }
        si += n;
    }
    (om, os, si)
}

/// Unpacks an entire stripe of `nblocks` blocks into zeroed `q`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack(
    mag: &[u8],
    sgn: &[u8],
    nblocks: usize,
    counts: &[u8],
    syms: &[u8],
    q: &mut [i32],
    simd: bool,
) -> Result<(), Error> {
    let nbc = nblocks * NCH;
    let (om, os, _) = unpack_range(mag, sgn, nbc, counts, syms, q, simd, 0, 0);
    if om > mag.len() as u64 * 8 || os > sgn.len() as u64 * 8 {
        return Err(Error::Corrupt("ternary bit stream overrun"));
    }
    Ok(())
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    #[test]
    fn ternary_lengths_are_prefix_free_and_within_log9() {
        let mut s = 0x9E37_79B9u32;
        for case in 0..100 {
            let na = if case % 2 == 0 { SYM_ALPHA } else { CNT_ALPHA };
            let tsize = 1u64 << LOG;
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
            let l = lengths_max(&freq, LOG);
            assert!(l.iter().all(|&v| v as u32 <= LOG));
            let k: u64 = l
                .iter()
                .filter(|&&v| v > 0)
                .map(|&v| 1u64 << (LOG - v as u32))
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
    fn qsh144_unpack_matches_reference_across_symbols_alignments_and_tiers() {
        let mut rng = 0xCAFE_BABE_1337_4242u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let nblocks = 200;
        let nbc = nblocks * NCH;
        let mut counts = vec![0u8; nbc];
        let mut syms = Vec::new();
        let mut mag = vec![0u8; 65536];
        let mut sgn = vec![0u8; 8192];
        for b in &mut mag {
            *b = next() as u8;
        }
        for b in &mut sgn {
            *b = next() as u8;
        }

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
                let sym = if bc < SYM_ALPHA {
                    ((bc + gi * 7) % SYM_ALPHA) as u8
                } else if bc % 5 == 0 {
                    (next() % QUINARY_COUNT as u64) as u8
                } else if bc % 5 == 1 {
                    match next() % 4 {
                        0 => (DENSE_BASE + (next() % 13) as usize) as u8,
                        1 => (SPARSE1_BASE + (next() % 13) as usize) as u8,
                        2 => (SPARSE2_BASE + (next() % 13) as usize) as u8,
                        _ => (next() % QUINARY_COUNT as u64) as u8,
                    }
                } else {
                    (next() % SYM_ALPHA as u64) as u8
                };
                syms.push(sym);
            }
        }
        let raw_syms_len = syms.len();
        syms.resize(raw_syms_len + PK_GROUPS, 0);

        let mut expected = vec![0i32; nbc * 64];
        let (exp_om, exp_os, exp_si) =
            unpack_range(&mag, &sgn, nbc, &counts, &syms, &mut expected, false, 0, 0);
        assert_eq!(exp_si, raw_syms_len);

        let mag_exact = &mag[..(exp_om as usize).div_ceil(8)];
        let sgn_exact = &sgn[..(exp_os as usize).div_ceil(8)];

        let mut q_scalar = vec![0i32; nbc * 64];
        unpack(
            mag_exact,
            sgn_exact,
            nblocks,
            &counts,
            &syms,
            &mut q_scalar,
            false,
        )
        .unwrap();
        assert_eq!(q_scalar, expected, "scalar QSH-144 unpack mismatch");

        let mut q_simd = vec![0i32; nbc * 64];
        unpack(
            mag_exact,
            sgn_exact,
            nblocks,
            &counts,
            &syms,
            &mut q_simd,
            true,
        )
        .unwrap();
        assert_eq!(q_simd, expected, "SIMD QSH-144 unpack mismatch");

        for bc in 0..nbc {
            assert_eq!(q_scalar[bc * 64], 0);
            assert_eq!(q_simd[bc * 64], 0);
        }

        let mut q_chunked = vec![0i32; nbc * 64];
        let (mut om, mut os, mut si) = (0u64, 0u64, 0usize);
        for chunk_start in (0..nbc).step_by(9) {
            let chunk_n = (nbc - chunk_start).min(9);
            let si_u;
            (om, os, si_u) = unpack_range(
                mag_exact,
                sgn_exact,
                chunk_n,
                &counts[chunk_start..chunk_start + chunk_n],
                &syms[si..],
                &mut q_chunked[chunk_start * 64..(chunk_start + chunk_n) * 64],
                true,
                om,
                os,
            );
            si += si_u;
        }
        assert_eq!((om, os, si), (exp_om, exp_os, raw_syms_len));
        assert_eq!(q_chunked, expected, "chunked QSH-144 unpack mismatch");

        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(t) = <archmage::X64V4xToken as archmage::SimdToken>::summon() {
            let mut q_v4x = vec![0i32; nbc * 64];
            let (v_om, v_os, v_si) = super::super::ternary_avx512::unpack_range(
                t, mag_exact, sgn_exact, nbc, &counts, &syms, &mut q_v4x, 0, 0,
            );
            assert_eq!((v_om, v_os, v_si), (exp_om, exp_os, raw_syms_len));
            assert_eq!(q_v4x, expected, "avx512 QSH-144 unpack mismatch");
        }

        #[cfg(target_arch = "x86_64")]
        if let Some(t) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
            let mut q_v3 = vec![0i32; nbc * 64];
            let (v_om, v_os, v_si) = super::super::ternary_avx2::unpack_range(
                t, mag_exact, sgn_exact, nbc, &counts, &syms, &mut q_v3, 0, 0,
            );
            assert_eq!((v_om, v_os, v_si), (exp_om, exp_os, raw_syms_len));
            assert_eq!(q_v3, expected, "avx2 QSH-144 unpack mismatch");
        }

        if !mag_exact.is_empty() {
            let mut q_err = vec![0i32; nbc * 64];
            assert!(
                unpack(
                    &mag_exact[..mag_exact.len() - 1],
                    sgn_exact,
                    nblocks,
                    &counts,
                    &syms,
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
                    &syms,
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
                "{label}: QSH-144 pixels diverged from SplitHuf"
            );
            if *label == "xyb-8x8" {
                assert!(
                    tern_bytes.len() < split_bytes.len(),
                    "expected QSH-144 ({}) < SplitHuf ({})",
                    tern_bytes.len(),
                    split_bytes.len()
                );
            }
        }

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
            "HDR16-P3-PQ QSH-144 pixels diverged from SplitHuf"
        );

        for cut in [0usize, 1, t16.len() / 2, t16.len() - 1] {
            let mut out = vec![0u8; rgb16.len()];
            assert!(crate::decode_into(&t16[..cut], &mut out, w * 6).is_err());
        }
        let bad_hdr = [0u8; 4];
        let mut br = BitReader::new(&bad_hdr);
        assert!(TernaryTables::read(&mut br, None).is_err());
    }
}
