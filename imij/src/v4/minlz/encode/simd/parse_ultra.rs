// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Pure-safe (`#![forbid(unsafe_code)]`, `no_std + alloc`) parser and driver
//! for `Level::UltraSimd` (MinLZ Level 9), ported from MinIO
//! `minlz-rs::block::{encode_ultra, simd::parse_ultra}` (Apache-2.0).
//!
//! Uses a binary-tree match finder (`btultra2`-style) and a forward dynamic
//! program over `OPT_NUM`-byte segments with adaptive stream pricing. Emits
//! 100% wire-exact MinLZ v1.1 SIMD blocks.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::super::Tables;
use super::super::alloc_array;
use super::super::load_store::{load32, load64};
use super::encode::{
    BLOCK_BITS, Coder, Encoder, Knobs, LEVEL_SMALLEST, LEVEL_ULTRA, MAX_LONG, OP_COSTS, Scratch,
    Table, log2,
};
use crate::Error;
use crate::v4::minlz::{ESC, LL, MAX_LEN, OFFC, TOK};

const OPT_NUM: usize = 4096;
const MAX_PRICE: i32 = 1 << 30;
/// The price of a byte: prices are in 1/256 bits.
const BYTE: isize = 8 << 8;
/// Depth of a binary-tree search.
const COMPARES: usize = 64;
/// Longer matches are committed immediately without DP pricing.
const SUFFICIENT: usize = 256;
/// Input interval between SIMD statistics rescales.
const RESCALE: usize = 1 << 18;
/// Largest SIMD block that prices its operation streams as stored.
const STORED_MAX: usize = 2 << 10;
/// Bitmask of all four operation streams (TOK..=ESC).
const ALL_STORED: u8 = (1 << TOK) | (1 << LL) | (1 << OFFC) | (1 << ESC);
/// Window for 3-byte hash matches.
const WIN3: usize = 64 << 10;
const HASH3_BITS: u32 = 17;
/// Base decode cost of a SIMD operation in 1/256 bits on top of zstd's 51.
const OP_COST: isize = 512 - 51;
/// Number of token symbols for standard (non-dictionary) SIMD blocks.
const TOK_SYMS: usize = 136;

/// Largest SIMD block parsed twice to detect stored operation streams.
const TWO_PASS_MAX: usize = 16 << 10;
/// Sample parameters for short-match profitability detection on >1 MiB blocks.
const SAMPLE_SIZE: usize = 64 << 10;
const SAMPLE_DIV: usize = 16;
const SAMPLED: usize = 1 << 20;
/// Blocks up to 1 MiB always try SmallestSimd fallback.
const FALLBACK_ALL: usize = 1 << 20;

#[derive(Clone, Copy)]
struct Match {
    off: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct Seq {
    ll: u32,
    off: u32,
    ml: u32,
}

#[derive(Clone, Copy, Default)]
struct Opt {
    price: i32,
    off: u32,
    mlen: u32,
    litlen: u32,
    rep: u32,
}

#[derive(Clone, Copy)]
struct Stats {
    lit: [u32; 256],
    tok: [u32; TOK_SYMS],
    ll: [u32; 34],
    off: [u32; 176],
    esc: [u32; 256],
    lit_sum: u32,
    tok_sum: u32,
    ll_sum: u32,
    off_sum: u32,
    esc_sum: u32,
    stored: u8,
    lit_w: [i32; 256],
    tok_w: [i32; TOK_SYMS],
    ll_w: [i32; 34],
    off_w: [i32; 176],
    esc_w: [i32; 256],
    lit_b: i32,
    tok_b: i32,
    ll_b: i32,
    off_b: i32,
    esc_b: i32,
}

/// Reusable binary-tree + DP parser state for `Level::UltraSimd`, allocated
/// lazily on first use inside [`Scratch`].
pub(crate) struct UltraParser {
    min_rep: usize,
    short: bool,
    op_cost: isize,
    max_off: usize,
    hash_bits: u32,
    hash: Vec<u32>,
    bt: Vec<u32>,
    bt_mask: usize,
    next: usize,
    hash3: Vec<u32>,
    hash3_bits: u32,
    next3: usize,
    opt: Box<[Opt; OPT_NUM + 16]>,
    ms: Vec<Match>,
    seqs: Vec<Seq>,
    tmp: Vec<Seq>,
    st: Stats,
}

#[inline(always)]
fn bit_len(x: usize) -> u32 {
    usize::BITS - x.leading_zeros()
}

#[inline(always)]
fn hash_bits(n: usize) -> u32 {
    bit_len(n.wrapping_sub(1)).clamp(12, 20)
}

#[inline(always)]
fn count(src: &[u8], a: usize, b: usize, end: usize) -> usize {
    debug_assert!(b < a && end <= src.len());
    let mut n = 0;
    while a + n + 8 <= end {
        let d = load64(src, a + n) ^ load64(src, b + n);
        if d != 0 {
            return n + (d.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while a + n < end && src[a + n] == src[b + n] {
        n += 1;
    }
    n
}

#[inline(always)]
fn weight(x: u32) -> i32 {
    let s = x.wrapping_add(1);
    let h = s.ilog2();
    (h * 256) as i32 + ((s << 8) >> h) as i32
}

#[inline(always)]
fn sum(t: &[u32]) -> u32 {
    t.iter().fold(0, |n, &v| n.wrapping_add(v))
}

#[inline(always)]
fn stream_weight(stored: u8, k: usize, v: u32) -> i32 {
    if (stored >> k) & 1 != 0 { 0 } else { weight(v) }
}

#[inline(always)]
fn off_sym(off: usize) -> (usize, usize) {
    let b = bit_len(off | 8) as usize - 4;
    (8 * b + (off >> b), b)
}

#[inline(always)]
fn rep_after(off: usize, ml: usize) -> usize {
    if off < MAX_LEN && ml > 2 * MAX_LEN {
        return off * MAX_LEN.div_ceil(off);
    }
    off
}

#[inline(always)]
fn long_opt(m: Match) -> Opt {
    Opt {
        off: m.off as u32,
        mlen: m.len as u32,
        ..Opt::default()
    }
}

fn fallible_zero_vec(v: &mut Vec<u32>, len: usize) -> Result<(), Error> {
    v.clear();
    if v.capacity() < len {
        v.try_reserve_exact(len - v.len())
            .map_err(|_| Error::TooLarge)?;
    }
    v.resize(len, 0);
    Ok(())
}

fn fallible_ensure_len(v: &mut Vec<u32>, len: usize) -> Result<(), Error> {
    if v.len() < len {
        v.try_reserve_exact(len - v.len())
            .map_err(|_| Error::TooLarge)?;
        v.resize(len, 0);
    }
    Ok(())
}

fn fallible_ensure_bytes(v: &mut Vec<u8>, len: usize) -> Result<(), Error> {
    if v.len() < len {
        v.try_reserve_exact(len - v.len())
            .map_err(|_| Error::TooLarge)?;
        v.resize(len, 0);
    }
    Ok(())
}

impl Stats {
    fn new() -> Self {
        Self {
            lit: [0; 256],
            tok: [0; TOK_SYMS],
            ll: [0; 34],
            off: [0; 176],
            esc: [0; 256],
            lit_sum: 0,
            tok_sum: 0,
            ll_sum: 0,
            off_sum: 0,
            esc_sum: 0,
            stored: 0,
            lit_w: [0; 256],
            tok_w: [0; TOK_SYMS],
            ll_w: [0; 34],
            off_w: [0; 176],
            esc_w: [0; 256],
            lit_b: 0,
            tok_b: 0,
            ll_b: 0,
            off_b: 0,
            esc_b: 0,
        }
    }

    fn init(&mut self, src: &[u8]) {
        let mut h = [0u32; 256];
        for &b in src {
            h[b as usize] += 1;
        }
        for (l, &c) in self.lit.iter_mut().zip(&h) {
            *l = (c >> 8) + c.min(1);
        }
        self.tok.fill(1);
        for (i, v) in self.ll.iter_mut().enumerate() {
            *v = i.min(1) as u32;
        }
        for (i, v) in self.off.iter_mut().enumerate() {
            *v = i.min(1) as u32;
        }
        self.esc.fill(1);
        (self.lit_sum, self.tok_sum, self.ll_sum) = (sum(&self.lit), sum(&self.tok), sum(&self.ll));
        (self.off_sum, self.esc_sum) = (sum(&self.off), sum(&self.esc));
        self.stored = if src.len() <= STORED_MAX {
            ALL_STORED
        } else {
            0
        };
        self.weigh();
    }

    fn weigh(&mut self) {
        for (w, &v) in self.lit_w.iter_mut().zip(&self.lit) {
            *w = weight(v);
        }
        let stored = self.stored;
        let set = |k: usize, f: &[u32], w: &mut [i32]| {
            for (w, &v) in w.iter_mut().zip(f) {
                *w = stream_weight(stored, k, v);
            }
        };
        set(TOK, &self.tok, &mut self.tok_w);
        set(LL, &self.ll, &mut self.ll_w);
        set(OFFC, &self.off, &mut self.off_w);
        set(ESC, &self.esc, &mut self.esc_w);
    }

    fn set_prices(&mut self) {
        let stored = self.stored;
        let base = |k: usize, sum: u32| {
            if (stored >> k) & 1 != 0 {
                BYTE as i32
            } else {
                weight(sum)
            }
        };
        self.lit_b = weight(self.lit_sum);
        (self.tok_b, self.ll_b) = (base(TOK, self.tok_sum), base(LL, self.ll_sum));
        (self.off_b, self.esc_b) = (base(OFFC, self.off_sum), base(ESC, self.esc_sum));
    }

    #[inline(always)]
    fn lit_price(&self, b: u8) -> isize {
        (self.lit_b - self.lit_w[b as usize].min(self.lit_b - 256)) as isize
    }

    fn rescale(&mut self) {
        fn sc(t: &mut [u32], log_target: u32) -> u32 {
            let f = sum(t) >> log_target;
            if f > 1 {
                let sh = f.ilog2();
                for v in t.iter_mut() {
                    *v = (*v >> sh) + 1;
                }
            }
            sum(t)
        }
        self.lit_sum = sc(&mut self.lit, 12);
        self.tok_sum = sc(&mut self.tok, 11);
        self.ll_sum = sc(&mut self.ll, 11);
        self.off_sum = sc(&mut self.off, 11);
        self.esc_sum = sc(&mut self.esc, 11);
        self.weigh();
    }

    fn update(&mut self, lits: &[u8], q: Seq, rep: usize) {
        let (off, mut ml) = (q.off as usize, q.ml as usize);
        for &b in lits {
            self.lit[b as usize] += 2;
            self.lit_w[b as usize] = weight(self.lit[b as usize]);
        }
        self.lit_sum += 2 * lits.len() as u32;
        let mut t = 0;
        let mut ll = q.ll as usize;
        if ll > 0 {
            t = 2;
            while ll > MAX_LONG {
                self.add_tok(3);
                self.add_ll(MAX_LEN + 1);
                self.add_esc(MAX_LONG - MAX_LEN - 1);
                ll -= MAX_LONG;
            }
            if ll > MAX_LEN {
                self.add_ll(MAX_LEN + 1);
                self.add_esc(ll - MAX_LEN - 1);
            } else {
                self.add_ll(ll);
            }
        }
        if off == rep {
            t |= 1;
        } else {
            self.add_off(off);
        }
        if off < MAX_LEN && ml > MAX_LEN {
            self.add_tok(MAX_LEN << 2 | t);
            ml -= MAX_LEN;
            if ml > MAX_LEN {
                self.add_off(rep_after(off, ml + MAX_LEN));
                t = 0;
            } else {
                t = 1;
            }
        }
        loop {
            let n = ml.min(MAX_LONG);
            if n > MAX_LEN {
                self.add_tok((MAX_LEN + 1) << 2 | t);
                self.add_esc(n - MAX_LEN - 1);
            } else {
                self.add_tok(n << 2 | t);
            }
            ml -= n;
            if ml == 0 {
                return;
            }
            t = 1;
        }
    }

    #[inline(always)]
    fn add_tok(&mut self, v: usize) {
        self.tok[v] += 1;
        self.tok_sum += 1;
        self.tok_w[v] = stream_weight(self.stored, TOK, self.tok[v]);
    }

    #[inline(always)]
    fn add_ll(&mut self, v: usize) {
        self.ll[v] += 1;
        self.ll_sum += 1;
        self.ll_w[v] = stream_weight(self.stored, LL, self.ll[v]);
    }

    #[inline(always)]
    fn add_esc(&mut self, v: usize) {
        self.esc[v] += 1;
        self.esc_sum += 1;
        self.esc_w[v] = stream_weight(self.stored, ESC, self.esc[v]);
    }

    #[inline(always)]
    fn add_off(&mut self, off: usize) {
        let s = off_sym(off).0;
        self.off[s] += 1;
        self.off_sum += 1;
        self.off_w[s] = stream_weight(self.stored, OFFC, self.off[s]);
    }
}

impl UltraParser {
    pub(crate) fn new() -> Result<Box<Self>, Error> {
        Ok(Box::new(Self {
            min_rep: 2,
            short: false,
            op_cost: 0,
            max_off: 0,
            hash_bits: 0,
            hash: Vec::new(),
            bt: Vec::new(),
            bt_mask: 0,
            next: 0,
            hash3: Vec::new(),
            hash3_bits: 0,
            next3: 0,
            opt: alloc_array()?,
            ms: Vec::new(),
            seqs: Vec::new(),
            tmp: Vec::new(),
            st: Stats::new(),
        }))
    }

    #[inline(always)]
    fn h4(&self, src: &[u8], p: usize) -> usize {
        let v = load32(src, p);
        (v.wrapping_mul(2654435761) >> (32 - self.hash_bits)) as usize
    }

    #[inline(always)]
    fn h3(&self, src: &[u8], p: usize) -> usize {
        let v = load32(src, p);
        ((v << 8).wrapping_mul(506832829) >> (32 - self.hash3_bits)) as usize
    }

    fn find3(&mut self, src: &[u8], cur: usize) -> usize {
        debug_assert!(cur + 4 <= src.len());
        while self.next3 < cur {
            let h = self.h3(src, self.next3);
            self.hash3[h] = (self.next3 + 1) as u32;
            self.next3 += 1;
        }
        self.hash3[self.h3(src, cur)] as usize
    }

    fn insert(&mut self, src: &[u8], cur: usize, end: usize) -> usize {
        debug_assert!(cur < end && end <= src.len() && cur + 4 <= src.len());
        let mask = self.bt_mask;
        let h = self.h4(src, cur);
        let mut m = self.hash[h] as usize;
        self.hash[h] = (cur + 1) as u32;
        let low = cur.saturating_sub(self.max_off);
        let (mut sp, mut lp) = (2 * (cur & mask), 2 * (cur & mask) + 1);
        let (mut cs, mut cl) = (0, 0);
        let (mut best, mut end_idx) = (8, cur + 9);
        let bt = &mut self.bt;
        let mut n = COMPARES;
        while n > 0 && m > low {
            let mi = m - 1;
            let mut ml = cs.min(cl);
            ml += count(src, cur + ml, mi + ml, end);
            if ml > best {
                best = ml;
                if ml > end_idx - mi {
                    end_idx = mi + ml;
                }
            }
            if cur + ml == end {
                break;
            }
            if src[mi + ml] < src[cur + ml] {
                bt[sp] = m as u32;
                cs = ml;
                sp = 2 * (mi & mask) + 1;
                m = bt[sp] as usize;
            } else {
                bt[lp] = m as u32;
                cl = ml;
                lp = 2 * (mi & mask);
                m = bt[lp] as usize;
            }
            n -= 1;
        }
        (bt[sp], bt[lp]) = (0, 0);
        let mut skip = 0;
        if best > 384 {
            skip = (best - 384).min(192);
        }
        skip.max(end_idx - (cur + 8))
    }

    #[inline(never)]
    fn get_all(&mut self, src: &[u8], cur: usize, end: usize, rep: usize) -> usize {
        self.ms.clear();
        if cur < self.next {
            return 0;
        }
        while self.next < cur {
            self.next += self.insert(src, self.next, end);
        }
        self.next = cur;
        let mut best = 3;
        if rep > 0 && rep <= cur {
            let l = count(src, cur, cur - rep, end);
            if l >= self.min_rep {
                self.ms.push(Match { off: rep, len: l });
                best = best.max(l);
                if l > SUFFICIENT || cur + l == end {
                    return self.ms.len();
                }
            }
        }
        if self.short && (self.ms.is_empty() || self.ms[0].len < 3) {
            let m = self.find3(src, cur);
            if m > 0 && cur - (m - 1) <= WIN3 {
                let l = count(src, cur, m - 1, end);
                if l >= 3 {
                    self.ms.push(Match {
                        off: cur - (m - 1),
                        len: l,
                    });
                    best = best.max(l);
                    if l > SUFFICIENT || cur + l == end {
                        return self.ms.len();
                    }
                }
            }
        }
        let mask = self.bt_mask;
        let low = cur.saturating_sub(self.max_off);
        let h = self.h4(src, cur);
        let mut m = self.hash[h] as usize;
        self.hash[h] = (cur + 1) as u32;
        let (mut sp, mut lp) = (2 * (cur & mask), 2 * (cur & mask) + 1);
        let (mut cs, mut cl) = (0, 0);
        let mut end_idx = cur + 9;
        let bt = &mut self.bt;
        let mut n = COMPARES;
        while n > 0 && m > low {
            let mi = m - 1;
            let mut ml = cs.min(cl);
            ml += count(src, cur + ml, mi + ml, end);
            if ml > best {
                if ml > end_idx - mi {
                    end_idx = mi + ml;
                }
                best = ml;
                self.ms.push(Match {
                    off: cur - mi,
                    len: ml,
                });
                if ml > OPT_NUM || cur + ml == end {
                    break;
                }
            }
            if src[mi + ml] < src[cur + ml] {
                bt[sp] = m as u32;
                cs = ml;
                sp = 2 * (mi & mask) + 1;
                m = bt[sp] as usize;
            } else {
                bt[lp] = m as u32;
                cl = ml;
                lp = 2 * (mi & mask);
                m = bt[lp] as usize;
            }
            n -= 1;
        }
        (bt[sp], bt[lp]) = (0, 0);
        self.next = end_idx - 8;
        self.ms.len()
    }

    #[inline(always)]
    fn ll_price(&self, mut ll: usize) -> isize {
        if ll == 0 {
            return 0;
        }
        let st = &self.st;
        let mut p = 0;
        if ll > MAX_LONG {
            let ops = (ll - 1) / MAX_LONG;
            p = ops as isize
                * (st.tok_b - st.tok_w[3] + st.ll_b - st.ll_w[MAX_LEN + 1] + st.esc_b
                    - st.esc_w[255]) as isize;
            ll -= ops * MAX_LONG;
        }
        if ll > MAX_LEN {
            return p
                + (st.ll_b - st.ll_w[MAX_LEN + 1] + st.esc_b - st.esc_w[ll - MAX_LEN - 1])
                    as isize;
        }
        p + (st.ll_b - st.ll_w[ll]) as isize
    }

    #[inline(always)]
    fn off_price(&self, off: usize) -> isize {
        let (s, raw) = off_sym(off);
        (self.st.off_b - self.st.off_w[s]) as isize + raw as isize * 256
    }

    fn relax_simd(&mut self, cur: usize, mut last_pos: usize, r0: usize) -> usize {
        let st = self.opt[cur];
        let (rep, litlen) = (st.rep as usize, st.litlen as usize);
        let (tok_b, esc_b) = (self.st.tok_b as isize, self.st.esc_b as isize);
        let (min_rep, op_cost) = (self.min_rep, self.op_cost);
        let min_new = if self.short { 3 } else { 4 };
        let base = st.price as isize + 51 + op_cost + tok_b;
        let t0 = if litlen > 0 { 2 } else { 0 };
        let mut prev = 0;
        for i in 0..self.ms.len() {
            let Match { off, len } = self.ms[i];
            let (mut start, mut t, mut p0) = (min_new, t0, base);
            if off == r0 {
                start = min_rep;
            }
            if off == rep {
                t |= 1;
                if litlen == 0 {
                    start = start.max(4);
                }
            } else {
                p0 += self.off_price(off);
            }
            start = start.max(prev + 1);
            prev = len;
            let (tok_w, esc_w) = (&self.st.tok_w, &self.st.esc_w);
            let p_esc = p0 - tok_w[(MAX_LEN + 1) << 2 | t] as isize + esc_b;
            let (mut p32, mut p64, mut rep_long) = (0, 0, off);
            if off < MAX_LEN {
                rep_long = rep_after(off, 3 * MAX_LEN);
                p32 = p0 - tok_w[MAX_LEN << 2 | t] as isize + op_cost + tok_b;
                p64 = p32 + self.off_price(rep_long) - tok_w[(MAX_LEN + 1) << 2] as isize + esc_b;
            }
            for ml in (start..=len).rev() {
                let (price, r) = if ml <= MAX_LEN {
                    (p0 - tok_w[ml << 2 | t] as isize, off)
                } else if off >= MAX_LEN {
                    (p_esc - esc_w[ml - MAX_LEN - 1] as isize, off)
                } else if ml <= 2 * MAX_LEN {
                    (p32 - tok_w[(ml - MAX_LEN) << 2 | 1] as isize, off)
                } else {
                    (p64 - esc_w[ml - 2 * MAX_LEN - 1] as isize, rep_long)
                };
                let pos = cur + ml;
                if pos > last_pos || price < self.opt[pos].price as isize {
                    while last_pos < pos {
                        last_pos += 1;
                        self.opt[last_pos] = Opt {
                            price: MAX_PRICE,
                            litlen: 1,
                            ..Opt::default()
                        };
                    }
                    self.opt[pos] = Opt {
                        price: price as i32,
                        off: off as u32,
                        mlen: ml as u32,
                        litlen: 0,
                        rep: r as u32,
                    };
                }
            }
        }
        last_pos
    }

    fn parse<F, const CANCEL: bool>(&mut self, src: &[u8], check: &mut F) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        let n = src.len();
        self.seqs.clear();
        self.hash_bits = hash_bits(n);
        fallible_zero_vec(&mut self.hash, 1 << self.hash_bits)?;
        self.bt_mask = (1 << bit_len(self.max_off)) - 1;
        fallible_ensure_len(&mut self.bt, 2 * (self.bt_mask + 1))?;
        self.next = 0;
        if self.short {
            self.hash3_bits = bit_len(n.wrapping_sub(1)).clamp(10, HASH3_BITS);
            fallible_zero_vec(&mut self.hash3, 1 << self.hash3_bits)?;
        }
        self.next3 = 0;
        self.parse_ops::<F, CANCEL>(src, check)
    }

    #[inline(never)]
    fn parse_ops<F, const CANCEL: bool>(&mut self, src: &[u8], check: &mut F) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        let n = src.len();
        self.st.set_prices();
        let ilimit = n.saturating_sub(8);
        let (mut ip, mut anchor, mut rep) = (1usize, 0usize, 1usize);
        let mut next_check = 4096usize;
        while ip < ilimit {
            if CANCEL && ip >= next_check {
                check()?;
                next_check = ip + 4096;
            }
            let litlen = ip - anchor;
            let r0 = if litlen == 0 { 0 } else { rep };
            let nm = self.get_all(src, ip, n, r0);
            if nm == 0 {
                ip += 1;
                continue;
            }
            self.opt[0] = Opt {
                price: self.ll_price(litlen) as i32,
                litlen: litlen as u32,
                rep: rep as u32,
                ..Opt::default()
            };
            let l = *self.ms.last().unwrap();
            let (mut last, mut last_pos, mut cur) = (long_opt(l), l.len, 0usize);
            if l.len <= SUFFICIENT {
                for pos in 1..=last_pos {
                    self.opt[pos] = Opt {
                        price: MAX_PRICE,
                        litlen: (litlen + pos) as u32,
                        ..Opt::default()
                    };
                }
                self.relax_simd(0, last_pos, r0);
                self.opt[last_pos + 1].price = MAX_PRICE;
                let mut immediate = false;
                cur = 1;
                while cur <= last_pos {
                    let inr = ip + cur;
                    let prev = self.opt[cur - 1];
                    let ll = prev.litlen as usize + 1;
                    let price =
                        prev.price as isize + self.st.lit_price(src[inr - 1]) + self.ll_price(ll)
                            - self.ll_price(ll - 1);
                    if price <= self.opt[cur].price as isize {
                        let mut old = self.opt[cur];
                        self.opt[cur] = Opt {
                            price: price as i32,
                            litlen: ll as u32,
                            ..prev
                        };
                        if old.litlen == 0 && old.mlen > 0 && inr < n {
                            let w1 =
                                old.price as isize + self.st.lit_price(src[inr]) + self.ll_price(1);
                            let wm = price + self.st.lit_price(src[inr]) + self.ll_price(ll + 1)
                                - self.ll_price(ll);
                            if w1 < wm && w1 < self.opt[cur + 1].price as isize {
                                (old.litlen, old.price) = (1, w1 as i32);
                                self.opt[cur + 1] = old;
                                if cur + 1 > last_pos {
                                    last_pos = cur + 1;
                                    self.opt[last_pos + 1].price = MAX_PRICE;
                                }
                            }
                        }
                    }
                    if inr >= ilimit {
                        cur += 1;
                        continue;
                    }
                    if cur == last_pos {
                        break;
                    }
                    let st = self.opt[cur];
                    let r0 = if st.litlen == 0 { 0 } else { st.rep as usize };
                    let nm = self.get_all(src, inr, n, r0);
                    if nm == 0 {
                        cur += 1;
                        continue;
                    }
                    let l = *self.ms.last().unwrap();
                    if (l.len > SUFFICIENT || cur + l.len >= OPT_NUM || inr + l.len >= n)
                        && (l.len >= 4 || st.litlen > 0 || l.off != st.rep as usize)
                    {
                        (last, last_pos, immediate) = (long_opt(l), cur + l.len, true);
                        break;
                    }
                    last_pos = self.relax_simd(cur, last_pos, r0);
                    self.opt[last_pos + 1].price = MAX_PRICE;
                    cur += 1;
                }
                if !immediate {
                    last = self.opt[last_pos];
                    if last.mlen == 0 {
                        ip += last_pos;
                        continue;
                    }
                    cur = last_pos - (last.mlen + last.litlen) as usize;
                }
            }
            self.tmp.clear();
            let (mut s, mut sp) = (last, cur);
            loop {
                let nx = self.opt[sp];
                self.tmp.push(Seq {
                    ll: nx.litlen,
                    off: s.off,
                    ml: s.mlen,
                });
                if nx.mlen == 0 {
                    break;
                }
                s = nx;
                sp -= (nx.litlen + nx.mlen) as usize;
            }
            let prev = anchor;
            for &q in self.tmp.iter().rev() {
                self.st.update(&src[anchor..anchor + q.ll as usize], q, rep);
                self.seqs.push(q);
                rep = rep_after(q.off as usize, q.ml as usize);
                anchor += (q.ll + q.ml) as usize;
            }
            if prev.saturating_sub(1) / RESCALE != (anchor - 1) / RESCALE {
                self.st.rescale();
            }
            self.st.set_prices();
            ip = anchor;
        }
        Ok(())
    }

    fn parse_simd<F, const CANCEL: bool>(
        &mut self,
        src: &[u8],
        short: bool,
        knobs: Knobs,
        check: &mut F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        self.min_rep = 2;
        self.max_off = src.len() - 1;
        let op_idx = (knobs.op_cost as usize).min(OP_COSTS.len() - 1);
        self.short = short;
        self.op_cost = (OP_COSTS[op_idx] << 8) as isize;
        if short {
            self.min_rep = 1;
            self.op_cost += OP_COST;
        }
        self.st.init(src);
        let n = src.len();
        if n > STORED_MAX && n <= TWO_PASS_MAX {
            let first = self.st;
            self.parse::<F, CANCEL>(src, check)?;
            self.st.stored = stored_streams(&self.st, &first);
            self.st.rescale();
        }
        self.parse::<F, CANCEL>(src, check)
    }
}

fn stored_streams(cur: &Stats, first: &Stats) -> u8 {
    let mut h = [0u64; 256];
    let mut t = Table::default();
    let mut stored = 0u8;
    let streams: [(&[u32], &[u32]); 4] = [
        (&cur.tok, &first.tok),
        (&cur.ll, &first.ll),
        (&cur.off, &first.off),
        (&cur.esc, &first.esc),
    ];
    for (k, (c, f)) in streams.into_iter().enumerate() {
        h.fill(0);
        let mut n = 0usize;
        for ((h, &c), &f) in h.iter_mut().zip(c).zip(f) {
            *h = c.wrapping_sub(f) as u64;
            n += *h as usize;
        }
        let mut coded = false;
        if n > BLOCK_BITS / 7 {
            let syms = c.len();
            t.set_code(k, &h);
            let (bits, ok) = t.cost(&h, syms);
            coded = ok && bits + 8 * t.n + BLOCK_BITS < 8 * n;
            if !coded {
                t.set_class(k, &h, syms);
                let (bits, ok) = t.cost(&h, syms);
                coded = ok && bits + 8 * t.n + BLOCK_BITS < 8 * n;
            }
        }
        if !coded {
            stored |= 1 << k;
        }
    }
    stored
}

fn run_once<F, const CANCEL: bool, const TIGHT: bool>(
    out: &mut [u8],
    src: &[u8],
    level: i32,
    long: bool,
    knobs: Knobs,
    scratch: &mut Scratch,
    tables: &mut Tables,
    check: &mut F,
) -> Result<usize, Error>
where
    F: FnMut() -> Result<(), Error>,
{
    let mut e = Encoder::with_scratch(out, scratch);
    e.knobs = knobs;
    e.free_tables = true;
    e.ultra_long = long;
    e.parse::<F, CANCEL>(src, level, tables, check)?;
    Ok(e.finish::<TIGHT>())
}

fn sample_short<F, const CANCEL: bool>(
    src: &[u8],
    knobs: Knobs,
    scratch: &mut Scratch,
    tables: &mut Tables,
    check: &mut F,
) -> Result<bool, Error>
where
    F: FnMut() -> Result<(), Error>,
{
    let k = (src.len() / (SAMPLE_DIV * SAMPLE_SIZE)).max(1);
    let n = SAMPLE_SIZE + 1;
    let mut buf = core::mem::take(&mut scratch.ultra_buf);
    fallible_ensure_bytes(&mut buf, n)?;
    let mut sizes = [0usize; 2];
    for i in 0..k {
        let at = (2 * i + 1) * src.len() / (2 * k) - SAMPLE_SIZE / 2;
        let smp = &src[at..at + SAMPLE_SIZE];
        for (size, long) in sizes.iter_mut().zip([false, true]) {
            let m = run_once::<F, CANCEL, false>(
                &mut buf[..n],
                smp,
                LEVEL_ULTRA,
                long,
                knobs,
                scratch,
                tables,
                check,
            )?;
            *size += if m == 0 { smp.len() } else { m };
        }
    }
    scratch.ultra_buf = buf;
    Ok(sizes[0] <= sizes[1])
}

fn try_fallback(c: &mut Coder, src: &[u8], n: usize) -> bool {
    if n == 0 || src.len() <= FALLBACK_ALL || n < src.len() / 32 {
        return true;
    }
    c.histogram(src, 256);
    let mut h0 = src.len() as i64 * log2(src.len() as u64) as i64;
    for &f in c.hist.iter() {
        if f > 1 {
            h0 -= f as i64 * log2(f) as i64;
        }
    }
    80 * 256 * n as i64 > 9 * h0
}

/// Top-level entry point for `LEVEL_ULTRA` SIMD blocks (with short-match
/// sampling and `LEVEL_SMALLEST` fallback, matching upstream `parse_ultra::encode`).
pub(super) fn encode<F, const CANCEL: bool, const TIGHT: bool>(
    dst: &mut [u8],
    src: &[u8],
    knobs: Knobs,
    scratch: &mut Scratch,
    tables: &mut Tables,
    check: &mut F,
) -> Result<usize, Error>
where
    F: FnMut() -> Result<(), Error>,
{
    let long = if src.len() > SAMPLED {
        !sample_short::<F, CANCEL>(src, knobs, scratch, tables, check)?
    } else {
        true
    };
    let mut n =
        run_once::<F, CANCEL, TIGHT>(dst, src, LEVEL_ULTRA, long, knobs, scratch, tables, check)?;
    if try_fallback(&mut scratch.c, src, n) {
        let mut buf = core::mem::take(&mut scratch.ultra_buf);
        fallible_ensure_bytes(&mut buf, dst.len())?;
        let m = run_once::<F, CANCEL, TIGHT>(
            &mut buf[..dst.len()],
            src,
            LEVEL_SMALLEST,
            false,
            knobs,
            scratch,
            tables,
            check,
        )?;
        if m > 0 && (n == 0 || m < n) {
            dst[..m].copy_from_slice(&buf[..m]);
            n = m;
        }
        scratch.ultra_buf = buf;
    }
    Ok(n)
}

impl<'a> Encoder<'a> {
    pub(super) fn encode_block_ultra<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        check: &mut F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        let mut u = match self.s.ultra_parser.take() {
            Some(u) => u,
            None => UltraParser::new()?,
        };
        let res = u.parse_simd::<F, CANCEL>(src, !self.ultra_long, self.knobs, check);
        if res.is_ok() {
            self.emit_ultra(src, &u.seqs);
        }
        self.s.ultra_parser = Some(u);
        res
    }

    fn emit_ultra(&mut self, src: &'a [u8], seqs: &[Seq]) {
        let (mut lit, mut anchor) = (0usize, 0usize);
        for q in seqs {
            let (ml, off) = (q.ml as usize, q.off as usize);
            let base = anchor + q.ll as usize;
            let lits = &src[lit..base];
            anchor = base + ml;
            let mut n = ml;
            if off < MAX_LEN && n > 2 * MAX_LEN {
                n = MAX_LEN;
            }
            let rep = off == self.rep;
            if rep && lits.is_empty() && ml < 4 {
                continue;
            }
            if rep {
                self.emit_repeat_lits(lits, n);
            } else {
                self.emit_copy_lits(lits, off, n);
            }
            if n < ml {
                self.emit_copy(rep_after(off, ml), ml - n);
            }
            lit = anchor;
        }
        if lit < src.len() {
            self.emit_literals(&src[lit..]);
        }
    }
}
