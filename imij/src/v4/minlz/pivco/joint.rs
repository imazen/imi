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

//! Code length shaping: a pure-safe (`#![forbid(unsafe_code)]`, `no_std + alloc`) port of
//! upstream `pivco_joint_optimize_lengths` (`PIVCO_EFFORT_FASTER_DECOMPRESS`), matching
//! MinIO `minlz-rs::pivco::joint` (Apache-2.0).
//!
//! Reshapes canonical Huffman code lengths to flatten PivCo subtrees whenever the modeled
//! decode-time reduction is at least 10% (`time_c <= 0.90 * time_b`) for at most 1.5% more
//! coded bits (`bits_c <= 1.015 * bits_b`). Wire-exact with existing PivCo decoders.

use alloc::boxed::Box;
use alloc::vec;

use super::MAX_CODE_LEN;
use super::huffman::{Leaf, sort_leaves};

/// Bits one merge pass is worth.
const LAMBDA: f64 = 0.1;
/// Cost of one schedule record, in merged symbols.
const GAMMA: u64 = 170;
const MAX: usize = 64;
const W: usize = MAX / 2 + 1;
const PLANE: usize = (MAX + 1) * W;

/// Reusable scratch for [`Shaper::shape`]. Large DP tables live on the heap to keep stack usage
/// minimal.
pub struct Shaper {
    leaves: [Leaf; 256],
    p: [f64; 257],
    dpt: [[[f32; W]; 9]; 2],
    dp0: [f32; MAX + 1],
    cost: Box<[f32; PLANE]>,
    arch: Box<[[u16; PLANE]; MAX_CODE_LEN]>,
}

impl Default for Shaper {
    fn default() -> Self {
        Shaper {
            leaves: [Leaf::default(); 256],
            p: [0.0; 257],
            dpt: [[[0.0; W]; 9]; 2],
            dp0: [0.0; MAX + 1],
            cost: vec![0.0; PLANE].into_boxed_slice().try_into().unwrap(),
            arch: vec![[0; PLANE]; MAX_CODE_LEN]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        }
    }
}

impl Shaper {
    /// Reshapes `lens` (from [`super::build_lengths`] for `h`) so that a [`super::Table`] built
    /// from them decodes faster, for at most 1.5% more coded bits. Reports whether `lens` changed.
    /// Up to 3 unused symbols in `[lo, hi)` (`lo <= hi <= 256`) may receive ghost codes.
    pub fn shape(&mut self, h: &[u64; 256], lens: &mut [u8; 256], lo: usize, hi: usize) -> bool {
        let mut n = 0;
        let mut or = 0;
        for (i, &f) in h.iter().enumerate() {
            if f != 0 {
                let f = f.min(u32::MAX.into());
                self.leaves[n] = Leaf {
                    freq: f,
                    sym: i as u8,
                };
                n += 1;
                or |= f;
            }
        }
        if n < 2 {
            return false;
        }
        let l = &mut self.leaves[..n];
        sort_leaves(l, or);
        l.reverse();
        let p = &mut self.p;
        p[0] = 0.0;
        for (i, x) in l.iter().enumerate() {
            p[i + 1] = p[i] + x.freq as f64;
        }

        let glog = if n > 128 {
            2
        } else if n > 64 {
            1
        } else {
            0
        };
        let mut c = lo;
        while n & ((1 << glog) - 1) != 0 {
            if c >= hi {
                return false;
            }
            if h[c] == 0 {
                self.leaves[n] = Leaf {
                    freq: 0,
                    sym: c as u8,
                };
                p[n + 1] = p[n];
                n += 1;
            }
            c += 1;
        }
        let mut bl = [0u16; MAX_CODE_LEN + 1];
        if !self.solve(n >> glog, glog, &mut bl) {
            return false;
        }

        let mut cand = [0u8; 256];
        let mut k = 0;
        for (ln, &cnt_ln) in bl.iter().enumerate().skip(1) {
            let cnt_ln = usize::from(cnt_ln);
            for x in &self.leaves[k..k + cnt_ln] {
                cand[usize::from(x.sym)] = ln as u8;
            }
            k += cnt_ln;
        }
        let mut cnt = [0u16; MAX_CODE_LEN + 1];
        for &x in lens.iter() {
            cnt[usize::from(x)] += 1;
        }
        let (bits_b, time_b) = shape_cost(h, lens, &cnt);
        let (bits_c, time_c) = shape_cost(h, &cand, &bl);
        if time_c as f64 > 0.90 * time_b as f64 || bits_c as f64 > 1.015 * bits_b as f64 {
            return false;
        }
        *lens = cand;
        true
    }

    fn solve(&mut self, sigma: usize, glog: usize, bl: &mut [u16; MAX_CODE_LEN + 1]) -> bool {
        let (lmax, bcap) = (MAX_CODE_LEN - glog, 8 - glog);
        const TC1: f32 = 34.0;
        let tc0: f32 = if glog > 0 { TC1 } else { 17.0 };
        let Shaper {
            p,
            dpt,
            dp0,
            cost,
            arch,
            ..
        } = self;
        for (par, dp) in dpt.iter_mut().enumerate() {
            for (b, dp) in dp.iter_mut().enumerate().take(bcap + 1).skip(1) {
                for k in (par..).step_by(2).take_while(|k| k + (1 << b) <= sigma) {
                    dp[k >> 1] = (p[(k + (1 << b)) << glog] - p[k << glog]) as f32;
                }
            }
        }
        for k in 1..=sigma {
            dp0[k] = (p[k << glog] - p[(k - 1) << glog]) as f32;
        }
        let (mut tlo, mut thi) = ([0; MAX_CODE_LEN + 1], [0; MAX_CODE_LEN + 1]);
        for ln in 1..=lmax {
            let h = lmax - ln;
            thi[ln] = (1 << ln).min(sigma);
            tlo[ln] = ((sigma + (1 << h) - 1) >> h).max(1);
        }

        let w = (sigma >> 1) + 1;
        let cost = &mut cost[..(sigma + 1) * w];
        cost[tlo[1] * w..(thi[1] + 1) * w].fill(f32::INFINITY);
        cost[2 * w] = 0.0;
        for ln in 1..=lmax {
            let h = lmax - ln;
            let arch = &mut arch[ln - 1][..cost.len()];
            for t in tlo[ln]..=thi[ln] {
                let Some(jcap) = row_cap(t, h, sigma) else {
                    continue;
                };
                let row = &mut cost[t * w..][..jcap + 1];
                let prow = &mut arch[t * w..][..jcap + 1];
                prow.fill(0);
                for b in (1..=ln.min(bcap)).rev() {
                    let step = 1 << (b - 1);
                    if jcap < step {
                        continue;
                    }
                    let m = jcap + 1 - step;
                    let a = (ln as f64 + LAMBDA * (ln - b) as f64) as f32;
                    let d = &dpt[t & 1][b][..m];
                    let bit = 1u16 << b;
                    for j in (0..m).rev() {
                        let c = row[j] + a * d[j] + TC1;
                        if c < row[j + step] {
                            row[j + step] = c;
                            prow[j + step] = prow[j] | bit;
                        }
                    }
                }
            }
            if ln == lmax {
                break;
            }
            let a0 = (ln as f64 * 1.1) as f32;
            for tp in (tlo[ln + 1]..=thi[ln + 1]).rev() {
                let Some(jcap) = row_cap(tp, h - 1, sigma) else {
                    continue;
                };
                let (pp, nrow) = (tp & 1, tp * w);
                let t0 = (tp + pp) >> 1;
                let jhi = (thi[ln] - t0).min(jcap);
                cost[nrow + jhi + 1..=nrow + jcap].fill(f32::INFINITY);
                for j in (jhi.saturating_sub(1)..=jhi).rev() {
                    let d = ((t0 + j) ^ pp) & 1;
                    let floor = if d == 1 && pp == 0 && j & 1 == 0 {
                        2
                    } else {
                        0
                    };
                    for jj in (floor..=j).rev().step_by(2) {
                        let (t, k) = (t0 + jj, 2 * jj + pp);
                        let src = cost[t * w + ((k - d - (t & 1)) >> 1)];
                        cost[nrow + jj] = if d == 0 { src } else { src + a0 * dp0[k] + tc0 };
                    }
                    if floor == 2 {
                        cost[nrow] = f32::INFINITY;
                    }
                }
            }
        }
        if !cost[sigma * w + (sigma >> 1)].is_finite() {
            return false;
        }
        let (mut k, mut sl) = (sigma, 0);
        for ln in (1..=lmax).rev() {
            let t = k + sl;
            let odd = sl & 1;
            let picks = arch[ln - 1][t * w + ((k - odd - (t & 1)) >> 1)] | odd as u16;
            bl[ln + glog] = picks << glog;
            k -= usize::from(picks);
            sl += usize::from(picks);
            if ln > 1 {
                sl >>= 1;
            }
        }
        true
    }
}

pub(super) fn shape_cost(
    h: &[u64; 256],
    lens: &[u8; 256],
    cnt: &[u16; MAX_CODE_LEN + 1],
) -> (u64, u64) {
    let mut pos = [0u16; MAX_CODE_LEN + 1];
    let (mut nbits, mut time) = (0, 0);
    for (&f, &l) in h.iter().zip(lens) {
        if l == 0 {
            continue;
        }
        let l = usize::from(l);
        let f = f.min(u32::MAX.into());
        let b = (u16::BITS - (cnt[l] ^ pos[l]).leading_zeros()) as usize;
        nbits += f * l as u64;
        time += f * (l + 1 - b) as u64;
        pos[l] += 1;
    }
    let mut recs = -1i64;
    for &c in &cnt[1..] {
        recs += 2 * i64::from(c.count_ones()) - i64::from(c & 1);
    }
    (nbits, time + GAMMA * recs as u64)
}

fn row_cap(t: usize, h: usize, sigma: usize) -> Option<usize> {
    let mut kcap = t;
    if h > 0 {
        kcap = ((t << h).checked_sub(sigma)? / ((1 << h) - 1)).min(t);
    }
    Some(kcap.checked_sub(t & 1)? >> 1)
}
