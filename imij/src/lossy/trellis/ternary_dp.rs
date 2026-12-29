//! Exact per-group QSH-123 (`TernaryHuf`) trellis dynamic program under frozen
//! [`TernaryPrices`].
//!
//! For each 4-coefficient zigzag group (`len = 4` for `gi < 15`, `3` for
//! `gi == 15`), every candidate symbol `s ∈ 0..123` (quinary `0..81`, dense
//! `SplitHuf` `81..102`, or sparse-masked `102..123`) has an exact base cost
//! (distortion + raw magnitude/mask bits + sign bits) that is independent of
//! the context `wid_ctx(ch, gi, l)`. Selecting the optimal symbol for any
//! context adds `sym_bits[ctx][s]`, and an outer loop over the 17 active group
//! counts `n ∈ 0..=16` picks the globally optimal block quantization under
//! frozen Huffman lengths.

use super::LossyTrellis;
use super::huf_dp::group_count;
use super::rates::{Powers, TernaryPrices};
use super::rl_dp::*;
use crate::lossy::*;
use archmage::prelude::*;
use coef::PK_GROUPS;

/// QSH-123 symbol (`0..123`) of each coded group `0..n` of a block channel.
pub(super) fn group_syms(q: &[i32], n: u32) -> [u8; PK_GROUPS] {
    let mut t = [0u8; PK_GROUPS];
    for (gi, ti) in t.iter_mut().enumerate().take(n as usize) {
        *ti = ternary::classify_group(q, gi).0;
    }
    t
}

/// Optimal `(base_cost, mags)` per reachable QSH-123 symbol `s ∈ 0..123` of
/// one 4-coefficient group.
struct GroupOpt {
    syms: [u8; ternary::SYM_ALPHA],
    costs: [f64; ternary::SYM_ALPHA],
    mags: [[u32; 4]; ternary::SYM_ALPHA],
    count: usize,
}

impl GroupOpt {
    fn build(gi: usize, lw: f64, a: &[f64; 64], near: &[u32; 64]) -> Self {
        let len = coef::pk_len(gi);
        let mut c0 = [0.0f64; 4];
        let mut c1 = [0.0f64; 4];
        let mut c2 = [0.0f64; 4];
        let mut dmax = [0u8; 4];
        let mut max_near = 0u32;

        for j in 0..len {
            let k = 1 + 4 * gi + j;
            let ak = a[k];
            let nk = near[k];
            c0[j] = lw * ak * ak;
            let e1 = 1.0 - ak;
            c1[j] = lw * e1 * e1 + 1.0;
            let e2 = 2.0 - ak;
            c2[j] = lw * e2 * e2 + 1.0;
            if nk >= 2 {
                dmax[j] = 2;
                if nk > max_near {
                    max_near = nk;
                }
            } else {
                dmax[j] = 1;
            }
        }

        let mut opt = Self {
            syms: [0; ternary::SYM_ALPHA],
            costs: [f64::INFINITY; ternary::SYM_ALPHA],
            mags: [[0; 4]; ternary::SYM_ALPHA],
            count: 0,
        };

        // 1. Quinary candidates `0..81` (zero magnitude bits).
        let d0_lim = dmax[0];
        let d1_lim = if len > 1 { dmax[1] } else { 0 };
        let d2_lim = if len > 2 { dmax[2] } else { 0 };
        let d3_lim = if len > 3 { dmax[3] } else { 0 };
        for d3 in 0..=d3_lim {
            for d2 in 0..=d2_lim {
                for d1 in 0..=d1_lim {
                    for d0 in 0..=d0_lim {
                        let ds = [d0, d1, d2, d3];
                        let sym = d0 + 3 * d1 + 9 * d2 + 27 * d3;
                        let mut cost = 0.0f64;
                        for j in 0..len {
                            cost += match ds[j] {
                                0 => c0[j],
                                1 => c1[j],
                                _ => c2[j],
                            };
                        }
                        let idx = opt.count;
                        opt.syms[idx] = sym;
                        opt.costs[idx] = cost;
                        opt.mags[idx] = [d0 as u32, d1 as u32, d2 as u32, d3 as u32];
                        opt.count += 1;
                    }
                }
            }
        }

        if max_near >= 3 {
            let max_w = (32 - max_near.leading_zeros()).clamp(2, 22);
            // 2. Dense SplitHuf candidates `81..102` (`w = 2..=max_w`).
            for w in 2..=max_w {
                let cap = (1u32 << w) - 1;
                let lo = if w == 2 { 3u32 } else { 1u32 << (w - 1) };
                let mut total = (len as u32 * w) as f64;
                let mut best_m = [0u32; 4];
                let mut has_lo = false;
                let mut min_lift = f64::INFINITY;
                let mut lift_j = 0usize;
                for j in 0..len {
                    let k = 1 + 4 * gi + j;
                    let ak = a[k];
                    let cand_m = near[k].clamp(1, cap);
                    let ec = cand_m as f64 - ak;
                    let cc = lw * ec * ec + 1.0;
                    let base_c = if c0[j] <= cc {
                        best_m[j] = 0;
                        c0[j]
                    } else {
                        best_m[j] = cand_m;
                        cc
                    };
                    total += base_c;
                    if best_m[j] >= lo {
                        has_lo = true;
                    } else {
                        let el = lo as f64 - ak;
                        let cl = lw * el * el + 1.0;
                        let ex = cl - base_c;
                        if ex < min_lift {
                            min_lift = ex;
                            lift_j = j;
                        }
                    }
                }
                if !has_lo {
                    total += min_lift;
                    best_m[lift_j] = lo;
                }
                let idx = opt.count;
                opt.syms[idx] = (ternary::DENSE_BASE as u32 + (w - 2)) as u8;
                opt.costs[idx] = total;
                opt.mags[idx] = best_m;
                opt.count += 1;
            }

            // 3. Sparse-1 (`102..123`) & Sparse-2 (`123..144`) candidates (`w = 2..=max_ws`, coding `|v| - 1`).
            let max_ws = (32 - (max_near - 1).leading_zeros()).clamp(2, 22);
            let sum_c0: f64 = c0[..len].iter().sum();
            for w in 2..=max_ws {
                let cap = 1u32 << w;
                let lo = if w == 2 { 3u32 } else { (1u32 << (w - 1)) + 1 };
                // Sparse-1: pick single lane j with |v_j| in lo..=cap (other lanes 0).
                let mut best1_c = f64::INFINITY;
                let mut best1_j = 0usize;
                let mut best1_m = lo;
                for j in 0..len {
                    let k = 1 + 4 * gi + j;
                    let ak = a[k];
                    let m = near[k].clamp(lo, cap);
                    let e = m as f64 - ak;
                    let c = sum_c0 - c0[j] + lw * e * e + (3 + w) as f64;
                    if c < best1_c {
                        best1_c = c;
                        best1_j = j;
                        best1_m = m;
                    }
                }
                let idx1 = opt.count;
                opt.syms[idx1] = (ternary::SPARSE1_BASE as u32 + (w - 2)) as u8;
                opt.costs[idx1] = best1_c;
                opt.mags[idx1] = [0; 4];
                opt.mags[idx1][best1_j] = best1_m;
                opt.count += 1;

                // Sparse-2: pick pair (j0, j1) with max(|v_j0|, |v_j1|) in lo..=cap.
                let mut best2_c = f64::INFINITY;
                let mut best2_m = [0u32; 4];
                let rate2 = (len as u32 + 2 + 2 * w) as f64;
                for j0 in 0..len {
                    let k0 = 1 + 4 * gi + j0;
                    let a0 = a[k0];
                    let m0_f = near[k0].clamp(1, cap);
                    let m0_l = near[k0].clamp(lo, cap);
                    let c0_f = lw * (m0_f as f64 - a0).powi(2);
                    let c0_l = lw * (m0_l as f64 - a0).powi(2);
                    for j1 in j0 + 1..len {
                        let k1 = 1 + 4 * gi + j1;
                        let a1 = a[k1];
                        let m1_f = near[k1].clamp(1, cap);
                        let m1_l = near[k1].clamp(lo, cap);
                        let c1_f = lw * (m1_f as f64 - a1).powi(2);
                        let c1_l = lw * (m1_l as f64 - a1).powi(2);
                        let base = sum_c0 - c0[j0] - c0[j1] + rate2;
                        let (dc, v0, v1) = if c0_l + c1_f <= c0_f + c1_l {
                            (c0_l + c1_f, m0_l, m1_f)
                        } else {
                            (c0_f + c1_l, m0_f, m1_l)
                        };
                        let tot = base + dc;
                        if tot < best2_c {
                            best2_c = tot;
                            best2_m = [0; 4];
                            best2_m[j0] = v0;
                            best2_m[j1] = v1;
                        }
                    }
                }
                let idx2 = opt.count;
                opt.syms[idx2] = (ternary::SPARSE2_BASE as u32 + (w - 2)) as u8;
                opt.costs[idx2] = best2_c;
                opt.mags[idx2] = best2_m;
                opt.count += 1;
            }
        }
        opt
    }

    /// Best `(total_cost, opt_idx)` under symbol Huffman row `sym_bits`.
    /// When `require_nz` is true, skips `sym == 0` (always at `idx == 0`).
    #[inline]
    fn best_for(&self, sym_bits: &[f64; ternary::SYM_ALPHA], require_nz: bool) -> (f64, usize) {
        let start = usize::from(require_nz);
        let mut best_c = f64::INFINITY;
        let mut best_i = start;
        for i in start..self.count {
            let sym = self.syms[i] as usize;
            let c = self.costs[i] + sym_bits[sym];
            if c < best_c {
                best_c = c;
                best_i = i;
            }
        }
        (best_c, best_i)
    }

    fn write_group(&self, opt_idx: usize, gi: usize, src: &[f32], q: &mut [i32], mask: &mut u64) {
        let len = coef::pk_len(gi);
        let mags = self.mags[opt_idx];
        for (j, &m) in mags.iter().enumerate().take(len) {
            let k = 1 + 4 * gi + j;
            let z = ZIGZAG[k] as usize;
            q[z] = if src[z] < 0.0 { -(m as i32) } else { m as i32 };
            *mask |= ((m != 0) as u64) << k;
        }
    }
}

fn zero_wins(near: &[u32; 64], count_bits: &[f64; PK_GROUPS + 1]) -> bool {
    near[1..].iter().all(|&v| v == 0) && count_bits[1..].iter().all(|&c| count_bits[0] + 1e-6 <= c)
}

#[allow(clippy::too_many_arguments)]
fn ternary_channel_norm(
    src: &[f32],
    steps: &[f32; 64],
    set: &LossyTrellis,
    pw: Powers,
    norm_override: Option<f64>,
    lambda_mul: f64,
    count_bits: &[f64; PK_GROUPS + 1],
    tp: &TernaryPrices,
    ch: usize,
    ref_luma: u32,
    q: &mut [i32],
    nz: &mut u64,
) -> (u32, [u8; PK_GROUPS]) {
    let mut a = [0f64; 64];
    let mut near = [0u32; 64];
    let norm = incant!(
        setup(src, steps, &mut a, &mut near),
        [v3, neon, wasm128, scalar]
    );
    let norm = norm_override.unwrap_or(norm);
    let lw = 64.0 * set.lambda_p(norm * 64.0 / 63.0, pw) * lambda_mul;

    if *nz & !1 == 0 && zero_wins(&near, count_bits) {
        return (0, [0; PK_GROUPS]);
    }

    let mut opts: [Option<GroupOpt>; PK_GROUPS] = core::array::from_fn(|_| None);
    let mut zero = [0.0f64; PK_GROUPS];
    for gi in 0..PK_GROUPS {
        let mut z = 0.0f64;
        for j in 0..coef::pk_len(gi) {
            let ak = a[1 + 4 * gi + j];
            z += lw * ak * ak;
        }
        zero[gi] = z;
    }
    let mut tail = [0.0f64; PK_GROUPS + 1];
    for gi in (0..PK_GROUPS).rev() {
        tail[gi] = tail[gi + 1] + zero[gi];
    }

    let mut max_nz_group = 0usize;
    for gi in 0..PK_GROUPS {
        for j in 0..coef::pk_len(gi) {
            if near[1 + 4 * gi + j] != 0 {
                max_nz_group = gi + 1;
            }
        }
    }
    let n_limit = if max_nz_group == 0 {
        1
    } else {
        PK_GROUPS.min(max_nz_group + 1)
    };

    let mut memo_cost = [[f64::INFINITY; 12]; PK_GROUPS];
    let mut memo_idx = [[u16::MAX; 12]; PK_GROUPS];

    let mut best_tot = count_bits[0] + tail[0];
    let mut best_n = 0u32;
    let mut best_sel = [0usize; PK_GROUPS];

    for n in 1..=n_limit as u32 {
        let mut total = count_bits[n as usize] + tail[n as usize];
        if total >= best_tot {
            continue;
        }
        let mut sel = [0usize; PK_GROUPS];
        let mut ok = true;
        for gi in 0..n as usize {
            let require_nz = gi + 1 == n as usize;
            let d = (if ch == 0 { n } else { ref_luma })
                .saturating_sub(gi as u32)
                .min(5) as usize;
            let slot = d * 2 + usize::from(require_nz);
            let (c, idx) = if memo_idx[gi][slot] != u16::MAX {
                (memo_cost[gi][slot], memo_idx[gi][slot] as usize)
            } else {
                let opt = opts[gi].get_or_insert_with(|| GroupOpt::build(gi, lw, &a, &near));
                let ctx = (ch * 6 + coef::PK_BAND[gi] as usize) * 6 + d;
                let res = opt.best_for(&tp.sym[ctx], require_nz);
                memo_cost[gi][slot] = res.0;
                memo_idx[gi][slot] = res.1 as u16;
                res
            };
            total += c;
            if total >= best_tot {
                ok = false;
                break;
            }
            sel[gi] = idx;
        }
        if ok && total < best_tot {
            best_tot = total;
            best_n = n;
            best_sel = sel;
        }
    }

    let mut mask = *nz & 1;
    if *nz & !1 != 0 {
        q[1..].fill(0);
    }
    let mut syms = [0u8; PK_GROUPS];
    for gi in 0..best_n as usize {
        let opt = opts[gi].as_ref().unwrap();
        let idx = best_sel[gi];
        syms[gi] = opt.syms[idx];
        opt.write_group(idx, gi, src, q, &mut mask);
    }
    *nz = mask;
    (best_n, syms)
}

/// Block-level QSH-123 trellis search for channel `ch` of block `b`.
/// Luma includes exact lookahead for next-block luma count and both chroma
/// channels' count and symbol contexts.
#[allow(clippy::too_many_arguments)]
pub(super) fn ternary_block_channel_norm(
    sc: &mut StripeCoefs,
    b: usize,
    ch: usize,
    src: &[f32],
    steps: &[f32; 64],
    tp: &TernaryPrices,
    set: &LossyTrellis,
    pw: Powers,
    norm_override: Option<f64>,
    lambda_mul: f64,
) -> (u32, [u8; PK_GROUPS]) {
    let lum = |sc: &StripeCoefs, b: usize| group_count(sc.nz[b * NCH] & !1);
    let bc = b * NCH + ch;
    if ch == 0 {
        let nb = sc.nby * sc.bw;
        let slice = huf::slice_len(nb);
        let prev = if b.is_multiple_of(slice) {
            0
        } else {
            lum(sc, b - 1)
        };
        let next = (b + 1 < nb && !(b + 1).is_multiple_of(slice)).then(|| lum(sc, b + 1));
        let chroma: [(u32, [u8; PK_GROUPS]); 2] = core::array::from_fn(|i| {
            let c = b * NCH + 1 + i;
            let n = group_count(sc.nz[c] & !1);
            (n, group_syms(&sc.q[c * 64..][..64], n))
        });
        let mut count_bits = [0.0f64; PK_GROUPS + 1];
        let prev_cls = huf::class(prev);
        for (n, cb) in count_bits.iter_mut().enumerate() {
            let cl = huf::class(n as u32);
            let mut bits = tp.luma[prev_cls][n];
            if let Some(nx) = next {
                bits += tp.luma[cl][nx as usize];
            }
            for i in 0..2 {
                let (cn, csyms) = &chroma[i];
                bits += tp.chroma[i * huf::CLASSES + cl][*cn as usize];
                for gi in 0..*cn as usize {
                    let ctx = huf::wid_ctx(1 + i, gi, n as u32);
                    bits += tp.sym[ctx][csyms[gi] as usize];
                }
            }
            *cb = bits;
        }
        ternary_channel_norm(
            src,
            steps,
            set,
            pw,
            norm_override,
            lambda_mul,
            &count_bits,
            tp,
            0,
            0,
            &mut sc.q[bc * 64..][..64],
            &mut sc.nz[bc],
        )
    } else {
        let l = lum(sc, b);
        let count_bits = &tp.chroma[(ch - 1) * huf::CLASSES + huf::class(l)];
        ternary_channel_norm(
            src,
            steps,
            set,
            pw,
            norm_override,
            lambda_mul,
            count_bits,
            tp,
            ch,
            l,
            &mut sc.q[bc * 64..][..64],
            &mut sc.nz[bc],
        )
    }
}

/// Trellis-quantize one standalone 64-slot AC unit under QSH-123 prices
/// (for candidate pricing in superblock selection and perceptual `PatchRdo`).
/// Preserves `q[0]` and `*nz & 1`.
#[allow(clippy::too_many_arguments)]
pub(in crate::lossy) fn trellis_unit_th(
    src: &[f32; 64],
    steps: &[f32; 64],
    ch: usize,
    ref_count: u32,
    tp: &TernaryPrices,
    set: &LossyTrellis,
    norm_override: Option<f64>,
    lambda_mul: f64,
    q: &mut [i32; 64],
    nz: &mut u64,
) {
    let pw = set.powers();
    q[1..].fill(0);
    *nz &= 1;
    let count_bits = if ch == 0 {
        &tp.luma[huf::class(ref_count)]
    } else {
        &tp.chroma[(ch - 1) * huf::CLASSES + huf::class(ref_count)]
    };
    ternary_channel_norm(
        src,
        steps,
        set,
        pw,
        norm_override,
        lambda_mul,
        count_bits,
        tp,
        ch,
        ref_count,
        q,
        nz,
    );
}
