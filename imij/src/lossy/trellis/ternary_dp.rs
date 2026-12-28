//! Exact per-group Ternary-Huf4 trellis dynamic program under frozen
//! [`TernaryPrices`].
//!
//! For each 4-coefficient zigzag group (`len = 4` for `gi < 15`, `3` for
//! `gi == 15`), every candidate ternary mask `tri ∈ 0..81` has an exact
//! base cost (distortion + sign bits + optimal residual width `w2` and raw
//! bits for `|v| >= 2` lanes) that is independent of the luma-count context
//! `l`. Selecting the optimal `tri` for any context `wid_ctx(ch, gi, l)` then
//! adds `tri_bits[ctx][tri]`, and an outer loop over the 17 active group
//! counts `n ∈ 0..=16` picks the globally optimal block quantization under
//! frozen Huffman lengths.

use super::LossyTrellis;
use super::huf_dp::group_count;
use super::rates::{Powers, TernaryPrices};
use super::rl_dp::*;
use crate::lossy::*;
use archmage::prelude::*;
use coef::PK_GROUPS;

/// Ternary mask (`0..81`) of each coded group `0..n` of a block channel.
pub(super) fn group_tris(q: &[i32], n: u32) -> [u8; PK_GROUPS] {
    let mut t = [0u8; PK_GROUPS];
    for (gi, ti) in t.iter_mut().enumerate().take(n as usize) {
        let mut tri = 0u8;
        let mut mul = 1u8;
        for j in 0..coef::pk_len(gi) {
            let v = q[ZIGZAG[1 + 4 * gi + j] as usize].unsigned_abs();
            let d = if v == 0 {
                0
            } else if v == 1 {
                1
            } else {
                2
            };
            tri += d * mul;
            mul *= 3;
        }
        *ti = tri;
    }
    t
}

/// Optimal `(base_cost, w2, lift_lane)` per reachable ternary mask `tri` of one
/// 4-coefficient group.
struct GroupOpt {
    tris: [u8; ternary::TRI_ALPHA],
    costs: [f64; ternary::TRI_ALPHA],
    w2s: [u8; ternary::TRI_ALPHA],
    lifts: [u8; ternary::TRI_ALPHA],
    count: usize,
}

impl GroupOpt {
    fn build(
        gi: usize,
        lw: f64,
        a: &[f64; 64],
        near: &[u32; 64],
        wid_bits: &[f64; huf::WID_ALPHA],
    ) -> Self {
        let len = coef::pk_len(gi);
        let mut c0 = [0.0f64; 4];
        let mut c1 = [0.0f64; 4];
        let mut dmax = [0u8; 4];
        let mut max_res = 0u32;
        let mut any_d2 = false;

        for j in 0..len {
            let k = 1 + 4 * gi + j;
            let ak = a[k];
            let nk = near[k];
            c0[j] = lw * ak * ak;
            let e1 = 1.0 - ak;
            c1[j] = lw * e1 * e1 + 1.0;
            if nk >= 2 {
                dmax[j] = 2;
                any_d2 = true;
                max_res |= nk - 2;
            } else {
                dmax[j] = 1;
            }
        }

        // Precompute per-(w2, lane) costs for state d == 2 when any lane has near >= 2.
        let max_w2 = if any_d2 {
            ((32 - max_res.leading_zeros()) as usize).min(huf::WID_ALPHA - 1)
        } else {
            0
        };
        let mut c2_free = [[f64::INFINITY; 4]; huf::WID_ALPHA];
        let mut c2_extra = [[0.0f64; 4]; huf::WID_ALPHA];
        if any_d2 {
            for w2 in 0..=max_w2 {
                let lo2 = if w2 == 0 {
                    2u32
                } else {
                    2 + (1u32 << (w2 - 1))
                };
                let cap2 = 1u32 + (1u32 << w2);
                let rate = 1.0 + w2 as f64;
                for j in 0..len {
                    if dmax[j] < 2 {
                        continue;
                    }
                    let k = 1 + 4 * gi + j;
                    let ak = a[k];
                    let nk = near[k];
                    let mf = nk.clamp(2, cap2) as f64;
                    let df = mf - ak;
                    let cf = lw * df * df + rate;
                    c2_free[w2][j] = cf;
                    if nk >= lo2 {
                        c2_extra[w2][j] = 0.0;
                    } else {
                        let ml = lo2 as f64;
                        let dl = ml - ak;
                        let cl = lw * dl * dl + rate;
                        c2_extra[w2][j] = cl - cf;
                    }
                }
            }
        }

        let mut opt = Self {
            tris: [0; ternary::TRI_ALPHA],
            costs: [f64::INFINITY; ternary::TRI_ALPHA],
            w2s: [u8::MAX; ternary::TRI_ALPHA],
            lifts: [u8::MAX; ternary::TRI_ALPHA],
            count: 0,
        };

        let d0_lim = dmax[0];
        let d1_lim = if len > 1 { dmax[1] } else { 0 };
        let d2_lim = if len > 2 { dmax[2] } else { 0 };
        let d3_lim = if len > 3 { dmax[3] } else { 0 };

        for d3 in 0..=d3_lim {
            for d2 in 0..=d2_lim {
                for d1 in 0..=d1_lim {
                    for d0 in 0..=d0_lim {
                        let ds = [d0, d1, d2, d3];
                        let tri = d0 + 3 * d1 + 9 * d2 + 27 * d3;
                        let mut has_gt1 = false;
                        let mut base01 = 0.0f64;
                        for j in 0..len {
                            match ds[j] {
                                0 => base01 += c0[j],
                                1 => base01 += c1[j],
                                _ => has_gt1 = true,
                            }
                        }
                        if !has_gt1 {
                            let idx = opt.count;
                            opt.tris[idx] = tri;
                            opt.costs[idx] = base01;
                            opt.w2s[idx] = u8::MAX;
                            opt.lifts[idx] = u8::MAX;
                            opt.count += 1;
                        } else {
                            let mut best_c = f64::INFINITY;
                            let mut best_w = 0u8;
                            let mut best_l = u8::MAX;
                            for w2 in 0..=max_w2 {
                                let mut c = base01 + wid_bits[w2];
                                let mut min_ex = f64::INFINITY;
                                let mut lift_j = u8::MAX;
                                for j in 0..len {
                                    if ds[j] == 2 {
                                        c += c2_free[w2][j];
                                        let ex = c2_extra[w2][j];
                                        if ex < min_ex {
                                            min_ex = ex;
                                            lift_j = j as u8;
                                        }
                                    }
                                }
                                let tot = c + min_ex;
                                if tot < best_c {
                                    best_c = tot;
                                    best_w = w2 as u8;
                                    best_l = if min_ex > 0.0 { lift_j } else { u8::MAX };
                                }
                            }
                            let idx = opt.count;
                            opt.tris[idx] = tri;
                            opt.costs[idx] = best_c;
                            opt.w2s[idx] = best_w;
                            opt.lifts[idx] = best_l;
                            opt.count += 1;
                        }
                    }
                }
            }
        }
        opt
    }

    /// Best `(total_cost, opt_idx)` under ternary Huffman row `tri_bits`.
    /// When `require_nz` is true, skips `tri == 0` (always at `idx == 0`).
    #[inline]
    fn best_for(&self, tri_bits: &[f64; ternary::TRI_ALPHA], require_nz: bool) -> (f64, usize) {
        let start = usize::from(require_nz);
        let mut best_c = f64::INFINITY;
        let mut best_i = start;
        for i in start..self.count {
            let tri = self.tris[i] as usize;
            let c = self.costs[i] + tri_bits[tri];
            if c < best_c {
                best_c = c;
                best_i = i;
            }
        }
        (best_c, best_i)
    }

    fn write_group(
        &self,
        opt_idx: usize,
        gi: usize,
        src: &[f32],
        near: &[u32; 64],
        q: &mut [i32],
        mask: &mut u64,
    ) {
        let len = coef::pk_len(gi);
        let mut tri = self.tris[opt_idx];
        let w2 = self.w2s[opt_idx];
        let lift = self.lifts[opt_idx];
        let (lo2, cap2) = if w2 == u8::MAX {
            (2u32, 2u32)
        } else {
            let w = w2 as u32;
            (
                if w == 0 { 2 } else { 2 + (1u32 << (w - 1)) },
                1u32 + (1u32 << w),
            )
        };
        for j in 0..len {
            let d = tri % 3;
            tri /= 3;
            let k = 1 + 4 * gi + j;
            let z = ZIGZAG[k] as usize;
            let m: u32 = match d {
                0 => 0,
                1 => 1,
                _ => {
                    if lift as usize == j {
                        lo2
                    } else {
                        near[k].clamp(2, cap2)
                    }
                }
            };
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

    // Build per-group optimal base tables lazily or up front (16 groups).
    // Trailing suffix of zero-group distortion.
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

    // Find highest group with any near != 0; still allow up to PK_GROUPS if
    // count_bits prefers it, though practically zero groups past max_nz never win.
    let mut max_nz_group = 0usize;
    for gi in 0..PK_GROUPS {
        for j in 0..coef::pk_len(gi) {
            if near[1 + 4 * gi + j] != 0 {
                max_nz_group = gi + 1;
            }
        }
    }
    // Check up to max(max_nz_group, 1) — any group past max_nz_group is all-zero
    // in `near`, so making it the mandatory-nonzero last group adds both distortion
    // and bits unless count_bits[n] drops dramatically.
    let n_limit = if max_nz_group == 0 {
        1
    } else {
        PK_GROUPS.min(max_nz_group + 1)
    };

    // Memoize best_for(ctx, require_nz) per (gi, d in 0..=5, require_nz).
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
                let opt = opts[gi].get_or_insert_with(|| {
                    let wc = ternary::w2_ctx(ch, gi);
                    GroupOpt::build(gi, lw, &a, &near, &tp.wid[wc])
                });
                let ctx = (ch * 6 + coef::PK_BAND[gi] as usize) * 6 + d;
                let res = opt.best_for(&tp.tri[ctx], require_nz);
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
    let mut tris = [0u8; PK_GROUPS];
    for gi in 0..best_n as usize {
        let opt = opts[gi].as_ref().unwrap();
        let idx = best_sel[gi];
        tris[gi] = opt.tris[idx];
        opt.write_group(idx, gi, src, &near, q, &mut mask);
    }
    *nz = mask;
    (best_n, tris)
}

/// Block-level Ternary-Huf4 trellis search for channel `ch` of block `b`.
/// Luma includes exact lookahead for next-block luma count and both chroma
/// channels' count and ternary-mask contexts.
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
            (n, group_tris(&sc.q[c * 64..][..64], n))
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
                let (cn, ctris) = &chroma[i];
                bits += tp.chroma[i * huf::CLASSES + cl][*cn as usize];
                for gi in 0..*cn as usize {
                    let ctx = huf::wid_ctx(1 + i, gi, n as u32);
                    bits += tp.tri[ctx][ctris[gi] as usize];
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

/// Trellis-quantize one standalone 64-slot AC unit under TernaryHuf prices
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
