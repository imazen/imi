//! Spatial predictors and 8-bit 16-lane row-output writers.
//!
//! Neighbors: `w` (left), `n` (above), `nw`, `ne`. Edge rules:
//! * row 0 always uses predictor `W`; its first pixel predicts 0.
//! * at x == 0: `w = n`, `nw = n`.
//! * at x == width-1: `ne = n`.
//!
//! Shared across all Tag 0 V4 Adaptive rANS profiles (`NeighbourSum`,
//! `ClusteredRes`, and `NorthOnly`) as well as V3 baseline (`recon.rs` / `v1.rs`).

#[cfg(all(test, feature = "encode"))]
#[path = "../predict_parity.rs"]
mod parity;

#[cfg(target_arch = "aarch64")]
mod neon;
pub(crate) mod scalar;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

use crate::adapt_color::AdaptWeights;
use crate::rans::NL;
use crate::{Channels, Error};

pub(crate) const NUM_PREDICTORS: u8 = 7;

pub(crate) const P_W: u8 = 0;
pub(crate) const P_N: u8 = 1;
pub(crate) const P_AVG_WN: u8 = 2;
pub(crate) const P_MED: u8 = 3;
pub(crate) const P_GRAD: u8 = 4;
pub(crate) const P_PAETH: u8 = 5;
pub(crate) const P_AVG_WNE: u8 = 6;
/// Inter frames only (a reference plane from the previous frame): the
/// reference value, W plus the reference's horizontal step, N plus the
/// reference's vertical step.
pub(crate) const P_REF: u8 = 7;
pub(crate) const P_REF_W: u8 = 8;
pub(crate) const P_REF_N: u8 = 9;
/// Predictors valid in inter frames.
pub(crate) const NUM_PREDICTORS_INTER: u8 = 10;

/// Extended stateless modular-safe spatial predictors (IDs 7..=9 in the
/// unified canonical 10-predictor table; IDs 0..=6 match `P_W..=P_AVG_WNE`).
/// `Nctx5` admits `{0, 1, 2, 3, 7}` directly with zero remapping.
pub(crate) const P_MOD_CLAMPED_GRAD: u8 = 7;
pub(crate) const P_MOD_AVG_NNE: u8 = 8;
pub(crate) const P_MOD_PLANAR3: u8 = 9;
#[cfg_attr(not(feature = "encode"), allow(dead_code))]
pub(crate) const NUM_MOD_PREDICTORS: u8 = 10;

/// Pseudo-predictor ID for 32-bit-intermediate Paeth (>14-bit samples).
#[cfg(target_arch = "x86_64")]
pub(crate) const PAETH32: u8 = 15;

#[inline(always)]
pub(crate) fn predict(p: u8, w: u32, n: u32, nw: u32, ne: u32, mask: u32) -> u32 {
    match p {
        P_W => w,
        P_N => n,
        P_AVG_WN => avg(w, n),
        P_MED => med(w, n, nw),
        P_GRAD => (w.wrapping_add(n).wrapping_sub(nw)) & mask,
        P_PAETH => paeth(w, n, nw),
        P_AVG_WNE => avg(w, ne),
        _ => unreachable!(),
    }
}

#[inline(always)]
pub(crate) fn med(w: u32, n: u32, nw: u32) -> u32 {
    let (lo, hi) = if w < n { (w, n) } else { (n, w) };
    if nw >= hi {
        lo
    } else if nw <= lo {
        hi
    } else {
        w.wrapping_add(n).wrapping_sub(nw)
    }
}

/// floor((a + b) / 2) without overflow.
#[inline(always)]
pub(crate) fn avg(a: u32, b: u32) -> u32 {
    (a >> 1) + (b >> 1) + (a & b & 1)
}

#[inline(always)]
pub(crate) fn paeth(a: u32, b: u32, c: u32) -> u32 {
    let p = a as i64 + b as i64 - c as i64;
    let pa = (p - a as i64).abs();
    let pb = (p - b as i64).abs();
    let pc = (p - c as i64).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(all(test, feature = "encode"))]
#[inline(always)]
pub(crate) fn zigzag(d: u32, bits: u32) -> u32 {
    // d is an n-bit modular value; interpret as signed.
    if bits == 0 {
        return 0;
    }
    let mask = (1u32 << bits) - 1;
    let sign = (d >> (bits - 1)) & 1;
    ((d << 1) ^ (0u32.wrapping_sub(sign))) & mask
}

#[inline(always)]
pub(crate) fn unzigzag(u: u32, mask: u32) -> u32 {
    ((u >> 1) ^ (0u32.wrapping_sub(u & 1))) & mask
}

#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn zigzag8(d: u8) -> u32 {
    let s = u32::from(d >> 7);
    ((u32::from(d) << 1) ^ 0u32.wrapping_sub(s)) & 255
}

/// Modular-safe clamped gradient predictor on 8-bit samples.
#[inline(always)]
fn clamped_grad_mod8(w: u8, n: u8, nw: u8, ne: u8) -> u8 {
    let dn = n.wrapping_sub(w) as i8;
    let dnw = nw.wrapping_sub(w) as i8;
    let dne = ne.wrapping_sub(w) as i8;
    let lo = 0.min(dn).min(dne);
    let hi = 0.max(dn).max(dne);
    w.wrapping_add(dn.saturating_sub(dnw).clamp(lo, hi) as u8)
}

/// Modular-safe N/NE midpoint predictor on 8-bit samples.
#[inline(always)]
fn avg_nne_mod8(n: u8, ne: u8) -> u8 {
    let d = ne.wrapping_sub(n) as i8;
    n.wrapping_add((d >> 1) as u8)
}

/// Modular-safe 3-tap planar predictor on 8-bit samples.
#[inline(always)]
fn planar3_mod8(w: u8, n: u8, nw: u8) -> u8 {
    let dn = i32::from(n.wrapping_sub(w) as i8);
    let dnw = i32::from(nw.wrapping_sub(w) as i8);
    let d = (3 * dn - 2 * dnw + 2) >> 2;
    w.wrapping_add(d as i8 as u8)
}

/// Modular-safe spatial prediction for all 10 8-bit predictors (`0..=9`).
#[inline(always)]
pub(crate) fn predict_mod8(p: u8, w: u8, n: u8, nw: u8, ne: u8) -> u8 {
    match p {
        P_W => w,
        P_N => n,
        P_AVG_WN => avg(u32::from(w), u32::from(n)) as u8,
        P_MED => med(u32::from(w), u32::from(n), u32::from(nw)) as u8,
        P_GRAD => w.wrapping_add(n).wrapping_sub(nw),
        P_PAETH => paeth(u32::from(w), u32::from(n), u32::from(nw)) as u8,
        P_AVG_WNE => avg(u32::from(w), u32::from(ne)) as u8,
        P_MOD_CLAMPED_GRAD => clamped_grad_mod8(w, n, nw, ne),
        P_MOD_AVG_NNE => avg_nne_mod8(n, ne),
        P_MOD_PLANAR3 => planar3_mod8(w, n, nw),
        _ => w,
    }
}

/// Modular-safe clamped gradient predictor on 16-bit samples.
#[inline(always)]
fn clamped_grad_mod16(w: u16, n: u16, nw: u16, ne: u16) -> u16 {
    let dn = n.wrapping_sub(w) as i16;
    let dnw = nw.wrapping_sub(w) as i16;
    let dne = ne.wrapping_sub(w) as i16;
    let lo = 0.min(dn).min(dne);
    let hi = 0.max(dn).max(dne);
    w.wrapping_add(dn.saturating_sub(dnw).clamp(lo, hi) as u16)
}

/// Modular-safe N/NE midpoint predictor on 16-bit samples.
#[inline(always)]
fn avg_nne_mod16(n: u16, ne: u16) -> u16 {
    let d = ne.wrapping_sub(n) as i16;
    n.wrapping_add((d >> 1) as u16)
}

/// Modular-safe 3-tap planar predictor on 16-bit samples.
#[inline(always)]
fn planar3_mod16(w: u16, n: u16, nw: u16) -> u16 {
    let dn = i32::from(n.wrapping_sub(w) as i16);
    let dnw = i32::from(nw.wrapping_sub(w) as i16);
    let d = (3 * dn - 2 * dnw + 2) >> 2;
    w.wrapping_add(d as u16)
}

/// Modular-safe spatial prediction for all 10 16-bit predictors (`0..=9`).
#[inline(always)]
pub(crate) fn predict_mod16(p: u8, w: u16, n: u16, nw: u16, ne: u16) -> u16 {
    match p {
        P_W => w,
        P_N => n,
        P_AVG_WN => avg(u32::from(w), u32::from(n)) as u16,
        P_MED => med(u32::from(w), u32::from(n), u32::from(nw)) as u16,
        P_GRAD => w.wrapping_add(n).wrapping_sub(nw),
        P_PAETH => paeth(u32::from(w), u32::from(n), u32::from(nw)) as u16,
        P_AVG_WNE => avg(u32::from(w), u32::from(ne)) as u16,
        P_MOD_CLAMPED_GRAD => clamped_grad_mod16(w, n, nw, ne),
        P_MOD_AVG_NNE => avg_nne_mod16(n, ne),
        P_MOD_PLANAR3 => planar3_mod16(w, n, nw),
        _ => w,
    }
}

#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn zigzag16(d: u16) -> u16 {
    let s = d as i16;
    ((s << 1) ^ (s >> 15)) as u16
}

/// Dispatched 16-lane single-channel 8-bit spatial reconstruction (`0..=9`).
/// When `UNZIGZAG` is true, residuals are unzigzagged before wrapping addition.
pub(crate) fn unpredict_row_u8<const UNZIGZAG: bool>(
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            x86::unpredict_row_k_avx2::<1, UNZIGZAG>(
                t,
                pred_id,
                lw,
                row,
                widths,
                [res],
                [prev_pix],
                [cur_pix],
            );
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            neon::unpredict_row_k_neon::<1, UNZIGZAG>(
                t,
                pred_id,
                lw,
                row,
                widths,
                [res],
                [prev_pix],
                [cur_pix],
            );
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::Wasm128Token::summon() {
            wasm::unpredict_row_wasm::<UNZIGZAG>(
                t, pred_id, lw, row, widths, res, prev_pix, cur_pix,
            );
            return;
        }
    }
    scalar::unpredict_row_u8::<UNZIGZAG>(pred_id, lw, row, widths, res, prev_pix, cur_pix);
}

/// Dispatched 16-lane single-channel 16-bit modular spatial reconstruction.
/// When `UNZIGZAG` is true, residuals are unzigzagged before wrapping addition.
pub(crate) fn unpredict_row_u16<const UNZIGZAG: bool>(
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u16; NL]],
    prev_pix: &[[u16; NL]],
    cur_pix: &mut [[u16; NL]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            x86::unpredict_row_k_u16_avx2::<1, UNZIGZAG>(
                t,
                pred_id,
                lw,
                row,
                widths,
                [res],
                [prev_pix],
                [cur_pix],
            );
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            neon::unpredict_row_k_u16_neon::<1, UNZIGZAG>(
                t,
                pred_id,
                lw,
                row,
                widths,
                [res],
                [prev_pix],
                [cur_pix],
            );
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::Wasm128Token::summon() {
            wasm::unpredict_row_u16_wasm::<UNZIGZAG>(
                t, pred_id, lw, row, widths, res, prev_pix, cur_pix,
            );
            return;
        }
    }
    scalar::unpredict_row_u16::<UNZIGZAG>(pred_id, lw, row, widths, res, prev_pix, cur_pix);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! dispatch_rgb_k {
    ($call1:expr, $call2:expr, $call3:expr, $preds:expr, $row:expr, $res:expr, $prev:expr, $c0:expr, $c1:expr, $c2:expr) => {{
        if $row == 0 || ($preds[0] == $preds[1] && $preds[1] == $preds[2]) {
            ($call3)($preds[0], $res, $prev, [$c0, $c1, $c2]);
        } else if $preds[1] == $preds[2] {
            ($call1)($preds[0], [$res[0]], [$prev[0]], [$c0]);
            ($call2)(
                $preds[1],
                [$res[1], $res[2]],
                [$prev[1], $prev[2]],
                [$c1, $c2],
            );
        } else if $preds[0] == $preds[1] {
            ($call2)(
                $preds[0],
                [$res[0], $res[1]],
                [$prev[0], $prev[1]],
                [$c0, $c1],
            );
            ($call1)($preds[2], [$res[2]], [$prev[2]], [$c2]);
        } else if $preds[0] == $preds[2] {
            ($call2)(
                $preds[0],
                [$res[0], $res[2]],
                [$prev[0], $prev[2]],
                [$c0, $c2],
            );
            ($call1)($preds[1], [$res[1]], [$prev[1]], [$c1]);
        } else {
            ($call1)($preds[0], [$res[0]], [$prev[0]], [$c0]);
            ($call1)($preds[1], [$res[1]], [$prev[1]], [$c1]);
            ($call1)($preds[2], [$res[2]], [$prev[2]], [$c2]);
        }
    }};
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! dispatch_rgba_k {
    ($call1:expr, $call2:expr, $call3:expr, $call4:expr, $preds:expr, $row:expr, $res:expr, $prev:expr, $c0:expr, $c1:expr, $c2:expr, $c3:expr) => {{
        if $row == 0 || ($preds[0] == $preds[1] && $preds[1] == $preds[2] && $preds[2] == $preds[3])
        {
            ($call4)($preds[0], $res, $prev, [$c0, $c1, $c2, $c3]);
        } else if $preds[0] == $preds[1] && $preds[1] == $preds[2] {
            ($call3)(
                $preds[0],
                [$res[0], $res[1], $res[2]],
                [$prev[0], $prev[1], $prev[2]],
                [$c0, $c1, $c2],
            );
            ($call1)($preds[3], [$res[3]], [$prev[3]], [$c3]);
        } else if $preds[0] == $preds[1] && $preds[1] == $preds[3] {
            ($call3)(
                $preds[0],
                [$res[0], $res[1], $res[3]],
                [$prev[0], $prev[1], $prev[3]],
                [$c0, $c1, $c3],
            );
            ($call1)($preds[2], [$res[2]], [$prev[2]], [$c2]);
        } else if $preds[0] == $preds[2] && $preds[2] == $preds[3] {
            ($call3)(
                $preds[0],
                [$res[0], $res[2], $res[3]],
                [$prev[0], $prev[2], $prev[3]],
                [$c0, $c2, $c3],
            );
            ($call1)($preds[1], [$res[1]], [$prev[1]], [$c1]);
        } else if $preds[1] == $preds[2] && $preds[2] == $preds[3] {
            ($call3)(
                $preds[1],
                [$res[1], $res[2], $res[3]],
                [$prev[1], $prev[2], $prev[3]],
                [$c1, $c2, $c3],
            );
            ($call1)($preds[0], [$res[0]], [$prev[0]], [$c0]);
        } else {
            let mut cur_opt = [Some($c0), Some($c1), Some($c2), Some($c3)];
            let mut done = [false; 4];
            for i in 0..4 {
                if done[i] {
                    continue;
                }
                if let Some(j) = (i + 1..4).find(|&j| !done[j] && $preds[j] == $preds[i]) {
                    done[i] = true;
                    done[j] = true;
                    let ci = cur_opt[i].take().unwrap();
                    let cj = cur_opt[j].take().unwrap();
                    ($call2)(
                        $preds[i],
                        [$res[i], $res[j]],
                        [$prev[i], $prev[j]],
                        [ci, cj],
                    );
                }
            }
            for i in 0..4 {
                if let Some(ci) = cur_opt[i].take() {
                    ($call1)($preds[i], [$res[i]], [$prev[i]], [ci]);
                }
            }
        }
    }};
}

/// Reconstruct 3 8-bit channels together, interleaving channels that share a
/// predictor (`K = 3` or `K = 2`) on AVX2 and NEON to hide loop-carried latency.
pub(crate) fn unpredict_rgb_u8<const UNZIGZAG: bool>(
    preds: [u8; 3],
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u8; NL]]; 3],
    prev_pix: [&[[u8; NL]]; 3],
    cur_pix: [&mut [[u8; NL]]; 3],
) {
    let [c0, c1, c2] = cur_pix;
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            dispatch_rgb_k!(
                |p, r, pv, c| x86::unpredict_row_k_avx2::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_avx2::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_avx2::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2
            );
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            dispatch_rgb_k!(
                |p, r, pv, c| neon::unpredict_row_k_neon::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_neon::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_neon::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2
            );
            return;
        }
    }
    unpredict_row_u8::<UNZIGZAG>(preds[0], lw, row, widths, res[0], prev_pix[0], c0);
    unpredict_row_u8::<UNZIGZAG>(preds[1], lw, row, widths, res[1], prev_pix[1], c1);
    unpredict_row_u8::<UNZIGZAG>(preds[2], lw, row, widths, res[2], prev_pix[2], c2);
}

/// Reconstruct 4 8-bit channels (`[G, R', B', A]`) together, interleaving
/// channels that share a predictor (`K = 4`, `3 + 1`, `2 + 2`, `2 + 1 + 1`).
pub(crate) fn unpredict_rgba_u8<const UNZIGZAG: bool>(
    preds: [u8; 4],
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u8; NL]]; 4],
    prev_pix: [&[[u8; NL]]; 4],
    cur_pix: [&mut [[u8; NL]]; 4],
) {
    let [c0, c1, c2, c3] = cur_pix;
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            dispatch_rgba_k!(
                |p, r, pv, c| x86::unpredict_row_k_avx2::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_avx2::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_avx2::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_avx2::<4, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2,
                c3
            );
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            dispatch_rgba_k!(
                |p, r, pv, c| neon::unpredict_row_k_neon::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_neon::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_neon::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_neon::<4, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2,
                c3
            );
            return;
        }
    }
    unpredict_row_u8::<UNZIGZAG>(preds[0], lw, row, widths, res[0], prev_pix[0], c0);
    unpredict_row_u8::<UNZIGZAG>(preds[1], lw, row, widths, res[1], prev_pix[1], c1);
    unpredict_row_u8::<UNZIGZAG>(preds[2], lw, row, widths, res[2], prev_pix[2], c2);
    unpredict_row_u8::<UNZIGZAG>(preds[3], lw, row, widths, res[3], prev_pix[3], c3);
}

/// Reconstruct 3 16-bit channels together, interleaving channels that share a
/// predictor (`K = 3` or `K = 2`) on AVX2 and NEON to hide loop-carried latency.
pub(crate) fn unpredict_rgb_u16<const UNZIGZAG: bool>(
    preds: [u8; 3],
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u16; NL]]; 3],
    prev_pix: [&[[u16; NL]]; 3],
    cur_pix: [&mut [[u16; NL]]; 3],
) {
    let [c0, c1, c2] = cur_pix;
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            dispatch_rgb_k!(
                |p, r, pv, c| x86::unpredict_row_k_u16_avx2::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_u16_avx2::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_u16_avx2::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2
            );
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            dispatch_rgb_k!(
                |p, r, pv, c| neon::unpredict_row_k_u16_neon::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_u16_neon::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_u16_neon::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2
            );
            return;
        }
    }
    unpredict_row_u16::<UNZIGZAG>(preds[0], lw, row, widths, res[0], prev_pix[0], c0);
    unpredict_row_u16::<UNZIGZAG>(preds[1], lw, row, widths, res[1], prev_pix[1], c1);
    unpredict_row_u16::<UNZIGZAG>(preds[2], lw, row, widths, res[2], prev_pix[2], c2);
}

/// Reconstruct 4 16-bit channels together, interleaving channels that share a
/// predictor (`2 + 2`, `3 + 1`, `2 + 1 + 1`) on AVX2 and NEON.
pub(crate) fn unpredict_rgba_u16<const UNZIGZAG: bool>(
    preds: [u8; 4],
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: [&[[u16; NL]]; 4],
    prev_pix: [&[[u16; NL]]; 4],
    cur_pix: [&mut [[u16; NL]]; 4],
) {
    let [c0, c1, c2, c3] = cur_pix;
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V3Token::summon() {
            dispatch_rgba_k!(
                |p, r, pv, c| x86::unpredict_row_k_u16_avx2::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_u16_avx2::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| x86::unpredict_row_k_u16_avx2::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p,
                 r: [&[[u16; NL]]; 4],
                 pv: [&[[u16; NL]]; 4],
                 [a, b, c, d]: [&mut [[u16; NL]]; 4]| {
                    x86::unpredict_row_k_u16_avx2::<2, UNZIGZAG>(
                        t,
                        p,
                        lw,
                        row,
                        widths,
                        [r[0], r[1]],
                        [pv[0], pv[1]],
                        [a, b],
                    );
                    x86::unpredict_row_k_u16_avx2::<2, UNZIGZAG>(
                        t,
                        p,
                        lw,
                        row,
                        widths,
                        [r[2], r[3]],
                        [pv[2], pv[3]],
                        [c, d],
                    );
                },
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2,
                c3
            );
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            dispatch_rgba_k!(
                |p, r, pv, c| neon::unpredict_row_k_u16_neon::<1, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_u16_neon::<2, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p, r, pv, c| neon::unpredict_row_k_u16_neon::<3, UNZIGZAG>(
                    t, p, lw, row, widths, r, pv, c
                ),
                |p,
                 r: [&[[u16; NL]]; 4],
                 pv: [&[[u16; NL]]; 4],
                 [a, b, c, d]: [&mut [[u16; NL]]; 4]| {
                    neon::unpredict_row_k_u16_neon::<2, UNZIGZAG>(
                        t,
                        p,
                        lw,
                        row,
                        widths,
                        [r[0], r[1]],
                        [pv[0], pv[1]],
                        [a, b],
                    );
                    neon::unpredict_row_k_u16_neon::<2, UNZIGZAG>(
                        t,
                        p,
                        lw,
                        row,
                        widths,
                        [r[2], r[3]],
                        [pv[2], pv[3]],
                        [c, d],
                    );
                },
                preds,
                row,
                res,
                prev_pix,
                c0,
                c1,
                c2,
                c3
            );
            return;
        }
    }
    unpredict_row_u16::<UNZIGZAG>(preds[0], lw, row, widths, res[0], prev_pix[0], c0);
    unpredict_row_u16::<UNZIGZAG>(preds[1], lw, row, widths, res[1], prev_pix[1], c1);
    unpredict_row_u16::<UNZIGZAG>(preds[2], lw, row, widths, res[2], prev_pix[2], c2);
    unpredict_row_u16::<UNZIGZAG>(preds[3], lw, row, widths, res[3], prev_pix[3], c3);
}

/// Fused inverse color transform (`decor` 0=None, 1=SubGreen, or `adapt`) +
/// 16-lane de-interleave transpose + Gray8/RGB8/RGBA8 packed row output.
///
/// Channel slot convention matches V1/V4: `[G, R', B', A]` for RGB/RGBA, `[Y]` for Gray.
pub(crate) fn write_row_u8(
    channels: Channels,
    planes: [&[[u8; NL]]; 4],
    decor: u8,
    adapt: Option<&AdaptWeights>,
    widths: &[u32; NL],
    active: usize,
    lw: usize,
    out_row: &mut [u8],
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        #[cfg(feature = "avx512")]
        if matches!(channels, Channels::Rgb | Channels::Rgba)
            && let Some(t4x) = archmage::X64V4xToken::summon()
        {
            match channels {
                Channels::Rgb => {
                    x86::write_row_rgb_v4x::<3>(t4x, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                Channels::Rgba => {
                    x86::write_row_rgb_v4x::<4>(t4x, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                _ => {}
            }
        }
        if let Some(t) = archmage::X64V3Token::summon() {
            match channels {
                Channels::Gray => {
                    x86::write_row_gray_avx2(t, planes[0], widths, lw, out_row);
                    return Ok(());
                }
                Channels::Rgb => {
                    x86::write_row_rgb_avx2::<3>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                Channels::Rgba => {
                    x86::write_row_rgb_avx2::<4>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                _ => return Err(Error::Corrupt("unsupported 8-bit channel layout")),
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            match channels {
                Channels::Gray => {
                    neon::write_row_neon::<1>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                Channels::Rgb => {
                    neon::write_row_neon::<3>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                Channels::Rgba => {
                    neon::write_row_neon::<4>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                _ => return Err(Error::Corrupt("unsupported 8-bit channel layout")),
            }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::Wasm128Token::summon() {
            match channels {
                Channels::Gray => {
                    wasm::write_row_wasm::<1>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                Channels::Rgb => {
                    wasm::write_row_wasm::<3>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                Channels::Rgba => {
                    wasm::write_row_wasm::<4>(t, planes, decor, adapt, widths, lw, out_row);
                    return Ok(());
                }
                _ => return Err(Error::Corrupt("unsupported 8-bit channel layout")),
            }
        }
    }
    scalar::write_row_u8(channels, planes, decor, adapt, widths, active, lw, out_row)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    #[test]
    fn zigzag_roundtrip() {
        for bits in 1..=16u32 {
            let mask = (1u32 << bits) - 1;
            let mut seen = alloc::vec![false; 1 << bits];
            for d in 0..=mask {
                let u = zigzag(d, bits);
                assert!(u <= mask);
                assert!(!seen[u as usize]);
                seen[u as usize] = true;
                assert_eq!(unzigzag(u, mask), d);
            }
            // Small magnitudes map to small codes.
            assert_eq!(zigzag(0, bits), 0);
            if bits > 1 {
                assert_eq!(zigzag(mask, bits), 1); // -1
                assert_eq!(zigzag(1, bits), 2);
            }
        }
    }
}
