//! Experimental L1-cache-tight 16-lane rANS lossless coder (`H_RANS_V2`).
//!
//! Combines four SIMD-friendly improvements over baseline V1/V4 rANS:
//! 1. **L1-tight probability resolution (`LOG_M = 8` or `9`, `M = 256` or `512`)**
//!    with `NCTX ∈ {4, 8, 16}` contexts (`8 KiB`–`32 KiB` per slot, `1–2 KiB` per
//!    hot context — half the per-context L1d working set of `LOG_M = 10`).
//! 2. **Pure residual-only 64-class `Grid3Res` context** (`act8 × cr_bit × sw × sn`)
//!    requiring zero pixel access inside `decode_row`, mapped to `0..NCTX` via a
//!    single 64-byte L1 LUT (`vpermb` on AVX-512, `vqtbl4q_u8` on NEON).
//! 3. **10 stateless modular-safe spatial predictors** (`Base7` + `ClampedGradMod`,
//!    `AvgNNeMod`, `Planar3Mod`), all 16-lane SIMD parallel, paired with per-lane
//!    `DECOR_ADAPT_PIX = 4` lifting.
//! 4. **Per-stripe clustered rANS models (`1..=4` buckets per slot)** in the file
//!    head (zero per-pixel decode overhead).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(all(test, feature = "encode"))]
use crate::ImageInfo;
#[cfg(feature = "encode")]
use crate::SampleType;
use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::predict::{self, P_AVG_WN, P_AVG_WNE, P_GRAD, P_MED, P_N, P_PAETH, P_W, unzigzag};
use crate::rans::{NL, RANS_L, Words};
use crate::tokens::TokenCfg;
use crate::{ByteReader, Channels, Error};

#[cfg(all(feature = "encode", any(feature = "lab", test)))]
use crate::Metadata;
#[cfg(feature = "encode")]
use crate::{ImageRef, put_varint};
#[cfg(all(test, feature = "encode"))]
use how_far::NoPulse;
#[cfg(feature = "encode")]
use how_far::Pulse;

const BAD_RANS_V2: Error = Error::Corrupt("experimental rANS context stream");

pub(crate) const RAW_CLASSES: usize = 64;
#[cfg(feature = "encode")]
pub(crate) const MAX_BUCKETS: usize = 4;
#[cfg(feature = "encode")]
pub(crate) const RUN_MIN: u32 = 4;
pub(crate) const RUN_CAP: u32 = 1 << 15;

// Extended stateless modular-safe predictors (7..=9; 0..=6 match crate::predict).
const P_CLAMPED_GRAD: u8 = 7;
const P_AVG_NNE: u8 = 8;
const P_PLANAR3: u8 = 9;
const NUM_PREDS: u8 = 10;

/// Configuration for the experimental L1-tight rANS context encoder.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RansV2Config {
    /// Probability table log2 scale: `8` (`M=256`, `1 KiB/ctx`) or `9` (`M=512`, `2 KiB/ctx`).
    pub log_m: u8,
    /// Maximum contexts per slot model: `4`, `8`, or `16`.
    pub nctx: u8,
    /// Hybrid-uint direct token bits (`3`, `4`, or `5`; `m = 2`).
    pub k_low: u8,
    /// Per-stripe clustered models per slot (`1..=4`).
    pub buckets: u8,
    /// Stripe height in rows (0 = automatic, default 64).
    pub stripe_rows: u32,
    /// Minimum per-stripe byte savings (in permille, e.g. `8` = `0.8%`) required for
    /// 3-way hybrid encoding to choose rANS V2 over standard IMI V4 on a stripe.
    /// `0` selects the strictly smallest representation on every stripe.
    pub rans_gain_permille: u16,
}

#[cfg(feature = "encode")]
impl RansV2Config {
    /// Half-L1 preset (`8 KiB/slot`, `24 KiB` for all 3 RGB slots — fits in 32 KiB L1d).
    pub const fn l1_compact() -> Self {
        Self {
            log_m: 8,
            nctx: 8,
            k_low: 3,
            buckets: 4,
            stripe_rows: 64,
            rans_gain_permille: 0,
        }
    }

    /// Balanced preset (`16 KiB/slot`, `log_m = 9`, `nctx = 8`, `8‰` stripe margin)
    /// across all supported U8 channel layouts (Gray, RGB, RGBA).
    pub const fn balanced_for(_channels: Channels) -> Self {
        Self {
            log_m: 9,
            nctx: 8,
            k_low: 4,
            buckets: 4,
            stripe_rows: 64,
            rans_gain_permille: 8,
        }
    }

    /// Maximum-ratio preset (`32 KiB/slot`, `log_m = 9`, `nctx = 16`, `0‰` stripe margin)
    /// across all supported U8 channel layouts (Gray, RGB, RGBA).
    pub const fn max_ratio_for(channels: Channels) -> Self {
        Self {
            log_m: 9,
            nctx: 16,
            rans_gain_permille: 0,
            ..Self::balanced_for(channels)
        }
    }

    fn validate(self) -> Result<(), Error> {
        if !matches!(self.log_m, 8 | 9)
            || !matches!(self.nctx, 4 | 8 | 16)
            || !matches!(self.k_low, 3..=5)
            || !(1..=MAX_BUCKETS as u8).contains(&self.buckets)
            || self.rans_gain_permille > 500
        {
            return Err(Error::InvalidInput("invalid RansV2Config"));
        }
        Ok(())
    }
}

#[cfg(feature = "encode")]
impl Default for RansV2Config {
    fn default() -> Self {
        Self::balanced_for(Channels::Rgb)
    }
}

// =============================================================================
// Modular-safe spatial predictors (0..=9)
// =============================================================================

#[inline(always)]
fn clamped_grad_mod8(w: u8, n: u8, nw: u8, ne: u8) -> u8 {
    let dn = n.wrapping_sub(w) as i8 as i32;
    let dnw = nw.wrapping_sub(w) as i8 as i32;
    let dne = ne.wrapping_sub(w) as i8 as i32;
    let dg = dn - dnw;
    let lo = 0.min(dn).min(dne);
    let hi = 0.max(dn).max(dne);
    w.wrapping_add(dg.clamp(lo, hi) as i8 as u8)
}

#[inline(always)]
fn avg_nne_mod8(n: u8, ne: u8) -> u8 {
    let d = ne.wrapping_sub(n) as i8 as i32;
    n.wrapping_add((d >> 1) as i8 as u8)
}

#[inline(always)]
fn planar3_mod8(w: u8, n: u8, nw: u8) -> u8 {
    let dn = n.wrapping_sub(w) as i8 as i32;
    let dnw = nw.wrapping_sub(w) as i8 as i32;
    let d = (3 * dn - 2 * dnw + 2) >> 2;
    w.wrapping_add(d as i8 as u8)
}

#[inline(always)]
fn predict8(p: u8, w: u8, n: u8, nw: u8, ne: u8) -> u8 {
    match p {
        P_W => w,
        P_N => n,
        P_AVG_WN => predict::avg(u32::from(w), u32::from(n)) as u8,
        P_MED => predict::med(u32::from(w), u32::from(n), u32::from(nw)) as u8,
        P_GRAD => w.wrapping_add(n).wrapping_sub(nw),
        P_PAETH => predict::paeth(u32::from(w), u32::from(n), u32::from(nw)) as u8,
        P_AVG_WNE => predict::avg(u32::from(w), u32::from(ne)) as u8,
        P_CLAMPED_GRAD => clamped_grad_mod8(w, n, nw, ne),
        P_AVG_NNE => avg_nne_mod8(n, ne),
        P_PLANAR3 => planar3_mod8(w, n, nw),
        _ => w,
    }
}

#[cfg(feature = "encode")]
#[inline(always)]
fn zigzag8(d: u8) -> u32 {
    let s = u32::from(d >> 7);
    ((u32::from(d) << 1) ^ 0u32.wrapping_sub(s)) & 255
}

// =============================================================================
// Token table & Decoder Model
// =============================================================================

#[inline(always)]
fn token_cfg(k_low: u8) -> TokenCfg {
    TokenCfg::v1(u32::from(k_low), 2, 8)
}

#[inline(always)]
fn active_alphabet(tc: TokenCfg) -> usize {
    let run_end = tc.run(RUN_CAP).0 as usize + 1;
    run_end.min(tc.alphabet() as usize)
}
#[inline(always)]
fn grid3res_raw_ctx(
    uw: u32,
    un: u32,
    unw: u32,
    une: u32,
    u_cross: u32,
    has_cross: bool,
    x: usize,
    row: usize,
) -> usize {
    let base_sum = match (x > 0, row > 0) {
        (true, true) => uw + un,
        (true, false) => 2 * uw,
        (false, true) => 2 * un,
        (false, false) => 0,
    };
    let act = (base_sum << 1) + unw + une;
    let act8 = ((32 - act.leading_zeros()) as usize).min(7);
    let cr_bit = if has_cross {
        usize::from(u_cross > 2)
    } else {
        usize::from(unw + une > uw + un + 2)
    };
    let sw = (uw & 1) as usize;
    let sn = (un & 1) as usize;
    (act8 << 3) | (cr_bit << 2) | (sw << 1) | sn
}

#[derive(Default)]
pub(crate) struct RansV2Scratch {
    res_cur: [Vec<[u8; NL]>; 4],
    res_prev: [Vec<[u8; NL]>; 4],
    res_next0: Vec<[u8; NL]>,
    pix_cur: [Vec<[u8; NL]>; 4],
    pix_prev: [Vec<[u8; NL]>; 4],
    preds: [Vec<u8>; 4],
}

impl RansV2Scratch {
    fn prepare(&mut self, nch: usize, lw: usize, rows: usize) {
        self.res_next0.resize(lw, [0u8; NL]);
        for s in 0..nch {
            self.res_cur[s].resize(lw, [0u8; NL]);
            self.res_prev[s].resize(lw, [0u8; NL]);
            self.pix_cur[s].resize(lw, [0u8; NL]);
            self.pix_prev[s].resize(lw, [0u8; NL]);
            self.preds[s].resize(rows, 0);
        }
    }
}

pub(crate) struct LaneStateV2 {
    pub(crate) x: [u32; NL],
    pub(crate) run: [u32; NL],
    pub(crate) wp: usize,
}

fn lane_widths(width: usize) -> (usize, [u32; NL], usize) {
    let lw = width.div_ceil(NL).max(1);
    let mut widths = [0u32; NL];
    let mut active = 0usize;
    for (l, w) in widths.iter_mut().enumerate() {
        let start = l * lw;
        if start < width {
            *w = lw.min(width - start) as u32;
            active = l + 1;
        }
    }
    (lw, widths, active)
}

pub(crate) fn execution_cost(width: u128, rows: u128, bpp: u128) -> Result<(u128, u128), Error> {
    let pixels = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    if pixels == 0 {
        return Err(Error::TooLarge);
    }
    let lw = width.div_ceil(NL as u128);
    let state = lw * (NL as u128) * 16 * bpp + rows * bpp + 4096;
    let work = pixels * (bpp + 4) + rows;
    Ok((state, work))
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod avx512;
mod decode;
#[cfg(feature = "encode")]
mod encode;
mod header;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_rans;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
mod x86_pixels;

pub(crate) use decode::decode_stripe;
#[cfg(feature = "encode")]
pub(crate) use encode::encode_parts_rects;
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
pub use encode::{encode_lossless_hybrid_rans_v2_zstd, encode_lossless_rans_v2};
use header::{DecModelV2, DecTableV2};
pub(crate) use header::{MAX_HEADER_BYTES, RansV2Header};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use header::{TBL_LEN_M8, TBL_LEN_M9};

#[cfg(all(test, feature = "encode"))]
mod tests;
