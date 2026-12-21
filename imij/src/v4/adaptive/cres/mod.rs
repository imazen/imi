//! `P_CRES_L8` and `P_CRES_L9` (`ClusteredRes` + `Mod10` + `SetupImmutable`)
//! L1-cache-tight 16-lane rANS lossless profiles folded into V4 Adaptive Models.
//!
//! Combines four SIMD-friendly mechanisms:
//! 1. **L1-tight probability resolution**: `P_CRES_L8` (`log_m = 8, nctx = 8`,
//!    `8 KiB/slot`) and `P_CRES_L9` (`log_m = 9, nctx ∈ {8, 16}`,
//!    `16–32 KiB/slot`).
//! 2. **Pure residual-only 64-class `Grid3Res` context** (`act8 × cr_bit × sw × sn`)
//!    requiring zero pixel access inside `decode_row`, mapped to `0..nctx` via a
//!    single 64-byte L1 LUT (`vpermb` on AVX-512, `vqtbl4q_u8` on NEON).
//! 3. **10 stateless modular-safe spatial predictors** (`PredSet::Mod10`,
//!    canonical IDs `0..=9`), all 16-lane SIMD parallel, paired with per-lane
//!    `DECOR_ADAPT_PIX = 4` lifting (strictly gated by `Feature::AdaptiveColor`).
//! 4. **Per-slot multi-model clustering (`1..=4` models per slot)** stored in
//!    the unified `AdaptiveModelTable` (zero per-pixel decode overhead).

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::coding_layout::Layout;
#[cfg(feature = "encode")]
use crate::predict::{
    self, NUM_MOD_PREDICTORS as NUM_PREDS, P_MED, predict_mod8 as predict8, predict_mod16, zigzag8,
    zigzag16,
};
use crate::predict::{P_N, P_W};
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::rans::HybridUintSpec;
use crate::rans::{LaneState, NL, RANS_L, Words, lane_widths};
use crate::tokens::TokenCfg;
use crate::{ByteReader, Channels, Error, ImageInfo, SampleType};

#[cfg(all(feature = "encode", any(feature = "lab", test)))]
use crate::Metadata;
#[cfg(feature = "encode")]
use crate::{ImageRef, put_varint};
#[cfg(feature = "encode")]
use how_far::Pulse;

use super::freq;
use super::{BAD_ADAPTIVE, PredSet};
#[cfg(feature = "encode")]
use super::{CtxModel, TableScope};

pub(crate) const RAW_CLASSES: usize = 64;
#[cfg(feature = "encode")]
pub(crate) const MAX_BUCKETS: usize = 4;
#[cfg(feature = "encode")]
pub(crate) const RUN_MIN: u32 = 4;
pub(crate) const RUN_CAP: u32 = 1 << 15;

pub(crate) const TBL_LEN_M9: usize = 16 << 9;

/// Configuration for the V4 `ClusteredRes` (`P_CRES_L9`) encoder.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CresConfig {
    /// Probability table log2 scale (`9`, `M=512`, `P_CRES_L9`).
    pub log_m: u8,
    /// Maximum contexts per slot model (`16`, `P_CRES_L9`).
    pub nctx: u8,
    /// Hybrid-uint direct token bits (`3`, `4`, or `5`; `m = 2`).
    pub k_low: u8,
    /// Per-stripe clustered models per slot (`1..=4`).
    pub buckets: u8,
    /// Stripe height in rows (0 = automatic, default 64).
    pub stripe_rows: u32,
    /// Minimum per-stripe byte savings (in permille, e.g. `8` = `0.8%`) required for
    /// hybrid encoding to choose `ClusteredRes` over `NeighbourSum` on a stripe.
    /// `0` selects the strictly smallest representation on every stripe.
    pub rans_gain_permille: u16,
}

#[cfg(feature = "encode")]
impl CresConfig {
    /// Maximum-ratio preset (`P_CRES_L9`: `log_m = 9`, `nctx = 16`, `32 KiB/slot`, `0‰` margin)
    /// across all supported U8/U16/F16 channel layouts (Gray, RGB, RGBA).
    pub const fn max_ratio_for(_channels: Channels) -> Self {
        Self {
            log_m: 9,
            nctx: 16,
            k_low: 4,
            buckets: 4,
            stripe_rows: 64,
            rans_gain_permille: 0,
        }
    }

    /// Compact / max-ratio 16-bit preset (`P_CRES_L9`: `log_m = 9`, `nctx = 16`, `32 KiB/slot`, `k = 4`, `4` buckets).
    pub const fn compact_u16() -> Self {
        Self::max_ratio_for(Channels::Rgb)
    }

    pub(crate) fn validate(self) -> Result<(), Error> {
        let admitted_profile = self.log_m == 9 && self.nctx == 16;
        if !admitted_profile
            || !matches!(self.k_low, 3..=5)
            || !(1..=MAX_BUCKETS as u8).contains(&self.buckets)
            || self.rans_gain_permille > 500
        {
            return Err(Error::InvalidInput("invalid CresConfig"));
        }
        Ok(())
    }
}

#[cfg(feature = "encode")]
impl Default for CresConfig {
    fn default() -> Self {
        Self::max_ratio_for(Channels::Rgb)
    }
}

// =============================================================================
// Token table & Decoder Model
// =============================================================================

#[inline(always)]
pub(crate) fn token_cfg_for_depth(k_low: u8, depth: u8) -> TokenCfg {
    TokenCfg::v1(u32::from(k_low), 2, u32::from(depth))
}

#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn token_cfg(k_low: u8) -> TokenCfg {
    token_cfg_for_depth(k_low, 8)
}

/// Compress a decoded residual `u` (`0..=65535`) into its 8-bit `Grid3Res` context code:
/// `(u >> ctx_shift).min(255) as u8`. For U8 (`ctx_shift == 0`, `u <= 255`), this is identity.
#[inline(always)]
pub(crate) fn res_ctx8(u: u32, ctx_shift: u8) -> u8 {
    (u >> ctx_shift).min(255) as u8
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

/// Decoded single-model `ClusteredRes` (`P_CRES_L9`) table for one slot.
pub(crate) struct DecModelV2 {
    pub(crate) ctx_map: [u8; RAW_CLASSES],
    /// Flat decode table of length `16 << 9 = 8192` (power of two).
    /// Entry: `(freq - 1) | (bias << 10) | (sym << 20) | (nb << 28)`.
    pub(crate) dec: Box<[u32; TBL_LEN_M9]>,
    pub(crate) tok: Vec<(u32, u32, bool)>,
    pub(crate) ctx_shift: u8,
    pub(crate) depth: u8,
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    pub(crate) k_low: u8,
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    pub(crate) vt: u32,
}

impl DecModelV2 {
    fn from_freqs(
        ctx_map: [u8; RAW_CLASSES],
        freqs: &[[u32; 256]; 16],
        k_low: u8,
        depth: u8,
        ctx_shift: u8,
    ) -> Result<Self, Error> {
        let admitted = match depth {
            8 => ctx_shift == 0,
            16 => ctx_shift <= 15,
            _ => false,
        };
        if !admitted || !matches!(k_low, 3..=5) {
            return Err(BAD_ADAPTIVE);
        }
        const M_TOTAL: u32 = 1u32 << 9;
        let tc = token_cfg_for_depth(k_low, depth);
        let vt = tc.value_tokens() as usize;
        let active_asz = active_alphabet(tc);
        let mut tok = Vec::new();
        tok.try_reserve_exact(active_asz)
            .map_err(|_| Error::TooLarge)?;
        for s in 0..active_asz {
            if s < vt {
                let (base, nb) = crate::tokens::hybrid_base(s as u32, tc.k, tc.m);
                tok.push((base, nb, false));
            } else {
                let (base, nb) = crate::tokens::hybrid_base((s - vt) as u32, tc.rk, tc.rm);
                tok.push((base, nb, true));
            }
        }
        let raw = bytemuck::allocation::try_zeroed_slice_box::<u32>(TBL_LEN_M9)
            .map_err(|_| Error::TooLarge)?;
        let mut dec: Box<[u32; TBL_LEN_M9]> = raw.try_into().ok().ok_or(BAD_ADAPTIVE)?;
        for (c, f_row) in freqs.iter().enumerate() {
            let active_row = &f_row[..active_asz];
            let sum = active_row
                .iter()
                .try_fold(0u32, |acc, &f| acc.checked_add(f))
                .ok_or(BAD_ADAPTIVE)?;
            if sum != M_TOTAL {
                return Err(BAD_ADAPTIVE);
            }
            let start = c << 9;
            crate::rans::fill_context_lut(
                &mut dec[start..start + M_TOTAL as usize],
                active_row,
                |s| tok[s].1,
            );
        }
        for &m in &ctx_map {
            if m >= 16 {
                return Err(BAD_ADAPTIVE);
            }
        }
        Ok(Self {
            ctx_map,
            dec,
            tok,
            ctx_shift,
            depth,
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            k_low,
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            vt: vt as u32,
        })
    }
}

/// Decoded `P_CRES_L9` model: one `DecModelV2` per coded slot.
pub(crate) struct CresModel {
    pub(crate) slots: Vec<DecModelV2>,
}

/// Retained memory charge for one `P_CRES_L9` model across `num_slots` slots.
#[inline]
pub(crate) fn retained_bytes(num_slots: usize) -> u128 {
    let table = (TBL_LEN_M9 as u128) * 4;
    (num_slots as u128) * (table + 2048)
}

/// Conservative decoder model bytes for planner budget checks across `buckets` models.
#[cfg(feature = "encode")]
#[inline]
pub(crate) fn model_bytes(contexts: u128, buckets: u128, slots: u128) -> u128 {
    let table = (TBL_LEN_M9 as u128) * 4;
    slots * buckets * (table + 2048) + contexts * 1024 + 4096
}

/// Read and validate a 32-byte 4-bit packed `ClusteredRes` context map (64 classes).
fn read_ctx_map_64(r: &mut ByteReader<'_>) -> Result<[u8; RAW_CLASSES], Error> {
    let raw = r.bytes(RAW_CLASSES / 2)?;
    let mut ctx_map = [0u8; RAW_CLASSES];
    for (i, &b) in raw.iter().enumerate() {
        ctx_map[2 * i] = b & 0x0f;
        ctx_map[2 * i + 1] = b >> 4;
    }
    Ok(ctx_map)
}

/// Pass-1 validation of `P_CRES_L9` `slot_tables` without allocating LUTs.
pub(crate) fn validate_slot_tables(
    r: &mut ByteReader<'_>,
    layout: &Layout,
    k_low: u8,
) -> Result<(), Error> {
    let depth = layout.slot_bits.first().copied().unwrap_or(8) as u8;
    let tc = token_cfg_for_depth(k_low, depth);
    let full_asz = tc.alphabet() as usize;
    let run_cap_end = crate::rans::run_cap_end(&tc);
    const M_TOTAL: u32 = 1u32 << 9;
    for _ in 0..layout.slot_bits.len() {
        let _ = read_ctx_map_64(r)?;
        for _ in 0..16 {
            freq::validate_freq_table(r, full_asz, M_TOTAL, false, Some(run_cap_end))?;
        }
    }
    Ok(())
}

/// Pass-2 fallible allocation and parsing of `P_CRES_L9` `slot_tables`.
pub(crate) fn parse_slot_tables(
    r: &mut ByteReader<'_>,
    layout: &Layout,
    k_low: u8,
    ctx_shift: u8,
) -> Result<CresModel, Error> {
    let ns = layout.slot_bits.len();
    let depth = layout.slot_bits.first().copied().unwrap_or(8) as u8;
    let tc = token_cfg_for_depth(k_low, depth);
    let full_asz = tc.alphabet() as usize;
    let run_cap_end = crate::rans::run_cap_end(&tc);
    const M_TOTAL: u32 = 1u32 << 9;

    let mut slots = Vec::new();
    slots.try_reserve_exact(ns).map_err(|_| Error::TooLarge)?;
    let mut freqs = [[0u32; 256]; 16];
    for _ in 0..ns {
        let ctx_map = read_ctx_map_64(r)?;
        for f_row in &mut freqs {
            freq::read_freq_table(r, full_asz, M_TOTAL, false, Some(run_cap_end), f_row)?;
        }
        slots.push(DecModelV2::from_freqs(
            ctx_map, &freqs, k_low, depth, ctx_shift,
        )?);
    }
    Ok(CresModel { slots })
}

/// Serialize one `P_CRES_L9` `AdaptiveModelDef` for `nch` U8/U16/F16 slots.
#[cfg(feature = "encode")]
pub(crate) fn write_cres_model_def(
    cfg: CresConfig,
    nch: usize,
    depth: u8,
    ctx_shift: u8,
    slot_models: &[(&[u8; RAW_CLASSES], &[Vec<u32>])],
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    cfg.validate()?;
    if slot_models.len() != nch
        || !matches!(nch, 1 | 3 | 4)
        || !matches!(depth, 8 | 16)
        || (depth == 8 && ctx_shift != 0)
        || (depth == 16 && ctx_shift > 15)
    {
        return Err(Error::InvalidInput("P_CRES model def shape mismatch"));
    }
    let scale_code = 1u8; // log_m = 9
    let nctx_code = 2u8; // nctx = 16
    let cross_channel = nch >= 3;
    // header_0: ctx_model=1 (ClusteredRes), scale_code, pred_set=1 (Mod10), table_scope=0 (SetupImmutable)
    let header_0 = (CtxModel::ClusteredRes as u8)
        | (scale_code << 3)
        | ((PredSet::Mod10 as u8) << 5)
        | ((TableScope::SetupImmutable as u8) << 7);
    // header_1: nctx_code, allow_runs=1, cross_channel, direct_u8=0, per_slot_predictors=1
    let header_1 = nctx_code | (1u8 << 2) | (u8::from(cross_channel) << 3) | (1u8 << 5);
    out.push(header_0);
    out.push(header_1);
    // token_params: k, m=2, rk=k, rm=2
    out.push(cfg.k_low);
    out.push(2);
    out.push(cfg.k_low);
    out.push(2);
    // ctx_params: ctx_shift byte present iff max_depth > 8.
    if depth > 8 {
        out.push(ctx_shift);
    }

    let tc = token_cfg_for_depth(cfg.k_low, depth);
    let full_asz = tc.alphabet() as usize;
    let m_total = 1u32 << cfg.log_m;
    let mut padded = [0u32; 256];
    for &(ctx_map, freqs) in slot_models {
        if freqs.len() != usize::from(cfg.nctx) {
            return Err(Error::InvalidInput("P_CRES context count mismatch"));
        }
        for i in 0..(RAW_CLASSES / 2) {
            let lo = ctx_map[2 * i];
            let hi = ctx_map[2 * i + 1];
            if lo >= cfg.nctx || hi >= cfg.nctx {
                return Err(Error::InvalidInput("P_CRES ctx_map entry out of range"));
            }
            out.push((lo & 0x0f) | ((hi & 0x0f) << 4));
        }
        for f_row in freqs {
            if f_row.len() > full_asz {
                return Err(Error::InvalidInput("P_CRES frequency row exceeds alphabet"));
            }
            padded[..full_asz].fill(0);
            padded[..f_row.len()].copy_from_slice(f_row);
            freq::write_freq_table(&padded[..full_asz], m_total, false, out)?;
        }
    }
    Ok(())
}

// =============================================================================
// Per-Worker Group Scratch & Cost Model
// =============================================================================

#[derive(Default)]
pub(crate) struct CresScratch {
    res_cur: [Vec<[u8; NL]>; 4],
    res_prev: [Vec<[u8; NL]>; 4],
    res_next0: Vec<[u8; NL]>,
    pix_cur: [Vec<[u8; NL]>; 4],
    pix_prev: [Vec<[u8; NL]>; 4],
    res_cur16: [Vec<[u16; NL]>; 4],
    res_next0_16: Vec<[u16; NL]>,
    pix_cur16: [Vec<[u16; NL]>; 4],
    pix_prev16: [Vec<[u16; NL]>; 4],
    undecor16: [Vec<[u16; NL]>; 2],
    preds: [Vec<u8>; 4],
}

impl CresScratch {
    pub(crate) fn retained_bytes(&self) -> usize {
        let mut total = self
            .res_next0
            .capacity()
            .saturating_mul(NL)
            .saturating_add(self.res_next0_16.capacity().saturating_mul(NL * 2));
        for v in self
            .res_cur
            .iter()
            .chain(&self.res_prev)
            .chain(&self.pix_cur)
            .chain(&self.pix_prev)
        {
            total = total.saturating_add(v.capacity().saturating_mul(NL));
        }
        for v in self
            .res_cur16
            .iter()
            .chain(&self.pix_cur16)
            .chain(&self.pix_prev16)
            .chain(&self.undecor16)
        {
            total = total.saturating_add(v.capacity().saturating_mul(NL * 2));
        }
        for v in &self.preds {
            total = total.saturating_add(v.capacity());
        }
        total
    }
}

#[inline(never)]
fn grow_zeroed<T: Copy>(v: &mut Vec<T>, len: usize, zero: T) -> Result<(), Error> {
    if v.len() < len {
        v.try_reserve_exact(len - v.len())
            .map_err(|_| Error::TooLarge)?;
    }
    v.resize(len, zero);
    Ok(())
}

impl CresScratch {
    fn prepare(&mut self, nch: usize, lw: usize, rows: usize) -> Result<(), Error> {
        grow_zeroed(&mut self.res_next0, lw, [0u8; NL])?;
        for s in 0..nch {
            grow_zeroed(&mut self.res_cur[s], lw, [0u8; NL])?;
            grow_zeroed(&mut self.res_prev[s], lw, [0u8; NL])?;
            grow_zeroed(&mut self.pix_cur[s], lw, [0u8; NL])?;
            grow_zeroed(&mut self.pix_prev[s], lw, [0u8; NL])?;
            grow_zeroed(&mut self.preds[s], rows, 0)?;
        }
        Ok(())
    }

    fn prepare_u16(&mut self, nch: usize, lw: usize, rows: usize) -> Result<(), Error> {
        grow_zeroed(&mut self.res_next0, lw, [0u8; NL])?;
        grow_zeroed(&mut self.res_next0_16, lw, [0u16; NL])?;
        for s in 0..nch {
            grow_zeroed(&mut self.res_cur[s], lw, [0u8; NL])?;
            grow_zeroed(&mut self.res_prev[s], lw, [0u8; NL])?;
            grow_zeroed(&mut self.res_cur16[s], lw, [0u16; NL])?;
            grow_zeroed(&mut self.pix_cur16[s], lw, [0u16; NL])?;
            grow_zeroed(&mut self.pix_prev16[s], lw, [0u16; NL])?;
            grow_zeroed(&mut self.preds[s], rows, 0)?;
        }
        if nch >= 3 {
            grow_zeroed(&mut self.undecor16[0], lw, [0u16; NL])?;
            grow_zeroed(&mut self.undecor16[1], lw, [0u16; NL])?;
        }
        Ok(())
    }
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

/// Row decode destination: 8-bit `Grid3Res` context row (`ctx8`) plus optional
/// 16-bit raw zigzag residual row (`raw16`, empty slice when `IS_U16 == false`).
pub(super) struct OutRow<'a> {
    pub(super) ctx8: &'a mut [[u8; NL]],
    pub(super) raw16: &'a mut [[u16; NL]],
}

impl<'a> OutRow<'a> {
    #[inline(always)]
    pub(super) fn u8(ctx8: &'a mut [[u8; NL]]) -> Self {
        Self {
            ctx8,
            raw16: &mut [],
        }
    }

    #[inline(always)]
    pub(super) fn u16(ctx8: &'a mut [[u8; NL]], raw16: &'a mut [[u16; NL]]) -> Self {
        Self { ctx8, raw16 }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod avx512;
mod decode;
#[cfg(feature = "encode")]
pub(crate) mod encode;
#[cfg(target_arch = "aarch64")]
mod neon_rans;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_rans;
#[cfg(target_arch = "x86_64")]
mod x86;

pub(crate) use decode::decode_group_after_select;
#[cfg(feature = "encode")]
pub(crate) use encode::encode_parts_rects;
#[cfg(all(feature = "encode", any(feature = "lab", test)))]
pub use encode::{encode_lossless_hybrid_rans_v2_zstd, encode_lossless_rans_v2};
