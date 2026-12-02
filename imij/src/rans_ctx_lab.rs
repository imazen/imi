//! Experimental L1-cache-tight 16-lane rANS lossless coder (`H_RANS_CTX_LAB`).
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

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(test)]
use crate::ImageInfo;
use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::predict::{self, P_AVG_WN, P_AVG_WNE, P_GRAD, P_MED, P_N, P_PAETH, P_W, unzigzag};
use crate::rans::{NL, RANS_L, Words};
use crate::tokens::TokenCfg;
use crate::{ByteReader, Channels, Error, SampleType};

#[cfg(feature = "encode")]
use crate::{ImageRef, Metadata, put_varint};
#[cfg(feature = "encode")]
use how_far::NoPulse;

const BAD_RANS_CTX: Error = Error::Corrupt("experimental rANS context stream");

pub(crate) const RAW_CLASSES: usize = 64;
pub(crate) const MAX_BUCKETS: usize = 4;
pub(crate) const RUN_MIN: u32 = 4;
pub(crate) const RUN_CAP: u32 = 1 << 15;
pub(crate) const MAX_HEADER_BYTES: usize = 256 * 1024;

// Extended stateless modular-safe predictors (7..=9; 0..=6 match crate::predict).
const P_CLAMPED_GRAD: u8 = 7;
const P_AVG_NNE: u8 = 8;
const P_PLANAR3: u8 = 9;
const NUM_PREDS: u8 = 10;

/// Configuration for the experimental L1-tight rANS context encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RansCtxConfig {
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

impl RansCtxConfig {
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

    /// Balanced L1 preset (`16 KiB/slot` max, `2 KiB/ctx` — same max size as V4 baseline).
    pub const fn l1_balanced() -> Self {
        Self {
            log_m: 9,
            nctx: 8,
            k_low: 4,
            buckets: 4,
            stripe_rows: 64,
            rans_gain_permille: 8,
        }
    }

    /// Maximum-ratio preset (`32 KiB/slot` max, `2 KiB/ctx`, 16 contexts).
    pub const fn max_ratio() -> Self {
        Self {
            log_m: 9,
            nctx: 16,
            k_low: 4,
            buckets: 4,
            stripe_rows: 64,
            rans_gain_permille: 0,
        }
    }

    fn validate(self) -> Result<(), Error> {
        if !matches!(self.log_m, 8 | 9)
            || !matches!(self.nctx, 4 | 8 | 16)
            || !matches!(self.k_low, 3..=5)
            || !(1..=MAX_BUCKETS as u8).contains(&self.buckets)
            || self.rans_gain_permille > 500
        {
            return Err(Error::InvalidInput("invalid RansCtxConfig"));
        }
        Ok(())
    }
}

impl Default for RansCtxConfig {
    fn default() -> Self {
        Self::l1_balanced()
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

/// Decoded single-bucket rANS model for one slot.
pub(crate) struct DecModelV2 {
    pub(crate) ctx_map: [u8; RAW_CLASSES],
    /// Flat decode table of length `nctx << log_m` (power of two).
    /// Entry: `(freq - 1) | (bias << 10) | (sym << 20) | (nb << 28)`.
    pub(crate) dec: Box<[u32]>,
    pub(crate) tok: Vec<(u32, u32, bool)>,
    pub(crate) log_m: u8,
    #[cfg(target_arch = "x86_64")]
    pub(crate) k_low: u8,
    #[cfg(target_arch = "x86_64")]
    pub(crate) vt: u32,
}

impl DecModelV2 {
    fn from_freqs(
        ctx_map: [u8; RAW_CLASSES],
        freqs: &[Vec<u32>],
        log_m: u8,
        k_low: u8,
    ) -> Result<Self, Error> {
        let nctx = freqs.len();
        if !matches!(log_m, 8 | 9) || !matches!(nctx, 4 | 8 | 16) {
            return Err(BAD_RANS_CTX);
        }
        let m_total = 1u32 << log_m;
        let tc = token_cfg(k_low);
        let vt = tc.value_tokens() as usize;
        let asz = active_alphabet(tc);
        let mut tok = Vec::with_capacity(asz);
        for s in 0..asz {
            if s < vt {
                let (base, nb) = crate::tokens::hybrid_base(s as u32, tc.k, tc.m);
                tok.push((base, nb, false));
            } else {
                let (base, nb) = crate::tokens::hybrid_base((s - vt) as u32, tc.rk, tc.rm);
                tok.push((base, nb, true));
            }
        }
        let mut dec = vec![0u32; nctx << log_m].into_boxed_slice();
        for (c, f_row) in freqs.iter().enumerate() {
            if f_row.len() != asz {
                return Err(BAD_RANS_CTX);
            }
            let mut sum = 0u32;
            for (s, &f) in f_row.iter().enumerate() {
                if f == 0 {
                    continue;
                }
                if sum + f > m_total {
                    return Err(BAD_RANS_CTX);
                }
                let nb = tok[s].1.min(15);
                let base_idx = (c << log_m) + sum as usize;
                for bias in 0..f {
                    dec[base_idx + bias as usize] =
                        (f - 1) | (bias << 10) | ((s as u32) << 20) | (nb << 28);
                }
                sum += f;
            }
            if sum != m_total {
                return Err(BAD_RANS_CTX);
            }
        }
        for &m in &ctx_map {
            if m as usize >= nctx {
                return Err(BAD_RANS_CTX);
            }
        }
        Ok(Self {
            ctx_map,
            dec,
            tok,
            log_m,
            #[cfg(target_arch = "x86_64")]
            k_low,
            #[cfg(target_arch = "x86_64")]
            vt: vt as u32,
        })
    }
}

/// Immutable file-level rANS V2 model bundle stored in the V4 setup head.
pub(crate) struct RansCtxHeader {
    pub(crate) buckets: u8,
    /// `models[slot][bucket]`
    pub(crate) models: Vec<Vec<DecModelV2>>,
}

impl RansCtxHeader {
    pub(crate) fn parse(r: &mut ByteReader<'_>, nch: usize) -> Result<Self, Error> {
        let vf = r.u8()?;
        let log_m = match vf & 3 {
            0 => 8u8,
            1 => 9u8,
            _ => return Err(BAD_RANS_CTX),
        };
        let nctx = match (vf >> 2) & 3 {
            0 => 4u8,
            1 => 8u8,
            2 => 16u8,
            _ => return Err(BAD_RANS_CTX),
        };
        let k_low = match (vf >> 4) & 3 {
            0 => 3u8,
            1 => 4u8,
            2 => 5u8,
            _ => return Err(BAD_RANS_CTX),
        };
        let buckets = ((vf >> 6) & 3) + 1;
        let tc = token_cfg(k_low);
        let asz = active_alphabet(tc);
        let m_total = 1u32 << log_m;

        let mut models = Vec::with_capacity(nch);
        for _ in 0..nch {
            let mut slot_models = Vec::with_capacity(buckets as usize);
            for _ in 0..buckets {
                let raw_map = r.bytes(RAW_CLASSES / 2)?;
                let mut ctx_map = [0u8; RAW_CLASSES];
                for i in 0..(RAW_CLASSES / 2) {
                    let b = raw_map[i];
                    ctx_map[2 * i] = b & 0x0f;
                    ctx_map[2 * i + 1] = b >> 4;
                }
                let mut freqs = Vec::with_capacity(nctx as usize);
                for _ in 0..nctx {
                    let nz = r.u8()? as usize;
                    if nz == 0 || nz > asz {
                        return Err(BAD_RANS_CTX);
                    }
                    let mut f_row = vec![0u32; asz];
                    let mut sum = 0u32;
                    let mut prev_sym = None;
                    for _ in 0..nz {
                        let sym = r.u8()? as usize;
                        if sym >= asz || prev_sym.is_some_and(|ps| sym <= ps) {
                            return Err(BAD_RANS_CTX);
                        }
                        prev_sym = Some(sym);
                        let f = if nz == 1 {
                            m_total
                        } else {
                            let v = r.varint()?;
                            if v == 0 || v > u64::from(m_total) {
                                return Err(BAD_RANS_CTX);
                            }
                            v as u32
                        };
                        f_row[sym] = f;
                        sum = sum.saturating_add(f);
                    }
                    if sum != m_total {
                        return Err(BAD_RANS_CTX);
                    }
                    freqs.push(f_row);
                }
                slot_models.push(DecModelV2::from_freqs(ctx_map, &freqs, log_m, k_low)?);
            }
            models.push(slot_models);
        }
        Ok(Self { buckets, models })
    }

    #[cfg(feature = "encode")]
    fn encode_from_raw(
        cfg: RansCtxConfig,
        raw_models: &[Vec<([u8; RAW_CLASSES], Vec<Vec<u32>>)>],
    ) -> Result<Vec<u8>, Error> {
        let log_m_code = match cfg.log_m {
            8 => 0u8,
            9 => 1u8,
            _ => return Err(Error::InvalidInput("bad log_m")),
        };
        let nctx_code = match cfg.nctx {
            4 => 0u8,
            8 => 1u8,
            16 => 2u8,
            _ => return Err(Error::InvalidInput("bad nctx")),
        };
        let k_code = cfg.k_low - 3;
        let vf = log_m_code | (nctx_code << 2) | (k_code << 4) | ((cfg.buckets - 1) << 6);

        let mut payload = Vec::with_capacity(2048);
        payload.push(vf);
        for slot_buckets in raw_models {
            for (ctx_map, freqs) in slot_buckets {
                for i in 0..(RAW_CLASSES / 2) {
                    payload.push((ctx_map[2 * i] & 0x0f) | ((ctx_map[2 * i + 1] & 0x0f) << 4));
                }
                for f_row in freqs {
                    let nz: Vec<(usize, u32)> = f_row
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, f)| f > 0)
                        .collect();
                    payload.push(nz.len() as u8);
                    for &(sym, f) in &nz {
                        payload.push(sym as u8);
                        if nz.len() > 1 {
                            put_varint(&mut payload, u64::from(f));
                        }
                    }
                }
            }
        }
        let mut framed = Vec::with_capacity(payload.len() + 8);
        put_varint(&mut framed, payload.len() as u64);
        framed.extend_from_slice(&payload);
        Ok(framed)
    }
}

// =============================================================================
// Grid3Res context function (scalar + multi-ISA SIMD)
// =============================================================================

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
pub(crate) struct RansCtxScratch {
    res_cur: [Vec<[u8; NL]>; 4],
    res_prev: [Vec<[u8; NL]>; 4],
    res_next0: Vec<[u8; NL]>,
    pix_cur: [Vec<[u8; NL]>; 4],
    pix_prev: [Vec<[u8; NL]>; 4],
    preds: [Vec<u8>; 4],
}

impl RansCtxScratch {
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

// =============================================================================
// Scalar & Multi-ISA SIMD 16-lane rANS V2 Row Decoder
// =============================================================================

#[inline(always)]
fn renorm_one(x: &mut u32, wp: &mut usize, words: &Words<'_>) {
    if *x < RANS_L {
        *x = (*x << 16) | u32::from(words.word(*wp));
        *wp += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row_scalar<const LOG_M: u32>(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    let m_mask = (1u32 << LOG_M) - 1;
    let tbl_mask = md.dec.len() - 1;
    let has_cross = cross.is_some();
    let mut sym_l = [0u32; NL];
    let mut extra = [0u32; NL];
    let mut act = [false; NL];
    let mut prev_w = [0u32; NL];
    let mut x = 0usize;
    while x < lw {
        // Fast all-run skip when every active lane is inside a zero run.
        let mut min_run = lw - x;
        for l in 0..NL {
            let rem_w = (widths[l] as usize).saturating_sub(x);
            if rem_w > 0 {
                min_run = min_run.min(st.run[l] as usize).min(rem_w);
            }
        }
        if min_run > 0 {
            for l in 0..NL {
                if (x as u32) < widths[l] {
                    st.run[l] -= min_run as u32;
                }
            }
            for step in &mut out[x..x + min_run] {
                *step = [0u8; NL];
            }
            prev_w = [0u32; NL];
            x += min_run;
            continue;
        }

        let x_prev = x.saturating_sub(1);
        let x_next = (x + 1).min(lw - 1);
        let mut any_extra = false;
        for l in 0..NL {
            act[l] = false;
            if x as u32 >= widths[l] {
                out[x][l] = 0;
                prev_w[l] = 0;
                continue;
            }
            if st.run[l] > 0 {
                st.run[l] -= 1;
                out[x][l] = 0;
                prev_w[l] = 0;
                continue;
            }
            act[l] = true;
            let uw = if x > 0 { prev_w[l] } else { 0 };
            let un = if row > 0 { u32::from(prev[x][l]) } else { 0 };
            let unw = if row > 0 {
                if x > 0 {
                    u32::from(prev[x_prev][l])
                } else {
                    un
                }
            } else {
                0
            };
            let une = if row > 0 {
                if (x + 1) < widths[l] as usize {
                    u32::from(prev[x_next][l])
                } else {
                    un
                }
            } else {
                0
            };
            let u_cr = cross.map_or(0, |c| u32::from(c[x][l]));
            let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, x, row);
            let ctx = md.ctx_map[raw] as usize;
            let xs = st.x[l];
            let e = md.dec[((ctx << LOG_M) | (xs & m_mask) as usize) & tbl_mask];
            let mut nx = ((e & 1023) + 1) * (xs >> LOG_M) + ((e >> 10) & 1023);
            renorm_one(&mut nx, &mut st.wp, words);
            st.x[l] = nx;
            sym_l[l] = (e >> 20) & 255;
            extra[l] = 0;
            if (e >> 28) != 0 {
                any_extra = true;
            }
        }
        if any_extra {
            for l in 0..NL {
                if !act[l] {
                    continue;
                }
                let nb = md.tok[sym_l[l] as usize].1;
                if nb > 0 {
                    extra[l] = st.x[l] & crate::mask_of(nb);
                    st.x[l] >>= nb;
                    renorm_one(&mut st.x[l], &mut st.wp, words);
                }
            }
        }
        for l in 0..NL {
            if !act[l] {
                continue;
            }
            let (base, _, is_run) = md.tok[sym_l[l] as usize];
            let u = base.wrapping_add(extra[l]);
            if is_run {
                st.run[l] = u;
                out[x][l] = 0;
                prev_w[l] = 0;
            } else {
                out[x][l] = u as u8;
                prev_w[l] = u;
            }
        }
        x += 1;
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::*;
    use archmage::prelude::*;

    static LUT_BL_LO: [u8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
    static LUT_BL_HI: [u8; 16] = [0, 5, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7];

    struct K2 {
        cmap: [[u8; 16]; 4],
        vt: __m256i,
        vtm1: __m256i,
        dlim: __m256i,
        mpow: __m256i,
        mmask: __m256i,
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn pack16_u8(_t: X64V3Token, a: __m256i, b: __m256i) -> __m128i {
        let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a, b));
        _mm_packus_epi16(
            _mm256_castsi256_si128(p16),
            _mm256_extracti128_si256::<1>(p16),
        )
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn ld32(_t: X64V3Token, a: &[u32]) -> __m256i {
        let r: &[u32; 8] = a[..8].try_into().unwrap();
        _mm256_loadu_si256(r)
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn st32(_t: X64V3Token, a: &mut [u32], v: __m256i) {
        let r: &mut [u32; 8] = (&mut a[..8]).try_into().unwrap();
        _mm256_storeu_si256(r, v);
    }

    /// 16-lane `bitlen(act).min(7)` directly in 128-bit SSE from `u16x16` `act` (0..=1530).
    /// Zero float conversion, 6 instructions total for all 16 lanes!
    #[rite(import_intrinsics)]
    #[inline(always)]
    pub(super) fn bitlen_clamped7_u16(_t: X64V3Token, act16: __m256i) -> __m128i {
        let clamped = _mm256_min_epu16(act16, _mm256_set1_epi16(64));
        let a8 = _mm_packus_epi16(
            _mm256_castsi256_si128(clamped),
            _mm256_extracti128_si256::<1>(clamped),
        );
        let lo = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_LO), a8);
        let hi_n = _mm_and_si128(_mm_srli_epi16::<4>(a8), _mm_set1_epi8(15));
        let hi = _mm_shuffle_epi8(_mm_loadu_si128(&LUT_BL_HI), hi_n);
        _mm_max_epu8(lo, hi)
    }

    /// 16-lane 64-entry LUT directly from `raw8` (`0..=63` per byte) -> `(ctx0, ctx1)`.
    #[rite(import_intrinsics)]
    #[inline(always)]
    fn lut64_from_u8(_t: X64V3Token, cmap: &[[u8; 16]; 4], raw8: __m128i) -> (__m256i, __m256i) {
        let lo_idx = _mm_and_si128(raw8, _mm_set1_epi8(15));
        let q0 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[0]), lo_idx);
        let q1 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[1]), lo_idx);
        let q2 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[2]), lo_idx);
        let q3 = _mm_shuffle_epi8(_mm_loadu_si128(&cmap[3]), lo_idx);
        // Bit 4 -> bit 7 (sign bit for pblendvb); bit 5 -> bit 7.
        let b4 = _mm_slli_epi16::<3>(raw8);
        let b5 = _mm_slli_epi16::<2>(raw8);
        let q01 = _mm_blendv_epi8(q0, q1, b4);
        let q23 = _mm_blendv_epi8(q2, q3, b4);
        let res = _mm_blendv_epi8(q01, q23, b5);
        (
            _mm256_cvtepu8_epi32(res),
            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(res)),
        )
    }

    /// Bounds-check-free packed `[u64; 8]` 16-lane software gather (`TBL_LEN` is power of 2).
    #[rite(import_intrinsics)]
    #[inline(always)]
    fn gather16_avx2<const TBL_LEN: usize>(
        _t: X64V3Token,
        dec: &[u32; TBL_LEN],
        i0: __m256i,
        i1: __m256i,
    ) -> (__m256i, __m256i) {
        let mut ia = [0u64; 8];
        _mm256_storeu_si256(<&mut [u64; 4]>::try_from(&mut ia[..4]).unwrap(), i0);
        _mm256_storeu_si256(<&mut [u64; 4]>::try_from(&mut ia[4..]).unwrap(), i1);
        let mut ev = [0u64; 8];
        for j in 0..8 {
            let p = ia[j];
            let lo = dec[(p as usize) & (TBL_LEN - 1)] as u64;
            let hi = dec[((p >> 32) as usize) & (TBL_LEN - 1)] as u64;
            ev[j] = lo | (hi << 32);
        }
        (
            _mm256_loadu_si256(<&[u64; 4]>::try_from(&ev[..4]).unwrap()),
            _mm256_loadu_si256(<&[u64; 4]>::try_from(&ev[4..]).unwrap()),
        )
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn token_update<const LOG_M: i32>(
        t: X64V3Token,
        e: __m256i,
        act: __m256i,
        w: &Words<'_>,
        wp: &mut usize,
        x: &mut __m256i,
    ) {
        let zero = _mm256_setzero_si256();
        let m1023 = _mm256_set1_epi32(1023);
        let f = _mm256_add_epi32(_mm256_and_si256(e, m1023), _mm256_set1_epi32(1));
        let bias = _mm256_and_si256(_mm256_srli_epi32::<10>(e), m1023);
        let nx = _mm256_add_epi32(_mm256_mullo_epi32(f, _mm256_srli_epi32::<LOG_M>(*x)), bias);
        let xx = _mm256_blendv_epi8(*x, nx, act);
        let need = _mm256_and_si256(act, _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(xx), zero));
        *x = crate::rans::avx2::refill(t, xx, need, w, wp);
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn token_update_all<const LOG_M: i32>(
        t: X64V3Token,
        e: __m256i,
        w: &Words<'_>,
        wp: &mut usize,
        x: &mut __m256i,
    ) {
        let zero = _mm256_setzero_si256();
        let m1023 = _mm256_set1_epi32(1023);
        let f = _mm256_add_epi32(_mm256_and_si256(e, m1023), _mm256_set1_epi32(1));
        let bias = _mm256_and_si256(_mm256_srli_epi32::<10>(e), m1023);
        let nx = _mm256_add_epi32(_mm256_mullo_epi32(f, _mm256_srli_epi32::<LOG_M>(*x)), bias);
        let need = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(nx), zero);
        *x = crate::rans::avx2::refill(t, nx, need, w, wp);
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn extra_phase(
        t: X64V3Token,
        k: &K2,
        w: &Words<'_>,
        wp: &mut usize,
        x: &mut __m256i,
        run: &mut __m256i,
        act: __m256i,
        e: __m256i,
    ) -> __m256i {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let nb = _mm256_srli_epi32::<28>(e);
        let sym = _mm256_and_si256(_mm256_srli_epi32::<20>(e), _mm256_set1_epi32(255));
        let ebits = _mm256_and_si256(*x, _mm256_sub_epi32(_mm256_sllv_epi32(one, nb), one));
        let xx = _mm256_blendv_epi8(*x, _mm256_srlv_epi32(*x, nb), act);
        let need = _mm256_and_si256(act, _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(xx), zero));
        *x = crate::rans::avx2::refill(t, xx, need, w, wp);
        let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
        let tt = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
        let direct = _mm256_cmpgt_epi32(k.dlim, tt);
        let hb = _mm256_sllv_epi32(_mm256_or_si256(k.mpow, _mm256_and_si256(tt, k.mmask)), nb);
        let base = _mm256_blendv_epi8(hb, tt, direct);
        let u = _mm256_add_epi32(base, ebits);
        let run_now = _mm256_and_si256(act, is_run);
        *run = _mm256_blendv_epi8(*run, u, run_now);
        _mm256_andnot_si256(run_now, _mm256_and_si256(act, u))
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn extra_phase_all(
        t: X64V3Token,
        k: &K2,
        w: &Words<'_>,
        wp: &mut usize,
        x: &mut __m256i,
        run: &mut __m256i,
        e: __m256i,
    ) -> __m256i {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let nb = _mm256_srli_epi32::<28>(e);
        let sym = _mm256_and_si256(_mm256_srli_epi32::<20>(e), _mm256_set1_epi32(255));
        let ebits = _mm256_and_si256(*x, _mm256_sub_epi32(_mm256_sllv_epi32(one, nb), one));
        let xx = _mm256_srlv_epi32(*x, nb);
        let need = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(xx), zero);
        *x = crate::rans::avx2::refill(t, xx, need, w, wp);
        let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
        let tt = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
        let direct = _mm256_cmpgt_epi32(k.dlim, tt);
        let hb = _mm256_sllv_epi32(_mm256_or_si256(k.mpow, _mm256_and_si256(tt, k.mmask)), nb);
        let base = _mm256_blendv_epi8(hb, tt, direct);
        let u = _mm256_add_epi32(base, ebits);
        *run = _mm256_and_si256(is_run, u);
        _mm256_andnot_si256(is_run, u)
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn no_extra(_t: X64V3Token, k: &K2, run: &mut __m256i, act: __m256i, e: __m256i) -> __m256i {
        let sym = _mm256_and_si256(_mm256_srli_epi32::<20>(e), _mm256_set1_epi32(255));
        let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
        let u = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
        let run_now = _mm256_and_si256(act, is_run);
        *run = _mm256_blendv_epi8(*run, u, run_now);
        _mm256_andnot_si256(run_now, _mm256_and_si256(act, u))
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn no_extra_all(_t: X64V3Token, k: &K2, run: &mut __m256i, e: __m256i) -> __m256i {
        let sym = _mm256_srli_epi32::<20>(e);
        let is_run = _mm256_cmpgt_epi32(sym, k.vtm1);
        let u = _mm256_sub_epi32(sym, _mm256_and_si256(is_run, k.vt));
        *run = _mm256_and_si256(is_run, u);
        _mm256_andnot_si256(is_run, u)
    }

    struct Inst2<'a, 'w, const TBL_LEN: usize> {
        k: K2,
        dec: &'a [u32; TBL_LEN],
        w: &'a Words<'w>,
        prev: &'a [[u8; NL]],
        cross: Option<&'a [[u8; NL]]>,
        x0: __m256i,
        x1: __m256i,
        r0: __m256i,
        r1: __m256i,
        w8: __m128i,
        wp: usize,
        xi: usize,
        row: usize,
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn inst2<'a, 'w, const TBL_LEN: usize>(
        t: X64V3Token,
        md: &'a DecModelV2,
        dec: &'a [u32; TBL_LEN],
        w: &'a Words<'w>,
        st: &LaneStateV2,
        prev: &'a [[u8; NL]],
        cross: Option<&'a [[u8; NL]]>,
        row: usize,
    ) -> Inst2<'a, 'w, TBL_LEN> {
        let cmap: [[u8; 16]; 4] =
            core::array::from_fn(|q| md.ctx_map[q * 16..(q + 1) * 16].try_into().unwrap());
        Inst2 {
            k: K2 {
                cmap,
                vt: _mm256_set1_epi32(md.vt as i32),
                vtm1: _mm256_set1_epi32(md.vt as i32 - 1),
                dlim: _mm256_set1_epi32(1 << md.k_low),
                mpow: _mm256_set1_epi32(4),
                mmask: _mm256_set1_epi32(3),
            },
            dec,
            w,
            prev,
            cross,
            x0: ld32(t, &st.x[..8]),
            x1: ld32(t, &st.x[8..]),
            r0: ld32(t, &st.run[..8]),
            r1: ld32(t, &st.run[8..]),
            w8: _mm_setzero_si128(),
            wp: st.wp,
            xi: 0,
            row,
        }
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn finish2<const TBL_LEN: usize>(
        t: X64V3Token,
        i: &Inst2<'_, '_, TBL_LEN>,
        st: &mut LaneStateV2,
    ) {
        st32(t, &mut st.x[..8], i.x0);
        st32(t, &mut st.x[8..], i.x1);
        st32(t, &mut st.run[..8], i.r0);
        st32(t, &mut st.run[8..], i.r1);
        st.wp = i.wp;
    }

    /// Compute 16-lane `Grid3Res` raw class (`0..=63` per byte in `__m128i`) for interior columns
    /// (`x >= 1` and `x + 1 < widths[l]` for all 16 lanes).
    #[rite(import_intrinsics)]
    #[inline(always)]
    pub(super) fn grid3res_inner_u8(
        t: X64V3Token,
        row: usize,
        x: usize,
        w8: __m128i,
        prev: &[[u8; NL]],
        cross: Option<&[[u8; NL]]>,
    ) -> __m128i {
        let c1_8 = _mm_set1_epi8(1);
        let c2_8 = _mm_set1_epi8(2);
        let c4_8 = _mm_set1_epi8(4);
        let sign8 = _mm_set1_epi8(0x80u8 as i8);
        let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);

        if row > 0 {
            let un8 = _mm_loadu_si128(&prev[x]);
            let unw16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(&prev[x - 1]));
            let une16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(&prev[x + 1]));
            let diag16 = _mm256_add_epi16(unw16, une16);
            let bs16 = _mm256_add_epi16(_mm256_cvtepu8_epi16(w8), _mm256_cvtepu8_epi16(un8));
            let act16 = _mm256_add_epi16(_mm256_slli_epi16::<1>(bs16), diag16);
            let act8 = bitlen_clamped7_u16(t, act16);
            let cr4 = if let Some(cr) = cross {
                let c8 = _mm_loadu_si128(&cr[x]);
                let gt2 = _mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8);
                _mm_and_si128(gt2, c4_8)
            } else {
                let gt16 = _mm256_cmpgt_epi16(diag16, _mm256_add_epi16(bs16, _mm256_set1_epi16(2)));
                let gt8 = _mm_packs_epi16(
                    _mm256_castsi256_si128(gt16),
                    _mm256_extracti128_si256::<1>(gt16),
                );
                _mm_and_si128(gt8, c4_8)
            };
            let sw2 = _mm_and_si128(_mm_add_epi8(w8, w8), c2_8);
            let sn1 = _mm_and_si128(un8, c1_8);
            _mm_or_si128(
                _mm_or_si128(_mm_slli_epi16::<3>(act8), cr4),
                _mm_or_si128(sw2, sn1),
            )
        } else {
            let act16 = _mm256_slli_epi16::<2>(_mm256_cvtepu8_epi16(w8));
            let act8 = bitlen_clamped7_u16(t, act16);
            let cr4 = if let Some(cr) = cross {
                let c8 = _mm_loadu_si128(&cr[x]);
                let gt2 = _mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8);
                _mm_and_si128(gt2, c4_8)
            } else {
                _mm_setzero_si128()
            };
            let sw2 = _mm_and_si128(_mm_add_epi8(w8, w8), c2_8);
            _mm_or_si128(_mm_or_si128(_mm_slli_epi16::<3>(act8), cr4), sw2)
        }
    }

    /// General step for edge columns (`x == 0`, `x >= min_w - 1`) or all-run skip.
    #[rite(import_intrinsics)]
    fn step_slow<const LOG_M: i32, const TBL_LEN: usize>(
        t: X64V3Token,
        i: &mut Inst2<'_, '_, TBL_LEN>,
        wid0: __m256i,
        wid1: __m256i,
        lw: usize,
        out: &mut [[u8; NL]],
    ) {
        let zero = _mm256_setzero_si256();
        let zero8 = _mm_setzero_si128();
        let ones = _mm256_set1_epi32(-1);
        let m_mask = _mm256_set1_epi32(((1u32 << LOG_M) - 1) as i32);
        let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
        let (row, x) = (i.row, i.xi);
        let colv = _mm256_set1_epi32(x as i32);
        let inw0 = _mm256_cmpgt_epi32(wid0, colv);
        let inw1 = _mm256_cmpgt_epi32(wid1, colv);
        let inr0 = _mm256_and_si256(_mm256_cmpgt_epi32(i.r0, zero), inw0);
        let inr1 = _mm256_and_si256(_mm256_cmpgt_epi32(i.r1, zero), inw1);
        let idle0 = _mm256_or_si256(inr0, _mm256_andnot_si256(inw0, ones));
        let idle1 = _mm256_or_si256(inr1, _mm256_andnot_si256(inw1, ones));
        let bm0 = _mm256_movemask_ps(_mm256_castsi256_ps(idle0));
        let bm1 = _mm256_movemask_ps(_mm256_castsi256_ps(idle1));

        if (bm0 & bm1) == 0xFF {
            let big = _mm256_set1_epi32(i32::MAX);
            let m0 = _mm256_blendv_epi8(
                big,
                _mm256_min_epu32(i.r0, _mm256_sub_epi32(wid0, colv)),
                inw0,
            );
            let m1 = _mm256_blendv_epi8(
                big,
                _mm256_min_epu32(i.r1, _mm256_sub_epi32(wid1, colv)),
                inw1,
            );
            let mut mm = [0u32; 8];
            _mm256_storeu_si256(&mut mm, _mm256_min_epu32(m0, m1));
            let kk = (mm.iter().copied().min().unwrap() as usize).min(lw - x);
            if kk > 0 {
                let kv = _mm256_set1_epi32(kk as i32);
                i.r0 = _mm256_sub_epi32(i.r0, _mm256_and_si256(kv, inw0));
                i.r1 = _mm256_sub_epi32(i.r1, _mm256_and_si256(kv, inw1));
                for step_row in &mut out[x..x + kk] {
                    *step_row = [0u8; NL];
                }
                i.w8 = zero8;
                i.xi += kk;
                return;
            }
        }

        i.r0 = _mm256_add_epi32(i.r0, inr0);
        i.r1 = _mm256_add_epi32(i.r1, inr1);
        let a0 = _mm256_andnot_si256(inr0, inw0);
        let a1 = _mm256_andnot_si256(inr1, inw1);

        let (un8, unw8, une8) = if row > 0 {
            let n8 = _mm_loadu_si128(&i.prev[x]);
            let nw8 = if x > 0 {
                _mm_loadu_si128(&i.prev[x - 1])
            } else {
                n8
            };
            let x_next = (x + 1).min(lw - 1);
            let ne_raw = _mm_loadu_si128(&i.prev[x_next]);
            let next_col = _mm256_set1_epi32((x + 1) as i32);
            let hm0 = _mm256_cmpgt_epi32(wid0, next_col);
            let hm1 = _mm256_cmpgt_epi32(wid1, next_col);
            let hm16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(hm0, hm1));
            let hm8 = _mm_packs_epi16(
                _mm256_castsi256_si128(hm16),
                _mm256_extracti128_si256::<1>(hm16),
            );
            (n8, nw8, _mm_blendv_epi8(n8, ne_raw, hm8))
        } else {
            (zero8, zero8, zero8)
        };

        let uw8 = if x > 0 { i.w8 } else { zero8 };
        let w16 = _mm256_cvtepu8_epi16(uw8);
        let un16 = _mm256_cvtepu8_epi16(un8);
        let bs16 = match (x > 0, row > 0) {
            (true, true) => _mm256_add_epi16(w16, un16),
            (true, false) => _mm256_add_epi16(w16, w16),
            (false, true) => _mm256_add_epi16(un16, un16),
            (false, false) => zero,
        };
        let diag16 = _mm256_add_epi16(_mm256_cvtepu8_epi16(unw8), _mm256_cvtepu8_epi16(une8));
        let act16 = _mm256_add_epi16(_mm256_slli_epi16::<1>(bs16), diag16);
        let act8 = bitlen_clamped7_u16(t, act16);

        let c1_8 = _mm_set1_epi8(1);
        let c2_8 = _mm_set1_epi8(2);
        let c4_8 = _mm_set1_epi8(4);
        let cr4 = if let Some(cr) = i.cross {
            let sign8 = _mm_set1_epi8(0x80u8 as i8);
            let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
            let c8 = _mm_loadu_si128(&cr[x]);
            _mm_and_si128(_mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8), c4_8)
        } else {
            let thr16 = _mm256_add_epi16(_mm256_add_epi16(w16, un16), _mm256_set1_epi16(2));
            let gt16 = _mm256_cmpgt_epi16(diag16, thr16);
            let gt8 = _mm_packs_epi16(
                _mm256_castsi256_si128(gt16),
                _mm256_extracti128_si256::<1>(gt16),
            );
            _mm_and_si128(gt8, c4_8)
        };
        let sw2 = _mm_and_si128(_mm_add_epi8(uw8, uw8), c2_8);
        let sn1 = _mm_and_si128(un8, c1_8);
        let raw8 = _mm_or_si128(
            _mm_or_si128(_mm_slli_epi16::<3>(act8), cr4),
            _mm_or_si128(sw2, sn1),
        );

        let (ctx0, ctx1) = lut64_from_u8(t, &i.k.cmap, raw8);
        let idx0 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx0),
            _mm256_and_si256(i.x0, m_mask),
        );
        let idx1 = _mm256_or_si256(
            _mm256_slli_epi32::<LOG_M>(ctx1),
            _mm256_and_si256(i.x1, m_mask),
        );
        let (e0, e1) = gather16_avx2::<TBL_LEN>(t, i.dec, idx0, idx1);
        token_update::<LOG_M>(t, e0, a0, i.w, &mut i.wp, &mut i.x0);
        token_update::<LOG_M>(t, e1, a1, i.w, &mut i.wp, &mut i.x1);

        let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
        let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
            (
                no_extra(t, &i.k, &mut i.r0, a0, e0),
                no_extra(t, &i.k, &mut i.r1, a1, e1),
            )
        } else {
            (
                extra_phase(t, &i.k, i.w, &mut i.wp, &mut i.x0, &mut i.r0, a0, e0),
                extra_phase(t, &i.k, i.w, &mut i.wp, &mut i.x1, &mut i.r1, a1, e1),
            )
        };
        let w8 = pack16_u8(t, w0, w1);
        _mm_storeu_si128(&mut out[x], w8);
        i.w8 = w8;
        i.xi = x + 1;
    }

    /// Hot-loop macro for interior columns (`1 <= x < min_w - 1`):
    /// all 16 lanes are guaranteed in-width AND have valid `prev[x-1]` and `prev[x+1]`.
    macro_rules! avx2_step_inner {
        ($t:expr, $inst:expr, $wid0:expr, $wid1:expr, $lw:expr, $out_c:expr, $log_m:expr, $tbl_len:expr) => {{
            let zero = _mm256_setzero_si256();
            let ones = _mm256_set1_epi32(-1);
            let m_mask = _mm256_set1_epi32(((1u32 << $log_m) - 1) as i32);
            let hi_mask = _mm256_set1_epi32(0xF000_0000u32 as i32);
            let or_r = _mm256_or_si256($inst.r0, $inst.r1);
            if _mm256_testz_si256(or_r, or_r) != 0 {
                let x = $inst.xi;
                let raw8 = grid3res_inner_u8($t, $inst.row, x, $inst.w8, $inst.prev, $inst.cross);
                let (ctx0, ctx1) = lut64_from_u8($t, &$inst.k.cmap, raw8);
                let i0 = _mm256_or_si256(
                    _mm256_slli_epi32::<$log_m>(ctx0),
                    _mm256_and_si256($inst.x0, m_mask),
                );
                let i1 = _mm256_or_si256(
                    _mm256_slli_epi32::<$log_m>(ctx1),
                    _mm256_and_si256($inst.x1, m_mask),
                );
                let (e0, e1) = gather16_avx2::<$tbl_len>($t, $inst.dec, i0, i1);
                token_update_all::<$log_m>($t, e0, $inst.w, &mut $inst.wp, &mut $inst.x0);
                token_update_all::<$log_m>($t, e1, $inst.w, &mut $inst.wp, &mut $inst.x1);
                let hi = _mm256_or_si256(e0, e1);
                let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
                    (
                        no_extra_all($t, &$inst.k, &mut $inst.r0, e0),
                        no_extra_all($t, &$inst.k, &mut $inst.r1, e1),
                    )
                } else {
                    (
                        extra_phase_all(
                            $t,
                            &$inst.k,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x0,
                            &mut $inst.r0,
                            e0,
                        ),
                        extra_phase_all(
                            $t,
                            &$inst.k,
                            $inst.w,
                            &mut $inst.wp,
                            &mut $inst.x1,
                            &mut $inst.r1,
                            e1,
                        ),
                    )
                };
                let w8 = pack16_u8($t, w0, w1);
                _mm_storeu_si128(&mut $out_c[x], w8);
                $inst.w8 = w8;
                $inst.xi = x + 1;
            } else {
                let in_r0 = _mm256_cmpgt_epi32($inst.r0, zero);
                let in_r1 = _mm256_cmpgt_epi32($inst.r1, zero);
                if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(in_r0, in_r1))) == 0xFF {
                    step_slow::<$log_m, $tbl_len>($t, &mut $inst, $wid0, $wid1, $lw, $out_c);
                } else {
                    $inst.r0 = _mm256_add_epi32($inst.r0, in_r0);
                    $inst.r1 = _mm256_add_epi32($inst.r1, in_r1);
                    let a0 = _mm256_xor_si256(in_r0, ones);
                    let a1 = _mm256_xor_si256(in_r1, ones);
                    let x = $inst.xi;
                    let raw8 =
                        grid3res_inner_u8($t, $inst.row, x, $inst.w8, $inst.prev, $inst.cross);
                    let (ctx0, ctx1) = lut64_from_u8($t, &$inst.k.cmap, raw8);
                    let i0 = _mm256_or_si256(
                        _mm256_slli_epi32::<$log_m>(ctx0),
                        _mm256_and_si256($inst.x0, m_mask),
                    );
                    let i1 = _mm256_or_si256(
                        _mm256_slli_epi32::<$log_m>(ctx1),
                        _mm256_and_si256($inst.x1, m_mask),
                    );
                    let (e0, e1) = gather16_avx2::<$tbl_len>($t, $inst.dec, i0, i1);
                    token_update::<$log_m>($t, e0, a0, $inst.w, &mut $inst.wp, &mut $inst.x0);
                    token_update::<$log_m>($t, e1, a1, $inst.w, &mut $inst.wp, &mut $inst.x1);
                    let hi = _mm256_or_si256(_mm256_and_si256(e0, a0), _mm256_and_si256(e1, a1));
                    let (w0, w1) = if _mm256_testz_si256(hi, hi_mask) != 0 {
                        (
                            no_extra($t, &$inst.k, &mut $inst.r0, a0, e0),
                            no_extra($t, &$inst.k, &mut $inst.r1, a1, e1),
                        )
                    } else {
                        (
                            extra_phase(
                                $t,
                                &$inst.k,
                                $inst.w,
                                &mut $inst.wp,
                                &mut $inst.x0,
                                &mut $inst.r0,
                                a0,
                                e0,
                            ),
                            extra_phase(
                                $t,
                                &$inst.k,
                                $inst.w,
                                &mut $inst.wp,
                                &mut $inst.x1,
                                &mut $inst.r1,
                                a1,
                                e1,
                            ),
                        )
                    };
                    let w8 = pack16_u8($t, w0, w1);
                    _mm_storeu_si128(&mut $out_c[x], w8);
                    $inst.w8 = w8;
                    $inst.xi = x + 1;
                }
            }
        }};
    }

    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    fn decode_row_avx2<const LOG_M: i32, const TBL_LEN: usize>(
        t: X64V3Token,
        md: &DecModelV2,
        dec: &[u32; TBL_LEN],
        words: &Words<'_>,
        st: &mut LaneStateV2,
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: &[[u8; NL]],
        cross: Option<&[[u8; NL]]>,
        out: &mut [[u8; NL]],
    ) {
        let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
        let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
        let inner_w = min_w.min(lw).saturating_sub(1);
        let mut a = inst2(t, md, dec, words, st, prev, cross, row);
        if a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, out);
        }
        while a.xi < inner_w {
            avx2_step_inner!(t, a, wid0, wid1, lw, out, LOG_M, TBL_LEN);
        }
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, out);
        }
        finish2(t, &a, st);
    }

    /// Lockstep 2-slot AVX2 row decoder (R' and B' sharing `cross = Some(G)`).
    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    fn decode_row2_avx2<const LOG_M: i32, const TBL_LEN: usize>(
        t: X64V3Token,
        md: [&DecModelV2; 2],
        dec: [&[u32; TBL_LEN]; 2],
        words: [&Words<'_>; 2],
        st: [&mut LaneStateV2; 2],
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: [&[[u8; NL]]; 2],
        cross: Option<&[[u8; NL]]>,
        out: [&mut [[u8; NL]]; 2],
    ) {
        let (wid0, wid1) = (ld32(t, &widths[..8]), ld32(t, &widths[8..]));
        let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
        let inner_w = min_w.min(lw).saturating_sub(1);
        let [sa, sb] = st;
        let [oa, ob] = out;
        let mut a = inst2(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
        let mut b = inst2(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
        if a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, oa);
        }
        if b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, wid0, wid1, lw, ob);
        }
        while a.xi < inner_w && b.xi < inner_w {
            avx2_step_inner!(t, a, wid0, wid1, lw, oa, LOG_M, TBL_LEN);
            avx2_step_inner!(t, b, wid0, wid1, lw, ob, LOG_M, TBL_LEN);
        }
        while a.xi < inner_w {
            avx2_step_inner!(t, a, wid0, wid1, lw, oa, LOG_M, TBL_LEN);
        }
        while b.xi < inner_w {
            avx2_step_inner!(t, b, wid0, wid1, lw, ob, LOG_M, TBL_LEN);
        }
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, wid0, wid1, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, wid0, wid1, lw, ob);
        }
        finish2(t, &a, sa);
        finish2(t, &b, sb);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_row_avx2_dispatch(
        t: X64V3Token,
        md: &DecModelV2,
        words: &Words<'_>,
        st: &mut LaneStateV2,
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: &[[u8; NL]],
        cross: Option<&[[u8; NL]]>,
        out: &mut [[u8; NL]],
    ) {
        macro_rules! go {
            ($lm:expr, $len:expr) => {{
                let dec: &[u32; $len] = md.dec.as_ref().try_into().unwrap();
                decode_row_avx2::<$lm, $len>(
                    t, md, dec, words, st, widths, lw, row, prev, cross, out,
                );
            }};
        }
        match (md.log_m, md.dec.len()) {
            (8, 1024) => go!(8, 1024),
            (8, 2048) => go!(8, 2048),
            (8, 4096) => go!(8, 4096),
            (9, 2048) => go!(9, 2048),
            (9, 4096) => go!(9, 4096),
            _ => go!(9, 8192),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_row2_avx2_dispatch(
        t: X64V3Token,
        md: [&DecModelV2; 2],
        words: [&Words<'_>; 2],
        st: [&mut LaneStateV2; 2],
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: [&[[u8; NL]]; 2],
        cross: Option<&[[u8; NL]]>,
        out: [&mut [[u8; NL]]; 2],
    ) {
        macro_rules! go2 {
            ($lm:expr, $len:expr) => {{
                let d0: &[u32; $len] = md[0].dec.as_ref().try_into().unwrap();
                let d1: &[u32; $len] = md[1].dec.as_ref().try_into().unwrap();
                decode_row2_avx2::<$lm, $len>(
                    t,
                    md,
                    [d0, d1],
                    words,
                    st,
                    widths,
                    lw,
                    row,
                    prev,
                    cross,
                    out,
                );
            }};
        }
        match (md[0].log_m, md[0].dec.len()) {
            (8, 1024) => go2!(8, 1024),
            (8, 2048) => go2!(8, 2048),
            (8, 4096) => go2!(8, 4096),
            (9, 2048) => go2!(9, 2048),
            (9, 4096) => go2!(9, 4096),
            _ => go2!(9, 8192),
        }
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn unzigzag16_u8(_t: X64V3Token, rv: __m128i) -> __m128i {
        let zero8 = _mm_setzero_si128();
        let one8 = _mm_set1_epi8(1);
        let m7f = _mm_set1_epi8(0x7F);
        let shr = _mm_and_si128(_mm_srli_epi16::<1>(rv), m7f);
        let neg = _mm_sub_epi8(zero8, _mm_and_si128(rv, one8));
        _mm_xor_si128(shr, neg)
    }

    /// 16-lane AVX2 spatial reconstruction for all 10 modular-safe 8-bit predictors!
    /// Pure 128-bit 8-bit arithmetic for `P_CLAMPED_GRAD`, `P_AVG_NNE`, `P_MED`, `P_GRAD`,
    /// `P_AVG_WN`, `P_AVG_WNE`, `P_W`, `P_N` — hoisted `pred_id` and zero interior `ne` clamp.
    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unpredict_row_avx2(
        t: X64V3Token,
        pred_id: u8,
        lw: usize,
        row: usize,
        widths: &[u32; NL],
        res: &[[u8; NL]],
        prev_pix: &[[u8; NL]],
        cur_pix: &mut [[u8; NL]],
    ) {
        if row == 0 {
            let mut w = _mm_setzero_si128();
            for x in 0..lw {
                let d = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
                w = _mm_add_epi8(w, d);
                _mm_storeu_si128(&mut cur_pix[x], w);
            }
            return;
        }

        let mut w = _mm_loadu_si128(&prev_pix[0]);
        let mut nw = w;
        let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
        let inner_w = min_w.min(lw).saturating_sub(1);
        let wid0 = ld32(t, &widths[..8]);
        let wid1 = ld32(t, &widths[8..]);

        macro_rules! load_ne_edge {
            ($x:expr, $n:expr) => {{
                let x_next = ($x + 1).min(lw - 1);
                let ne_raw = _mm_loadu_si128(&prev_pix[x_next]);
                let next_col = _mm256_set1_epi32(($x + 1) as i32);
                let m0 = _mm256_cmpgt_epi32(wid0, next_col);
                let m1 = _mm256_cmpgt_epi32(wid1, next_col);
                let m16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(m0, m1));
                let m8 = _mm_packs_epi16(
                    _mm256_castsi256_si128(m16),
                    _mm256_extracti128_si256::<1>(m16),
                );
                _mm_blendv_epi8($n, ne_raw, m8)
            }};
        }

        macro_rules! loop_no_ne {
            (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
                for x in 0..lw {
                    let $n = _mm_loadu_si128(&prev_pix[x]);
                    let $w = w;
                    let $nw = nw;
                    let p = $pred;
                    let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
                    let cur = _mm_add_epi8(p, dz8);
                    _mm_storeu_si128(&mut cur_pix[x], cur);
                    w = cur;
                    nw = $n;
                }
            }};
        }

        macro_rules! loop_with_ne {
            (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
                for x in 0..inner_w {
                    let $n = _mm_loadu_si128(&prev_pix[x]);
                    let $ne = _mm_loadu_si128(&prev_pix[x + 1]);
                    let $w = w;
                    let $nw = nw;
                    let p = $pred;
                    let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
                    let cur = _mm_add_epi8(p, dz8);
                    _mm_storeu_si128(&mut cur_pix[x], cur);
                    w = cur;
                    nw = $n;
                }
                for x in inner_w..lw {
                    let $n = _mm_loadu_si128(&prev_pix[x]);
                    let $ne = load_ne_edge!(x, $n);
                    let $w = w;
                    let $nw = nw;
                    let p = $pred;
                    let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[x]));
                    let cur = _mm_add_epi8(p, dz8);
                    _mm_storeu_si128(&mut cur_pix[x], cur);
                    w = cur;
                    nw = $n;
                }
            }};
        }

        match pred_id {
            P_W => loop_no_ne!(|w, n, nw| {
                let _ = (n, nw);
                w
            }),
            P_N => loop_no_ne!(|w, n, nw| {
                let _ = (w, nw);
                n
            }),
            P_AVG_WN => {
                let ones8 = _mm_set1_epi8(1);
                loop_no_ne!(|w, n, nw| {
                    let _ = nw;
                    let a = _mm_avg_epu8(w, n);
                    let odd = _mm_and_si128(_mm_xor_si128(w, n), ones8);
                    _mm_sub_epi8(a, odd)
                });
            }
            P_MED => loop_no_ne!(|w, n, nw| {
                let lo = _mm_min_epu8(w, n);
                let hi = _mm_max_epu8(w, n);
                let grad = _mm_sub_epi8(_mm_add_epi8(w, n), nw);
                let ge_hi = _mm_cmpeq_epi8(_mm_max_epu8(nw, hi), nw);
                let le_lo = _mm_cmpeq_epi8(_mm_min_epu8(nw, lo), nw);
                _mm_blendv_epi8(_mm_blendv_epi8(grad, hi, le_lo), lo, ge_hi)
            }),
            P_GRAD => loop_no_ne!(|w, n, nw| _mm_sub_epi8(_mm_add_epi8(w, n), nw)),
            P_PAETH => {
                let neg1 = _mm256_set1_epi16(-1);
                loop_no_ne!(|w, n, nw| {
                    let w16 = _mm256_cvtepu8_epi16(w);
                    let n16 = _mm256_cvtepu8_epi16(n);
                    let nw16 = _mm256_cvtepu8_epi16(nw);
                    let pa = _mm256_abs_epi16(_mm256_sub_epi16(n16, nw16));
                    let pb = _mm256_abs_epi16(_mm256_sub_epi16(w16, nw16));
                    let pc = _mm256_abs_epi16(_mm256_sub_epi16(
                        _mm256_add_epi16(w16, n16),
                        _mm256_add_epi16(nw16, nw16),
                    ));
                    let pick_w = _mm256_andnot_si256(
                        _mm256_or_si256(_mm256_cmpgt_epi16(pa, pb), _mm256_cmpgt_epi16(pa, pc)),
                        neg1,
                    );
                    let nb_or_nw = _mm256_blendv_epi8(n16, nw16, _mm256_cmpgt_epi16(pb, pc));
                    let r16 = _mm256_blendv_epi8(nb_or_nw, w16, pick_w);
                    _mm_packus_epi16(
                        _mm256_castsi256_si128(r16),
                        _mm256_extracti128_si256::<1>(r16),
                    )
                });
            }
            P_AVG_WNE => {
                let ones8 = _mm_set1_epi8(1);
                loop_with_ne!(|w, n, nw, ne| {
                    let _ = (n, nw);
                    let a = _mm_avg_epu8(w, ne);
                    let odd = _mm_and_si128(_mm_xor_si128(w, ne), ones8);
                    _mm_sub_epi8(a, odd)
                });
            }
            P_CLAMPED_GRAD => {
                // Pure 8-bit saturating signed subtract + clamp (exact for all u8x4!).
                let zero8 = _mm_setzero_si128();
                loop_with_ne!(|w, n, nw, ne| {
                    let dn = _mm_sub_epi8(n, w);
                    let dnw = _mm_sub_epi8(nw, w);
                    let dne = _mm_sub_epi8(ne, w);
                    let dg = _mm_subs_epi8(dn, dnw);
                    let lo = _mm_min_epi8(_mm_min_epi8(zero8, dn), dne);
                    let hi = _mm_max_epi8(_mm_max_epi8(zero8, dn), dne);
                    let cl = _mm_min_epi8(_mm_max_epi8(dg, lo), hi);
                    _mm_add_epi8(w, cl)
                });
            }
            P_AVG_NNE => {
                // Pure 8-bit arithmetic shift right by 1: ((d ^ 0x80) >> 1) - 64!
                let sign8 = _mm_set1_epi8(0x80u8 as i8);
                let m7f = _mm_set1_epi8(0x7F);
                let c64 = _mm_set1_epi8(64);
                loop_with_ne!(|w, n, nw, ne| {
                    let _ = (w, nw);
                    let d = _mm_sub_epi8(ne, n);
                    let u = _mm_xor_si128(d, sign8);
                    let half = _mm_and_si128(_mm_srli_epi16::<1>(u), m7f);
                    let h = _mm_sub_epi8(half, c64);
                    _mm_add_epi8(n, h)
                });
            }
            P_PLANAR3 => {
                let two16 = _mm256_set1_epi16(2);
                let mask_ff = _mm256_set1_epi16(0x00FF);
                loop_no_ne!(|w, n, nw| {
                    let dn = _mm256_cvtepi8_epi16(_mm_sub_epi8(n, w));
                    let dnw = _mm256_cvtepi8_epi16(_mm_sub_epi8(nw, w));
                    // 3*dn - 2*dnw + 2 = dn + 2*(dn - dnw) + 2 (zero multiply!)
                    let num = _mm256_add_epi16(
                        _mm256_add_epi16(dn, _mm256_slli_epi16::<1>(_mm256_sub_epi16(dn, dnw))),
                        two16,
                    );
                    let q = _mm256_and_si256(_mm256_srai_epi16::<2>(num), mask_ff);
                    let q8 = _mm_packus_epi16(
                        _mm256_castsi256_si128(q),
                        _mm256_extracti128_si256::<1>(q),
                    );
                    _mm_add_epi8(w, q8)
                });
            }
            _ => loop_no_ne!(|w, n, nw| {
                let _ = (n, nw);
                w
            }),
        }
    }

    /// Multi-channel (`K = 2` or `K = 3`) lockstep AVX2 spatial reconstruction for channels
    /// sharing the same `pred_id` on a row. Interleaves `K` independent `w -> cur` serial
    /// dependency chains to hide the 6-7 cycle loop-carried latency on `P_CLAMPED_GRAD` / `P_MED`.
    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unpredict_row_k_avx2<const K: usize>(
        t: X64V3Token,
        pred_id: u8,
        lw: usize,
        row: usize,
        widths: &[u32; NL],
        res: [&[[u8; NL]]; K],
        prev_pix: [&[[u8; NL]]; K],
        cur_pix: [&mut [[u8; NL]]; K],
    ) {
        if row == 0 {
            let mut w = [_mm_setzero_si128(); K];
            for x in 0..lw {
                for c in 0..K {
                    let d = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
                    w[c] = _mm_add_epi8(w[c], d);
                    _mm_storeu_si128(&mut cur_pix[c][x], w[c]);
                }
            }
            return;
        }

        let mut w: [__m128i; K] = core::array::from_fn(|c| _mm_loadu_si128(&prev_pix[c][0]));
        let mut nw = w;
        let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
        let inner_w = min_w.min(lw).saturating_sub(1);
        let wid0 = ld32(t, &widths[..8]);
        let wid1 = ld32(t, &widths[8..]);

        macro_rules! ne_mask_edge {
            ($x:expr) => {{
                let next_col = _mm256_set1_epi32(($x + 1) as i32);
                let m0 = _mm256_cmpgt_epi32(wid0, next_col);
                let m1 = _mm256_cmpgt_epi32(wid1, next_col);
                let m16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(m0, m1));
                _mm_packs_epi16(
                    _mm256_castsi256_si128(m16),
                    _mm256_extracti128_si256::<1>(m16),
                )
            }};
        }

        macro_rules! loop_no_ne_k {
            (|$w:ident, $n:ident, $nw:ident| $pred:expr) => {{
                for x in 0..lw {
                    for c in 0..K {
                        let $n = _mm_loadu_si128(&prev_pix[c][x]);
                        let $w = w[c];
                        let $nw = nw[c];
                        let p = $pred;
                        let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
                        let cur = _mm_add_epi8(p, dz8);
                        _mm_storeu_si128(&mut cur_pix[c][x], cur);
                        w[c] = cur;
                        nw[c] = $n;
                    }
                }
            }};
        }

        macro_rules! loop_with_ne_k {
            (|$w:ident, $n:ident, $nw:ident, $ne:ident| $pred:expr) => {{
                for x in 0..inner_w {
                    for c in 0..K {
                        let $n = _mm_loadu_si128(&prev_pix[c][x]);
                        let $ne = _mm_loadu_si128(&prev_pix[c][x + 1]);
                        let $w = w[c];
                        let $nw = nw[c];
                        let p = $pred;
                        let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
                        let cur = _mm_add_epi8(p, dz8);
                        _mm_storeu_si128(&mut cur_pix[c][x], cur);
                        w[c] = cur;
                        nw[c] = $n;
                    }
                }
                for x in inner_w..lw {
                    let x_next = (x + 1).min(lw - 1);
                    let m8 = ne_mask_edge!(x);
                    for c in 0..K {
                        let $n = _mm_loadu_si128(&prev_pix[c][x]);
                        let ne_raw = _mm_loadu_si128(&prev_pix[c][x_next]);
                        let $ne = _mm_blendv_epi8($n, ne_raw, m8);
                        let $w = w[c];
                        let $nw = nw[c];
                        let p = $pred;
                        let dz8 = unzigzag16_u8(t, _mm_loadu_si128(&res[c][x]));
                        let cur = _mm_add_epi8(p, dz8);
                        _mm_storeu_si128(&mut cur_pix[c][x], cur);
                        w[c] = cur;
                        nw[c] = $n;
                    }
                }
            }};
        }

        match pred_id {
            P_W => loop_no_ne_k!(|w, n, nw| {
                let _ = (n, nw);
                w
            }),
            P_N => loop_no_ne_k!(|w, n, nw| {
                let _ = (w, nw);
                n
            }),
            P_AVG_WN => {
                let ones8 = _mm_set1_epi8(1);
                loop_no_ne_k!(|w, n, nw| {
                    let _ = nw;
                    let a = _mm_avg_epu8(w, n);
                    let odd = _mm_and_si128(_mm_xor_si128(w, n), ones8);
                    _mm_sub_epi8(a, odd)
                });
            }
            P_MED => loop_no_ne_k!(|w, n, nw| {
                let lo = _mm_min_epu8(w, n);
                let hi = _mm_max_epu8(w, n);
                let grad = _mm_sub_epi8(_mm_add_epi8(w, n), nw);
                let ge_hi = _mm_cmpeq_epi8(_mm_max_epu8(nw, hi), nw);
                let le_lo = _mm_cmpeq_epi8(_mm_min_epu8(nw, lo), nw);
                _mm_blendv_epi8(_mm_blendv_epi8(grad, hi, le_lo), lo, ge_hi)
            }),
            P_GRAD => loop_no_ne_k!(|w, n, nw| _mm_sub_epi8(_mm_add_epi8(w, n), nw)),
            P_PAETH => {
                let neg1 = _mm256_set1_epi16(-1);
                loop_no_ne_k!(|w, n, nw| {
                    let w16 = _mm256_cvtepu8_epi16(w);
                    let n16 = _mm256_cvtepu8_epi16(n);
                    let nw16 = _mm256_cvtepu8_epi16(nw);
                    let pa = _mm256_abs_epi16(_mm256_sub_epi16(n16, nw16));
                    let pb = _mm256_abs_epi16(_mm256_sub_epi16(w16, nw16));
                    let pc = _mm256_abs_epi16(_mm256_sub_epi16(
                        _mm256_add_epi16(w16, n16),
                        _mm256_add_epi16(nw16, nw16),
                    ));
                    let pick_w = _mm256_andnot_si256(
                        _mm256_or_si256(_mm256_cmpgt_epi16(pa, pb), _mm256_cmpgt_epi16(pa, pc)),
                        neg1,
                    );
                    let nb_or_nw = _mm256_blendv_epi8(n16, nw16, _mm256_cmpgt_epi16(pb, pc));
                    let r16 = _mm256_blendv_epi8(nb_or_nw, w16, pick_w);
                    _mm_packus_epi16(
                        _mm256_castsi256_si128(r16),
                        _mm256_extracti128_si256::<1>(r16),
                    )
                });
            }
            P_AVG_WNE => {
                let ones8 = _mm_set1_epi8(1);
                loop_with_ne_k!(|w, n, nw, ne| {
                    let _ = (n, nw);
                    let a = _mm_avg_epu8(w, ne);
                    let odd = _mm_and_si128(_mm_xor_si128(w, ne), ones8);
                    _mm_sub_epi8(a, odd)
                });
            }
            P_CLAMPED_GRAD => {
                let zero8 = _mm_setzero_si128();
                loop_with_ne_k!(|w, n, nw, ne| {
                    let dn = _mm_sub_epi8(n, w);
                    let dnw = _mm_sub_epi8(nw, w);
                    let dne = _mm_sub_epi8(ne, w);
                    let dg = _mm_subs_epi8(dn, dnw);
                    let lo = _mm_min_epi8(_mm_min_epi8(zero8, dn), dne);
                    let hi = _mm_max_epi8(_mm_max_epi8(zero8, dn), dne);
                    let cl = _mm_min_epi8(_mm_max_epi8(dg, lo), hi);
                    _mm_add_epi8(w, cl)
                });
            }
            P_AVG_NNE => {
                let sign8 = _mm_set1_epi8(0x80u8 as i8);
                let m7f = _mm_set1_epi8(0x7F);
                let c64 = _mm_set1_epi8(64);
                loop_with_ne_k!(|w, n, nw, ne| {
                    let _ = (w, nw);
                    let d = _mm_sub_epi8(ne, n);
                    let u = _mm_xor_si128(d, sign8);
                    let half = _mm_and_si128(_mm_srli_epi16::<1>(u), m7f);
                    let h = _mm_sub_epi8(half, c64);
                    _mm_add_epi8(n, h)
                });
            }
            P_PLANAR3 => {
                let two16 = _mm256_set1_epi16(2);
                let mask_ff = _mm256_set1_epi16(0x00FF);
                loop_no_ne_k!(|w, n, nw| {
                    let dn = _mm256_cvtepi8_epi16(_mm_sub_epi8(n, w));
                    let dnw = _mm256_cvtepi8_epi16(_mm_sub_epi8(nw, w));
                    let num = _mm256_add_epi16(
                        _mm256_add_epi16(dn, _mm256_slli_epi16::<1>(_mm256_sub_epi16(dn, dnw))),
                        two16,
                    );
                    let q = _mm256_and_si256(_mm256_srai_epi16::<2>(num), mask_ff);
                    let q8 = _mm_packus_epi16(
                        _mm256_castsi256_si128(q),
                        _mm256_extracti128_si256::<1>(q),
                    );
                    _mm_add_epi8(w, q8)
                });
            }
            _ => loop_no_ne_k!(|w, n, nw| {
                let _ = (n, nw);
                w
            }),
        }
    }

    /// Fused AVX2 inverse color transform + 16x16 transpose + RGB/RGBA output writer.
    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_row_rgb_avx2<const NCH: usize>(
        t: X64V3Token,
        pix_cur: &[Vec<[u8; NL]>; 4],
        decor: u8,
        adapt: Option<&AdaptWeights>,
        widths: &[u32; NL],
        lw: usize,
        out_row: &mut [u8],
    ) {
        let zero = _mm256_setzero_si256();
        let c128 = _mm256_set1_epi16(128);
        let mask_ff = _mm256_set1_epi16(0x00FF);
        let (v_gr, v_gb, v_rb) = if let Some(aw) = adapt {
            (
                _mm256_loadu_si256(&aw.gr),
                _mm256_loadu_si256(&aw.gb),
                _mm256_loadu_si256(&aw.rb),
            )
        } else {
            (zero, zero, zero)
        };
        let blocks = lw.div_ceil(16);
        let mut tmp = [0u8; 64];
        for bk in 0..blocks {
            let x0 = bk * 16;
            let n = 16.min(lw - x0);
            let mut r_rows = [zero; 16];
            let mut g_rows = [zero; 16];
            let mut b_rows = [zero; 16];
            let mut a_rows = [zero; 16];

            if adapt.is_some() {
                for i in 0..n {
                    let x = x0 + i;
                    let gv = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[0][x]));
                    let ri = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[1][x]));
                    let bi = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[2][x]));
                    let gs = _mm256_sub_epi16(gv, c128);
                    let pr = _mm256_srai_epi16::<5>(_mm256_mullo_epi16(v_gr, gs));
                    let rv = _mm256_and_si256(_mm256_add_epi16(ri, pr), mask_ff);
                    let rs = _mm256_sub_epi16(rv, c128);
                    let pb = _mm256_srai_epi16::<5>(_mm256_add_epi16(
                        _mm256_mullo_epi16(v_gb, gs),
                        _mm256_mullo_epi16(v_rb, rs),
                    ));
                    let bv = _mm256_and_si256(_mm256_add_epi16(bi, pb), mask_ff);
                    r_rows[i] = rv;
                    g_rows[i] = gv;
                    b_rows[i] = bv;
                    if NCH == 4 {
                        a_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[3][x]));
                    }
                }
            } else if decor == 1 {
                for i in 0..n {
                    let x = x0 + i;
                    let gv = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[0][x]));
                    let ri = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[1][x]));
                    let bi = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[2][x]));
                    r_rows[i] = _mm256_and_si256(_mm256_add_epi16(ri, gv), mask_ff);
                    g_rows[i] = gv;
                    b_rows[i] = _mm256_and_si256(_mm256_add_epi16(bi, gv), mask_ff);
                    if NCH == 4 {
                        a_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[3][x]));
                    }
                }
            } else {
                for i in 0..n {
                    let x = x0 + i;
                    g_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[0][x]));
                    r_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[1][x]));
                    b_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[2][x]));
                    if NCH == 4 {
                        a_rows[i] = _mm256_cvtepu8_epi16(_mm_loadu_si128(&pix_cur[3][x]));
                    }
                }
            }

            let lanes_r = crate::recon::out_avx2::transpose16(t, &r_rows);
            let lanes_g = crate::recon::out_avx2::transpose16(t, &g_rows);
            let lanes_b = crate::recon::out_avx2::transpose16(t, &b_rows);
            let lanes_a = if NCH == 4 {
                crate::recon::out_avx2::transpose16(t, &a_rows)
            } else {
                [zero; 16]
            };

            for l in 0..NL {
                let wl = widths[l] as usize;
                if wl <= x0 {
                    continue;
                }
                let cnt = 16.min(wl - x0);
                let ch = [lanes_r[l], lanes_g[l], lanes_b[l], lanes_a[l]];
                let px = l * lw + x0;
                if cnt == 16 {
                    crate::recon::out_avx2::write8(
                        t,
                        &ch,
                        NCH,
                        &mut out_row[px * NCH..px * NCH + 16 * NCH],
                    );
                } else {
                    crate::recon::out_avx2::write8(t, &ch, NCH, &mut tmp[..16 * NCH]);
                    out_row[px * NCH..(px + cnt) * NCH].copy_from_slice(&tmp[..cnt * NCH]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_x86_avx512 {
    use super::*;
    use archmage::prelude::*;

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn ld32(_t: X64V4Token, a: &[u32; NL]) -> __m512i {
        _mm512_loadu_si512(a)
    }

    /// 16-lane 64-entry context LUT in 1 `vpermb` + 1 `vpmovzxbd` via AVX-512 VBMI!
    #[rite(import_intrinsics)]
    #[inline(always)]
    fn lut64_vpermb(_t: X64V4xToken, cmap512: __m512i, raw8: __m128i) -> __m512i {
        let idx512 = _mm512_castsi128_si512(raw8);
        let c8 = _mm512_castsi512_si128(_mm512_permutexvar_epi8(idx512, cmap512));
        _mm512_cvtepu8_epi32(c8)
    }

    /// 16-lane hardware `vpgatherdd` with compile-time power-of-2 table length (zero bounds checks).
    #[rite(import_intrinsics)]
    #[inline(always)]
    fn gather_dec512<const TBL_LEN: usize>(
        t4: X64V4Token,
        dec: &[u32; TBL_LEN],
        idx: __m512i,
    ) -> __m512i {
        use magetypes::simd::generic::u32x16;
        u32x16::<X64V4Token>::gather_wrapping(dec, u32x16::<X64V4Token>::from_raw_t(t4, idx)).raw()
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn refill512(
        _t: X64V4Token,
        x: __m512i,
        need: __mmask16,
        w: &Words<'_>,
        wp: &mut usize,
    ) -> __m512i {
        let wv = w.chunk(*wp);
        let v = _mm512_maskz_expand_epi32(need, _mm512_cvtepu16_epi32(_mm256_loadu_si256(wv)));
        *wp += need.count_ones() as usize;
        _mm512_mask_mov_epi32(x, need, _mm512_or_si512(_mm512_slli_epi32::<16>(x), v))
    }

    struct Inst512<'a, 'w, const TBL_LEN: usize> {
        dec: &'a [u32; TBL_LEN],
        w: &'a Words<'w>,
        prev: &'a [[u8; NL]],
        cross: Option<&'a [[u8; NL]]>,
        cmap512: __m512i,
        vt: __m512i,
        dlim: __m512i,
        mpow: __m512i,
        mmask: __m512i,
        x: __m512i,
        run: __m512i,
        w8: __m128i,
        wp: usize,
        xi: usize,
        row: usize,
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn inst512<'a, 'w, const TBL_LEN: usize>(
        _t: X64V4xToken,
        md: &'a DecModelV2,
        dec: &'a [u32; TBL_LEN],
        w: &'a Words<'w>,
        st: &LaneStateV2,
        prev: &'a [[u8; NL]],
        cross: Option<&'a [[u8; NL]]>,
        row: usize,
    ) -> Inst512<'a, 'w, TBL_LEN> {
        Inst512 {
            dec,
            w,
            prev,
            cross,
            cmap512: _mm512_loadu_si512(&md.ctx_map),
            vt: _mm512_set1_epi32(md.vt as i32),
            dlim: _mm512_set1_epi32(1 << md.k_low),
            mpow: _mm512_set1_epi32(4),
            mmask: _mm512_set1_epi32(3),
            x: _mm512_loadu_si512(&st.x),
            run: _mm512_loadu_si512(&st.run),
            w8: _mm_setzero_si128(),
            wp: st.wp,
            xi: 0,
            row,
        }
    }

    #[rite(import_intrinsics)]
    #[inline(always)]
    fn finish512<const TBL_LEN: usize>(
        _t: X64V4xToken,
        i: &Inst512<'_, '_, TBL_LEN>,
        st: &mut LaneStateV2,
    ) {
        _mm512_storeu_si512(&mut st.x, i.x);
        _mm512_storeu_si512(&mut st.run, i.run);
        st.wp = i.wp;
    }

    /// General step for edge columns (`xi == 0`, `xi >= inner_w`) or all-run skip.
    #[rite(import_intrinsics)]
    fn step_slow<const LOG_M: u32, const TBL_LEN: usize>(
        t: X64V4xToken,
        i: &mut Inst512<'_, '_, TBL_LEN>,
        widv: __m512i,
        lw: usize,
        out: &mut [[u8; NL]],
    ) {
        let (t3, t4) = (t.v3(), t.v4());
        let zero = _mm512_setzero_si512();
        let zero8 = _mm_setzero_si128();
        let one = _mm512_set1_epi32(1);
        let c1023 = _mm512_set1_epi32(1023);
        let m_mask = _mm512_set1_epi32(((1u32 << LOG_M) - 1) as i32);
        let lim = _mm512_set1_epi32(RANS_L as i32);
        let (row, xi) = (i.row, i.xi);
        let colv = _mm512_set1_epi32(xi as i32);
        let inw: __mmask16 = _mm512_cmpgt_epu32_mask(widv, colv);
        let running: __mmask16 = _mm512_test_epi32_mask(i.run, i.run);
        if (running | !inw) == 0xFFFF {
            let rem = _mm512_min_epu32(i.run, _mm512_sub_epi32(widv, colv));
            let m = _mm512_mask_reduce_min_epu32(inw, rem);
            let k = (m as usize).min(lw - xi);
            if k > 0 {
                i.run = _mm512_mask_sub_epi32(i.run, inw, i.run, _mm512_set1_epi32(k as i32));
                for step_row in &mut out[xi..xi + k] {
                    *step_row = [0u8; NL];
                }
                i.w8 = zero8;
                i.xi += k;
                return;
            }
        }
        let in_run = running & inw;
        i.run = _mm512_mask_sub_epi32(i.run, in_run, i.run, one);
        let act = inw & !in_run;

        let (un8, unw8, une8) = if row > 0 {
            let n8 = _mm_loadu_si128(&i.prev[xi]);
            let nw8 = if xi > 0 {
                _mm_loadu_si128(&i.prev[xi - 1])
            } else {
                n8
            };
            let x_next = (xi + 1).min(lw - 1);
            let ne_raw = _mm_loadu_si128(&i.prev[x_next]);
            let ne_mask = _mm512_cmpgt_epu32_mask(widv, _mm512_set1_epi32((xi + 1) as i32));
            (n8, nw8, _mm_mask_mov_epi8(n8, ne_mask, ne_raw))
        } else {
            (zero8, zero8, zero8)
        };

        let uw8 = if xi > 0 { i.w8 } else { zero8 };
        let w16 = _mm256_cvtepu8_epi16(uw8);
        let un16 = _mm256_cvtepu8_epi16(un8);
        let bs16 = match (xi > 0, row > 0) {
            (true, true) => _mm256_add_epi16(w16, un16),
            (true, false) => _mm256_add_epi16(w16, w16),
            (false, true) => _mm256_add_epi16(un16, un16),
            (false, false) => _mm256_setzero_si256(),
        };
        let diag16 = _mm256_add_epi16(_mm256_cvtepu8_epi16(unw8), _mm256_cvtepu8_epi16(une8));
        let act16 = _mm256_add_epi16(_mm256_slli_epi16::<1>(bs16), diag16);
        let act8 = simd_x86::bitlen_clamped7_u16(t3, act16);

        let c1_8 = _mm_set1_epi8(1);
        let c2_8 = _mm_set1_epi8(2);
        let c4_8 = _mm_set1_epi8(4);
        let cr4 = if let Some(cr) = i.cross {
            let sign8 = _mm_set1_epi8(0x80u8 as i8);
            let c2_bias8 = _mm_set1_epi8((2u8 ^ 0x80) as i8);
            let c8 = _mm_loadu_si128(&cr[xi]);
            _mm_and_si128(_mm_cmpgt_epi8(_mm_xor_si128(c8, sign8), c2_bias8), c4_8)
        } else {
            let thr16 = _mm256_add_epi16(_mm256_add_epi16(w16, un16), _mm256_set1_epi16(2));
            let gt16 = _mm256_cmpgt_epi16(diag16, thr16);
            let gt8 = _mm_packs_epi16(
                _mm256_castsi256_si128(gt16),
                _mm256_extracti128_si256::<1>(gt16),
            );
            _mm_and_si128(gt8, c4_8)
        };
        let sw2 = _mm_and_si128(_mm_add_epi8(uw8, uw8), c2_8);
        let sn1 = _mm_and_si128(un8, c1_8);
        let raw8 = _mm_or_si128(
            _mm_or_si128(_mm_slli_epi16::<3>(act8), cr4),
            _mm_or_si128(sw2, sn1),
        );
        let ctx = lut64_vpermb(t, i.cmap512, raw8);
        let idx = _mm512_or_si512(
            _mm512_slli_epi32::<LOG_M>(ctx),
            _mm512_and_si512(i.x, m_mask),
        );
        let e = gather_dec512(t4, i.dec, idx);
        let f = _mm512_add_epi32(_mm512_and_si512(e, c1023), one);
        let bias = _mm512_and_si512(_mm512_srli_epi32::<10>(e), c1023);
        let nx = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32::<LOG_M>(i.x)), bias);
        let mut x = _mm512_mask_mov_epi32(i.x, act, nx);
        let need = _mm512_mask_cmplt_epu32_mask(act, x, lim);
        x = refill512(t4, x, need, i.w, &mut i.wp);

        let has_extra: __mmask16 =
            _mm512_mask_test_epi32_mask(act, e, _mm512_set1_epi32(0xF000_0000u32 as i32));
        let val = if has_extra == 0 {
            let sym = _mm512_and_si512(_mm512_srli_epi32::<20>(e), _mm512_set1_epi32(255));
            let run_now: __mmask16 = _mm512_mask_cmpge_epu32_mask(act, sym, i.vt);
            let u = _mm512_mask_sub_epi32(sym, run_now, sym, i.vt);
            i.run = _mm512_mask_mov_epi32(i.run, run_now, u);
            _mm512_maskz_mov_epi32(act & !run_now, u)
        } else {
            let nb = _mm512_srli_epi32::<28>(e);
            let sym = _mm512_and_si512(_mm512_srli_epi32::<20>(e), _mm512_set1_epi32(255));
            let ebits = _mm512_and_si512(x, _mm512_sub_epi32(_mm512_sllv_epi32(one, nb), one));
            x = _mm512_mask_mov_epi32(x, act, _mm512_srlv_epi32(x, nb));
            let need = _mm512_mask_cmplt_epu32_mask(act, x, lim);
            x = refill512(t4, x, need, i.w, &mut i.wp);
            let run_now: __mmask16 = _mm512_mask_cmpge_epu32_mask(act, sym, i.vt);
            let tt = _mm512_mask_sub_epi32(sym, run_now, sym, i.vt);
            let direct: __mmask16 = _mm512_cmplt_epu32_mask(tt, i.dlim);
            let hb = _mm512_sllv_epi32(_mm512_or_si512(i.mpow, _mm512_and_si512(tt, i.mmask)), nb);
            let base = _mm512_mask_mov_epi32(hb, direct, tt);
            let u = _mm512_add_epi32(base, ebits);
            i.run = _mm512_mask_mov_epi32(i.run, run_now, u);
            _mm512_maskz_mov_epi32(act & !run_now, u)
        };
        let _ = zero;
        i.x = x;
        let val8 = _mm512_cvtepi32_epi8(val);
        i.w8 = val8;
        _mm_storeu_si128(&mut out[xi], val8);
        i.xi = xi + 1;
    }

    macro_rules! avx512_prep_idx {
        ($t:expr, $t3:expr, $i:expr, $act:ident, $idx:ident, $lm:expr) => {
            let one = _mm512_set1_epi32(1);
            let m_mask = _mm512_set1_epi32(((1u32 << $lm) - 1) as i32);
            let running: __mmask16 = _mm512_test_epi32_mask($i.run, $i.run);
            let $act: __mmask16 = !running;
            if running != 0 {
                $i.run = _mm512_mask_sub_epi32($i.run, running, $i.run, one);
            }
            let raw8 = simd_x86::grid3res_inner_u8($t3, $i.row, $i.xi, $i.w8, $i.prev, $i.cross);
            let ctx = lut64_vpermb($t, $i.cmap512, raw8);
            let $idx = _mm512_or_si512(
                _mm512_slli_epi32::<$lm>(ctx),
                _mm512_and_si512($i.x, m_mask),
            );
        };
    }

    macro_rules! avx512_finish_step {
        ($t4:expr, $i:expr, $act:expr, $e:expr, $out:expr, $lm:expr) => {{
            let one = _mm512_set1_epi32(1);
            let c1023 = _mm512_set1_epi32(1023);
            let lim = _mm512_set1_epi32(RANS_L as i32);
            let xi = $i.xi;
            let f = _mm512_add_epi32(_mm512_and_si512($e, c1023), one);
            let bias = _mm512_and_si512(_mm512_srli_epi32::<10>($e), c1023);
            let nx = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32::<$lm>($i.x)), bias);
            let mut x = _mm512_mask_mov_epi32($i.x, $act, nx);
            let need = _mm512_mask_cmplt_epu32_mask($act, x, lim);
            x = refill512($t4, x, need, $i.w, &mut $i.wp);
            let has_extra: __mmask16 =
                _mm512_mask_test_epi32_mask($act, $e, _mm512_set1_epi32(0xF000_0000u32 as i32));
            let val = if has_extra == 0 {
                let sym = _mm512_srli_epi32::<20>($e);
                let run_now: __mmask16 = _mm512_mask_cmpge_epu32_mask($act, sym, $i.vt);
                let u = _mm512_mask_sub_epi32(sym, run_now, sym, $i.vt);
                $i.run = _mm512_mask_mov_epi32($i.run, run_now, u);
                _mm512_maskz_mov_epi32($act & !run_now, u)
            } else {
                let nb = _mm512_srli_epi32::<28>($e);
                let sym = _mm512_and_si512(_mm512_srli_epi32::<20>($e), _mm512_set1_epi32(255));
                let ebits = _mm512_and_si512(x, _mm512_sub_epi32(_mm512_sllv_epi32(one, nb), one));
                x = _mm512_mask_mov_epi32(x, $act, _mm512_srlv_epi32(x, nb));
                let need = _mm512_mask_cmplt_epu32_mask($act, x, lim);
                x = refill512($t4, x, need, $i.w, &mut $i.wp);
                let run_now: __mmask16 = _mm512_mask_cmpge_epu32_mask($act, sym, $i.vt);
                let tt = _mm512_mask_sub_epi32(sym, run_now, sym, $i.vt);
                let direct: __mmask16 = _mm512_cmplt_epu32_mask(tt, $i.dlim);
                let hb =
                    _mm512_sllv_epi32(_mm512_or_si512($i.mpow, _mm512_and_si512(tt, $i.mmask)), nb);
                let base = _mm512_mask_mov_epi32(hb, direct, tt);
                let u = _mm512_add_epi32(base, ebits);
                $i.run = _mm512_mask_mov_epi32($i.run, run_now, u);
                _mm512_maskz_mov_epi32($act & !run_now, u)
            };
            $i.x = x;
            let val8 = _mm512_cvtepi32_epi8(val);
            $i.w8 = val8;
            _mm_storeu_si128(&mut $out[xi], val8);
            $i.xi = xi + 1;
        }};
    }

    macro_rules! avx512_step_inner {
        ($t:expr, $t3:expr, $t4:expr, $i:expr, $widv:expr, $lw:expr, $out:expr, $lm:expr, $tlen:expr) => {{
            if _mm512_test_epi32_mask($i.run, $i.run) == 0xFFFF {
                step_slow::<$lm, $tlen>($t, &mut $i, $widv, $lw, $out);
            } else {
                avx512_prep_idx!($t, $t3, $i, act, idx, $lm);
                let e = gather_dec512($t4, $i.dec, idx);
                avx512_finish_step!($t4, $i, act, e, $out, $lm);
            }
        }};
    }

    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    fn decode_row_avx512<const LOG_M: u32, const TBL_LEN: usize>(
        t: X64V4xToken,
        md: &DecModelV2,
        dec: &[u32; TBL_LEN],
        words: &Words<'_>,
        st: &mut LaneStateV2,
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: &[[u8; NL]],
        cross: Option<&[[u8; NL]]>,
        out: &mut [[u8; NL]],
    ) {
        let (t3, t4) = (t.v3(), t.v4());
        let widv = ld32(t4, widths);
        let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
        let inner_w = min_w.min(lw).saturating_sub(1);
        let mut a = inst512(t, md, dec, words, st, prev, cross, row);
        if a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, widv, lw, out);
        }
        while a.xi < inner_w {
            avx512_step_inner!(t, t3, t4, a, widv, lw, out, LOG_M, TBL_LEN);
        }
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, widv, lw, out);
        }
        finish512(t, &a, st);
    }

    /// 2-way phase-interleaved AVX-512 row decoder (overlaps both 512-bit hardware gathers!).
    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    fn decode_row2_avx512<const LOG_M: u32, const TBL_LEN: usize>(
        t: X64V4xToken,
        md: [&DecModelV2; 2],
        dec: [&[u32; TBL_LEN]; 2],
        words: [&Words<'_>; 2],
        st: [&mut LaneStateV2; 2],
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: [&[[u8; NL]]; 2],
        cross: Option<&[[u8; NL]]>,
        out: [&mut [[u8; NL]]; 2],
    ) {
        let (t3, t4) = (t.v3(), t.v4());
        let widv = ld32(t4, widths);
        let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
        let inner_w = min_w.min(lw).saturating_sub(1);
        let [sa, sb] = st;
        let [oa, ob] = out;
        let mut a = inst512(t, md[0], dec[0], words[0], sa, prev[0], cross, row);
        let mut b = inst512(t, md[1], dec[1], words[1], sb, prev[1], cross, row);
        if a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, widv, lw, oa);
        }
        if b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, widv, lw, ob);
        }
        while a.xi < inner_w && b.xi < inner_w {
            if _mm512_test_epi32_mask(a.run, a.run) != 0xFFFF
                && _mm512_test_epi32_mask(b.run, b.run) != 0xFFFF
            {
                avx512_prep_idx!(t, t3, a, act_a, idx_a, LOG_M);
                avx512_prep_idx!(t, t3, b, act_b, idx_b, LOG_M);
                let ea = gather_dec512(t4, a.dec, idx_a);
                let eb = gather_dec512(t4, b.dec, idx_b);
                avx512_finish_step!(t4, a, act_a, ea, oa, LOG_M);
                avx512_finish_step!(t4, b, act_b, eb, ob, LOG_M);
            } else {
                avx512_step_inner!(t, t3, t4, a, widv, lw, oa, LOG_M, TBL_LEN);
                avx512_step_inner!(t, t3, t4, b, widv, lw, ob, LOG_M, TBL_LEN);
            }
        }
        while a.xi < inner_w {
            avx512_step_inner!(t, t3, t4, a, widv, lw, oa, LOG_M, TBL_LEN);
        }
        while b.xi < inner_w {
            avx512_step_inner!(t, t3, t4, b, widv, lw, ob, LOG_M, TBL_LEN);
        }
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, widv, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, widv, lw, ob);
        }
        finish512(t, &a, sa);
        finish512(t, &b, sb);
    }

    /// 3-way phase-interleaved AVX-512 row decoder: slots 1 and 2 of row `r`
    /// plus slot 0 of row `r + 1` (overlaps ALL 3 512-bit hardware gathers!).
    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    fn decode_row3_avx512<const LOG_M: u32, const TBL_LEN: usize>(
        t: X64V4xToken,
        md: [&DecModelV2; 3],
        dec: [&[u32; TBL_LEN]; 3],
        words: [&Words<'_>; 3],
        st: [&mut LaneStateV2; 3],
        widths: &[u32; NL],
        lw: usize,
        rows: [usize; 3],
        prev: [&[[u8; NL]]; 3],
        cross: [Option<&[[u8; NL]]>; 3],
        out: [&mut [[u8; NL]]; 3],
    ) {
        let (t3, t4) = (t.v3(), t.v4());
        let widv = ld32(t4, widths);
        let min_w = widths.iter().copied().min().unwrap_or(0) as usize;
        let inner_w = min_w.min(lw).saturating_sub(1);
        let [sa, sb, sc] = st;
        let [oa, ob, oc] = out;
        let mut a = inst512(t, md[0], dec[0], words[0], sa, prev[0], cross[0], rows[0]);
        let mut b = inst512(t, md[1], dec[1], words[1], sb, prev[1], cross[1], rows[1]);
        let mut c = inst512(t, md[2], dec[2], words[2], sc, prev[2], cross[2], rows[2]);
        if a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, widv, lw, oa);
        }
        if b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, widv, lw, ob);
        }
        if c.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut c, widv, lw, oc);
        }
        while a.xi < inner_w && b.xi < inner_w && c.xi < inner_w {
            if _mm512_test_epi32_mask(a.run, a.run) != 0xFFFF
                && _mm512_test_epi32_mask(b.run, b.run) != 0xFFFF
                && _mm512_test_epi32_mask(c.run, c.run) != 0xFFFF
            {
                avx512_prep_idx!(t, t3, a, act_a, idx_a, LOG_M);
                avx512_prep_idx!(t, t3, b, act_b, idx_b, LOG_M);
                avx512_prep_idx!(t, t3, c, act_c, idx_c, LOG_M);
                let ea = gather_dec512(t4, a.dec, idx_a);
                let eb = gather_dec512(t4, b.dec, idx_b);
                let ec = gather_dec512(t4, c.dec, idx_c);
                avx512_finish_step!(t4, a, act_a, ea, oa, LOG_M);
                avx512_finish_step!(t4, b, act_b, eb, ob, LOG_M);
                avx512_finish_step!(t4, c, act_c, ec, oc, LOG_M);
            } else {
                avx512_step_inner!(t, t3, t4, a, widv, lw, oa, LOG_M, TBL_LEN);
                avx512_step_inner!(t, t3, t4, b, widv, lw, ob, LOG_M, TBL_LEN);
                avx512_step_inner!(t, t3, t4, c, widv, lw, oc, LOG_M, TBL_LEN);
            }
        }
        while a.xi < inner_w {
            avx512_step_inner!(t, t3, t4, a, widv, lw, oa, LOG_M, TBL_LEN);
        }
        while b.xi < inner_w {
            avx512_step_inner!(t, t3, t4, b, widv, lw, ob, LOG_M, TBL_LEN);
        }
        while c.xi < inner_w {
            avx512_step_inner!(t, t3, t4, c, widv, lw, oc, LOG_M, TBL_LEN);
        }
        while a.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut a, widv, lw, oa);
        }
        while b.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut b, widv, lw, ob);
        }
        while c.xi < lw {
            step_slow::<LOG_M, TBL_LEN>(t, &mut c, widv, lw, oc);
        }
        finish512(t, &a, sa);
        finish512(t, &b, sb);
        finish512(t, &c, sc);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_row3_avx512_dispatch(
        t: X64V4xToken,
        md: [&DecModelV2; 3],
        words: [&Words<'_>; 3],
        st: [&mut LaneStateV2; 3],
        widths: &[u32; NL],
        lw: usize,
        rows: [usize; 3],
        prev: [&[[u8; NL]]; 3],
        cross: [Option<&[[u8; NL]]>; 3],
        out: [&mut [[u8; NL]]; 3],
    ) {
        macro_rules! go3 {
            ($lm:expr, $len:expr) => {{
                let d0: &[u32; $len] = md[0].dec.as_ref().try_into().unwrap();
                let d1: &[u32; $len] = md[1].dec.as_ref().try_into().unwrap();
                let d2: &[u32; $len] = md[2].dec.as_ref().try_into().unwrap();
                decode_row3_avx512::<$lm, $len>(
                    t,
                    md,
                    [d0, d1, d2],
                    words,
                    st,
                    widths,
                    lw,
                    rows,
                    prev,
                    cross,
                    out,
                );
            }};
        }
        match (md[0].log_m, md[0].dec.len()) {
            (8, 1024) => go3!(8, 1024),
            (8, 2048) => go3!(8, 2048),
            (8, 4096) => go3!(8, 4096),
            (9, 2048) => go3!(9, 2048),
            (9, 4096) => go3!(9, 4096),
            _ => go3!(9, 8192),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_row_avx512_dispatch(
        t: X64V4xToken,
        md: &DecModelV2,
        words: &Words<'_>,
        st: &mut LaneStateV2,
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: &[[u8; NL]],
        cross: Option<&[[u8; NL]]>,
        out: &mut [[u8; NL]],
    ) {
        macro_rules! go {
            ($lm:expr, $len:expr) => {{
                let dec: &[u32; $len] = md.dec.as_ref().try_into().unwrap();
                decode_row_avx512::<$lm, $len>(
                    t, md, dec, words, st, widths, lw, row, prev, cross, out,
                );
            }};
        }
        match (md.log_m, md.dec.len()) {
            (8, 1024) => go!(8, 1024),
            (8, 2048) => go!(8, 2048),
            (8, 4096) => go!(8, 4096),
            (9, 2048) => go!(9, 2048),
            (9, 4096) => go!(9, 4096),
            _ => go!(9, 8192),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_row2_avx512_dispatch(
        t: X64V4xToken,
        md: [&DecModelV2; 2],
        words: [&Words<'_>; 2],
        st: [&mut LaneStateV2; 2],
        widths: &[u32; NL],
        lw: usize,
        row: usize,
        prev: [&[[u8; NL]]; 2],
        cross: Option<&[[u8; NL]]>,
        out: [&mut [[u8; NL]]; 2],
    ) {
        macro_rules! go2 {
            ($lm:expr, $len:expr) => {{
                let d0: &[u32; $len] = md[0].dec.as_ref().try_into().unwrap();
                let d1: &[u32; $len] = md[1].dec.as_ref().try_into().unwrap();
                decode_row2_avx512::<$lm, $len>(
                    t,
                    md,
                    [d0, d1],
                    words,
                    st,
                    widths,
                    lw,
                    row,
                    prev,
                    cross,
                    out,
                );
            }};
        }
        match (md[0].log_m, md[0].dec.len()) {
            (8, 1024) => go2!(8, 1024),
            (8, 2048) => go2!(8, 2048),
            (8, 4096) => go2!(8, 4096),
            (9, 2048) => go2!(9, 2048),
            (9, 4096) => go2!(9, 4096),
            _ => go2!(9, 8192),
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod simd_neon {
    use super::*;
    use archmage::prelude::*;

    /// 16-lane NEON spatial reconstruction for all 10 modular-safe 8-bit predictors!
    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unpredict_row_neon(
        _t: NeonToken,
        pred_id: u8,
        lw: usize,
        row: usize,
        widths: &[u32; NL],
        res: &[[u8; NL]],
        prev_pix: &[[u8; NL]],
        cur_pix: &mut [[u8; NL]],
    ) {
        let one8 = vdupq_n_u8(1);
        let z8 = vdupq_n_u8(0);
        if row == 0 {
            let mut w = z8;
            for x in 0..lw {
                let r = vld1q_u8(&res[x]);
                let dz = veorq_u8(vshrq_n_u8::<1>(r), vsubq_u8(z8, vandq_u8(r, one8)));
                w = vaddq_u8(w, dz);
                vst1q_u8(&mut cur_pix[x], w);
            }
            return;
        }

        let mut w = vld1q_u8(&prev_pix[0]);
        let mut nw = w;
        let zs8 = vdupq_n_s8(0);
        for x in 0..lw {
            let n = vld1q_u8(&prev_pix[x]);
            let x_next = (x + 1).min(lw - 1);
            let mut ne_arr = prev_pix[x_next];
            for l in 0..NL {
                if (x + 1) >= widths[l] as usize {
                    ne_arr[l] = prev_pix[x][l];
                }
            }
            let ne = vld1q_u8(&ne_arr);

            let p = match pred_id {
                P_W => w,
                P_N => n,
                P_AVG_WN => vhaddq_u8(w, n),
                P_MED => {
                    let lo = vminq_u8(w, n);
                    let hi = vmaxq_u8(w, n);
                    let grad = vsubq_u8(vaddq_u8(w, n), nw);
                    let ge_hi = vcgeq_u8(nw, hi);
                    let le_lo = vcleq_u8(nw, lo);
                    vbslq_u8(ge_hi, lo, vbslq_u8(le_lo, hi, grad))
                }
                P_GRAD => vsubq_u8(vaddq_u8(w, n), nw),
                P_AVG_WNE => vhaddq_u8(w, ne),
                P_CLAMPED_GRAD => {
                    // Pure 8-bit saturating signed subtract + clamp (exact for all u8x4!).
                    let dn = vreinterpretq_s8_u8(vsubq_u8(n, w));
                    let dnw = vreinterpretq_s8_u8(vsubq_u8(nw, w));
                    let dne = vreinterpretq_s8_u8(vsubq_u8(ne, w));
                    let dg = vqsubq_s8(dn, dnw);
                    let lo = vminq_s8(vminq_s8(zs8, dn), dne);
                    let hi = vmaxq_s8(vmaxq_s8(zs8, dn), dne);
                    let cl = vminq_s8(vmaxq_s8(dg, lo), hi);
                    vaddq_u8(w, vreinterpretq_u8_s8(cl))
                }
                P_AVG_NNE => {
                    let d = vreinterpretq_s8_u8(vsubq_u8(ne, n));
                    let h = vshrq_n_s8::<1>(d);
                    vaddq_u8(n, vreinterpretq_u8_s8(h))
                }
                P_PLANAR3 => {
                    let dn = vreinterpretq_s8_u8(vsubq_u8(n, w));
                    let dnw = vreinterpretq_s8_u8(vsubq_u8(nw, w));
                    let dn_lo = vmovl_s8(vget_low_s8(dn));
                    let dn_hi = vmovl_high_s8(dn);
                    let dnw_lo = vmovl_s8(vget_low_s8(dnw));
                    let dnw_hi = vmovl_high_s8(dnw);
                    let c2 = vdupq_n_s16(2);
                    let q_lo = vshrq_n_s16::<2>(vaddq_s16(
                        vaddq_s16(dn_lo, vshlq_n_s16::<1>(vsubq_s16(dn_lo, dnw_lo))),
                        c2,
                    ));
                    let q_hi = vshrq_n_s16::<2>(vaddq_s16(
                        vaddq_s16(dn_hi, vshlq_n_s16::<1>(vsubq_s16(dn_hi, dnw_hi))),
                        c2,
                    ));
                    let q = vcombine_s8(vmovn_s16(q_lo), vmovn_s16(q_hi));
                    vaddq_u8(w, vreinterpretq_u8_s8(q))
                }
                _ => {
                    let mut wa = [0u8; NL];
                    let mut na = [0u8; NL];
                    let mut nwa = [0u8; NL];
                    vst1q_u8(&mut wa, w);
                    vst1q_u8(&mut na, n);
                    vst1q_u8(&mut nwa, nw);
                    let mut pa = [0u8; NL];
                    for l in 0..NL {
                        pa[l] =
                            predict::paeth(u32::from(wa[l]), u32::from(na[l]), u32::from(nwa[l]))
                                as u8;
                    }
                    vld1q_u8(&pa)
                }
            };

            let r = vld1q_u8(&res[x]);
            let dz = veorq_u8(vshrq_n_u8::<1>(r), vsubq_u8(z8, vandq_u8(r, one8)));
            let cur = vaddq_u8(p, dz);
            vst1q_u8(&mut cur_pix[x], cur);
            w = cur;
            nw = n;
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod simd_wasm {
    use super::*;
    use archmage::prelude::*;

    #[arcane(import_intrinsics)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unpredict_row_wasm(
        _t: Wasm128Token,
        pred_id: u8,
        lw: usize,
        row: usize,
        widths: &[u32; NL],
        res: &[[u8; NL]],
        prev_pix: &[[u8; NL]],
        cur_pix: &mut [[u8; NL]],
    ) {
        let z8 = u8x16_splat(0);
        let one8 = u8x16_splat(1);
        if row == 0 {
            let mut w = z8;
            for x in 0..lw {
                let r = v128_load(&res[x]);
                let dz = v128_xor(u8x16_shr(r, 1), u8x16_sub(z8, v128_and(r, one8)));
                w = u8x16_add(w, dz);
                v128_store(&mut cur_pix[x], w);
            }
            return;
        }
        let mut w = v128_load(&prev_pix[0]);
        let mut nw = w;
        for x in 0..lw {
            let n = v128_load(&prev_pix[x]);
            let x_next = (x + 1).min(lw - 1);
            let mut ne_arr = prev_pix[x_next];
            for l in 0..NL {
                if (x + 1) >= widths[l] as usize {
                    ne_arr[l] = prev_pix[x][l];
                }
            }
            let ne = v128_load(&ne_arr);
            let p = match pred_id {
                P_W => w,
                P_N => n,
                P_AVG_WN => {
                    let a = u8x16_avgr(w, n);
                    let odd = v128_and(v128_xor(w, n), one8);
                    u8x16_sub(a, odd)
                }
                P_MED => {
                    let lo = u8x16_min(w, n);
                    let hi = u8x16_max(w, n);
                    let grad = u8x16_sub(u8x16_add(w, n), nw);
                    let ge_hi = u8x16_ge(nw, hi);
                    let le_lo = u8x16_le(nw, lo);
                    v128_bitselect(lo, v128_bitselect(hi, grad, le_lo), ge_hi)
                }
                P_GRAD => u8x16_sub(u8x16_add(w, n), nw),
                P_AVG_WNE => {
                    let a = u8x16_avgr(w, ne);
                    let odd = v128_and(v128_xor(w, ne), one8);
                    u8x16_sub(a, odd)
                }
                P_CLAMPED_GRAD => {
                    let dn = u8x16_sub(n, w);
                    let dnw = u8x16_sub(nw, w);
                    let dne = u8x16_sub(ne, w);
                    let dg = i8x16_sub_sat(dn, dnw);
                    let lo = i8x16_min(i8x16_min(z8, dn), dne);
                    let hi = i8x16_max(i8x16_max(z8, dn), dne);
                    u8x16_add(w, i8x16_min(i8x16_max(dg, lo), hi))
                }
                P_AVG_NNE => {
                    let d = u8x16_sub(ne, n);
                    u8x16_add(n, i8x16_shr(d, 1))
                }
                _ => {
                    let mut wa = [0u8; NL];
                    let mut na = [0u8; NL];
                    let mut nwa = [0u8; NL];
                    v128_store(&mut wa, w);
                    v128_store(&mut na, n);
                    v128_store(&mut nwa, nw);
                    let mut pa = [0u8; NL];
                    for l in 0..NL {
                        pa[l] = predict8(pred_id, wa[l], na[l], nwa[l], ne_arr[l]);
                    }
                    v128_load(&pa)
                }
            };
            let r = v128_load(&res[x]);
            let dz = v128_xor(u8x16_shr(r, 1), u8x16_sub(z8, v128_and(r, one8)));
            let cur = u8x16_add(p, dz);
            v128_store(&mut cur_pix[x], cur);
            w = cur;
            nw = n;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpredict_row_scalar(
    pred_id: u8,
    lw: usize,
    row: usize,
    widths: &[u32; NL],
    res: &[[u8; NL]],
    prev_pix: &[[u8; NL]],
    cur_pix: &mut [[u8; NL]],
) {
    if row == 0 {
        let mut w = [0u8; NL];
        for x in 0..lw {
            for l in 0..NL {
                let d = unzigzag(u32::from(res[x][l]), 255) as u8;
                w[l] = w[l].wrapping_add(d);
                cur_pix[x][l] = w[l];
            }
        }
        return;
    }
    let mut w = prev_pix[0];
    let mut nw = w;
    for x in 0..lw {
        let n = prev_pix[x];
        let x_next = (x + 1).min(lw - 1);
        for l in 0..NL {
            let ne = if (x + 1) < widths[l] as usize {
                prev_pix[x_next][l]
            } else {
                n[l]
            };
            let p = predict8(pred_id, w[l], n[l], nw[l], ne);
            let d = unzigzag(u32::from(res[x][l]), 255) as u8;
            let c = p.wrapping_add(d);
            cur_pix[x][l] = c;
            w[l] = c;
            nw[l] = n[l];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row_dispatch(
    md: &DecModelV2,
    words: &Words<'_>,
    st: &mut LaneStateV2,
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: &[[u8; NL]],
    cross: Option<&[[u8; NL]]>,
    out: &mut [[u8; NL]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V4xToken::summon() {
            simd_x86_avx512::decode_row_avx512_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
        if let Some(t) = archmage::X64V3Token::summon() {
            simd_x86::decode_row_avx2_dispatch(t, md, words, st, widths, lw, row, prev, cross, out);
            return;
        }
    }
    match md.log_m {
        8 => decode_row_scalar::<8>(md, words, st, widths, lw, row, prev, cross, out),
        _ => decode_row_scalar::<9>(md, words, st, widths, lw, row, prev, cross, out),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row2_dispatch(
    md: [&DecModelV2; 2],
    words: [&Words<'_>; 2],
    st: [&mut LaneStateV2; 2],
    widths: &[u32; NL],
    lw: usize,
    row: usize,
    prev: [&[[u8; NL]]; 2],
    cross: Option<&[[u8; NL]]>,
    out: [&mut [[u8; NL]]; 2],
) {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::X64V4xToken::summon() {
            simd_x86_avx512::decode_row2_avx512_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
        if let Some(t) = archmage::X64V3Token::summon() {
            simd_x86::decode_row2_avx2_dispatch(
                t, md, words, st, widths, lw, row, prev, cross, out,
            );
            return;
        }
    }
    let [sa, sb] = st;
    let [oa, ob] = out;
    decode_row_dispatch(md[0], words[0], sa, widths, lw, row, prev[0], cross, oa);
    decode_row_dispatch(md[1], words[1], sb, widths, lw, row, prev[1], cross, ob);
}

#[allow(clippy::too_many_arguments)]
fn unpredict_row_dispatch(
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
            simd_x86::unpredict_row_avx2(t, pred_id, lw, row, widths, res, prev_pix, cur_pix);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            simd_neon::unpredict_row_neon(t, pred_id, lw, row, widths, res, prev_pix, cur_pix);
            return;
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::Wasm128Token::summon() {
            simd_wasm::unpredict_row_wasm(t, pred_id, lw, row, widths, res, prev_pix, cur_pix);
            return;
        }
    }
    unpredict_row_scalar(pred_id, lw, row, widths, res, prev_pix, cur_pix);
}

/// Reconstruct 3 RGB/G-R'-B' channels together, interleaving matching predictors (`K = 3`
/// or `K = 2`) on x86_64 AVX2 to hide the serial pixel-prediction dependency chain.
#[allow(clippy::too_many_arguments)]
fn unpredict_rgb_dispatch(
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
            if row == 0 || (preds[0] == preds[1] && preds[1] == preds[2]) {
                simd_x86::unpredict_row_k_avx2::<3>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    res,
                    prev_pix,
                    [c0, c1, c2],
                );
                return;
            }
            if preds[1] == preds[2] {
                simd_x86::unpredict_row_avx2(t, preds[0], lw, row, widths, res[0], prev_pix[0], c0);
                simd_x86::unpredict_row_k_avx2::<2>(
                    t,
                    preds[1],
                    lw,
                    row,
                    widths,
                    [res[1], res[2]],
                    [prev_pix[1], prev_pix[2]],
                    [c1, c2],
                );
                return;
            }
            if preds[0] == preds[1] {
                simd_x86::unpredict_row_k_avx2::<2>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[1]],
                    [prev_pix[0], prev_pix[1]],
                    [c0, c1],
                );
                simd_x86::unpredict_row_avx2(t, preds[2], lw, row, widths, res[2], prev_pix[2], c2);
                return;
            }
            if preds[0] == preds[2] {
                simd_x86::unpredict_row_k_avx2::<2>(
                    t,
                    preds[0],
                    lw,
                    row,
                    widths,
                    [res[0], res[2]],
                    [prev_pix[0], prev_pix[2]],
                    [c0, c2],
                );
                simd_x86::unpredict_row_avx2(t, preds[1], lw, row, widths, res[1], prev_pix[1], c1);
                return;
            }
            simd_x86::unpredict_row_avx2(t, preds[0], lw, row, widths, res[0], prev_pix[0], c0);
            simd_x86::unpredict_row_avx2(t, preds[1], lw, row, widths, res[1], prev_pix[1], c1);
            simd_x86::unpredict_row_avx2(t, preds[2], lw, row, widths, res[2], prev_pix[2], c2);
            return;
        }
    }
    unpredict_row_dispatch(preds[0], lw, row, widths, res[0], prev_pix[0], c0);
    unpredict_row_dispatch(preds[1], lw, row, widths, res[1], prev_pix[1], c1);
    unpredict_row_dispatch(preds[2], lw, row, widths, res[2], prev_pix[2], c2);
}

// =============================================================================
// Full Stripe Decoder
// =============================================================================

#[inline(always)]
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
    let state = lw * (NL as u128) * 16 * bpp + 128 * 1024;
    let work = pixels * (bpp + 4) + rows;
    Ok((state, work))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_stripe(
    hdr: &RansCtxHeader,
    (width, rows): (usize, usize),
    channels: Channels,
    bytes: &[u8],
    expected_tag: u8,
    output: &mut [u8],
    stride: usize,
    scratch: &mut RansCtxScratch,
    mut check_row: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let nch = channels.count();
    if hdr.models.len() != nch
        || !matches!(channels, Channels::Gray | Channels::Rgb | Channels::Rgba)
    {
        return Err(BAD_RANS_CTX);
    }
    let (lw, widths, active) = lane_widths(width);
    let mut r = ByteReader::new(bytes);
    if r.u8()? != expected_tag {
        return Err(BAD_RANS_CTX);
    }
    let bucket_sel = r.u8()?;
    let mut b_idx = [0usize; 4];
    for s in 0..nch {
        let b = ((bucket_sel >> (2 * s)) & 3) as usize;
        if b >= hdr.buckets as usize {
            return Err(BAD_RANS_CTX);
        }
        b_idx[s] = b;
    }
    let decor = r.u8()?;
    let adapt = match decor {
        0 => None,
        1 if nch >= 3 => None,
        DECOR_ADAPT_PIX if nch >= 3 => Some(AdaptWeights::read_from(&mut r, active)?),
        _ => return Err(BAD_RANS_CTX),
    };

    scratch.prepare(nch, lw, rows);
    let pred_bytes = rows.saturating_sub(1).div_ceil(2);
    for s in 0..nch {
        scratch.preds[s][0] = P_W;
        if pred_bytes > 0 {
            let pb = r.bytes(pred_bytes)?;
            for dy in 1..rows {
                let idx = dy - 1;
                let nib = if idx & 1 == 0 {
                    pb[idx >> 1] & 0x0f
                } else {
                    pb[idx >> 1] >> 4
                };
                if nib >= NUM_PREDS {
                    return Err(BAD_RANS_CTX);
                }
                scratch.preds[s][dy] = nib;
            }
            if (rows - 1) & 1 != 0 && (pb[pred_bytes - 1] & 0xf0) != 0 {
                return Err(BAD_RANS_CTX);
            }
        }
    }

    let mut states: [LaneStateV2; 4] = core::array::from_fn(|_| LaneStateV2 {
        x: [RANS_L; NL],
        run: [0; NL],
        wp: 0,
    });
    let mut word_slices: [&[u8]; 4] = [&[]; 4];
    let mut n_words = [0usize; 4];
    for s in 0..nch {
        let init_raw = r.bytes(active * 4)?;
        for l in 0..active {
            let v = u32::from_le_bytes(init_raw[l * 4..l * 4 + 4].try_into().unwrap());
            if v < RANS_L {
                return Err(BAD_RANS_CTX);
            }
            states[s].x[l] = v;
        }
        let nw = r.var_usize()?;
        let wb = r.bytes(nw.checked_mul(2).ok_or(BAD_RANS_CTX)?)?;
        word_slices[s] = wb;
        n_words[s] = nw;
    }
    if r.remaining() != 0 {
        return Err(BAD_RANS_CTX);
    }

    let words: [Words<'_>; 4] = [
        Words::from_body(word_slices[0])?,
        Words::from_body(word_slices[1])?,
        Words::from_body(word_slices[2])?,
        Words::from_body(word_slices[3])?,
    ];

    #[cfg(target_arch = "x86_64")]
    let avx512_tok = if nch >= 3 && rows > 0 {
        use archmage::SimdToken;
        archmage::X64V4xToken::summon()
    } else {
        None
    };
    #[cfg(target_arch = "x86_64")]
    let use_row3 = avx512_tok.is_some();
    #[cfg(not(target_arch = "x86_64"))]
    let use_row3 = false;

    if use_row3 {
        decode_row_dispatch(
            &hdr.models[0][b_idx[0]],
            &words[0],
            &mut states[0],
            &widths,
            lw,
            0,
            &scratch.res_prev[0],
            None,
            &mut scratch.res_cur[0],
        );
    }

    for dy in 0..rows {
        check_row()?;
        // Slot 0 (G / Gray) first so slots 1 & 2 can use it as cross-channel context.
        if !use_row3 {
            decode_row_dispatch(
                &hdr.models[0][b_idx[0]],
                &words[0],
                &mut states[0],
                &widths,
                lw,
                dy,
                &scratch.res_prev[0],
                None,
                &mut scratch.res_cur[0],
            );
        }
        if nch == 1 {
            unpredict_row_dispatch(
                scratch.preds[0][dy],
                lw,
                dy,
                &widths,
                &scratch.res_cur[0],
                &scratch.pix_prev[0],
                &mut scratch.pix_cur[0],
            );
        } else {
            #[cfg(target_arch = "x86_64")]
            if let Some(t512) = avx512_tok
                && dy + 1 < rows
            {
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [st0, st1, st2, _] = &mut states;
                simd_x86_avx512::decode_row3_avx512_dispatch(
                    t512,
                    [
                        &hdr.models[1][b_idx[1]],
                        &hdr.models[2][b_idx[2]],
                        &hdr.models[0][b_idx[0]],
                    ],
                    [&words[1], &words[2], &words[0]],
                    [st1, st2, st0],
                    &widths,
                    lw,
                    [dy, dy, dy + 1],
                    [&scratch.res_prev[1], &scratch.res_prev[2], rc0],
                    [Some(rc0), Some(rc0), None],
                    [rc1, rc2, &mut scratch.res_next0],
                );
            } else {
                // Lockstep 2-slot decode for R' (slot 1) and B' (slot 2) sharing cross = slot 0!
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, st1, st2, _] = &mut states;
                decode_row2_dispatch(
                    [&hdr.models[1][b_idx[1]], &hdr.models[2][b_idx[2]]],
                    [&words[1], &words[2]],
                    [st1, st2],
                    &widths,
                    lw,
                    dy,
                    [&scratch.res_prev[1], &scratch.res_prev[2]],
                    Some(rc0),
                    [rc1, rc2],
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let [rc0, rc1, rc2, _] = &mut scratch.res_cur;
                let [_, st1, st2, _] = &mut states;
                decode_row2_dispatch(
                    [&hdr.models[1][b_idx[1]], &hdr.models[2][b_idx[2]]],
                    [&words[1], &words[2]],
                    [st1, st2],
                    &widths,
                    lw,
                    dy,
                    [&scratch.res_prev[1], &scratch.res_prev[2]],
                    Some(rc0),
                    [rc1, rc2],
                );
            }
            let [pc0, pc1, pc2, _] = &mut scratch.pix_cur;
            unpredict_rgb_dispatch(
                [
                    scratch.preds[0][dy],
                    scratch.preds[1][dy],
                    scratch.preds[2][dy],
                ],
                lw,
                dy,
                &widths,
                [
                    &scratch.res_cur[0],
                    &scratch.res_cur[1],
                    &scratch.res_cur[2],
                ],
                [
                    &scratch.pix_prev[0],
                    &scratch.pix_prev[1],
                    &scratch.pix_prev[2],
                ],
                [pc0, pc1, pc2],
            );
            if nch == 4 {
                decode_row_dispatch(
                    &hdr.models[3][b_idx[3]],
                    &words[3],
                    &mut states[3],
                    &widths,
                    lw,
                    dy,
                    &scratch.res_prev[3],
                    None,
                    &mut scratch.res_cur[3],
                );
                unpredict_row_dispatch(
                    scratch.preds[3][dy],
                    lw,
                    dy,
                    &widths,
                    &scratch.res_cur[3],
                    &scratch.pix_prev[3],
                    &mut scratch.pix_cur[3],
                );
            }
        }

        // Write de-interleaved + inverse-color-lifted output row.
        let dst = &mut output[dy * stride..][..width * nch];
        #[cfg(target_arch = "x86_64")]
        let wrote_fast = if matches!(channels, Channels::Rgb | Channels::Rgba) {
            use archmage::SimdToken;
            if let Some(t) = archmage::X64V3Token::summon() {
                if channels == Channels::Rgb {
                    simd_x86::write_row_rgb_avx2::<3>(
                        t,
                        &scratch.pix_cur,
                        decor,
                        adapt.as_ref(),
                        &widths,
                        lw,
                        dst,
                    );
                } else {
                    simd_x86::write_row_rgb_avx2::<4>(
                        t,
                        &scratch.pix_cur,
                        decor,
                        adapt.as_ref(),
                        &widths,
                        lw,
                        dst,
                    );
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let wrote_fast = false;
        if !wrote_fast {
            match channels {
                Channels::Gray => {
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        for lx in 0..w_l {
                            dst[x0 + lx] = scratch.pix_cur[0][lx][l];
                        }
                    }
                }
                Channels::Rgb => {
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        if let Some(ref aw) = adapt {
                            let wgr = i32::from(aw.gr[l]);
                            let wgb = i32::from(aw.gb[l]);
                            let wrb = i32::from(aw.rb[l]);
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let rp = scratch.pix_cur[1][lx][l];
                                let bp = scratch.pix_cur[2][lx][l];
                                let gs = i32::from(g) - 128;
                                let r = (i32::from(rp) + ((wgr * gs) >> 5)) as u8;
                                let rs = i32::from(r) - 128;
                                let b = (i32::from(bp) + ((wgb * gs + wrb * rs) >> 5)) as u8;
                                let p = (x0 + lx) * 3;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                            }
                        } else if decor == 1 {
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let r = scratch.pix_cur[1][lx][l].wrapping_add(g);
                                let b = scratch.pix_cur[2][lx][l].wrapping_add(g);
                                let p = (x0 + lx) * 3;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                            }
                        } else {
                            for lx in 0..w_l {
                                let p = (x0 + lx) * 3;
                                dst[p] = scratch.pix_cur[1][lx][l];
                                dst[p + 1] = scratch.pix_cur[0][lx][l];
                                dst[p + 2] = scratch.pix_cur[2][lx][l];
                            }
                        }
                    }
                }
                Channels::Rgba => {
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        if let Some(ref aw) = adapt {
                            let wgr = i32::from(aw.gr[l]);
                            let wgb = i32::from(aw.gb[l]);
                            let wrb = i32::from(aw.rb[l]);
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let rp = scratch.pix_cur[1][lx][l];
                                let bp = scratch.pix_cur[2][lx][l];
                                let a = scratch.pix_cur[3][lx][l];
                                let gs = i32::from(g) - 128;
                                let r = (i32::from(rp) + ((wgr * gs) >> 5)) as u8;
                                let rs = i32::from(r) - 128;
                                let b = (i32::from(bp) + ((wgb * gs + wrb * rs) >> 5)) as u8;
                                let p = (x0 + lx) * 4;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                                dst[p + 3] = a;
                            }
                        } else if decor == 1 {
                            for lx in 0..w_l {
                                let g = scratch.pix_cur[0][lx][l];
                                let r = scratch.pix_cur[1][lx][l].wrapping_add(g);
                                let b = scratch.pix_cur[2][lx][l].wrapping_add(g);
                                let a = scratch.pix_cur[3][lx][l];
                                let p = (x0 + lx) * 4;
                                dst[p] = r;
                                dst[p + 1] = g;
                                dst[p + 2] = b;
                                dst[p + 3] = a;
                            }
                        } else {
                            for lx in 0..w_l {
                                let p = (x0 + lx) * 4;
                                dst[p] = scratch.pix_cur[1][lx][l];
                                dst[p + 1] = scratch.pix_cur[0][lx][l];
                                dst[p + 2] = scratch.pix_cur[2][lx][l];
                                dst[p + 3] = scratch.pix_cur[3][lx][l];
                            }
                        }
                    }
                }
                _ => return Err(BAD_RANS_CTX),
            }
        }

        for s in 0..nch {
            core::mem::swap(&mut scratch.res_prev[s], &mut scratch.res_cur[s]);
            core::mem::swap(&mut scratch.pix_prev[s], &mut scratch.pix_cur[s]);
        }
        if use_row3 && dy + 1 < rows {
            core::mem::swap(&mut scratch.res_cur[0], &mut scratch.res_next0);
        }
    }

    // Verify exact stream consumption & terminal states across all slots.
    for s in 0..nch {
        if states[s].wp != n_words[s] {
            return Err(BAD_RANS_CTX);
        }
        for l in 0..active {
            if states[s].run[l] != 0 {
                return Err(BAD_RANS_CTX);
            }
        }
    }
    Ok(())
}

// =============================================================================
// Encoder (Pass 1 analysis -> KL stripe buckets & context clustering -> Pass 2 rANS)
// =============================================================================

#[cfg(feature = "encode")]
mod enc {
    use super::*;

    struct EncSym {
        freq: u32,
        cum: u32,
        recip: u64,
    }

    struct EncTable {
        ctx_map: [u8; RAW_CLASSES],
        asz: usize,
        syms: Vec<EncSym>,
        log_m: u8,
    }

    impl EncTable {
        fn new(ctx_map: [u8; RAW_CLASSES], freqs: &[Vec<u32>], log_m: u8) -> Self {
            let asz = freqs[0].len();
            let mut syms = Vec::with_capacity(freqs.len() * asz);
            for f_row in freqs {
                let mut cum = 0u32;
                for &f in f_row {
                    let recip = if f > 0 {
                        ((1u128 << 64).div_ceil(u128::from(f))) as u64
                    } else {
                        0
                    };
                    syms.push(EncSym {
                        freq: f,
                        cum,
                        recip,
                    });
                    cum += f;
                }
            }
            Self {
                ctx_map,
                asz,
                syms,
                log_m,
            }
        }

        #[inline(always)]
        fn encode_sym(&self, x: &mut u32, raw_ctx: usize, tok: usize, out_words: &mut Vec<u16>) {
            let ctx = self.ctx_map[raw_ctx] as usize;
            let s = &self.syms[ctx * self.asz + tok];
            let max_x = (u64::from(RANS_L >> self.log_m) << 16) * u64::from(s.freq);
            if u64::from(*x) >= max_x {
                out_words.push(*x as u16);
                *x >>= 16;
            }
            let (q, r) = if s.freq == 1 {
                (*x, 0)
            } else {
                let mut q = ((u128::from(*x) * u128::from(s.recip)) >> 64) as u32;
                if u64::from(q) * u64::from(s.freq) > u64::from(*x) {
                    q -= 1;
                }
                (q, *x - q * s.freq)
            };
            *x = (q << self.log_m) + s.cum + r;
        }
    }

    #[inline(always)]
    fn encode_extra(x: &mut u32, val: u32, nb: u32, out_words: &mut Vec<u16>) {
        if nb == 0 {
            return;
        }
        let max_x = u64::from(RANS_L >> nb) << 16;
        if u64::from(*x) >= max_x {
            out_words.push(*x as u16);
            *x >>= 16;
        }
        *x = (*x << nb) | val;
    }

    struct AnalyzedStripe {
        decor: u8,
        adapt: Option<AdaptWeights>,
        preds: Vec<Vec<u8>>, // [slot][row]
        /// Per-slot `[raw_ctx][tok]` histogram.
        hists: Vec<Vec<Vec<u64>>>,
        /// Per-slot residual planes `[slot][row * width + x]` (u16 zigzag).
        res_zz: Vec<Vec<u16>>,
    }

    fn fit_adapt_weights(
        pixels: &[u8],
        stride: usize,
        width: usize,
        rows: usize,
        nch: usize,
    ) -> AdaptWeights {
        let (lw, widths, active) = lane_widths(width);
        let mut gr = [0i16; NL];
        let mut gb = [0i16; NL];
        let mut rb = [0i16; NL];
        for l in 0..active {
            let x0 = l * lw;
            let w_l = widths[l] as usize;
            let (mut s_gg, mut s_gr, mut s_gb, mut s_rr, mut s_rb) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for dy in 0..rows {
                let row = &pixels[dy * stride..];
                let mut pr = f64::from(row[x0 * nch]);
                let mut pg = f64::from(row[x0 * nch + 1]);
                let mut pb = f64::from(row[x0 * nch + 2]);
                for lx in 1..w_l {
                    let p = (x0 + lx) * nch;
                    let r = f64::from(row[p]);
                    let g = f64::from(row[p + 1]);
                    let b = f64::from(row[p + 2]);
                    let (dg, dr, db) = (g - pg, r - pr, b - pb);
                    s_gg += dg * dg;
                    s_gr += dg * dr;
                    s_gb += dg * db;
                    s_rr += dr * dr;
                    s_rb += dr * db;
                    pr = r;
                    pg = g;
                    pb = b;
                }
            }
            gr[l] = if s_gg > 1.0 {
                libm::round((s_gr / s_gg) * 32.0).clamp(-127.0, 127.0) as i16
            } else {
                32
            };
            let det = s_gg * s_rr - s_gr * s_gr;
            if det.abs() > 16.0 {
                gb[l] = libm::round(((s_rr * s_gb - s_gr * s_rb) / det) * 32.0).clamp(-127.0, 127.0)
                    as i16;
                rb[l] = libm::round(((s_gg * s_rb - s_gr * s_gb) / det) * 32.0).clamp(-127.0, 127.0)
                    as i16;
            } else if s_gg > 1.0 {
                gb[l] = libm::round((s_gb / s_gg) * 32.0).clamp(-127.0, 127.0) as i16;
                rb[l] = 0;
            } else {
                gb[l] = 32;
                rb[l] = 0;
            }
        }
        AdaptWeights { gr, gb, rb }
    }

    fn transform_planes(
        pixels: &[u8],
        stride: usize,
        width: usize,
        rows: usize,
        channels: Channels,
        decor: u8,
        adapt: Option<&AdaptWeights>,
    ) -> Vec<Vec<u8>> {
        let nch = channels.count();
        let (lw, widths, active) = lane_widths(width);
        let mut planes = vec![vec![0u8; rows * width]; nch];
        match channels {
            Channels::Gray => {
                for dy in 0..rows {
                    planes[0][dy * width..(dy + 1) * width]
                        .copy_from_slice(&pixels[dy * stride..][..width]);
                }
            }
            Channels::Rgb | Channels::Rgba => {
                for dy in 0..rows {
                    let row = &pixels[dy * stride..];
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        if let Some(aw) = adapt {
                            let (wgr, wgb, wrb) = (
                                i32::from(aw.gr[l]),
                                i32::from(aw.gb[l]),
                                i32::from(aw.rb[l]),
                            );
                            for lx in 0..w_l {
                                let p = (x0 + lx) * nch;
                                let (r, g, b) = (row[p], row[p + 1], row[p + 2]);
                                let (gs, rs) = (i32::from(g) - 128, i32::from(r) - 128);
                                let idx = dy * width + x0 + lx;
                                planes[0][idx] = g;
                                planes[1][idx] = (i32::from(r) - ((wgr * gs) >> 5)) as u8;
                                planes[2][idx] =
                                    (i32::from(b) - ((wgb * gs + wrb * rs) >> 5)) as u8;
                                if nch == 4 {
                                    planes[3][idx] = row[p + 3];
                                }
                            }
                        } else if decor == 1 {
                            for lx in 0..w_l {
                                let p = (x0 + lx) * nch;
                                let (r, g, b) = (row[p], row[p + 1], row[p + 2]);
                                let idx = dy * width + x0 + lx;
                                planes[0][idx] = g;
                                planes[1][idx] = r.wrapping_sub(g);
                                planes[2][idx] = b.wrapping_sub(g);
                                if nch == 4 {
                                    planes[3][idx] = row[p + 3];
                                }
                            }
                        } else {
                            for lx in 0..w_l {
                                let p = (x0 + lx) * nch;
                                let idx = dy * width + x0 + lx;
                                planes[0][idx] = row[p + 1];
                                planes[1][idx] = row[p];
                                planes[2][idx] = row[p + 2];
                                if nch == 4 {
                                    planes[3][idx] = row[p + 3];
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        planes
    }

    fn decor_sad(planes: &[Vec<u8>], width: usize, rows: usize) -> u64 {
        let mut total = 0u64;
        for p in planes {
            for dy in 1..rows {
                let row = &p[dy * width..(dy + 1) * width];
                let prev = &p[(dy - 1) * width..dy * width];
                for x in 1..width {
                    let pred = predict::med(
                        u32::from(row[x - 1]),
                        u32::from(prev[x]),
                        u32::from(prev[x - 1]),
                    ) as u8;
                    total += u64::from((row[x].wrapping_sub(pred) as i8).unsigned_abs());
                }
            }
        }
        total
    }

    fn analyze_stripe(
        pixels: &[u8],
        stride: usize,
        width: usize,
        rows: usize,
        channels: Channels,
        cfg: RansCtxConfig,
    ) -> AnalyzedStripe {
        let nch = channels.count();
        let (lw, widths, active) = lane_widths(width);
        let tc = token_cfg(cfg.k_low);
        let asz = active_alphabet(tc);

        // Select best decorrelation mode (0=none, 1=SG, 4=DECOR_ADAPT_PIX).
        let (decor, adapt, planes) = if nch >= 3 {
            let p0 = transform_planes(pixels, stride, width, rows, channels, 0, None);
            let p1 = transform_planes(pixels, stride, width, rows, channels, 1, None);
            let aw = fit_adapt_weights(pixels, stride, width, rows, nch);
            let p4 = transform_planes(
                pixels,
                stride,
                width,
                rows,
                channels,
                DECOR_ADAPT_PIX,
                Some(&aw),
            );
            let s0 = decor_sad(&p0, width, rows);
            let s1 = decor_sad(&p1, width, rows);
            let s4 = decor_sad(&p4, width, rows) + (aw.byte_len(active) as u64) * 8;
            if s4 <= s1 && s4 <= s0 {
                (DECOR_ADAPT_PIX, Some(aw), p4)
            } else if s1 <= s0 {
                (1, None, p1)
            } else {
                (0, None, p0)
            }
        } else {
            (
                0,
                None,
                transform_planes(pixels, stride, width, rows, channels, 0, None),
            )
        };

        let mut preds = vec![vec![0u8; rows]; nch];
        let mut res_zz = vec![vec![0u16; rows * width]; nch];
        let mut hists = vec![vec![vec![0u64; asz]; RAW_CLASSES]; nch];

        for s in 0..nch {
            let p = &planes[s];
            preds[s][0] = P_W;
            // Row 0: P_W per lane
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                let mut w_val = 0u8;
                for lx in 0..w_l {
                    let cur = p[x0 + lx];
                    res_zz[s][x0 + lx] = zigzag8(cur.wrapping_sub(w_val)) as u16;
                    w_val = cur;
                }
            }
            // Rows 1..rows: pick best of 10 modular-safe predictors per row
            for dy in 1..rows {
                let mut best_p = P_MED;
                let mut best_cost = u64::MAX;
                for pr_id in 0..NUM_PREDS {
                    let mut cost = 0u64;
                    for l in 0..active {
                        let x0 = l * lw;
                        let w_l = widths[l] as usize;
                        for lx in 0..w_l {
                            let x = x0 + lx;
                            let i = dy * width + x;
                            let n = p[i - width];
                            let w = if lx > 0 { p[i - 1] } else { n };
                            let nw = if lx > 0 { p[i - width - 1] } else { n };
                            let ne = if lx + 1 < w_l { p[i - width + 1] } else { n };
                            let pr = predict8(pr_id, w, n, nw, ne);
                            let e = p[i].wrapping_sub(pr) as i8;
                            cost += u64::from(e.unsigned_abs());
                        }
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_p = pr_id;
                    }
                }
                preds[s][dy] = best_p;
                for l in 0..active {
                    let x0 = l * lw;
                    let w_l = widths[l] as usize;
                    for lx in 0..w_l {
                        let x = x0 + lx;
                        let i = dy * width + x;
                        let n = p[i - width];
                        let w = if lx > 0 { p[i - 1] } else { n };
                        let nw = if lx > 0 { p[i - width - 1] } else { n };
                        let ne = if lx + 1 < w_l { p[i - width + 1] } else { n };
                        let pr = predict8(best_p, w, n, nw, ne);
                        res_zz[s][i] = zigzag8(p[i].wrapping_sub(pr)) as u16;
                    }
                }
            }

            // Walk lane streams in exact decode order to build Grid3Res histograms!
            let has_cross = s == 1 || s == 2;
            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                let mut run_len = 0u32;
                let mut run_ctx = 0usize;
                for dy in 0..rows {
                    for lx in 0..w_l {
                        let x = x0 + lx;
                        let i = dy * width + x;
                        let zz = u32::from(res_zz[s][i]);
                        let uw = if lx > 0 {
                            u32::from(res_zz[s][i - 1])
                        } else {
                            0
                        };
                        let un = if dy > 0 {
                            u32::from(res_zz[s][i - width])
                        } else {
                            0
                        };
                        let unw = if dy > 0 {
                            if lx > 0 {
                                u32::from(res_zz[s][i - width - 1])
                            } else {
                                un
                            }
                        } else {
                            0
                        };
                        let une = if dy > 0 {
                            if lx + 1 < w_l {
                                u32::from(res_zz[s][i - width + 1])
                            } else {
                                un
                            }
                        } else {
                            0
                        };
                        let u_cr = if has_cross {
                            u32::from(res_zz[0][i])
                        } else {
                            0
                        };
                        let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, lx, dy);
                        if zz == 0 {
                            if run_len == 0 {
                                run_ctx = raw;
                            }
                            run_len += 1;
                            if run_len == RUN_CAP {
                                let (tok, _, _) = tc.run(run_len);
                                hists[s][run_ctx][tok as usize] += 1;
                                run_len = 0;
                            }
                        } else {
                            if run_len > 0 {
                                if run_len >= RUN_MIN {
                                    let (tok, _, _) = tc.run(run_len);
                                    hists[s][run_ctx][tok as usize] += 1;
                                } else {
                                    // Emit individual zeros at their exact step contexts!
                                    emit_short_zero_hist(
                                        &res_zz[s],
                                        if has_cross { Some(&res_zz[0]) } else { None },
                                        width,
                                        x0,
                                        w_l,
                                        dy,
                                        lx,
                                        run_len,
                                        &mut hists[s],
                                    );
                                }
                                run_len = 0;
                            }
                            let (tok, _, _) = tc.value(zz);
                            hists[s][raw][tok as usize] += 1;
                        }
                    }
                }
                if run_len > 0 {
                    if run_len >= RUN_MIN {
                        let (tok, _, _) = tc.run(run_len);
                        hists[s][run_ctx][tok as usize] += 1;
                    } else {
                        emit_short_zero_hist(
                            &res_zz[s],
                            if has_cross { Some(&res_zz[0]) } else { None },
                            width,
                            x0,
                            w_l,
                            rows,
                            0,
                            run_len,
                            &mut hists[s],
                        );
                    }
                }
            }
        }

        AnalyzedStripe {
            decor,
            adapt,
            preds,
            hists,
            res_zz,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_short_zero_hist(
        res_s: &[u16],
        res_g: Option<&[u16]>,
        width: usize,
        x0: usize,
        w_l: usize,
        end_dy: usize,
        end_lx: usize,
        run_len: u32,
        hist: &mut [Vec<u64>],
    ) {
        let end_step = end_dy * w_l + end_lx;
        let start_step = end_step - run_len as usize;
        let has_cross = res_g.is_some();
        for step in start_step..end_step {
            let dy = step / w_l;
            let lx = step % w_l;
            let x = x0 + lx;
            let i = dy * width + x;
            let uw = if lx > 0 { u32::from(res_s[i - 1]) } else { 0 };
            let un = if dy > 0 {
                u32::from(res_s[i - width])
            } else {
                0
            };
            let unw = if dy > 0 {
                if lx > 0 {
                    u32::from(res_s[i - width - 1])
                } else {
                    un
                }
            } else {
                0
            };
            let une = if dy > 0 {
                if lx + 1 < w_l {
                    u32::from(res_s[i - width + 1])
                } else {
                    un
                }
            } else {
                0
            };
            let u_cr = res_g.map_or(0, |g| u32::from(g[i]));
            let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, lx, dy);
            hist[raw][0] += 1;
        }
    }

    fn quantize_freq(counts: &[u64], m_total: u32) -> (Vec<u32>, u64) {
        let asz = counts.len();
        let total: u64 = counts.iter().sum();
        let mut freq = vec![0u32; asz];
        if total == 0 {
            freq[0] = m_total;
            return (freq, 16);
        }
        let nz: Vec<usize> = (0..asz).filter(|&i| counts[i] > 0).collect();
        if nz.len() == 1 {
            freq[nz[0]] = m_total;
            return (freq, 16);
        }
        let mut sum = 0u32;
        for &i in &nz {
            let f = ((u128::from(counts[i]) * u128::from(m_total) + u128::from(total / 2))
                / u128::from(total)) as u32;
            freq[i] = f.max(1);
            sum += freq[i];
        }
        while sum > m_total {
            let mut best_i = nz[0];
            let mut best_cost = f64::MAX;
            for &i in &nz {
                if freq[i] > 1 {
                    let c =
                        counts[i] as f64 * libm::log2(f64::from(freq[i]) / f64::from(freq[i] - 1));
                    if c < best_cost {
                        best_cost = c;
                        best_i = i;
                    }
                }
            }
            freq[best_i] -= 1;
            sum -= 1;
        }
        while sum < m_total {
            let mut best_i = nz[0];
            let mut best_gain = -1.0f64;
            for &i in &nz {
                let g = counts[i] as f64 * libm::log2(f64::from(freq[i] + 1) / f64::from(freq[i]));
                if g > best_gain {
                    best_gain = g;
                    best_i = i;
                }
            }
            freq[best_i] += 1;
            sum += 1;
        }
        (freq, 8 + (nz.len() as u64) * 16)
    }

    fn rans_bits(counts: &[u64], freq: &[u32], log_m: u8) -> f64 {
        let m = f64::from(1u32 << log_m);
        let mut bits = 0.0;
        for (&c, &f) in counts.iter().zip(freq) {
            if c > 0 {
                bits += (c as f64) * libm::log2(m / f64::from(f));
            }
        }
        bits
    }

    fn cluster_contexts(
        raw_hists: &[Vec<u64>],
        nctx: usize,
        log_m: u8,
    ) -> ([u8; RAW_CLASSES], Vec<Vec<u32>>) {
        let asz = raw_hists[0].len();
        let m_total = 1u32 << log_m;
        let mut groups: Vec<(Vec<usize>, Vec<u64>, f64)> = Vec::new();
        for (idx, h) in raw_hists.iter().enumerate() {
            if h.iter().all(|&v| v == 0) {
                continue;
            }
            let (f, hdr) = quantize_freq(h, m_total);
            let cost = rans_bits(h, &f, log_m) + hdr as f64;
            groups.push((vec![idx], h.clone(), cost));
        }
        if groups.is_empty() {
            let mut freqs = vec![vec![0u32; asz]; nctx];
            for f in &mut freqs {
                f[0] = m_total;
            }
            return ([0u8; RAW_CLASSES], freqs);
        }
        while groups.len() > 1 {
            let mut best: Option<(f64, usize, usize, Vec<u64>, f64)> = None;
            for i in 0..groups.len() {
                for j in (i + 1)..groups.len() {
                    let merged: Vec<u64> = groups[i]
                        .1
                        .iter()
                        .zip(&groups[j].1)
                        .map(|(a, b)| a + b)
                        .collect();
                    let (f, hdr) = quantize_freq(&merged, m_total);
                    let mc = rans_bits(&merged, &f, log_m) + hdr as f64;
                    let delta = mc - groups[i].2 - groups[j].2;
                    if best.as_ref().is_none_or(|b| delta < b.0) {
                        best = Some((delta, i, j, merged, mc));
                    }
                }
            }
            let (delta, i, j, merged, mc) = best.unwrap();
            if delta > 0.0 && groups.len() <= nctx {
                break;
            }
            let mut idxs = groups[i].0.clone();
            idxs.extend_from_slice(&groups[j].0);
            groups[i] = (idxs, merged, mc);
            groups.remove(j);
        }
        let mut ctx_map = [0u8; RAW_CLASSES];
        let mut freqs = Vec::with_capacity(nctx);
        for (gi, (idxs, h, _)) in groups.into_iter().enumerate() {
            for r in idxs {
                ctx_map[r] = gi as u8;
            }
            freqs.push(quantize_freq(&h, m_total).0);
        }
        while freqs.len() < nctx {
            let mut dummy = vec![0u32; asz];
            dummy[0] = m_total;
            freqs.push(dummy);
        }
        (ctx_map, freqs)
    }

    fn encode_stripe_payload(
        st: &AnalyzedStripe,
        width: usize,
        rows: usize,
        nch: usize,
        cfg: RansCtxConfig,
        bucket_idx: &[usize],
        enc_tables: &[Vec<EncTable>],
    ) -> Vec<u8> {
        let (lw, widths, active) = lane_widths(width);
        let tc = token_cfg(cfg.k_low);

        let mut out = Vec::with_capacity(rows * width);
        out.push(0u8); // tag = 0 (rANS V2)
        let mut bsel = 0u8;
        for (s, &b) in bucket_idx.iter().enumerate().take(nch) {
            bsel |= ((b as u8) & 3) << (2 * s);
        }
        out.push(bsel);
        out.push(st.decor);
        if let Some(ref aw) = st.adapt {
            aw.write_to(&mut out, active);
        }

        // Write packed 4-bit per-row predictors for dy = 1..rows
        let pred_bytes = rows.saturating_sub(1).div_ceil(2);
        for s in 0..nch {
            let start = out.len();
            out.resize(start + pred_bytes, 0);
            for dy in 1..rows {
                let idx = dy - 1;
                let nib = st.preds[s][dy] & 0x0f;
                if idx & 1 == 0 {
                    out[start + (idx >> 1)] |= nib;
                } else {
                    out[start + (idx >> 1)] |= nib << 4;
                }
            }
        }

        // Encode each slot's 16-lane interleaved rANS stream!
        // Collect per-step events in forward order, then reverse-encode!
        #[derive(Clone, Copy)]
        struct LaneStep {
            raw_ctx: u8,
            tok: u8,
            extra: u16,
            nb: u8,
        }

        for s in 0..nch {
            let et = &enc_tables[s][bucket_idx[s]];
            let has_cross = s == 1 || s == 2;
            let total_steps = rows * lw;
            let mut events: Vec<[Option<LaneStep>; NL]> = vec![[None; NL]; total_steps];

            for l in 0..active {
                let x0 = l * lw;
                let w_l = widths[l] as usize;
                let mut run_len = 0u32;
                let mut run_start = 0usize;
                let mut run_ctx = 0usize;

                for dy in 0..rows {
                    for lx in 0..w_l {
                        let x = x0 + lx;
                        let i = dy * width + x;
                        let step_idx = dy * lw + lx;
                        let zz = u32::from(st.res_zz[s][i]);
                        let uw = if lx > 0 {
                            u32::from(st.res_zz[s][i - 1])
                        } else {
                            0
                        };
                        let un = if dy > 0 {
                            u32::from(st.res_zz[s][i - width])
                        } else {
                            0
                        };
                        let unw = if dy > 0 {
                            if lx > 0 {
                                u32::from(st.res_zz[s][i - width - 1])
                            } else {
                                un
                            }
                        } else {
                            0
                        };
                        let une = if dy > 0 {
                            if lx + 1 < w_l {
                                u32::from(st.res_zz[s][i - width + 1])
                            } else {
                                un
                            }
                        } else {
                            0
                        };
                        let u_cr = if has_cross {
                            u32::from(st.res_zz[0][i])
                        } else {
                            0
                        };
                        let raw = grid3res_raw_ctx(uw, un, unw, une, u_cr, has_cross, lx, dy);

                        if zz == 0 {
                            if run_len == 0 {
                                run_start = step_idx;
                                run_ctx = raw;
                            }
                            run_len += 1;
                            if run_len == RUN_CAP {
                                let (tok, ex, nb) = tc.run(run_len);
                                events[run_start][l] = Some(LaneStep {
                                    raw_ctx: run_ctx as u8,
                                    tok: tok as u8,
                                    extra: ex as u16,
                                    nb: nb as u8,
                                });
                                run_len = 0;
                            }
                        } else {
                            if run_len > 0 {
                                if run_len >= RUN_MIN {
                                    let (tok, ex, nb) = tc.run(run_len);
                                    events[run_start][l] = Some(LaneStep {
                                        raw_ctx: run_ctx as u8,
                                        tok: tok as u8,
                                        extra: ex as u16,
                                        nb: nb as u8,
                                    });
                                } else {
                                    // Emit individual zeros at each step in the short run
                                    let end_ls = dy * w_l + lx;
                                    for ls in (end_ls - run_len as usize)..end_ls {
                                        let rdy = ls / w_l;
                                        let rlx = ls % w_l;
                                        let ri = rdy * width + x0 + rlx;
                                        let ruw = if rlx > 0 {
                                            u32::from(st.res_zz[s][ri - 1])
                                        } else {
                                            0
                                        };
                                        let run_n = if rdy > 0 {
                                            u32::from(st.res_zz[s][ri - width])
                                        } else {
                                            0
                                        };
                                        let runw = if rdy > 0 {
                                            if rlx > 0 {
                                                u32::from(st.res_zz[s][ri - width - 1])
                                            } else {
                                                run_n
                                            }
                                        } else {
                                            0
                                        };
                                        let rune = if rdy > 0 {
                                            if rlx + 1 < w_l {
                                                u32::from(st.res_zz[s][ri - width + 1])
                                            } else {
                                                run_n
                                            }
                                        } else {
                                            0
                                        };
                                        let rcr = if has_cross {
                                            u32::from(st.res_zz[0][ri])
                                        } else {
                                            0
                                        };
                                        let rraw = grid3res_raw_ctx(
                                            ruw, run_n, runw, rune, rcr, has_cross, rlx, rdy,
                                        );
                                        events[rdy * lw + rlx][l] = Some(LaneStep {
                                            raw_ctx: rraw as u8,
                                            tok: 0,
                                            extra: 0,
                                            nb: 0,
                                        });
                                    }
                                }
                                run_len = 0;
                            }
                            let (tok, ex, nb) = tc.value(zz);
                            events[step_idx][l] = Some(LaneStep {
                                raw_ctx: raw as u8,
                                tok: tok as u8,
                                extra: ex as u16,
                                nb: nb as u8,
                            });
                        }
                    }
                }
                if run_len > 0 {
                    if run_len >= RUN_MIN {
                        let (tok, ex, nb) = tc.run(run_len);
                        events[run_start][l] = Some(LaneStep {
                            raw_ctx: run_ctx as u8,
                            tok: tok as u8,
                            extra: ex as u16,
                            nb: nb as u8,
                        });
                    } else {
                        let end_ls = rows * w_l;
                        for ls in (end_ls - run_len as usize)..end_ls {
                            let rdy = ls / w_l;
                            let rlx = ls % w_l;
                            let ri = rdy * width + x0 + rlx;
                            let ruw = if rlx > 0 {
                                u32::from(st.res_zz[s][ri - 1])
                            } else {
                                0
                            };
                            let run_n = if rdy > 0 {
                                u32::from(st.res_zz[s][ri - width])
                            } else {
                                0
                            };
                            let runw = if rdy > 0 {
                                if rlx > 0 {
                                    u32::from(st.res_zz[s][ri - width - 1])
                                } else {
                                    run_n
                                }
                            } else {
                                0
                            };
                            let rune = if rdy > 0 {
                                if rlx + 1 < w_l {
                                    u32::from(st.res_zz[s][ri - width + 1])
                                } else {
                                    run_n
                                }
                            } else {
                                0
                            };
                            let rcr = if has_cross {
                                u32::from(st.res_zz[0][ri])
                            } else {
                                0
                            };
                            let rraw =
                                grid3res_raw_ctx(ruw, run_n, runw, rune, rcr, has_cross, rlx, rdy);
                            events[rdy * lw + rlx][l] = Some(LaneStep {
                                raw_ctx: rraw as u8,
                                tok: 0,
                                extra: 0,
                                nb: 0,
                            });
                        }
                    }
                }
            }

            // Reverse-encode in exact opposite order of decode:
            // Decode step order: token (l=0..active), then extra (l=0..active).
            // So encode reverse order: extra (l=active-1..0), then token (l=active-1..0)!
            let mut x_st = [RANS_L; NL];
            let mut rev_words: Vec<u16> = Vec::with_capacity(rows * width / 4 + 64);
            for step in events.iter().rev() {
                for l in (0..active).rev() {
                    if let Some(ev) = step[l] {
                        encode_extra(
                            &mut x_st[l],
                            u32::from(ev.extra),
                            u32::from(ev.nb),
                            &mut rev_words,
                        );
                    }
                }
                for l in (0..active).rev() {
                    if let Some(ev) = step[l] {
                        et.encode_sym(
                            &mut x_st[l],
                            ev.raw_ctx as usize,
                            ev.tok as usize,
                            &mut rev_words,
                        );
                    }
                }
            }

            for l in 0..active {
                out.extend_from_slice(&x_st[l].to_le_bytes());
            }
            put_varint(&mut out, rev_words.len() as u64);
            for &w in rev_words.iter().rev() {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    pub(super) fn encode_parts_rects(
        image: ImageRef<'_>,
        cfg: RansCtxConfig,
        rects: &[(usize, usize, usize, usize)],
        threads: usize,
    ) -> Result<(Vec<u8>, Vec<Vec<u8>>), Error> {
        cfg.validate()?;
        let info = image.info;
        if !matches!(
            info.channels,
            Channels::Gray | Channels::Rgb | Channels::Rgba
        ) || info.sample != SampleType::U8
        {
            return Err(Error::InvalidInput("RansCtxLab expects Gray8/Rgb8/Rgba8"));
        }
        info.validate_precision()?;
        let extent = info
            .checked_stride_len(image.stride)
            .ok_or(Error::InvalidInput("RansCtxLab image layout"))?;
        if image.pixels.len() < extent {
            return Err(Error::InvalidInput("RansCtxLab source extent"));
        }
        let nch = info.channels.count();
        let n_stripes = rects.len();
        let analyzed = crate::par::par_map(rects.to_vec(), threads, |_, (x0, y0, gw, gh)| {
            analyze_stripe(
                &image.pixels[y0 * image.stride + x0 * nch..],
                image.stride,
                gw,
                gh,
                info.channels,
                cfg,
            )
        });

        let tc = token_cfg(cfg.k_low);
        let asz = active_alphabet(tc);
        let eff_buckets = (cfg.buckets as usize).min(n_stripes.max(1));
        let mut eff_cfg = cfg;
        eff_cfg.buckets = eff_buckets as u8;

        // Per-slot KL stripe clustering + context clustering
        let mut raw_models: Vec<Vec<([u8; RAW_CLASSES], Vec<Vec<u32>>)>> = Vec::with_capacity(nch);
        let mut enc_tables: Vec<Vec<EncTable>> = Vec::with_capacity(nch);
        let mut stripe_buckets = vec![vec![0usize; nch]; n_stripes];

        for s in 0..nch {
            let mut assign = vec![0usize; n_stripes];
            if eff_buckets > 1 && n_stripes >= eff_buckets * 2 {
                let mut stripe_ent: Vec<(f64, usize)> = (0..n_stripes)
                    .map(|si| {
                        let mut tot = 0u64;
                        let mut weighted = 0u64;
                        for r in 0..RAW_CLASSES {
                            for t in 0..asz {
                                let c = analyzed[si].hists[s][r][t];
                                tot += c;
                                weighted += c * (t as u64);
                            }
                        }
                        let e = if tot > 0 {
                            weighted as f64 / tot as f64
                        } else {
                            0.0
                        };
                        (e, si)
                    })
                    .collect();
                stripe_ent.sort_by(|a, b| a.0.total_cmp(&b.0));
                let chunk = n_stripes.div_ceil(eff_buckets);
                for (rank, &(_, si)) in stripe_ent.iter().enumerate() {
                    assign[si] = (rank / chunk).min(eff_buckets - 1);
                }
                for _ in 0..2 {
                    let mut b_prob = vec![vec![0.0f64; asz]; eff_buckets];
                    for b in 0..eff_buckets {
                        let mut flat = vec![0u64; asz];
                        for si in 0..n_stripes {
                            if assign[si] == b {
                                for r in 0..RAW_CLASSES {
                                    for t in 0..asz {
                                        flat[t] += analyzed[si].hists[s][r][t];
                                    }
                                }
                            }
                        }
                        let tot = flat.iter().sum::<u64>() as f64 + asz as f64;
                        for t in 0..asz {
                            b_prob[b][t] = libm::log2(tot / (flat[t] as f64 + 1.0));
                        }
                    }
                    for si in 0..n_stripes {
                        let mut best_b = 0;
                        let mut best_c = f64::MAX;
                        for b in 0..eff_buckets {
                            let mut c = 0.0;
                            for r in 0..RAW_CLASSES {
                                for t in 0..asz {
                                    let cnt = analyzed[si].hists[s][r][t];
                                    if cnt > 0 {
                                        c += cnt as f64 * b_prob[b][t];
                                    }
                                }
                            }
                            if c < best_c {
                                best_c = c;
                                best_b = b;
                            }
                        }
                        assign[si] = best_b;
                    }
                }
            }
            for si in 0..n_stripes {
                stripe_buckets[si][s] = assign[si];
            }

            let mut slot_raw = Vec::with_capacity(eff_buckets);
            let mut slot_enc = Vec::with_capacity(eff_buckets);
            for b in 0..eff_buckets {
                let mut sub = vec![vec![0u64; asz]; RAW_CLASSES];
                for si in 0..n_stripes {
                    if assign[si] == b {
                        for r in 0..RAW_CLASSES {
                            for t in 0..asz {
                                sub[r][t] += analyzed[si].hists[s][r][t];
                            }
                        }
                    }
                }
                let (cmap, freqs) = cluster_contexts(&sub, eff_cfg.nctx as usize, eff_cfg.log_m);
                slot_enc.push(EncTable::new(cmap, &freqs, eff_cfg.log_m));
                slot_raw.push((cmap, freqs));
            }
            raw_models.push(slot_raw);
            enc_tables.push(slot_enc);
        }

        let header_blob = RansCtxHeader::encode_from_raw(eff_cfg, &raw_models)?;
        let enc_ref = &enc_tables;
        let analyzed_ref = &analyzed;
        let sb_ref = &stripe_buckets;
        let stripe_ids: Vec<usize> = (0..n_stripes).collect();
        let units = crate::par::par_map(stripe_ids, threads, |_, si| {
            let (_, _, gw, gh) = rects[si];
            encode_stripe_payload(
                &analyzed_ref[si],
                gw,
                gh,
                nch,
                eff_cfg,
                &sb_ref[si],
                enc_ref,
            )
        });

        Ok((header_blob, units))
    }

    pub(super) fn encode_parts(
        image: ImageRef<'_>,
        cfg: RansCtxConfig,
        threads: usize,
    ) -> Result<(Vec<u8>, Vec<Vec<u8>>, usize), Error> {
        let width = image.info.width as usize;
        let height = image.info.height as usize;
        let stripe_rows = if cfg.stripe_rows == 0 {
            64
        } else {
            cfg.stripe_rows as usize
        }
        .min(height)
        .max(1);
        let rects: Vec<(usize, usize, usize, usize)> = (0..height)
            .step_by(stripe_rows)
            .map(|y0| (0, y0, width, stripe_rows.min(height - y0)))
            .collect();
        let (header_blob, units) = encode_parts_rects(image, cfg, &rects, threads)?;
        Ok((header_blob, units, stripe_rows))
    }
}

/// Write a complete V4 laboratory image using L1-tight 16-lane rANS V2 context
/// modeling (`H_RANS_CTX_LAB`).
#[cfg(feature = "encode")]
pub fn encode_lossless_rans_ctx(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: RansCtxConfig,
    threads: usize,
) -> Result<Vec<u8>, Error> {
    let (header_blob, units, stripe_rows) = enc::encode_parts(image, cfg, threads)?;
    let mut head = Vec::with_capacity(16 + header_blob.len());
    let present = crate::v1::H_QUICK | crate::v1::H_RANS_CTX_LAB;
    put_varint(&mut head, present);
    head.push(1);
    put_varint(&mut head, stripe_rows as u64);
    put_varint(&mut head, 0);
    head.extend_from_slice(&header_blob);
    crate::v4::emit::encode_numeric_v4_file(
        image.info,
        meta,
        &head,
        &units,
        crate::quick::features(crate::QuickBitSmarts::Off),
        &[],
        None,
        &NoPulse,
    )
}

/// Write a complete 3-way hybrid V4 laboratory image combining:
/// 1. Standard IMI V4 lossless stripes (palette, template, bilevel, 2D-pred)
/// 2. L1-tight 16-lane rANS V2 context modeling (`H_RANS_CTX_LAB`)
/// 3. V3 direct-Zstd groups (`H_HYBRID_ZSTD_LAB` + optional `H_ZSTD_DICT_LAB`)
///    plus whole-image single/coarse direct-Zstd fallback.
///
/// Automatically prunes unused model headers and picks the strictly smallest
/// valid V4 container across 3-way, 2-way (rANS V2 + Zstd), 2-way (IMI + Zstd),
/// and single/coarse direct-Zstd candidates.
#[cfg(all(feature = "encode", feature = "lab-zstd"))]
#[allow(clippy::too_many_arguments)]
pub fn encode_lossless_hybrid_rans_ctx_zstd(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: RansCtxConfig,
    threads: usize,
    filter: crate::quick::lz::ZstdFilter,
    level: i32,
) -> Result<Vec<u8>, Error> {
    cfg.validate()?;
    let info = image.info;
    if !matches!(
        info.channels,
        Channels::Gray | Channels::Rgb | Channels::Rgba
    ) || info.sample != SampleType::U8
    {
        return Err(Error::InvalidInput("RansCtxLab expects Gray8/Rgb8/Rgba8"));
    }
    info.validate_precision()?;
    let extent = info
        .checked_stride_len(image.stride)
        .ok_or(Error::InvalidInput("RansCtxLab image layout"))?;
    if image.pixels.len() < extent {
        return Err(Error::InvalidInput("RansCtxLab source extent"));
    }
    let width = info.width as usize;
    let height = info.height as usize;
    let nch = info.channels.count();

    // 1. Standard baseline IMI V4 lossless parts (gives palette/template/bilevel stripes + grid).
    let imi_enc_cfg = crate::ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .with_threads(threads);
    let lowered = match imi_enc_cfg.lower() {
        crate::config::Lowered::Lossless(c) => c,
        _ => unreachable!(),
    };
    let (raw_head, imi_units) =
        crate::v1::encode_v4_parts_for_hybrid(image.pixels, image.stride, info, &lowered)?;
    let mut hr = ByteReader::new(&raw_head);
    let base_present = hr.varint()?;
    let head_tail = &raw_head[hr.pos..];
    let mut tr = ByteReader::new(head_tail);
    let _lanes = tr.u8()?;
    let hs = tr.var_usize()?;
    let gcols = tr.var_usize()?;
    let ngroups = if gcols == 0 { 1 } else { width.div_ceil(gcols) };
    let total_groups = imi_units.len();

    let rects: Vec<(usize, usize, usize, usize)> = (0..total_groups)
        .map(|id| {
            let gx = id % ngroups;
            let gy = id / ngroups;
            let x0 = if gcols == 0 { 0 } else { gx * gcols };
            let gw = if gcols == 0 {
                width
            } else {
                gcols.min(width - x0)
            };
            let y0 = gy * hs;
            let gh = hs.min(height - y0);
            (x0, y0, gw, gh)
        })
        .collect();

    // 2. L1-tight rANS V2 on the exact same group grid.
    let (rans_hdr_blob, rans_units) = enc::encode_parts_rects(image, cfg, &rects, threads)?;

    // 3. V3 direct-Zstd candidates on the exact same group grid.
    let global_pal = if filter.uses_v3_shared()
        && total_groups > 1
        && info.channels == Channels::Rgb
        && info.sample == SampleType::U8
    {
        crate::quick::lz::find_global_palette(image.pixels, image.stride, width, height)
    } else {
        None
    };
    let global_pal_ref = global_pal.as_ref();
    let zstd_opts = crate::par::par_map(rects.clone(), threads, |_, (x0, y0, gw, gh)| {
        if gw * gh <= crate::quick::lz::FILTER_LIMIT {
            Ok::<_, Error>(Some(crate::quick::lz::select_group_candidate_for_hybrid(
                &image.pixels[y0 * image.stride + x0 * nch..],
                image.stride,
                gw,
                gh,
                info.channels,
                info.sample,
                filter,
                level,
                global_pal_ref,
            )?))
        } else {
            Ok(None)
        }
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    // Helper: optionally train shared Zstd dict + encode shared context blob for winning Zstd units.
    let build_shared_zstd = |units: &mut [Vec<u8>],
                             z_indices: &[usize],
                             z_bytes: usize|
     -> Result<Option<Vec<u8>>, Error> {
        let used_pal = global_pal
            .as_ref()
            .filter(|_| {
                units
                    .iter()
                    .any(|u| crate::quick::lz::unit_uses_global_palette(u))
            })
            .map(|p| p.colors.as_slice());
        let mut dict_bytes: Option<Vec<u8>> = None;
        if filter.uses_v3_shared() && z_indices.len() >= 4 {
            let cand_refs: Vec<_> = z_indices
                .iter()
                .filter_map(|&idx| zstd_opts[idx].as_ref().map(|(c, _)| c))
                .collect();
            if cand_refs.len() == z_indices.len()
                && let Some((dict, dict_units)) =
                    crate::quick::lz::try_train_shared_dict_for_hybrid(
                        &cand_refs, z_bytes, used_pal, level, threads,
                    )?
            {
                for (&slot, new_u) in z_indices.iter().zip(dict_units) {
                    units[slot] = new_u;
                }
                dict_bytes = Some(dict);
            }
        }
        if used_pal.is_some() || dict_bytes.is_some() {
            Ok(Some(
                crate::quick::lz::encode_shared_context_blob_for_hybrid(
                    used_pal,
                    dict_bytes.as_deref(),
                    level,
                )?,
            ))
        } else {
            Ok(None)
        }
    };

    // Helper: emit compact 2-way (rANS V2 + Zstd, H_QUICK | H_RANS_CTX_LAB) file.
    let emit_rans_zstd_quick = || -> Result<(Vec<u8>, usize), Error> {
        let mut units = Vec::with_capacity(total_groups);
        let mut z_indices = Vec::new();
        let mut z_bytes = 0usize;
        for id in 0..total_groups {
            let ru = &rans_units[id];
            if let Some((_, zu)) = &zstd_opts[id]
                && zu.len() < ru.len()
            {
                z_indices.push(id);
                z_bytes += zu.len();
                units.push(zu.clone());
                continue;
            }
            units.push(ru.clone());
        }
        let z_wins = z_indices.len();
        let shared_blob = build_shared_zstd(&mut units, &z_indices, z_bytes)?;
        let mut present = crate::v1::H_QUICK | crate::v1::H_RANS_CTX_LAB;
        if z_wins > 0 {
            present |= crate::v1::H_HYBRID_ZSTD_LAB;
        }
        if shared_blob.is_some() {
            present |= crate::v1::H_ZSTD_DICT_LAB;
        }
        let mut head =
            Vec::with_capacity(16 + rans_hdr_blob.len() + shared_blob.as_ref().map_or(0, Vec::len));
        put_varint(&mut head, present);
        head.push(1);
        put_varint(&mut head, hs as u64);
        put_varint(&mut head, gcols as u64);
        head.extend_from_slice(&rans_hdr_blob);
        if let Some(ref sb) = shared_blob {
            head.extend_from_slice(sb);
        }
        let file = crate::v4::emit::encode_numeric_v4_file(
            info,
            meta,
            &head,
            &units,
            crate::quick::features(crate::QuickBitSmarts::Off),
            &[],
            None,
            &NoPulse,
        )?;
        Ok((file, z_wins))
    };

    // Helper: emit 2-way V3 (Baseline IMI + Zstd, no rANS V2 header).
    let emit_imi_zstd = || -> Result<Vec<u8>, Error> {
        let mut z_indices = Vec::new();
        let mut z_bytes = 0usize;
        let mut picks_zstd = vec![false; total_groups];
        for id in 0..total_groups {
            let imi_len = 1 + imi_units[id].len();
            if let Some((_, zu)) = &zstd_opts[id]
                && zu.len() < imi_len
            {
                picks_zstd[id] = true;
                z_indices.push(id);
                z_bytes += zu.len();
            }
        }
        if z_indices.is_empty() {
            let features = crate::v1::head_features(info, &raw_head)
                .union(crate::v1::stripes_features(&imi_units));
            return crate::v4::emit::encode_numeric_v4_file(
                info,
                meta,
                &raw_head,
                &imi_units,
                features,
                &[],
                None,
                &NoPulse,
            );
        }
        let mut units = Vec::with_capacity(total_groups);
        let mut imi_only = Vec::new();
        for id in 0..total_groups {
            if picks_zstd[id] {
                units.push(zstd_opts[id].as_ref().unwrap().1.clone());
            } else {
                imi_only.push(imi_units[id].clone());
                let mut tagged = Vec::with_capacity(1 + imi_units[id].len());
                tagged.push(0u8);
                tagged.extend_from_slice(&imi_units[id]);
                units.push(tagged);
            }
        }
        let shared_blob = build_shared_zstd(&mut units, &z_indices, z_bytes)?;
        let mut present = base_present | crate::v1::H_HYBRID_ZSTD_LAB;
        if shared_blob.is_some() {
            present |= crate::v1::H_ZSTD_DICT_LAB;
        }
        let mut head =
            Vec::with_capacity(raw_head.len() + 2 + shared_blob.as_ref().map_or(0, Vec::len));
        put_varint(&mut head, present);
        head.extend_from_slice(head_tail);
        if let Some(ref sb) = shared_blob {
            head.extend_from_slice(sb);
        }
        let features =
            crate::v1::head_features(info, &raw_head).union(crate::v1::stripes_features(&imi_only));
        crate::v4::emit::encode_numeric_v4_file(
            info,
            meta,
            &head,
            &units,
            features,
            &[],
            None,
            &NoPulse,
        )
    };

    // Candidate A: 3-way per-group selection (Baseline IMI tag=0, rANS V2 tag=1, V3 Zstd tag=4).
    // When `cfg.rans_gain_permille > 0`, rANS V2 must beat baseline IMI by at least that margin
    // so marginal stripes keep baseline IMI's faster decode path.
    let gain_scale = 1000u128 - u128::from(cfg.rans_gain_permille);
    let mut best_file: Option<Vec<u8>> = None;
    let mut best_has_rans = false;
    let mut zstd_wins_best = 0usize;
    let (imi_wins, rans_wins, z_wins_3way) = {
        let mut imi_w = 0usize;
        let mut rans_w = 0usize;
        let mut z_indices = Vec::new();
        let mut z_bytes = 0usize;
        let mut choice = vec![0u8; total_groups]; // 0=IMI, 1=rANS V2, 4=Zstd
        for id in 0..total_groups {
            let imi_len = 1 + imi_units[id].len();
            let rans_len = rans_units[id].len();
            let zstd_len = zstd_opts[id].as_ref().map_or(usize::MAX, |(_, u)| u.len());
            let rans_beats_imi = (rans_len as u128) * 1000 <= (imi_len as u128) * gain_scale;
            if zstd_len <= rans_len && zstd_len <= imi_len {
                choice[id] = crate::quick::lz::FILTER_MODE;
                z_indices.push(id);
                z_bytes += zstd_len;
            } else if rans_beats_imi {
                choice[id] = 1;
                rans_w += 1;
            } else {
                choice[id] = 0;
                imi_w += 1;
            }
        }
        let z_w = z_indices.len();
        if imi_w > 0 && rans_w > 0 {
            let mut units = Vec::with_capacity(total_groups);
            let mut imi_only = Vec::new();
            for id in 0..total_groups {
                match choice[id] {
                    0 => {
                        imi_only.push(imi_units[id].clone());
                        let mut tagged = Vec::with_capacity(1 + imi_units[id].len());
                        tagged.push(0u8);
                        tagged.extend_from_slice(&imi_units[id]);
                        units.push(tagged);
                    }
                    1 => {
                        let mut ru = rans_units[id].clone();
                        ru[0] = 1u8;
                        units.push(ru);
                    }
                    _ => units.push(zstd_opts[id].as_ref().unwrap().1.clone()),
                }
            }
            let shared_blob = build_shared_zstd(&mut units, &z_indices, z_bytes)?;
            let mut present = base_present | crate::v1::H_RANS_CTX_LAB;
            if z_w > 0 {
                present |= crate::v1::H_HYBRID_ZSTD_LAB;
            }
            if shared_blob.is_some() {
                present |= crate::v1::H_ZSTD_DICT_LAB;
            }
            let mut head = Vec::with_capacity(
                raw_head.len() + 2 + rans_hdr_blob.len() + shared_blob.as_ref().map_or(0, Vec::len),
            );
            put_varint(&mut head, present);
            head.extend_from_slice(head_tail);
            head.extend_from_slice(&rans_hdr_blob);
            if let Some(ref sb) = shared_blob {
                head.extend_from_slice(sb);
            }
            let features = crate::v1::head_features(info, &raw_head)
                .union(crate::v1::stripes_features(&imi_only));
            best_file = Some(crate::v4::emit::encode_numeric_v4_file(
                info,
                meta,
                &head,
                &units,
                features,
                &[],
                None,
                &NoPulse,
            )?);
            best_has_rans = true;
            zstd_wins_best = z_w;
        }
        (imi_w, rans_w, z_w)
    };

    // Candidate B: 2-way Compact (rANS V2 + Zstd, zero baseline IMI head overhead).
    if rans_wins > 0 {
        let (cand_b, z_b) = emit_rans_zstd_quick()?;
        let take_b = match &best_file {
            None => true,
            Some(b) => (cand_b.len() as u128) * 1000 < (b.len() as u128) * gain_scale,
        };
        if take_b {
            best_file = Some(cand_b);
            best_has_rans = true;
            zstd_wins_best = z_b.max(z_wins_3way);
        }
    }

    // Candidate C: 2-way V3 (Baseline IMI + Zstd, zero rANS V2 head overhead).
    if imi_wins > 0 || best_file.is_none() {
        let cand_c = emit_imi_zstd()?;
        let take_c = match &best_file {
            None => true,
            Some(b) if best_has_rans => {
                (b.len() as u128) * 1000 > (cand_c.len() as u128) * gain_scale
            }
            Some(b) => cand_c.len() < b.len(),
        };
        if take_c {
            best_file = Some(cand_c);
        }
    }

    let mut best_file = best_file.unwrap();

    // Candidate D: Whole-image single-group or coarse direct-Zstd fallback.
    let pixels = width.saturating_mul(height);
    if pixels <= crate::quick::lz::FILTER_LIMIT {
        let single = crate::quick::lz::encode_lossless_zstd_filter(
            image,
            meta,
            height as u32,
            threads,
            filter,
            level,
        )?;
        if single.len() < best_file.len() {
            best_file = single;
        }
    } else if filter.uses_v3_shared()
        && (zstd_wins_best * 4 >= total_groups || global_pal.is_some())
    {
        let coarse_rows = if global_pal.is_some() || pixels <= 4_194_304 {
            (crate::quick::lz::FILTER_LIMIT / width).max(1).min(height)
        } else {
            (262_144 / width)
                .max(1)
                .min(crate::quick::lz::FILTER_LIMIT / width)
                .min(height)
        };
        let coarse = crate::quick::lz::encode_lossless_zstd_filter(
            image,
            meta,
            coarse_rows as u32,
            threads,
            filter,
            level,
        )?;
        if coarse.len() < best_file.len() {
            best_file = coarse;
        }
    }
    Ok(best_file)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    fn synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 3);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for y in 0..h {
            for x in 0..w {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                if y < h / 3 {
                    // Smooth gradient + small noise
                    let g = ((x * 2 + y * 3) & 255) as u8;
                    let r = g.wrapping_add(((x / 4 + (rng & 3) as usize) & 255) as u8);
                    let b = g.wrapping_sub(((y / 4 + ((rng >> 4) & 3) as usize) & 255) as u8);
                    out.extend_from_slice(&[r, g, b]);
                } else if y < 2 * h / 3 {
                    // Flat UI blocks (exercises zero-runs & all-run skip)
                    let c = match ((x / 16) + (y / 16)) % 3 {
                        0 => [240, 240, 240],
                        1 => [30, 34, 40],
                        _ => [40, 120, 210],
                    };
                    out.extend_from_slice(&c);
                } else {
                    // Textured high-activity noise
                    let g = (rng & 255) as u8;
                    let r = g.wrapping_add(((rng >> 8) & 63) as u8);
                    let b = g.wrapping_add(((rng >> 16) & 63) as u8);
                    out.extend_from_slice(&[r, g, b]);
                }
            }
        }
        out
    }

    #[test]
    fn rans_ctx_v2_roundtrip_all_presets_formats_and_simd_permutations() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let configs = [
            RansCtxConfig::l1_compact(),
            RansCtxConfig::l1_balanced(),
            RansCtxConfig::max_ratio(),
            RansCtxConfig {
                log_m: 8,
                nctx: 16,
                k_low: 4,
                buckets: 2,
                stripe_rows: 32,
                rans_gain_permille: 0,
            },
        ];
        // Odd & edge widths including < 16 lanes, exact multiple, non-multiple.
        let mut encoded = Vec::new();
        for &(w, h) in &[(7usize, 9usize), (17, 19), (79, 137)] {
            let rgb = synthetic_rgb(w, h);
            let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
            for &cfg in &configs {
                let file = encode_lossless_rans_ctx(
                    ImageRef::packed(&rgb, &info),
                    &Metadata::default(),
                    cfg,
                    2,
                )
                .unwrap();
                encoded.push((w, h, Channels::Rgb, cfg, rgb.clone(), file));
            }
        }
        // Gray8 and RGBA8
        let (w, h) = (53, 71);
        let gray: Vec<u8> = (0..w * h)
            .map(|i| ((i * 13 + (i / w) * 7) & 255) as u8)
            .collect();
        let ginfo = ImageInfo::new(w as u32, h as u32, Channels::Gray, SampleType::U8);
        let gfile = encode_lossless_rans_ctx(
            ImageRef::packed(&gray, &ginfo),
            &Metadata::default(),
            RansCtxConfig::l1_balanced(),
            2,
        )
        .unwrap();
        encoded.push((
            w,
            h,
            Channels::Gray,
            RansCtxConfig::l1_balanced(),
            gray,
            gfile,
        ));

        let rgba: Vec<u8> = synthetic_rgb(w, h)
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, p)| [p[0], p[1], p[2], ((i * 5) & 255) as u8])
            .collect();
        let ainfo = ImageInfo::new(w as u32, h as u32, Channels::Rgba, SampleType::U8);
        let afile = encode_lossless_rans_ctx(
            ImageRef::packed(&rgba, &ainfo),
            &Metadata::default(),
            RansCtxConfig::l1_compact(),
            2,
        )
        .unwrap();
        encoded.push((
            w,
            h,
            Channels::Rgba,
            RansCtxConfig::l1_compact(),
            rgba,
            afile,
        ));

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for (w, h, ch, cfg, expected, file) in &encoded {
                let (got_info, got) = crate::decode(file)
                    .unwrap_or_else(|e| panic!("{w}x{h} {ch:?} {cfg:?} {perm}: {e}"));
                assert_eq!(got_info.width as usize, *w);
                assert_eq!(got_info.height as usize, *h);
                assert_eq!(&got, expected, "{w}x{h} {ch:?} {cfg:?} {perm}");
            }
        });
        assert!(report.permutations_run >= 1);

        #[cfg(feature = "std")]
        {
            // Verify multi-threaded decode and RegionReader::decode_region on 79x137.
            let (_, _, _, _, ref expected, ref file) = encoded[8];
            let mut out = vec![0xaa; expected.len()];
            crate::decode_into_threads(file, &mut out, 79 * 3, 4).unwrap();
            assert_eq!(&out, expected);
            let crop = crate::planes::Rect::new(5, 30, 31, 45);
            let mut region = vec![0u8; 31 * 45 * 3];
            let mut reader =
                crate::region::RegionReader::open(crate::planes::SliceReader::new(file)).unwrap();
            reader.decode_region(crop, &mut region, 31 * 3).unwrap();
            for (line, want) in region
                .as_chunks::<{ 31 * 3 }>()
                .0
                .iter()
                .zip(expected.as_chunks::<{ 79 * 3 }>().0.iter().skip(30))
            {
                assert_eq!(&line[..], &want[5 * 3..(5 + 31) * 3]);
            }
        }
    }

    #[cfg(feature = "lab-zstd")]
    #[test]
    fn hybrid_rans_ctx_zstd_v4_roundtrip_threaded_and_region() {
        let (w, h) = (128, 128);
        let rgb = synthetic_rgb(w, h);
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        let file = encode_lossless_hybrid_rans_ctx_zstd(
            ImageRef::packed(&rgb, &info),
            &Metadata::default(),
            RansCtxConfig::l1_balanced(),
            2,
            crate::quick::lz::ZstdFilter::AutoV3Fast,
            6,
        )
        .unwrap();
        let (_, got) = crate::decode(&file).unwrap();
        assert_eq!(got, rgb);
        #[cfg(feature = "std")]
        {
            let mut out = vec![0xbb; rgb.len()];
            crate::decode_into_threads(&file, &mut out, w * 3, 4).unwrap();
            assert_eq!(out, rgb);
        }
    }

    #[test]
    fn rans_ctx_v2_rejects_malformed_streams() {
        let (w, h) = (33, 35);
        let rgb = synthetic_rgb(w, h);
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        let valid = encode_lossless_rans_ctx(
            ImageRef::packed(&rgb, &info),
            &Metadata::default(),
            RansCtxConfig::l1_compact(),
            1,
        )
        .unwrap();

        // Truncation at every prefix fails cleanly without panicking.
        for cut in [0, 4, 16, 32, valid.len() / 2, valid.len() - 1] {
            assert!(
                crate::decode(&valid[..cut]).is_err(),
                "prefix {cut} should fail"
            );
        }

        // Invalid header flags / truncated header body.
        for bad_hdr in [
            vec![0xffu8],             // invalid log_m / nctx / k_low bits
            vec![0x02u8, 0x00, 0x00], // log_m_code = 2 (invalid)
            vec![0x0cu8, 0x00, 0x00], // nctx_code = 3 (invalid)
            vec![0x30u8, 0x00, 0x00], // k_low_code = 3 (invalid)
            vec![0x00u8; 8],          // truncated ctx_map
        ] {
            let mut r = ByteReader::new(&bad_hdr);
            assert!(RansCtxHeader::parse(&mut r, 3).is_err());
        }

        // Invalid config rejected at encode time.
        let bad_cfg = RansCtxConfig {
            log_m: 10,
            ..RansCtxConfig::l1_compact()
        };
        assert!(
            encode_lossless_rans_ctx(
                ImageRef::packed(&rgb, &info),
                &Metadata::default(),
                bad_cfg,
                1
            )
            .is_err()
        );

        // Corrupting trailing stripe bytes must error cleanly without panic.
        let mut corrupt = valid.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        corrupt[last - 3] ^= 0x55;
        assert!(crate::decode(&corrupt).is_err());
    }

    #[cfg(feature = "lab-zstd")]
    #[test]
    fn hybrid_v4_3way_mixes_imi_palette_rans_v2_and_zstd() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        // 256x192 RGB8: 3 stripes of 64 rows -> force stripe 0 = Baseline IMI (tag 0),
        // stripe 1 = rANS V2 (tag 1), stripe 2 = V3 direct-Zstd (tag 4 = FILTER_MODE)!
        let (w, h) = (256usize, 192usize);
        let rgb = synthetic_rgb(w, h);
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        let img = ImageRef::packed(&rgb, &info);

        // 1. Auto 3-way encoder roundtrip + threaded + RegionReader
        let auto_file = encode_lossless_hybrid_rans_ctx_zstd(
            img,
            &Metadata::default(),
            RansCtxConfig::l1_balanced(),
            2,
            crate::quick::lz::ZstdFilter::AutoV3Fast,
            6,
        )
        .unwrap();
        let (_, auto_got) = crate::decode(&auto_file).unwrap();
        assert_eq!(auto_got, rgb);

        // 2. Explicit 3-way file containing all 3 stripe tags (0, 1, 4) in one container
        let imi_enc = crate::ImiEncoderConfig::lossless()
            .with_effort(7.5)
            .with_threads(2);
        let lowered = match imi_enc.lower() {
            crate::config::Lowered::Lossless(c) => c,
            _ => unreachable!(),
        };
        let (raw_head, imi_units) =
            crate::v1::encode_v4_parts_for_hybrid(&rgb, w * 3, &info, &lowered).unwrap();
        let mut hr = ByteReader::new(&raw_head);
        let base_present = hr.varint().unwrap();
        let head_tail = &raw_head[hr.pos..];
        let mut tr = ByteReader::new(head_tail);
        let _lanes = tr.u8().unwrap();
        let hs = tr.var_usize().unwrap();
        let gcols = tr.var_usize().unwrap();
        assert_eq!(gcols, 0);
        let rects: Vec<(usize, usize, usize, usize)> = (0..imi_units.len())
            .map(|gy| (0, gy * hs, w, hs.min(h - gy * hs)))
            .collect();
        assert!(rects.len() >= 3, "need >= 3 stripes to test all 3 tags");
        let (rans_hdr, rans_units) =
            enc::encode_parts_rects(img, RansCtxConfig::l1_compact(), &rects, 2).unwrap();

        let mut units = Vec::with_capacity(rects.len());
        let mut imi_only = Vec::new();
        for (i, &(x0, y0, gw, gh)) in rects.iter().enumerate() {
            match i % 3 {
                0 => {
                    imi_only.push(imi_units[i].clone());
                    let mut u = Vec::with_capacity(1 + imi_units[i].len());
                    u.push(0u8);
                    u.extend_from_slice(&imi_units[i]);
                    units.push(u);
                }
                1 => {
                    let mut u = rans_units[i].clone();
                    u[0] = 1u8;
                    units.push(u);
                }
                _ => {
                    let (_, zu) = crate::quick::lz::select_group_candidate_for_hybrid(
                        &rgb[y0 * (w * 3) + x0 * 3..],
                        w * 3,
                        gw,
                        gh,
                        Channels::Rgb,
                        SampleType::U8,
                        crate::quick::lz::ZstdFilter::AutoV3Fast,
                        6,
                        None,
                    )
                    .unwrap();
                    units.push(zu);
                }
            }
        }
        let present = base_present | crate::v1::H_RANS_CTX_LAB | crate::v1::H_HYBRID_ZSTD_LAB;
        let mut head = Vec::new();
        put_varint(&mut head, present);
        head.extend_from_slice(head_tail);
        head.extend_from_slice(&rans_hdr);
        let features = crate::v1::head_features(&info, &raw_head)
            .union(crate::v1::stripes_features(&imi_only));
        let forced_3way = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &units,
            features,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let (_, got) = crate::decode(&forced_3way)
                .unwrap_or_else(|e| panic!("3-way decode failed on {perm}: {e}"));
            assert_eq!(got, rgb, "3-way pixel mismatch on {perm}");
        });
        assert!(report.permutations_run >= 1);

        #[cfg(feature = "std")]
        {
            let mut out = vec![0xcc; rgb.len()];
            crate::decode_into_threads(&forced_3way, &mut out, w * 3, 4).unwrap();
            assert_eq!(out, rgb);

            // Region decode spanning all 3 stripe types (IMI + rANS V2 + Zstd)!
            let crop = crate::planes::Rect::new(13, 20, 120, 150);
            let mut region = vec![0u8; 120 * 150 * 3];
            let mut reader =
                crate::region::RegionReader::open(crate::planes::SliceReader::new(&forced_3way))
                    .unwrap();
            reader.decode_region(crop, &mut region, 120 * 3).unwrap();
            for (line, want) in region
                .as_chunks::<{ 120 * 3 }>()
                .0
                .iter()
                .zip(rgb.as_chunks::<{ 256 * 3 }>().0.iter().skip(20))
            {
                assert_eq!(&line[..], &want[13 * 3..(13 + 120) * 3]);
            }
        }

        // Negative test: invalid group tag byte (2) must fail cleanly.
        let mut bad_units = units.clone();
        bad_units[1][0] = 2u8;
        let bad_file = crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &bad_units,
            features,
            &[],
            None,
            &NoPulse,
        )
        .unwrap();
        assert!(crate::decode(&bad_file).is_err());
    }

    #[test]
    fn unpredict_row_simd_matches_scalar_all_predictors_and_edges() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        const EDGES: [u8; 16] = [
            0, 1, 2, 3, 63, 64, 65, 126, 127, 128, 129, 191, 192, 253, 254, 255,
        ];
        let lw = 32usize;
        let mut widths = [32u32; NL];
        widths[15] = 27;
        widths[14] = 30;
        let mut prev_px = vec![[0u8; NL]; lw];
        let mut res = vec![[0u8; NL]; lw];
        for xi in 0..lw {
            for l in 0..NL {
                prev_px[xi][l] = EDGES[(xi * 7 + l * 3 + 1) & 15];
                res[xi][l] = EDGES[(xi * 5 + l * 11 + 2) & 15];
            }
        }
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for pred in 0..=P_PLANAR3 {
                for row in [0usize, 1] {
                    let mut got_scalar = vec![[0u8; NL]; lw];
                    let mut got_simd = vec![[0u8; NL]; lw];
                    unpredict_row_scalar(pred, lw, row, &widths, &res, &prev_px, &mut got_scalar);
                    unpredict_row_dispatch(pred, lw, row, &widths, &res, &prev_px, &mut got_simd);
                    assert_eq!(
                        got_simd, got_scalar,
                        "unpredict mismatch for pred={pred} row={row} on {perm}"
                    );
                }
            }
            // Also verify 3-way and 2-way interleaved RGB spatial reconstruction!
            let mut prev3 = [prev_px.clone(), prev_px.clone(), prev_px.clone()];
            let mut res3 = [res.clone(), res.clone(), res.clone()];
            for xi in 0..lw {
                for l in 0..NL {
                    prev3[1][xi][l] = prev3[0][xi][l].wrapping_add(37);
                    prev3[2][xi][l] = prev3[0][xi][l].wrapping_mul(3).wrapping_add(11);
                    res3[1][xi][l] = res3[0][xi][l].wrapping_add(53);
                    res3[2][xi][l] = res3[0][xi][l].wrapping_mul(5).wrapping_add(7);
                }
            }
            for preds in [
                [P_CLAMPED_GRAD, P_CLAMPED_GRAD, P_CLAMPED_GRAD],
                [P_MED, P_CLAMPED_GRAD, P_CLAMPED_GRAD],
                [P_PLANAR3, P_PLANAR3, P_AVG_NNE],
                [P_AVG_WN, P_PAETH, P_AVG_WN],
                [P_W, P_N, P_GRAD],
            ] {
                for row in [0usize, 1] {
                    let mut sc = [
                        vec![[0u8; NL]; lw],
                        vec![[0u8; NL]; lw],
                        vec![[0u8; NL]; lw],
                    ];
                    let mut sm = [
                        vec![[0u8; NL]; lw],
                        vec![[0u8; NL]; lw],
                        vec![[0u8; NL]; lw],
                    ];
                    for c in 0..3 {
                        unpredict_row_scalar(
                            preds[c], lw, row, &widths, &res3[c], &prev3[c], &mut sc[c],
                        );
                    }
                    let [s0, s1, s2] = &mut sm;
                    unpredict_rgb_dispatch(
                        preds,
                        lw,
                        row,
                        &widths,
                        [&res3[0], &res3[1], &res3[2]],
                        [&prev3[0], &prev3[1], &prev3[2]],
                        [s0, s1, s2],
                    );
                    assert_eq!(
                        sm, sc,
                        "unpredict_rgb mismatch for {preds:?} row={row} on {perm}"
                    );
                }
            }
        });
        assert!(report.permutations_run >= 1);
    }
}
