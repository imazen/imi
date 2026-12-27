//! Reversible byte-filtered V4 numeric groups backed by pure-safe `misa77`
//! (`Light`, `Heavy`, and `Entropy`) or MinLZ compression (`Feature::FastLz`).
//!
//! Designed for ultra-fast multi-GB/s pure-safe (`#![forbid(unsafe_code)]`)
//! decoding across x86-64 (AVX2/AVX-512), AArch64 (NEON), and WASM128, with
//! zero-allocation `misa77` Light/Heavy decompression and bounded per-group
//! scratch (`<= ~2 MiB` raw group cap + codec scratch).

use alloc::vec::Vec;
use archmage::prelude::*;

#[cfg(feature = "encode")]
use super::GROUP_TAG_BASELINE;
#[cfg(feature = "encode")]
use super::adaptive::nctx;
use super::{METHOD_MASK, MINLZ, MISA};
#[cfg(feature = "encode")]
use crate::adapt_color::DECOR_ADAPT_PIX;
#[cfg(feature = "encode")]
use crate::v1::{EncodeConfig, H_FAST_LZ, H_NO_RANS};
use crate::{Channels, Error, SampleType};
#[cfg(feature = "encode")]
use crate::{ImageInfo, ImageRef, Metadata, put_varint};
#[cfg(feature = "encode")]
use how_far::Pulse;

const FILTER_LIMIT: usize = 524_288;
pub(crate) const MAX_FAST_LZ_GROUP_RAW_BYTES: usize = (2 << 20) - 4096;
/// Conservative upper bound on `misa77::Decompressor` working memory for Entropy
/// streams (Light and Heavy use 0 B).
const MISA77_MAX_DECOMPRESS_SCRATCH: u128 = 1_150_000;
/// Conservative fixed `minlz::Decoder` SIMD-block working memory (token,
/// literal-length, offset and escape streams, PivCo banks, ops and tables);
/// the literal buffer adds at most the group raw size on top.
const MINLZ_FIXED_DECOMPRESS_SCRATCH: u128 = 800_000;

pub(crate) const FILTER_RAW: u8 = 0;
pub(crate) const FILTER_PGD8: u8 = 1;
pub(crate) const FILTER_PGD16: u8 = 2;
pub(crate) const FILTER_PLANAR8: u8 = 3;
pub(crate) const FILTER_PLANAR16: u8 = 4;
pub(crate) const SG_SUB: u8 = 5;
pub(crate) const SG_PLANES: u8 = 6;
pub(crate) const SG_PLANES_MED: u8 = 7;
pub(crate) const PACKED_SG_MED: u8 = 8;
pub(crate) const BYTE_PLANES: u8 = 9;
pub(crate) const MIX_PLANES: u8 = 10;
// Self-describing byte-plane filter (Raw/Constant/Copy/MaskPack/DictPack/SubN).
pub(crate) const FILTER_BYTE_PLANES_SMART: u8 = 11;
#[cfg(feature = "extended")]
pub(crate) const FILTER_ORDERED_WIDE: u8 = 12;
#[cfg(feature = "extended")]
pub(crate) const FILTER_PLANAR_WIDE: u8 = 13;
// Shared-registry UI/docs filters.
pub(crate) const FILTER_ROWMIX_SG: u8 = 14;
pub(crate) const FILTER_PALETTE: u8 = 15;
// Production format-polymorphic per-plane planar predictor for 8/16-bit
// layouts without green subtraction (GrayAlpha, CMYK, Oklab, OklabAlpha,
// Scalar, and signed I8/I16 coded as unsigned after sign flip).
pub(crate) const FILTER_PLANAR_PLAIN: u8 = 16;
pub(crate) const FILTER_RAW_PLANES: u8 = 17;
pub(crate) const FILTER_OPAQUE_RGBA_RGB: u8 = 18;
pub(crate) const FILTER_PALETTE_ROWMIX: u8 = 19;
// Production sequential 8-pixel span / whole-row exact-repeat filter (bpp <= 4)
// used by SampledFast instant presets for screen/document/UI content.
pub(crate) const FILTER_SPAN8_SKIP: u8 = 20;
// Production inter-frame temporal-delta filters (require `inter == true`;
// rejected on intra frames).
pub(crate) const FILTER_TEMP_SUB: u8 = 21;
pub(crate) const FILTER_TEMP_SUB_SG_PLANAR: u8 = 22;
pub(crate) const FILTER_TEMP_SPAN8_UP: u8 = 23;
pub(crate) const FILTER_TEMP_SPAN8_DELTA: u8 = 24;

pub(crate) mod packed;
pub(crate) mod registry;
pub(crate) mod smart_planes;
mod span8;
#[cfg(feature = "extended")]
mod wide;
#[cfg(feature = "extended")]
mod wide_row;

const BAD_FAST_LZ: Error = Error::Corrupt("V4 fast-LZ group");

/// Fast-LZ lossless compression tier for V4 `Feature::FastLz` groups.
///
/// Codec-agnostic operating points for bounded reversible byte-filtered groups
/// backed by pure-safe `misa77` (`method 4`) and/or MinLZ (`method 3`):
/// - `UltraFast` / `Light` / `Heavy`: zero-allocation LZ77 decode (~1.5–3.5 GP/s native 1t).
/// - `CompactFast` / `Compact`: entropy-coded LZ+Huffman decode (~1.0–1.6 GP/s native 1t).
///
/// Select an explicit wire backend via [`FastLzBackend`] or filter-search policy
/// via [`FastLzFilterSearch`] on [`crate::LosslessTuning`].
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FastLzPreset {
    /// Fastest encode (~200–240 MP/s 1t) and multi-GB/s zero-alloc LZ77 decode.
    UltraFast,
    /// Balanced encode (~76–83 MP/s 1t) and peak zero-alloc LZ77 decode.
    Light,
    /// Tighter zero-alloc LZ77 codebook decode (~1.5 GP/s native 1t, ~780+ MP/s WASM128 1w).
    Heavy,
    /// Fast-encode entropy-coded fast-LZ (~24–35 MP/s enc, ~1.0+ GP/s native 1t).
    CompactFast,
    /// Tightest fast-decode entropy-coded fast-LZ (~1.0–1.6 GP/s native 1t, ~305+ MP/s WASM128 1w).
    Compact,
}

/// Wire backend selector for V4 `Feature::FastLz` groups (`method 4` `misa77`,
/// `method 3` MinLZ). Orthogonal to [`FastLzPreset`] and [`FastLzFilterSearch`].
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum FastLzBackend {
    /// Automatic backend selection: MinLZ for `UltraFast`/`CompactFast`/`Compact`
    /// (fastest encode + PivCo-Shaped `SmallestSimd` entropy coding), and
    /// `misa77` for `Light`/`Heavy` (peak zero-alloc LZ77 decode).
    #[default]
    Auto,
    /// Pure-safe `misa77` (`method 4`) across all tiers.
    Misa77,
    /// Portable MinLZ (`method 3`): SuperFast classic blocks on `UltraFast`/`Light`,
    /// strip-adaptive classic/SIMD on `Heavy`, SIMD Fastest on `CompactFast`/`Compact`.
    Minlz,
}

/// Per-group byte-filter search policy for V4 `Feature::FastLz` groups.
/// Orthogonal to [`FastLzPreset`] and [`FastLzBackend`].
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum FastLzFilterSearch {
    /// Preset default (`Sampled` for `UltraFast`/`Light`/`CompactFast`, full-group
    /// zero-order search for `Heavy`, `Exact` coded-size search for `Compact`).
    #[default]
    Auto,
    /// Run the single natural filter directly (PGD for LZ-only, planar for entropy).
    Single,
    /// Score admitted candidates on a centered strip and run only the winner.
    Sampled,
    /// Try every compatible intra filter through the active backend and keep the
    /// strictly smallest coded packet.
    Exact,
}

#[cfg(feature = "encode")]
impl FastLzPreset {
    const fn compression_mode(self) -> misa77::CompressionMode {
        match self {
            Self::UltraFast => misa77::CompressionMode::LightFast,
            Self::Light => misa77::CompressionMode::LightBalanced,
            Self::Heavy => misa77::CompressionMode::HeavyOptimal,
            Self::CompactFast => misa77::CompressionMode::EntropyFast,
            Self::Compact => misa77::CompressionMode::EntropyOptimal,
        }
    }

    const fn minlz_level(self) -> Option<super::minlz::encode::Level> {
        match self {
            Self::UltraFast | Self::Light => Some(super::minlz::encode::Level::SuperFast),
            Self::CompactFast => Some(super::minlz::encode::Level::FastestSimd),
            Self::Compact => Some(super::minlz::encode::Level::SmallestSimd),
            Self::Heavy => None,
        }
    }

    const fn minlz_simd_knobs(self) -> super::minlz::encode::SimdKnobs {
        match self {
            Self::Compact => super::minlz::encode::SimdKnobs {
                no_overlap: false,
                split_cost: false,
                long_runs: false,
                shape_tables: true,
                small_chunks: false,
                literals_only: false,
                op_cost: 2,
            },
            Self::CompactFast | Self::Heavy => super::minlz::encode::SimdKnobs {
                no_overlap: false,
                split_cost: false,
                long_runs: false,
                shape_tables: true,
                small_chunks: false,
                literals_only: false,
                op_cost: 0,
            },
            Self::UltraFast | Self::Light => super::minlz::encode::SimdKnobs {
                no_overlap: false,
                split_cost: false,
                long_runs: false,
                shape_tables: true,
                small_chunks: false,
                literals_only: true,
                op_cost: 0,
            },
        }
    }

    const fn minlz_adaptive(self) -> bool {
        matches!(self, Self::Heavy)
    }

    /// Whether `Auto` backend routes directly to MinLZ for peak encode speed
    /// and PivCo-Shaped entropy coding.
    const fn auto_prefers_minlz(self) -> bool {
        matches!(self, Self::UltraFast | Self::CompactFast | Self::Compact)
    }

    /// Whether `Auto` backend compares both `misa77` and MinLZ per group.
    const fn auto_compare_both(self) -> bool {
        false
    }

    /// Whether groups use planar per-row predictor filters rather than PGD.
    const fn planar_filters(self) -> bool {
        matches!(self, Self::CompactFast | Self::Compact)
    }

    /// Resolve the effective filter-selection strategy for `(self, search)`.
    const fn filter_selection(self, search: FastLzFilterSearch) -> FilterSelectionMode {
        match search {
            FastLzFilterSearch::Single => FilterSelectionMode::Single,
            FastLzFilterSearch::Sampled => match self {
                Self::UltraFast | Self::Light | Self::Heavy => FilterSelectionMode::SampledFast,
                Self::CompactFast | Self::Compact => FilterSelectionMode::SampledAll,
            },
            FastLzFilterSearch::Exact => FilterSelectionMode::ExactSearch,
            FastLzFilterSearch::Auto => match self {
                Self::UltraFast | Self::Light => FilterSelectionMode::SampledFast,
                Self::CompactFast => FilterSelectionMode::SampledAll,
                Self::Heavy => FilterSelectionMode::FullSearch,
                Self::Compact => FilterSelectionMode::ExactSearch,
            },
        }
    }
}

#[cfg(feature = "encode")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum FilterSelectionMode {
    /// Run the single natural filter directly with zero overhead.
    Single,
    /// Score fast-decoding RGB8/RGBA8 candidates (`PGD`, `RAW`, `Span8Skip`,
    /// `Palette`, `PaletteRowMix`) on a centered 8-row sample strip using the
    /// group's LZ77 compressor and run only the winning filter on the full
    /// group.
    SampledFast,
    /// Score all admitted candidates on a centered 16-row sample strip and run
    /// only the winning filter on the full group.
    SampledAll,
    /// Run all admitted candidates on the full group and keep the lowest
    /// estimated cost.
    FullSearch,
    /// Compress the natural filter and each eligible candidate with the group's
    /// actual `misa77` compressor and keep the strictly smallest coded packet
    /// (monotonically pre-screened solely against the natural filter's cost so
    /// enabling any candidate can never grow a group).
    ExactSearch,
}

#[cfg(feature = "encode")]
struct PulseStop<'a>(&'a dyn Pulse);

#[cfg(feature = "encode")]
impl misa77::Stop for PulseStop<'_> {
    fn check(&self) -> Result<(), misa77::StopReason> {
        self.0.check()
    }
}

#[cfg(feature = "encode")]
fn encode_minlz_block(
    encoder: &mut super::minlz::encode::Encoder,
    dst: &mut Vec<u8>,
    src: &[u8],
    level: super::minlz::encode::Level,
    pulse: &dyn Pulse,
) -> Result<(), Error> {
    encoder.encode_block_tight(dst, src, level, || {
        pulse.check().map_err(|_| Error::Cancelled)
    })
}

/// Encode one strip-adaptive MinLZ block already prefixed by its fast-LZ group
/// bytes. Returns whether the SIMD block replaced the classic candidate.
#[cfg(feature = "encode")]
fn encode_minlz_adaptive(
    encoder: &mut super::minlz::encode::Encoder,
    dst: &mut Vec<u8>,
    simd_scratch: &mut Vec<u8>,
    src: &[u8],
    prefix: usize,
    pulse: &dyn Pulse,
) -> Result<bool, Error> {
    // 2026-12-09 strip adaptation, mapped to the admitted fast levels: small or
    // extremely compressible strips stay classic; SIMD must save 8% at >=16 KiB
    // classic size or 25% below it.
    encode_minlz_block(
        encoder,
        dst,
        src,
        super::minlz::encode::Level::SuperFast,
        pulse,
    )?;
    let classic_len = dst.len() - prefix;
    if src.len() < 32_768 || classic_len < 8_192 {
        return Ok(false);
    }
    simd_scratch.clear();
    encoder.set_simd_knobs(FastLzPreset::Heavy.minlz_simd_knobs());
    encode_minlz_block(
        encoder,
        simd_scratch,
        src,
        super::minlz::encode::Level::FastestSimd,
        pulse,
    )?;
    let use_simd = if classic_len >= 16_384 {
        simd_scratch.len() * 100 < classic_len * 92
    } else {
        simd_scratch.len() * 100 < classic_len * 75
    };
    if use_simd {
        dst.truncate(prefix);
        dst.extend_from_slice(simd_scratch);
    }
    Ok(use_simd)
}

/// Reusable per-worker scratch for `Feature::FastLz` group decoding.
pub(crate) struct FastLzScratch {
    decompressor: misa77::Decompressor,
    minlz: super::minlz::Decoder,
    raw: Vec<u8>,
    filter: registry::FilterScratch,
}

impl FastLzScratch {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.raw
            .capacity()
            .saturating_add(self.filter.retained_bytes())
    }
}

impl Default for FastLzScratch {
    fn default() -> Self {
        Self {
            decompressor: misa77::Decompressor::new()
                .with_max_output_size(Some(MAX_FAST_LZ_GROUP_RAW_BYTES)),
            minlz: super::minlz::Decoder::new(),
            raw: Vec::new(),
            filter: registry::FilterScratch::default(),
        }
    }
}

pub(crate) fn supports_format(channels: Channels, sample: SampleType) -> bool {
    registry::FILTERS
        .iter()
        .any(|spec| spec.admits(channels, sample))
}

#[cfg(feature = "encode")]
pub(crate) fn max_group_rows(width: usize, bpp: usize) -> usize {
    if width == 0 || bpp == 0 {
        return 0;
    }
    width
        .checked_mul(bpp)
        .and_then(|n| n.checked_add(1))
        .map_or(0, |row_bytes| {
            // `+ 1`: planar-predictor filters add at most one predictor byte per row.
            (MAX_FAST_LZ_GROUP_RAW_BYTES / row_bytes)
                .min(FILTER_LIMIT / width)
                .max(1)
        })
}

pub(crate) fn group_fits(width: usize, rows: usize, bpp: usize) -> bool {
    width != 0
        && rows != 0
        && width.checked_mul(rows).is_some_and(|n| n <= FILTER_LIMIT)
        && width
            .checked_mul(bpp)
            .and_then(|n| n.checked_mul(rows))
            .and_then(|n| n.checked_add(rows))
            .is_some_and(|n| n <= MAX_FAST_LZ_GROUP_RAW_BYTES)
}

pub(crate) fn execution_cost(width: u128, rows: u128, bpp: u128) -> Result<(u128, u128), Error> {
    let fits = usize::try_from(width)
        .ok()
        .zip(usize::try_from(rows).ok())
        .zip(usize::try_from(bpp).ok())
        .is_some_and(|((w, h), b)| group_fits(w, h, b));
    if !fits {
        return Err(Error::TooLarge);
    }
    let raw = expanded_bound(width, rows, bpp);
    // The method bits are read after admission, so admit the larger codec scratch.
    let codec_scratch = MISA77_MAX_DECOMPRESS_SCRATCH.max(MINLZ_FIXED_DECOMPRESS_SCRATCH + raw);
    let bytes = raw + width * bpp * 2 + codec_scratch;
    let work = 8 * raw + rows + 64;
    Ok((bytes, work))
}

fn check_extent(
    width: usize,
    rows: usize,
    bpp: usize,
    stride: usize,
    len: usize,
) -> Result<(), Error> {
    let row = width.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let extent = rows
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(row))
        .ok_or(Error::TooLarge)?;
    if stride < row || len < extent {
        return Err(Error::InvalidInput("V4 fast-LZ raster extent"));
    }
    Ok(())
}

// =============================================================================
// Reversible Planar Green-Delta Forward Filters (Encode)
// =============================================================================

#[cfg(feature = "encode")]
fn try_zeroed_vec<T: Copy>(len: usize, zero: T) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    v.resize(len, zero);
    Ok(v)
}

#[cfg(feature = "encode")]
fn encode_group_planar(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<u8, Error> {
    let sb = sample.bytes();
    super::planar_pred::encode_group(pixels, stride, width, rows, channels.count(), sb, out)?;
    Ok(if sb == 1 {
        FILTER_PLANAR8
    } else {
        FILTER_PLANAR16
    })
}

#[cfg(feature = "encode")]
fn encode_group_filtered(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<u8, Error> {
    let n = width.checked_mul(rows).ok_or(Error::TooLarge)?;
    let bpp = channels.count() * sample.bytes();
    let total = n.checked_mul(bpp).ok_or(Error::TooLarge)?;
    registry::ensure_zeroed(out, total, 0)?;

    let id = match (channels.count(), sample.bytes()) {
        (3, 1) => {
            let (gp, rest) = out.split_at_mut(n);
            let (rp, bp) = rest.split_at_mut(n);
            let mut prev_g = try_zeroed_vec(width, 0u8)?;
            let mut prev_dr = try_zeroed_vec(width, 0u8)?;
            let mut prev_db = try_zeroed_vec(width, 0u8)?;
            for y in 0..rows {
                let row = &pixels[y * stride..][..width * 3];
                let rg = &mut gp[y * width..(y + 1) * width];
                let rr = &mut rp[y * width..(y + 1) * width];
                let rb = &mut bp[y * width..(y + 1) * width];
                for (x, &[r, g, b]) in row.as_chunks::<3>().0.iter().enumerate() {
                    let dr = r.wrapping_sub(g);
                    let db = b.wrapping_sub(g);
                    rg[x] = g.wrapping_sub(prev_g[x]);
                    rr[x] = dr.wrapping_sub(prev_dr[x]);
                    rb[x] = db.wrapping_sub(prev_db[x]);
                    prev_g[x] = g;
                    prev_dr[x] = dr;
                    prev_db[x] = db;
                }
            }
            FILTER_PGD8
        }
        (4, 1) => {
            let (gp, rest) = out.split_at_mut(n);
            let (rp, rest) = rest.split_at_mut(n);
            let (bp, ap) = rest.split_at_mut(n);
            let mut prev_g = try_zeroed_vec(width, 0u8)?;
            let mut prev_dr = try_zeroed_vec(width, 0u8)?;
            let mut prev_db = try_zeroed_vec(width, 0u8)?;
            let mut prev_a = try_zeroed_vec(width, 0u8)?;
            for y in 0..rows {
                let row = &pixels[y * stride..][..width * 4];
                let rg = &mut gp[y * width..(y + 1) * width];
                let rr = &mut rp[y * width..(y + 1) * width];
                let rb = &mut bp[y * width..(y + 1) * width];
                let ra = &mut ap[y * width..(y + 1) * width];
                for (x, &[r, g, b, a]) in row.as_chunks::<4>().0.iter().enumerate() {
                    let dr = r.wrapping_sub(g);
                    let db = b.wrapping_sub(g);
                    rg[x] = g.wrapping_sub(prev_g[x]);
                    rr[x] = dr.wrapping_sub(prev_dr[x]);
                    rb[x] = db.wrapping_sub(prev_db[x]);
                    ra[x] = a.wrapping_sub(prev_a[x]);
                    prev_g[x] = g;
                    prev_dr[x] = dr;
                    prev_db[x] = db;
                    prev_a[x] = a;
                }
            }
            FILTER_PGD8
        }
        (1, 1) => {
            let mut prev = try_zeroed_vec(width, 0u8)?;
            for y in 0..rows {
                let row = &pixels[y * stride..][..width];
                let dst = &mut out[y * width..(y + 1) * width];
                for x in 0..width {
                    let v = row[x];
                    dst[x] = v.wrapping_sub(prev[x]);
                    prev[x] = v;
                }
            }
            FILTER_PGD8
        }
        (3, 2) => {
            let (p_gh, rest) = out.split_at_mut(n);
            let (p_rh, rest) = rest.split_at_mut(n);
            let (p_bh, rest) = rest.split_at_mut(n);
            let (p_gl, rest) = rest.split_at_mut(n);
            let (p_rl, p_bl) = rest.split_at_mut(n);
            let mut prev_g = try_zeroed_vec(width, 0u16)?;
            let mut prev_rg = try_zeroed_vec(width, 0u16)?;
            let mut prev_bg = try_zeroed_vec(width, 0u16)?;
            for y in 0..rows {
                let row = &pixels[y * stride..][..width * 6];
                let base = y * width;
                for (x, b) in row.as_chunks::<6>().0.iter().enumerate() {
                    let r = u16::from_ne_bytes([b[0], b[1]]);
                    let g = u16::from_ne_bytes([b[2], b[3]]);
                    let bl = u16::from_ne_bytes([b[4], b[5]]);
                    let rg = r.wrapping_sub(g);
                    let bg = bl.wrapping_sub(g);
                    let dg = g.wrapping_sub(prev_g[x]);
                    let dr = rg.wrapping_sub(prev_rg[x]);
                    let db = bg.wrapping_sub(prev_bg[x]);
                    prev_g[x] = g;
                    prev_rg[x] = rg;
                    prev_bg[x] = bg;
                    let idx = base + x;
                    p_gh[idx] = (dg >> 8) as u8;
                    p_gl[idx] = dg as u8;
                    p_rh[idx] = (dr >> 8) as u8;
                    p_rl[idx] = dr as u8;
                    p_bh[idx] = (db >> 8) as u8;
                    p_bl[idx] = db as u8;
                }
            }
            FILTER_PGD16
        }
        (4, 2) => {
            let (p_gh, rest) = out.split_at_mut(n);
            let (p_rh, rest) = rest.split_at_mut(n);
            let (p_bh, rest) = rest.split_at_mut(n);
            let (p_ah, rest) = rest.split_at_mut(n);
            let (p_gl, rest) = rest.split_at_mut(n);
            let (p_rl, rest) = rest.split_at_mut(n);
            let (p_bl, p_al) = rest.split_at_mut(n);
            let mut prev_g = try_zeroed_vec(width, 0u16)?;
            let mut prev_rg = try_zeroed_vec(width, 0u16)?;
            let mut prev_bg = try_zeroed_vec(width, 0u16)?;
            let mut prev_a = try_zeroed_vec(width, 0u16)?;
            for y in 0..rows {
                let row = &pixels[y * stride..][..width * 8];
                let base = y * width;
                for (x, b) in row.as_chunks::<8>().0.iter().enumerate() {
                    let r = u16::from_ne_bytes([b[0], b[1]]);
                    let g = u16::from_ne_bytes([b[2], b[3]]);
                    let bl = u16::from_ne_bytes([b[4], b[5]]);
                    let a = u16::from_ne_bytes([b[6], b[7]]);
                    let rg = r.wrapping_sub(g);
                    let bg = bl.wrapping_sub(g);
                    let dg = g.wrapping_sub(prev_g[x]);
                    let dr = rg.wrapping_sub(prev_rg[x]);
                    let db = bg.wrapping_sub(prev_bg[x]);
                    let da = a.wrapping_sub(prev_a[x]);
                    prev_g[x] = g;
                    prev_rg[x] = rg;
                    prev_bg[x] = bg;
                    prev_a[x] = a;
                    let idx = base + x;
                    p_gh[idx] = (dg >> 8) as u8;
                    p_gl[idx] = dg as u8;
                    p_rh[idx] = (dr >> 8) as u8;
                    p_rl[idx] = dr as u8;
                    p_bh[idx] = (db >> 8) as u8;
                    p_bl[idx] = db as u8;
                    p_ah[idx] = (da >> 8) as u8;
                    p_al[idx] = da as u8;
                }
            }
            FILTER_PGD16
        }
        (1, 2) => {
            let (p_hi, p_lo) = out.split_at_mut(n);
            let mut prev = try_zeroed_vec(width, 0u16)?;
            for y in 0..rows {
                let row = &pixels[y * stride..][..width * 2];
                let base = y * width;
                for (x, b) in row.as_chunks::<2>().0.iter().enumerate() {
                    let v = u16::from_ne_bytes([b[0], b[1]]);
                    let d = v.wrapping_sub(prev[x]);
                    prev[x] = v;
                    p_hi[base + x] = (d >> 8) as u8;
                    p_lo[base + x] = d as u8;
                }
            }
            FILTER_PGD16
        }
        _ => {
            for y in 0..rows {
                let row = &pixels[y * stride..][..width * bpp];
                registry::copy_wire_le_row(
                    &mut out[y * width * bpp..(y + 1) * width * bpp],
                    row,
                    sample.bytes(),
                );
            }
            FILTER_RAW
        }
    };
    Ok(id)
}

// =============================================================================
// Fused Single-Pass SIMD Inverse Planar Green-Delta Filters (Decode)
// =============================================================================

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
/// 16-pixel planar (R, G, B) -> 48-byte packed RGB8 shuffle masks (`0x80` = zero byte).
/// Works identically for AVX2 `pshufb`, NEON `vqtbl1q_u8`, and WASM128 `u8x16_swizzle` (`>= 16` outputs 0).
pub(crate) const SHUF_R0: [u8; 16] = [
    0, 0x80, 0x80, 1, 0x80, 0x80, 2, 0x80, 0x80, 3, 0x80, 0x80, 4, 0x80, 0x80, 5,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_G0: [u8; 16] = [
    0x80, 0, 0x80, 0x80, 1, 0x80, 0x80, 2, 0x80, 0x80, 3, 0x80, 0x80, 4, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_B0: [u8; 16] = [
    0x80, 0x80, 0, 0x80, 0x80, 1, 0x80, 0x80, 2, 0x80, 0x80, 3, 0x80, 0x80, 4, 0x80,
];

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_R1: [u8; 16] = [
    0x80, 0x80, 6, 0x80, 0x80, 7, 0x80, 0x80, 8, 0x80, 0x80, 9, 0x80, 0x80, 10, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_G1: [u8; 16] = [
    5, 0x80, 0x80, 6, 0x80, 0x80, 7, 0x80, 0x80, 8, 0x80, 0x80, 9, 0x80, 0x80, 10,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_B1: [u8; 16] = [
    0x80, 5, 0x80, 0x80, 6, 0x80, 0x80, 7, 0x80, 0x80, 8, 0x80, 0x80, 9, 0x80, 0x80,
];

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_R2: [u8; 16] = [
    0x80, 11, 0x80, 0x80, 12, 0x80, 0x80, 13, 0x80, 0x80, 14, 0x80, 0x80, 15, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_G2: [u8; 16] = [
    0x80, 0x80, 11, 0x80, 0x80, 12, 0x80, 0x80, 13, 0x80, 0x80, 14, 0x80, 0x80, 15, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) const SHUF_B2: [u8; 16] = [
    10, 0x80, 0x80, 11, 0x80, 0x80, 12, 0x80, 0x80, 13, 0x80, 0x80, 14, 0x80, 0x80, 15,
];

/// 8-pixel planar u16 (R, G, B) -> 48-byte packed RGB16 LE shuffle masks (`0x80` = zero byte).
/// Works identically for AVX2 `pshufb`, NEON `vqtbl1q_u8`, and WASM128 `u8x16_swizzle`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_R0: [u8; 16] = [
    0, 1, 0x80, 0x80, 0x80, 0x80, 2, 3, 0x80, 0x80, 0x80, 0x80, 4, 5, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_G0: [u8; 16] = [
    0x80, 0x80, 0, 1, 0x80, 0x80, 0x80, 0x80, 2, 3, 0x80, 0x80, 0x80, 0x80, 4, 5,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_B0: [u8; 16] = [
    0x80, 0x80, 0x80, 0x80, 0, 1, 0x80, 0x80, 0x80, 0x80, 2, 3, 0x80, 0x80, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_R1: [u8; 16] = [
    0x80, 0x80, 6, 7, 0x80, 0x80, 0x80, 0x80, 8, 9, 0x80, 0x80, 0x80, 0x80, 10, 11,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_G1: [u8; 16] = [
    0x80, 0x80, 0x80, 0x80, 6, 7, 0x80, 0x80, 0x80, 0x80, 8, 9, 0x80, 0x80, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_B1: [u8; 16] = [
    4, 5, 0x80, 0x80, 0x80, 0x80, 6, 7, 0x80, 0x80, 0x80, 0x80, 8, 9, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_R2: [u8; 16] = [
    0x80, 0x80, 0x80, 0x80, 12, 13, 0x80, 0x80, 0x80, 0x80, 14, 15, 0x80, 0x80, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_G2: [u8; 16] = [
    10, 11, 0x80, 0x80, 0x80, 0x80, 12, 13, 0x80, 0x80, 0x80, 0x80, 14, 15, 0x80, 0x80,
];
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const SHUF16_B2: [u8; 16] = [
    0x80, 0x80, 10, 11, 0x80, 0x80, 0x80, 0x80, 12, 13, 0x80, 0x80, 0x80, 0x80, 14, 15,
];

#[attune(wrap, import_intrinsics)]
fn pgd_rgb8_row_v3(
    _t: X64V3Token,
    g_row: &[u8],
    r_row: &[u8],
    b_row: &[u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
    out: &mut [u8],
) {
    let w = g_row.len();
    let dup256 = |m: &[u8; 16]| -> __m256i {
        let a = _mm_loadu_si128(m);
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), a)
    };
    let (mr0, mg0, mb0) = (dup256(&SHUF_R0), dup256(&SHUF_G0), dup256(&SHUF_B0));
    let (mr1, mg1, mb1) = (dup256(&SHUF_R1), dup256(&SHUF_G1), dup256(&SHUF_B1));
    let (mr2, mg2, mb2) = (dup256(&SHUF_R2), dup256(&SHUF_G2), dup256(&SHUF_B2));

    let mut x = 0usize;
    while x + 32 <= w {
        let g_in: &[u8; 32] = g_row[x..x + 32].try_into().unwrap();
        let r_in: &[u8; 32] = r_row[x..x + 32].try_into().unwrap();
        let b_in: &[u8; 32] = b_row[x..x + 32].try_into().unwrap();
        let pg_s: &mut [u8; 32] = (&mut pg[x..x + 32]).try_into().unwrap();
        let pr_s: &mut [u8; 32] = (&mut pr[x..x + 32]).try_into().unwrap();
        let pb_s: &mut [u8; 32] = (&mut pb[x..x + 32]).try_into().unwrap();

        let gv = _mm256_add_epi8(_mm256_loadu_si256(pg_s), _mm256_loadu_si256(g_in));
        let drv = _mm256_add_epi8(_mm256_loadu_si256(pr_s), _mm256_loadu_si256(r_in));
        let dbv = _mm256_add_epi8(_mm256_loadu_si256(pb_s), _mm256_loadu_si256(b_in));
        _mm256_storeu_si256(pg_s, gv);
        _mm256_storeu_si256(pr_s, drv);
        _mm256_storeu_si256(pb_s, dbv);

        let rv = _mm256_add_epi8(drv, gv);
        let bv = _mm256_add_epi8(dbv, gv);

        let o0 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr0), _mm256_shuffle_epi8(gv, mg0)),
            _mm256_shuffle_epi8(bv, mb0),
        );
        let o1 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr1), _mm256_shuffle_epi8(gv, mg1)),
            _mm256_shuffle_epi8(bv, mb1),
        );
        let o2 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr2), _mm256_shuffle_epi8(gv, mg2)),
            _mm256_shuffle_epi8(bv, mb2),
        );

        let ob = x * 3;
        let dst96: &mut [u8; 96] = (&mut out[ob..ob + 96]).try_into().unwrap();
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[0..16]).try_into().unwrap(),
            _mm256_castsi256_si128(o0),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[16..32]).try_into().unwrap(),
            _mm256_castsi256_si128(o1),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[32..48]).try_into().unwrap(),
            _mm256_castsi256_si128(o2),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[48..64]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(o0),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[64..80]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(o1),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[80..96]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(o2),
        );
        x += 32;
    }
    while x < w {
        let g = pg[x].wrapping_add(g_row[x]);
        let dr = pr[x].wrapping_add(r_row[x]);
        let db = pb[x].wrapping_add(b_row[x]);
        pg[x] = g;
        pr[x] = dr;
        pb[x] = db;
        out[3 * x] = dr.wrapping_add(g);
        out[3 * x + 1] = g;
        out[3 * x + 2] = db.wrapping_add(g);
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
fn pgd_rgb8_row_neon(
    _t: NeonToken,
    g_row: &[u8],
    r_row: &[u8],
    b_row: &[u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
    out: &mut [u8],
) {
    let w = g_row.len();
    let (mr0, mg0, mb0) = (vld1q_u8(&SHUF_R0), vld1q_u8(&SHUF_G0), vld1q_u8(&SHUF_B0));
    let (mr1, mg1, mb1) = (vld1q_u8(&SHUF_R1), vld1q_u8(&SHUF_G1), vld1q_u8(&SHUF_B1));
    let (mr2, mg2, mb2) = (vld1q_u8(&SHUF_R2), vld1q_u8(&SHUF_G2), vld1q_u8(&SHUF_B2));

    let mut x = 0usize;
    while x + 16 <= w {
        let g_in: &[u8; 16] = g_row[x..x + 16].try_into().unwrap();
        let r_in: &[u8; 16] = r_row[x..x + 16].try_into().unwrap();
        let b_in: &[u8; 16] = b_row[x..x + 16].try_into().unwrap();
        let pg_s: &mut [u8; 16] = (&mut pg[x..x + 16]).try_into().unwrap();
        let pr_s: &mut [u8; 16] = (&mut pr[x..x + 16]).try_into().unwrap();
        let pb_s: &mut [u8; 16] = (&mut pb[x..x + 16]).try_into().unwrap();

        let gv = vaddq_u8(vld1q_u8(pg_s), vld1q_u8(g_in));
        let drv = vaddq_u8(vld1q_u8(pr_s), vld1q_u8(r_in));
        let dbv = vaddq_u8(vld1q_u8(pb_s), vld1q_u8(b_in));
        vst1q_u8(pg_s, gv);
        vst1q_u8(pr_s, drv);
        vst1q_u8(pb_s, dbv);

        let rv = vaddq_u8(drv, gv);
        let bv = vaddq_u8(dbv, gv);

        let o0 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, mr0), vqtbl1q_u8(gv, mg0)),
            vqtbl1q_u8(bv, mb0),
        );
        let o1 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, mr1), vqtbl1q_u8(gv, mg1)),
            vqtbl1q_u8(bv, mb1),
        );
        let o2 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, mr2), vqtbl1q_u8(gv, mg2)),
            vqtbl1q_u8(bv, mb2),
        );

        let ob = x * 3;
        vst1q_u8((&mut out[ob..ob + 16]).try_into().unwrap(), o0);
        vst1q_u8((&mut out[ob + 16..ob + 32]).try_into().unwrap(), o1);
        vst1q_u8((&mut out[ob + 32..ob + 48]).try_into().unwrap(), o2);
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(g_row[x]);
        let dr = pr[x].wrapping_add(r_row[x]);
        let db = pb[x].wrapping_add(b_row[x]);
        pg[x] = g;
        pr[x] = dr;
        pb[x] = db;
        out[3 * x] = dr.wrapping_add(g);
        out[3 * x + 1] = g;
        out[3 * x + 2] = db.wrapping_add(g);
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
fn pgd_rgba8_row_v3(
    _t: X64V3Token,
    g_row: &[u8],
    r_row: &[u8],
    b_row: &[u8],
    a_row: &[u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
    pa: &mut [u8],
    out: &mut [u8],
) {
    let w = g_row.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let g_in: &[u8; 16] = g_row[x..x + 16].try_into().unwrap();
        let r_in: &[u8; 16] = r_row[x..x + 16].try_into().unwrap();
        let b_in: &[u8; 16] = b_row[x..x + 16].try_into().unwrap();
        let a_in: &[u8; 16] = a_row[x..x + 16].try_into().unwrap();
        let pg_s: &mut [u8; 16] = (&mut pg[x..x + 16]).try_into().unwrap();
        let pr_s: &mut [u8; 16] = (&mut pr[x..x + 16]).try_into().unwrap();
        let pb_s: &mut [u8; 16] = (&mut pb[x..x + 16]).try_into().unwrap();
        let pa_s: &mut [u8; 16] = (&mut pa[x..x + 16]).try_into().unwrap();

        let gv = _mm_add_epi8(_mm_loadu_si128(pg_s), _mm_loadu_si128(g_in));
        let drv = _mm_add_epi8(_mm_loadu_si128(pr_s), _mm_loadu_si128(r_in));
        let dbv = _mm_add_epi8(_mm_loadu_si128(pb_s), _mm_loadu_si128(b_in));
        let av = _mm_add_epi8(_mm_loadu_si128(pa_s), _mm_loadu_si128(a_in));
        _mm_storeu_si128(pg_s, gv);
        _mm_storeu_si128(pr_s, drv);
        _mm_storeu_si128(pb_s, dbv);
        _mm_storeu_si128(pa_s, av);

        let rv = _mm_add_epi8(drv, gv);
        let bv = _mm_add_epi8(dbv, gv);
        let rg_lo = _mm_unpacklo_epi8(rv, gv);
        let rg_hi = _mm_unpackhi_epi8(rv, gv);
        let ba_lo = _mm_unpacklo_epi8(bv, av);
        let ba_hi = _mm_unpackhi_epi8(bv, av);

        let ob = x * 4;
        _mm_storeu_si128::<[u8; 16]>(
            (&mut out[ob..ob + 16]).try_into().unwrap(),
            _mm_unpacklo_epi16(rg_lo, ba_lo),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut out[ob + 16..ob + 32]).try_into().unwrap(),
            _mm_unpackhi_epi16(rg_lo, ba_lo),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut out[ob + 32..ob + 48]).try_into().unwrap(),
            _mm_unpacklo_epi16(rg_hi, ba_hi),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut out[ob + 48..ob + 64]).try_into().unwrap(),
            _mm_unpackhi_epi16(rg_hi, ba_hi),
        );
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(g_row[x]);
        let dr = pr[x].wrapping_add(r_row[x]);
        let db = pb[x].wrapping_add(b_row[x]);
        let a = pa[x].wrapping_add(a_row[x]);
        pg[x] = g;
        pr[x] = dr;
        pb[x] = db;
        pa[x] = a;
        out[4 * x] = dr.wrapping_add(g);
        out[4 * x + 1] = g;
        out[4 * x + 2] = db.wrapping_add(g);
        out[4 * x + 3] = a;
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
fn pgd_rgba8_row_neon(
    _t: NeonToken,
    g_row: &[u8],
    r_row: &[u8],
    b_row: &[u8],
    a_row: &[u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
    pa: &mut [u8],
    out: &mut [u8],
) {
    let w = g_row.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let g_in: &[u8; 16] = g_row[x..x + 16].try_into().unwrap();
        let r_in: &[u8; 16] = r_row[x..x + 16].try_into().unwrap();
        let b_in: &[u8; 16] = b_row[x..x + 16].try_into().unwrap();
        let a_in: &[u8; 16] = a_row[x..x + 16].try_into().unwrap();
        let pg_s: &mut [u8; 16] = (&mut pg[x..x + 16]).try_into().unwrap();
        let pr_s: &mut [u8; 16] = (&mut pr[x..x + 16]).try_into().unwrap();
        let pb_s: &mut [u8; 16] = (&mut pb[x..x + 16]).try_into().unwrap();
        let pa_s: &mut [u8; 16] = (&mut pa[x..x + 16]).try_into().unwrap();

        let gv = vaddq_u8(vld1q_u8(pg_s), vld1q_u8(g_in));
        let drv = vaddq_u8(vld1q_u8(pr_s), vld1q_u8(r_in));
        let dbv = vaddq_u8(vld1q_u8(pb_s), vld1q_u8(b_in));
        let av = vaddq_u8(vld1q_u8(pa_s), vld1q_u8(a_in));
        vst1q_u8(pg_s, gv);
        vst1q_u8(pr_s, drv);
        vst1q_u8(pb_s, dbv);
        vst1q_u8(pa_s, av);

        let rv = vaddq_u8(drv, gv);
        let bv = vaddq_u8(dbv, gv);
        let rg0 = vreinterpretq_u16_u8(vzip1q_u8(rv, gv));
        let rg1 = vreinterpretq_u16_u8(vzip2q_u8(rv, gv));
        let ba0 = vreinterpretq_u16_u8(vzip1q_u8(bv, av));
        let ba1 = vreinterpretq_u16_u8(vzip2q_u8(bv, av));

        let ob = x * 4;
        vst1q_u8(
            (&mut out[ob..ob + 16]).try_into().unwrap(),
            vreinterpretq_u8_u16(vzip1q_u16(rg0, ba0)),
        );
        vst1q_u8(
            (&mut out[ob + 16..ob + 32]).try_into().unwrap(),
            vreinterpretq_u8_u16(vzip2q_u16(rg0, ba0)),
        );
        vst1q_u8(
            (&mut out[ob + 32..ob + 48]).try_into().unwrap(),
            vreinterpretq_u8_u16(vzip1q_u16(rg1, ba1)),
        );
        vst1q_u8(
            (&mut out[ob + 48..ob + 64]).try_into().unwrap(),
            vreinterpretq_u8_u16(vzip2q_u16(rg1, ba1)),
        );
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(g_row[x]);
        let dr = pr[x].wrapping_add(r_row[x]);
        let db = pb[x].wrapping_add(b_row[x]);
        let a = pa[x].wrapping_add(a_row[x]);
        pg[x] = g;
        pr[x] = dr;
        pb[x] = db;
        pa[x] = a;
        out[4 * x] = dr.wrapping_add(g);
        out[4 * x + 1] = g;
        out[4 * x + 2] = db.wrapping_add(g);
        out[4 * x + 3] = a;
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
fn vdelta_gray8_row_v3(_t: X64V3Token, src: &[u8], prev: &mut [u8], out: &mut [u8]) {
    let w = src.len();
    let mut x = 0usize;
    while x + 32 <= w {
        let s: &[u8; 32] = src[x..x + 32].try_into().unwrap();
        let p: &mut [u8; 32] = (&mut prev[x..x + 32]).try_into().unwrap();
        let d: &mut [u8; 32] = (&mut out[x..x + 32]).try_into().unwrap();
        let v = _mm256_add_epi8(_mm256_loadu_si256(p), _mm256_loadu_si256(s));
        _mm256_storeu_si256(p, v);
        _mm256_storeu_si256(d, v);
        x += 32;
    }
    while x < w {
        let v = prev[x].wrapping_add(src[x]);
        prev[x] = v;
        out[x] = v;
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
fn vdelta_gray8_row_neon(_t: NeonToken, src: &[u8], prev: &mut [u8], out: &mut [u8]) {
    let w = src.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let s: &[u8; 16] = src[x..x + 16].try_into().unwrap();
        let p: &mut [u8; 16] = (&mut prev[x..x + 16]).try_into().unwrap();
        let d: &mut [u8; 16] = (&mut out[x..x + 16]).try_into().unwrap();
        let v = vaddq_u8(vld1q_u8(p), vld1q_u8(s));
        vst1q_u8(p, v);
        vst1q_u8(d, v);
        x += 16;
    }
    while x < w {
        let v = prev[x].wrapping_add(src[x]);
        prev[x] = v;
        out[x] = v;
        x += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgb8_row_wasm(
    _t: Wasm128Token,
    g_row: &[u8],
    r_row: &[u8],
    b_row: &[u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
    out: &mut [u8],
) {
    let w = g_row.len();
    let (mr0, mg0, mb0) = (
        v128_load(&SHUF_R0),
        v128_load(&SHUF_G0),
        v128_load(&SHUF_B0),
    );
    let (mr1, mg1, mb1) = (
        v128_load(&SHUF_R1),
        v128_load(&SHUF_G1),
        v128_load(&SHUF_B1),
    );
    let (mr2, mg2, mb2) = (
        v128_load(&SHUF_R2),
        v128_load(&SHUF_G2),
        v128_load(&SHUF_B2),
    );

    let mut x = 0usize;
    while x + 16 <= w {
        let g_in: &[u8; 16] = g_row[x..x + 16].try_into().unwrap();
        let r_in: &[u8; 16] = r_row[x..x + 16].try_into().unwrap();
        let b_in: &[u8; 16] = b_row[x..x + 16].try_into().unwrap();
        let pg_s: &mut [u8; 16] = (&mut pg[x..x + 16]).try_into().unwrap();
        let pr_s: &mut [u8; 16] = (&mut pr[x..x + 16]).try_into().unwrap();
        let pb_s: &mut [u8; 16] = (&mut pb[x..x + 16]).try_into().unwrap();

        let gv = i8x16_add(v128_load(pg_s), v128_load(g_in));
        let drv = i8x16_add(v128_load(pr_s), v128_load(r_in));
        let dbv = i8x16_add(v128_load(pb_s), v128_load(b_in));
        v128_store(pg_s, gv);
        v128_store(pr_s, drv);
        v128_store(pb_s, dbv);

        let rv = i8x16_add(drv, gv);
        let bv = i8x16_add(dbv, gv);

        let o0 = v128_or(
            v128_or(u8x16_swizzle(rv, mr0), u8x16_swizzle(gv, mg0)),
            u8x16_swizzle(bv, mb0),
        );
        let o1 = v128_or(
            v128_or(u8x16_swizzle(rv, mr1), u8x16_swizzle(gv, mg1)),
            u8x16_swizzle(bv, mb1),
        );
        let o2 = v128_or(
            v128_or(u8x16_swizzle(rv, mr2), u8x16_swizzle(gv, mg2)),
            u8x16_swizzle(bv, mb2),
        );

        let ob = x * 3;
        v128_store::<[u8; 16]>((&mut out[ob..ob + 16]).try_into().unwrap(), o0);
        v128_store::<[u8; 16]>((&mut out[ob + 16..ob + 32]).try_into().unwrap(), o1);
        v128_store::<[u8; 16]>((&mut out[ob + 32..ob + 48]).try_into().unwrap(), o2);
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(g_row[x]);
        let dr = pr[x].wrapping_add(r_row[x]);
        let db = pb[x].wrapping_add(b_row[x]);
        pg[x] = g;
        pr[x] = dr;
        pb[x] = db;
        out[3 * x] = dr.wrapping_add(g);
        out[3 * x + 1] = g;
        out[3 * x + 2] = db.wrapping_add(g);
        x += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgba8_row_wasm(
    _t: Wasm128Token,
    g_row: &[u8],
    r_row: &[u8],
    b_row: &[u8],
    a_row: &[u8],
    pg: &mut [u8],
    pr: &mut [u8],
    pb: &mut [u8],
    pa: &mut [u8],
    out: &mut [u8],
) {
    let w = g_row.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let g_in: &[u8; 16] = g_row[x..x + 16].try_into().unwrap();
        let r_in: &[u8; 16] = r_row[x..x + 16].try_into().unwrap();
        let b_in: &[u8; 16] = b_row[x..x + 16].try_into().unwrap();
        let a_in: &[u8; 16] = a_row[x..x + 16].try_into().unwrap();
        let pg_s: &mut [u8; 16] = (&mut pg[x..x + 16]).try_into().unwrap();
        let pr_s: &mut [u8; 16] = (&mut pr[x..x + 16]).try_into().unwrap();
        let pb_s: &mut [u8; 16] = (&mut pb[x..x + 16]).try_into().unwrap();
        let pa_s: &mut [u8; 16] = (&mut pa[x..x + 16]).try_into().unwrap();

        let gv = i8x16_add(v128_load(pg_s), v128_load(g_in));
        let drv = i8x16_add(v128_load(pr_s), v128_load(r_in));
        let dbv = i8x16_add(v128_load(pb_s), v128_load(b_in));
        let av = i8x16_add(v128_load(pa_s), v128_load(a_in));
        v128_store(pg_s, gv);
        v128_store(pr_s, drv);
        v128_store(pb_s, dbv);
        v128_store(pa_s, av);

        let rv = i8x16_add(drv, gv);
        let bv = i8x16_add(dbv, gv);
        let rg0 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(rv, gv);
        let rg1 =
            u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(rv, gv);
        let ba0 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(bv, av);
        let ba1 =
            u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(bv, av);

        let ob = x * 4;
        v128_store::<[u8; 16]>(
            (&mut out[ob..ob + 16]).try_into().unwrap(),
            u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg0, ba0),
        );
        v128_store::<[u8; 16]>(
            (&mut out[ob + 16..ob + 32]).try_into().unwrap(),
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg0, ba0),
        );
        v128_store::<[u8; 16]>(
            (&mut out[ob + 32..ob + 48]).try_into().unwrap(),
            u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg1, ba1),
        );
        v128_store::<[u8; 16]>(
            (&mut out[ob + 48..ob + 64]).try_into().unwrap(),
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg1, ba1),
        );
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(g_row[x]);
        let dr = pr[x].wrapping_add(r_row[x]);
        let db = pb[x].wrapping_add(b_row[x]);
        let a = pa[x].wrapping_add(a_row[x]);
        pg[x] = g;
        pr[x] = dr;
        pb[x] = db;
        pa[x] = a;
        out[4 * x] = dr.wrapping_add(g);
        out[4 * x + 1] = g;
        out[4 * x + 2] = db.wrapping_add(g);
        out[4 * x + 3] = a;
        x += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
fn vdelta_gray8_row_wasm(_t: Wasm128Token, src: &[u8], prev: &mut [u8], out: &mut [u8]) {
    let w = src.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let s: &[u8; 16] = src[x..x + 16].try_into().unwrap();
        let p: &mut [u8; 16] = (&mut prev[x..x + 16]).try_into().unwrap();
        let d: &mut [u8; 16] = (&mut out[x..x + 16]).try_into().unwrap();
        let v = i8x16_add(v128_load(p), v128_load(s));
        v128_store(p, v);
        v128_store(d, v);
        x += 16;
    }
    while x < w {
        let v = prev[x].wrapping_add(src[x]);
        prev[x] = v;
        out[x] = v;
        x += 1;
    }
}

fn decode_pgd_rgb8(
    planes: &[u8],
    width: usize,
    rows: usize,
    output: &mut [u8],
    stride: usize,
    prev8: &mut Vec<u8>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let n = width * rows;
    let gp = &planes[..n];
    let rp = &planes[n..2 * n];
    let bp = &planes[2 * n..3 * n];
    registry::ensure_zeroed(prev8, width * 3, 0)?;
    let (pg, rest) = prev8[..width * 3].split_at_mut(width);
    let (pr, pb) = rest.split_at_mut(width);

    #[cfg(target_arch = "x86_64")]
    let v3 = archmage::X64V3Token::summon();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let neon = archmage::NeonToken::summon();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm = archmage::Wasm128Token::summon();

    for y in 0..rows {
        check_row()?;
        let g_row = &gp[y * width..(y + 1) * width];
        let r_row = &rp[y * width..(y + 1) * width];
        let b_row = &bp[y * width..(y + 1) * width];
        let out = &mut output[y * stride..][..width * 3];

        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = v3 {
            pgd_rgb8_row_v3(tok, g_row, r_row, b_row, pg, pr, pb, out);
            continue;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = neon {
            pgd_rgb8_row_neon(tok, g_row, r_row, b_row, pg, pr, pb, out);
            continue;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = wasm {
            pgd_rgb8_row_wasm(tok, g_row, r_row, b_row, pg, pr, pb, out);
            continue;
        }
        for x in 0..width {
            let g = pg[x].wrapping_add(g_row[x]);
            let dr = pr[x].wrapping_add(r_row[x]);
            let db = pb[x].wrapping_add(b_row[x]);
            pg[x] = g;
            pr[x] = dr;
            pb[x] = db;
            out[3 * x] = dr.wrapping_add(g);
            out[3 * x + 1] = g;
            out[3 * x + 2] = db.wrapping_add(g);
        }
    }
    Ok(())
}

fn decode_pgd_rgba8(
    planes: &[u8],
    width: usize,
    rows: usize,
    output: &mut [u8],
    stride: usize,
    prev8: &mut Vec<u8>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let n = width * rows;
    let gp = &planes[..n];
    let rp = &planes[n..2 * n];
    let bp = &planes[2 * n..3 * n];
    let ap = &planes[3 * n..4 * n];
    registry::ensure_zeroed(prev8, width * 4, 0)?;
    let (pg, rest) = prev8[..width * 4].split_at_mut(width);
    let (pr, rest) = rest.split_at_mut(width);
    let (pb, pa) = rest.split_at_mut(width);

    #[cfg(target_arch = "x86_64")]
    let v3 = archmage::X64V3Token::summon();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let neon = archmage::NeonToken::summon();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm = archmage::Wasm128Token::summon();

    for y in 0..rows {
        check_row()?;
        let g_row = &gp[y * width..(y + 1) * width];
        let r_row = &rp[y * width..(y + 1) * width];
        let b_row = &bp[y * width..(y + 1) * width];
        let a_row = &ap[y * width..(y + 1) * width];
        let out = &mut output[y * stride..][..width * 4];

        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = v3 {
            pgd_rgba8_row_v3(tok, g_row, r_row, b_row, a_row, pg, pr, pb, pa, out);
            continue;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = neon {
            pgd_rgba8_row_neon(tok, g_row, r_row, b_row, a_row, pg, pr, pb, pa, out);
            continue;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = wasm {
            pgd_rgba8_row_wasm(tok, g_row, r_row, b_row, a_row, pg, pr, pb, pa, out);
            continue;
        }
        for x in 0..width {
            let g = pg[x].wrapping_add(g_row[x]);
            let dr = pr[x].wrapping_add(r_row[x]);
            let db = pb[x].wrapping_add(b_row[x]);
            let a = pa[x].wrapping_add(a_row[x]);
            pg[x] = g;
            pr[x] = dr;
            pb[x] = db;
            pa[x] = a;
            out[4 * x] = dr.wrapping_add(g);
            out[4 * x + 1] = g;
            out[4 * x + 2] = db.wrapping_add(g);
            out[4 * x + 3] = a;
        }
    }
    Ok(())
}

fn decode_vdelta_gray8(
    planes: &[u8],
    width: usize,
    rows: usize,
    output: &mut [u8],
    stride: usize,
    prev8: &mut Vec<u8>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    registry::ensure_zeroed(prev8, width, 0)?;
    let prev = &mut prev8[..width];

    #[cfg(target_arch = "x86_64")]
    let v3 = archmage::X64V3Token::summon();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let neon = archmage::NeonToken::summon();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm = archmage::Wasm128Token::summon();

    for y in 0..rows {
        check_row()?;
        let src = &planes[y * width..(y + 1) * width];
        let out = &mut output[y * stride..][..width];

        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = v3 {
            vdelta_gray8_row_v3(tok, src, prev, out);
            continue;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = neon {
            vdelta_gray8_row_neon(tok, src, prev, out);
            continue;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = wasm {
            vdelta_gray8_row_wasm(tok, src, prev, out);
            continue;
        }
        for x in 0..width {
            let v = prev[x].wrapping_add(src[x]);
            prev[x] = v;
            out[x] = v;
        }
    }
    Ok(())
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgb16_row_v3(
    _t: X64V3Token,
    gl: &[u8],
    gh: &[u8],
    rl: &[u8],
    rh: &[u8],
    bl: &[u8],
    bh: &[u8],
    pg: &mut [u16],
    pr: &mut [u16],
    pb: &mut [u16],
    out: &mut [u8],
) {
    let w = gl.len();
    let dup256 = |m: &[u8; 16]| -> __m256i {
        let a = _mm_loadu_si128(m);
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), a)
    };
    let (mr0, mg0, mb0) = (dup256(&SHUF16_R0), dup256(&SHUF16_G0), dup256(&SHUF16_B0));
    let (mr1, mg1, mb1) = (dup256(&SHUF16_R1), dup256(&SHUF16_G1), dup256(&SHUF16_B1));
    let (mr2, mg2, mb2) = (dup256(&SHUF16_R2), dup256(&SHUF16_G2), dup256(&SHUF16_B2));
    let pg_b: &mut [u8] = bytemuck::cast_slice_mut(pg);
    let pr_b: &mut [u8] = bytemuck::cast_slice_mut(pr);
    let pb_b: &mut [u8] = bytemuck::cast_slice_mut(pb);

    let mut x = 0usize;
    while x + 16 <= w {
        let gl16 = _mm_loadu_si128::<[u8; 16]>(gl[x..x + 16].try_into().unwrap());
        let gh16 = _mm_loadu_si128::<[u8; 16]>(gh[x..x + 16].try_into().unwrap());
        let rl16 = _mm_loadu_si128::<[u8; 16]>(rl[x..x + 16].try_into().unwrap());
        let rh16 = _mm_loadu_si128::<[u8; 16]>(rh[x..x + 16].try_into().unwrap());
        let bl16 = _mm_loadu_si128::<[u8; 16]>(bl[x..x + 16].try_into().unwrap());
        let bh16 = _mm_loadu_si128::<[u8; 16]>(bh[x..x + 16].try_into().unwrap());

        let dg = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(gl16, gh16)),
            _mm_unpackhi_epi8(gl16, gh16),
        );
        let dr = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(rl16, rh16)),
            _mm_unpackhi_epi8(rl16, rh16),
        );
        let db = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(bl16, bh16)),
            _mm_unpackhi_epi8(bl16, bh16),
        );

        let xb = x * 2;
        let pg_s: &mut [u8; 32] = (&mut pg_b[xb..xb + 32]).try_into().unwrap();
        let pr_s: &mut [u8; 32] = (&mut pr_b[xb..xb + 32]).try_into().unwrap();
        let pb_s: &mut [u8; 32] = (&mut pb_b[xb..xb + 32]).try_into().unwrap();

        let gv = _mm256_add_epi16(_mm256_loadu_si256(pg_s), dg);
        let drv = _mm256_add_epi16(_mm256_loadu_si256(pr_s), dr);
        let dbv = _mm256_add_epi16(_mm256_loadu_si256(pb_s), db);
        _mm256_storeu_si256(pg_s, gv);
        _mm256_storeu_si256(pr_s, drv);
        _mm256_storeu_si256(pb_s, dbv);

        let rv = _mm256_add_epi16(drv, gv);
        let bv = _mm256_add_epi16(dbv, gv);

        let o0 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr0), _mm256_shuffle_epi8(gv, mg0)),
            _mm256_shuffle_epi8(bv, mb0),
        );
        let o1 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr1), _mm256_shuffle_epi8(gv, mg1)),
            _mm256_shuffle_epi8(bv, mb1),
        );
        let o2 = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(rv, mr2), _mm256_shuffle_epi8(gv, mg2)),
            _mm256_shuffle_epi8(bv, mb2),
        );

        let ob = x * 6;
        let dst96: &mut [u8; 96] = (&mut out[ob..ob + 96]).try_into().unwrap();
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[0..16]).try_into().unwrap(),
            _mm256_castsi256_si128(o0),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[16..32]).try_into().unwrap(),
            _mm256_castsi256_si128(o1),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[32..48]).try_into().unwrap(),
            _mm256_castsi256_si128(o2),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[48..64]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(o0),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[64..80]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(o1),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst96[80..96]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(o2),
        );
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
        let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
        let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
        pg[x] = g;
        pr[x] = rg;
        pb[x] = bg;
        let r = rg.wrapping_add(g).to_ne_bytes();
        let gb = g.to_ne_bytes();
        let b = bg.wrapping_add(g).to_ne_bytes();
        let ob = x * 6;
        out[ob] = r[0];
        out[ob + 1] = r[1];
        out[ob + 2] = gb[0];
        out[ob + 3] = gb[1];
        out[ob + 4] = b[0];
        out[ob + 5] = b[1];
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgb16_row_neon(
    _t: NeonToken,
    gl: &[u8],
    gh: &[u8],
    rl: &[u8],
    rh: &[u8],
    bl: &[u8],
    bh: &[u8],
    pg: &mut [u16],
    pr: &mut [u16],
    pb: &mut [u16],
    out: &mut [u8],
) {
    let w = gl.len();
    let (mr0, mg0, mb0) = (
        vld1q_u8(&SHUF16_R0),
        vld1q_u8(&SHUF16_G0),
        vld1q_u8(&SHUF16_B0),
    );
    let (mr1, mg1, mb1) = (
        vld1q_u8(&SHUF16_R1),
        vld1q_u8(&SHUF16_G1),
        vld1q_u8(&SHUF16_B1),
    );
    let (mr2, mg2, mb2) = (
        vld1q_u8(&SHUF16_R2),
        vld1q_u8(&SHUF16_G2),
        vld1q_u8(&SHUF16_B2),
    );

    let mut x = 0usize;
    while x + 8 <= w {
        let gl8 = vld1_u8(gl[x..x + 8].try_into().unwrap());
        let gh8 = vld1_u8(gh[x..x + 8].try_into().unwrap());
        let rl8 = vld1_u8(rl[x..x + 8].try_into().unwrap());
        let rh8 = vld1_u8(rh[x..x + 8].try_into().unwrap());
        let bl8 = vld1_u8(bl[x..x + 8].try_into().unwrap());
        let bh8 = vld1_u8(bh[x..x + 8].try_into().unwrap());

        let dg = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(gl8, gl8), vcombine_u8(gh8, gh8)));
        let dr = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(rl8, rl8), vcombine_u8(rh8, rh8)));
        let db = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(bl8, bl8), vcombine_u8(bh8, bh8)));

        let pg_s: &mut [u16; 8] = (&mut pg[x..x + 8]).try_into().unwrap();
        let pr_s: &mut [u16; 8] = (&mut pr[x..x + 8]).try_into().unwrap();
        let pb_s: &mut [u16; 8] = (&mut pb[x..x + 8]).try_into().unwrap();

        let gv = vaddq_u16(vld1q_u16(pg_s), dg);
        let drv = vaddq_u16(vld1q_u16(pr_s), dr);
        let dbv = vaddq_u16(vld1q_u16(pb_s), db);
        vst1q_u16(pg_s, gv);
        vst1q_u16(pr_s, drv);
        vst1q_u16(pb_s, dbv);

        let rv = vreinterpretq_u8_u16(vaddq_u16(drv, gv));
        let gb = vreinterpretq_u8_u16(gv);
        let bv = vreinterpretq_u8_u16(vaddq_u16(dbv, gv));

        let o0 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, mr0), vqtbl1q_u8(gb, mg0)),
            vqtbl1q_u8(bv, mb0),
        );
        let o1 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, mr1), vqtbl1q_u8(gb, mg1)),
            vqtbl1q_u8(bv, mb1),
        );
        let o2 = vorrq_u8(
            vorrq_u8(vqtbl1q_u8(rv, mr2), vqtbl1q_u8(gb, mg2)),
            vqtbl1q_u8(bv, mb2),
        );

        let ob = x * 6;
        vst1q_u8((&mut out[ob..ob + 16]).try_into().unwrap(), o0);
        vst1q_u8((&mut out[ob + 16..ob + 32]).try_into().unwrap(), o1);
        vst1q_u8((&mut out[ob + 32..ob + 48]).try_into().unwrap(), o2);
        x += 8;
    }
    while x < w {
        let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
        let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
        let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
        pg[x] = g;
        pr[x] = rg;
        pb[x] = bg;
        let r = rg.wrapping_add(g).to_ne_bytes();
        let gb = g.to_ne_bytes();
        let b = bg.wrapping_add(g).to_ne_bytes();
        let ob = x * 6;
        out[ob] = r[0];
        out[ob + 1] = r[1];
        out[ob + 2] = gb[0];
        out[ob + 3] = gb[1];
        out[ob + 4] = b[0];
        out[ob + 5] = b[1];
        x += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgb16_row_wasm(
    _t: Wasm128Token,
    gl: &[u8],
    gh: &[u8],
    rl: &[u8],
    rh: &[u8],
    bl: &[u8],
    bh: &[u8],
    pg: &mut [u16],
    pr: &mut [u16],
    pb: &mut [u16],
    out: &mut [u8],
) {
    let w = gl.len();
    let (mr0, mg0, mb0) = (
        v128_load(&SHUF16_R0),
        v128_load(&SHUF16_G0),
        v128_load(&SHUF16_B0),
    );
    let (mr1, mg1, mb1) = (
        v128_load(&SHUF16_R1),
        v128_load(&SHUF16_G1),
        v128_load(&SHUF16_B1),
    );
    let (mr2, mg2, mb2) = (
        v128_load(&SHUF16_R2),
        v128_load(&SHUF16_G2),
        v128_load(&SHUF16_B2),
    );
    let pg_b: &mut [u8] = bytemuck::cast_slice_mut(pg);
    let pr_b: &mut [u8] = bytemuck::cast_slice_mut(pr);
    let pb_b: &mut [u8] = bytemuck::cast_slice_mut(pb);

    let mut x = 0usize;
    while x + 16 <= w {
        let gl16 = v128_load::<[u8; 16]>(gl[x..x + 16].try_into().unwrap());
        let gh16 = v128_load::<[u8; 16]>(gh[x..x + 16].try_into().unwrap());
        let rl16 = v128_load::<[u8; 16]>(rl[x..x + 16].try_into().unwrap());
        let rh16 = v128_load::<[u8; 16]>(rh[x..x + 16].try_into().unwrap());
        let bl16 = v128_load::<[u8; 16]>(bl[x..x + 16].try_into().unwrap());
        let bh16 = v128_load::<[u8; 16]>(bh[x..x + 16].try_into().unwrap());

        let halves = [
            (
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(gl16, gh16),
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(rl16, rh16),
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(bl16, bh16),
                0usize,
            ),
            (
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    gl16, gh16,
                ),
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    rl16, rh16,
                ),
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    bl16, bh16,
                ),
                8usize,
            ),
        ];
        for (dg, dr, db, off) in halves {
            let xb = (x + off) * 2;
            let pg_s: &mut [u8; 16] = (&mut pg_b[xb..xb + 16]).try_into().unwrap();
            let pr_s: &mut [u8; 16] = (&mut pr_b[xb..xb + 16]).try_into().unwrap();
            let pb_s: &mut [u8; 16] = (&mut pb_b[xb..xb + 16]).try_into().unwrap();
            let gv = i16x8_add(v128_load(pg_s), dg);
            let drv = i16x8_add(v128_load(pr_s), dr);
            let dbv = i16x8_add(v128_load(pb_s), db);
            v128_store(pg_s, gv);
            v128_store(pr_s, drv);
            v128_store(pb_s, dbv);

            let rv = i16x8_add(drv, gv);
            let bv = i16x8_add(dbv, gv);
            let o0 = v128_or(
                v128_or(u8x16_swizzle(rv, mr0), u8x16_swizzle(gv, mg0)),
                u8x16_swizzle(bv, mb0),
            );
            let o1 = v128_or(
                v128_or(u8x16_swizzle(rv, mr1), u8x16_swizzle(gv, mg1)),
                u8x16_swizzle(bv, mb1),
            );
            let o2 = v128_or(
                v128_or(u8x16_swizzle(rv, mr2), u8x16_swizzle(gv, mg2)),
                u8x16_swizzle(bv, mb2),
            );
            let ob = (x + off) * 6;
            v128_store::<[u8; 16]>((&mut out[ob..ob + 16]).try_into().unwrap(), o0);
            v128_store::<[u8; 16]>((&mut out[ob + 16..ob + 32]).try_into().unwrap(), o1);
            v128_store::<[u8; 16]>((&mut out[ob + 32..ob + 48]).try_into().unwrap(), o2);
        }
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
        let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
        let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
        pg[x] = g;
        pr[x] = rg;
        pb[x] = bg;
        let r = rg.wrapping_add(g).to_ne_bytes();
        let gb = g.to_ne_bytes();
        let b = bg.wrapping_add(g).to_ne_bytes();
        let ob = x * 6;
        out[ob] = r[0];
        out[ob + 1] = r[1];
        out[ob + 2] = gb[0];
        out[ob + 3] = gb[1];
        out[ob + 4] = b[0];
        out[ob + 5] = b[1];
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgba16_row_v3(
    _t: X64V3Token,
    gl: &[u8],
    gh: &[u8],
    rl: &[u8],
    rh: &[u8],
    bl: &[u8],
    bh: &[u8],
    al: &[u8],
    ah: &[u8],
    pg: &mut [u16],
    pr: &mut [u16],
    pb: &mut [u16],
    pa: &mut [u16],
    out: &mut [u8],
) {
    let w = gl.len();
    let pg_b: &mut [u8] = bytemuck::cast_slice_mut(pg);
    let pr_b: &mut [u8] = bytemuck::cast_slice_mut(pr);
    let pb_b: &mut [u8] = bytemuck::cast_slice_mut(pb);
    let pa_b: &mut [u8] = bytemuck::cast_slice_mut(pa);

    let mut x = 0usize;
    while x + 16 <= w {
        let gl16 = _mm_loadu_si128::<[u8; 16]>(gl[x..x + 16].try_into().unwrap());
        let gh16 = _mm_loadu_si128::<[u8; 16]>(gh[x..x + 16].try_into().unwrap());
        let rl16 = _mm_loadu_si128::<[u8; 16]>(rl[x..x + 16].try_into().unwrap());
        let rh16 = _mm_loadu_si128::<[u8; 16]>(rh[x..x + 16].try_into().unwrap());
        let bl16 = _mm_loadu_si128::<[u8; 16]>(bl[x..x + 16].try_into().unwrap());
        let bh16 = _mm_loadu_si128::<[u8; 16]>(bh[x..x + 16].try_into().unwrap());
        let al16 = _mm_loadu_si128::<[u8; 16]>(al[x..x + 16].try_into().unwrap());
        let ah16 = _mm_loadu_si128::<[u8; 16]>(ah[x..x + 16].try_into().unwrap());

        let dg = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(gl16, gh16)),
            _mm_unpackhi_epi8(gl16, gh16),
        );
        let dr = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(rl16, rh16)),
            _mm_unpackhi_epi8(rl16, rh16),
        );
        let db = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(bl16, bh16)),
            _mm_unpackhi_epi8(bl16, bh16),
        );
        let da = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(al16, ah16)),
            _mm_unpackhi_epi8(al16, ah16),
        );

        let xb = x * 2;
        let pg_s: &mut [u8; 32] = (&mut pg_b[xb..xb + 32]).try_into().unwrap();
        let pr_s: &mut [u8; 32] = (&mut pr_b[xb..xb + 32]).try_into().unwrap();
        let pb_s: &mut [u8; 32] = (&mut pb_b[xb..xb + 32]).try_into().unwrap();
        let pa_s: &mut [u8; 32] = (&mut pa_b[xb..xb + 32]).try_into().unwrap();

        let gv = _mm256_add_epi16(_mm256_loadu_si256(pg_s), dg);
        let drv = _mm256_add_epi16(_mm256_loadu_si256(pr_s), dr);
        let dbv = _mm256_add_epi16(_mm256_loadu_si256(pb_s), db);
        let av = _mm256_add_epi16(_mm256_loadu_si256(pa_s), da);
        _mm256_storeu_si256(pg_s, gv);
        _mm256_storeu_si256(pr_s, drv);
        _mm256_storeu_si256(pb_s, dbv);
        _mm256_storeu_si256(pa_s, av);

        let rv = _mm256_add_epi16(drv, gv);
        let bv = _mm256_add_epi16(dbv, gv);
        let rg_lo = _mm256_unpacklo_epi16(rv, gv);
        let rg_hi = _mm256_unpackhi_epi16(rv, gv);
        let ba_lo = _mm256_unpacklo_epi16(bv, av);
        let ba_hi = _mm256_unpackhi_epi16(bv, av);

        let q0 = _mm256_unpacklo_epi32(rg_lo, ba_lo);
        let q1 = _mm256_unpackhi_epi32(rg_lo, ba_lo);
        let q2 = _mm256_unpacklo_epi32(rg_hi, ba_hi);
        let q3 = _mm256_unpackhi_epi32(rg_hi, ba_hi);

        let ob = x * 8;
        let dst: &mut [u8; 128] = (&mut out[ob..ob + 128]).try_into().unwrap();
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[0..16]).try_into().unwrap(),
            _mm256_castsi256_si128(q0),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[16..32]).try_into().unwrap(),
            _mm256_castsi256_si128(q1),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[32..48]).try_into().unwrap(),
            _mm256_castsi256_si128(q2),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[48..64]).try_into().unwrap(),
            _mm256_castsi256_si128(q3),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[64..80]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(q0),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[80..96]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(q1),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[96..112]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(q2),
        );
        _mm_storeu_si128::<[u8; 16]>(
            (&mut dst[112..128]).try_into().unwrap(),
            _mm256_extracti128_si256::<1>(q3),
        );
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
        let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
        let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
        let a = pa[x].wrapping_add(u16::from_le_bytes([al[x], ah[x]]));
        pg[x] = g;
        pr[x] = rg;
        pb[x] = bg;
        pa[x] = a;
        let r = rg.wrapping_add(g).to_ne_bytes();
        let gb = g.to_ne_bytes();
        let b = bg.wrapping_add(g).to_ne_bytes();
        let ab = a.to_ne_bytes();
        let ob = x * 8;
        out[ob] = r[0];
        out[ob + 1] = r[1];
        out[ob + 2] = gb[0];
        out[ob + 3] = gb[1];
        out[ob + 4] = b[0];
        out[ob + 5] = b[1];
        out[ob + 6] = ab[0];
        out[ob + 7] = ab[1];
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgba16_row_neon(
    _t: NeonToken,
    gl: &[u8],
    gh: &[u8],
    rl: &[u8],
    rh: &[u8],
    bl: &[u8],
    bh: &[u8],
    al: &[u8],
    ah: &[u8],
    pg: &mut [u16],
    pr: &mut [u16],
    pb: &mut [u16],
    pa: &mut [u16],
    out: &mut [u8],
) {
    let w = gl.len();
    let mut x = 0usize;
    while x + 8 <= w {
        let gl8 = vld1_u8(gl[x..x + 8].try_into().unwrap());
        let gh8 = vld1_u8(gh[x..x + 8].try_into().unwrap());
        let rl8 = vld1_u8(rl[x..x + 8].try_into().unwrap());
        let rh8 = vld1_u8(rh[x..x + 8].try_into().unwrap());
        let bl8 = vld1_u8(bl[x..x + 8].try_into().unwrap());
        let bh8 = vld1_u8(bh[x..x + 8].try_into().unwrap());
        let al8 = vld1_u8(al[x..x + 8].try_into().unwrap());
        let ah8 = vld1_u8(ah[x..x + 8].try_into().unwrap());

        let dg = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(gl8, gl8), vcombine_u8(gh8, gh8)));
        let dr = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(rl8, rl8), vcombine_u8(rh8, rh8)));
        let db = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(bl8, bl8), vcombine_u8(bh8, bh8)));
        let da = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(al8, al8), vcombine_u8(ah8, ah8)));

        let pg_s: &mut [u16; 8] = (&mut pg[x..x + 8]).try_into().unwrap();
        let pr_s: &mut [u16; 8] = (&mut pr[x..x + 8]).try_into().unwrap();
        let pb_s: &mut [u16; 8] = (&mut pb[x..x + 8]).try_into().unwrap();
        let pa_s: &mut [u16; 8] = (&mut pa[x..x + 8]).try_into().unwrap();

        let gv = vaddq_u16(vld1q_u16(pg_s), dg);
        let drv = vaddq_u16(vld1q_u16(pr_s), dr);
        let dbv = vaddq_u16(vld1q_u16(pb_s), db);
        let av = vaddq_u16(vld1q_u16(pa_s), da);
        vst1q_u16(pg_s, gv);
        vst1q_u16(pr_s, drv);
        vst1q_u16(pb_s, dbv);
        vst1q_u16(pa_s, av);

        let rv = vaddq_u16(drv, gv);
        let bv = vaddq_u16(dbv, gv);
        let rg0 = vreinterpretq_u32_u16(vzip1q_u16(rv, gv));
        let rg1 = vreinterpretq_u32_u16(vzip2q_u16(rv, gv));
        let ba0 = vreinterpretq_u32_u16(vzip1q_u16(bv, av));
        let ba1 = vreinterpretq_u32_u16(vzip2q_u16(bv, av));

        let ob = x * 8;
        vst1q_u8(
            (&mut out[ob..ob + 16]).try_into().unwrap(),
            vreinterpretq_u8_u32(vzip1q_u32(rg0, ba0)),
        );
        vst1q_u8(
            (&mut out[ob + 16..ob + 32]).try_into().unwrap(),
            vreinterpretq_u8_u32(vzip2q_u32(rg0, ba0)),
        );
        vst1q_u8(
            (&mut out[ob + 32..ob + 48]).try_into().unwrap(),
            vreinterpretq_u8_u32(vzip1q_u32(rg1, ba1)),
        );
        vst1q_u8(
            (&mut out[ob + 48..ob + 64]).try_into().unwrap(),
            vreinterpretq_u8_u32(vzip2q_u32(rg1, ba1)),
        );
        x += 8;
    }
    while x < w {
        let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
        let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
        let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
        let a = pa[x].wrapping_add(u16::from_le_bytes([al[x], ah[x]]));
        pg[x] = g;
        pr[x] = rg;
        pb[x] = bg;
        pa[x] = a;
        let r = rg.wrapping_add(g).to_ne_bytes();
        let gb = g.to_ne_bytes();
        let b = bg.wrapping_add(g).to_ne_bytes();
        let ab = a.to_ne_bytes();
        let ob = x * 8;
        out[ob] = r[0];
        out[ob + 1] = r[1];
        out[ob + 2] = gb[0];
        out[ob + 3] = gb[1];
        out[ob + 4] = b[0];
        out[ob + 5] = b[1];
        out[ob + 6] = ab[0];
        out[ob + 7] = ab[1];
        x += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn pgd_rgba16_row_wasm(
    _t: Wasm128Token,
    gl: &[u8],
    gh: &[u8],
    rl: &[u8],
    rh: &[u8],
    bl: &[u8],
    bh: &[u8],
    al: &[u8],
    ah: &[u8],
    pg: &mut [u16],
    pr: &mut [u16],
    pb: &mut [u16],
    pa: &mut [u16],
    out: &mut [u8],
) {
    let w = gl.len();
    let pg_b: &mut [u8] = bytemuck::cast_slice_mut(pg);
    let pr_b: &mut [u8] = bytemuck::cast_slice_mut(pr);
    let pb_b: &mut [u8] = bytemuck::cast_slice_mut(pb);
    let pa_b: &mut [u8] = bytemuck::cast_slice_mut(pa);

    let mut x = 0usize;
    while x + 16 <= w {
        let gl16 = v128_load::<[u8; 16]>(gl[x..x + 16].try_into().unwrap());
        let gh16 = v128_load::<[u8; 16]>(gh[x..x + 16].try_into().unwrap());
        let rl16 = v128_load::<[u8; 16]>(rl[x..x + 16].try_into().unwrap());
        let rh16 = v128_load::<[u8; 16]>(rh[x..x + 16].try_into().unwrap());
        let bl16 = v128_load::<[u8; 16]>(bl[x..x + 16].try_into().unwrap());
        let bh16 = v128_load::<[u8; 16]>(bh[x..x + 16].try_into().unwrap());
        let al16 = v128_load::<[u8; 16]>(al[x..x + 16].try_into().unwrap());
        let ah16 = v128_load::<[u8; 16]>(ah[x..x + 16].try_into().unwrap());

        let halves = [
            (
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(gl16, gh16),
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(rl16, rh16),
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(bl16, bh16),
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(al16, ah16),
                0usize,
            ),
            (
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    gl16, gh16,
                ),
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    rl16, rh16,
                ),
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    bl16, bh16,
                ),
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    al16, ah16,
                ),
                8usize,
            ),
        ];
        for (dg, dr, db, da, off) in halves {
            let xb = (x + off) * 2;
            let pg_s: &mut [u8; 16] = (&mut pg_b[xb..xb + 16]).try_into().unwrap();
            let pr_s: &mut [u8; 16] = (&mut pr_b[xb..xb + 16]).try_into().unwrap();
            let pb_s: &mut [u8; 16] = (&mut pb_b[xb..xb + 16]).try_into().unwrap();
            let pa_s: &mut [u8; 16] = (&mut pa_b[xb..xb + 16]).try_into().unwrap();
            let gv = i16x8_add(v128_load(pg_s), dg);
            let drv = i16x8_add(v128_load(pr_s), dr);
            let dbv = i16x8_add(v128_load(pb_s), db);
            let av = i16x8_add(v128_load(pa_s), da);
            v128_store(pg_s, gv);
            v128_store(pr_s, drv);
            v128_store(pb_s, dbv);
            v128_store(pa_s, av);

            let rv = i16x8_add(drv, gv);
            let bv = i16x8_add(dbv, gv);
            let rg0 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rv, gv);
            let rg1 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rv, gv);
            let ba0 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(bv, av);
            let ba1 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(bv, av);

            let ob = (x + off) * 8;
            v128_store::<[u8; 16]>(
                (&mut out[ob..ob + 16]).try_into().unwrap(),
                u32x4_shuffle::<0, 4, 1, 5>(rg0, ba0),
            );
            v128_store::<[u8; 16]>(
                (&mut out[ob + 16..ob + 32]).try_into().unwrap(),
                u32x4_shuffle::<2, 6, 3, 7>(rg0, ba0),
            );
            v128_store::<[u8; 16]>(
                (&mut out[ob + 32..ob + 48]).try_into().unwrap(),
                u32x4_shuffle::<0, 4, 1, 5>(rg1, ba1),
            );
            v128_store::<[u8; 16]>(
                (&mut out[ob + 48..ob + 64]).try_into().unwrap(),
                u32x4_shuffle::<2, 6, 3, 7>(rg1, ba1),
            );
        }
        x += 16;
    }
    while x < w {
        let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
        let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
        let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
        let a = pa[x].wrapping_add(u16::from_le_bytes([al[x], ah[x]]));
        pg[x] = g;
        pr[x] = rg;
        pb[x] = bg;
        pa[x] = a;
        let r = rg.wrapping_add(g).to_ne_bytes();
        let gb = g.to_ne_bytes();
        let b = bg.wrapping_add(g).to_ne_bytes();
        let ab = a.to_ne_bytes();
        let ob = x * 8;
        out[ob] = r[0];
        out[ob + 1] = r[1];
        out[ob + 2] = gb[0];
        out[ob + 3] = gb[1];
        out[ob + 4] = b[0];
        out[ob + 5] = b[1];
        out[ob + 6] = ab[0];
        out[ob + 7] = ab[1];
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
fn split16_gray_row_v3(_t: X64V3Token, lo: &[u8], hi: &[u8], prev: &mut [u16], out: &mut [u8]) {
    let w = lo.len();
    let prev_b: &mut [u8] = bytemuck::cast_slice_mut(prev);
    let mut x = 0usize;
    while x + 16 <= w {
        let l16 = _mm_loadu_si128::<[u8; 16]>(lo[x..x + 16].try_into().unwrap());
        let h16 = _mm_loadu_si128::<[u8; 16]>(hi[x..x + 16].try_into().unwrap());
        let d = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(l16, h16)),
            _mm_unpackhi_epi8(l16, h16),
        );
        let xb = x * 2;
        let p_s: &mut [u8; 32] = (&mut prev_b[xb..xb + 32]).try_into().unwrap();
        let o_s: &mut [u8; 32] = (&mut out[xb..xb + 32]).try_into().unwrap();
        let v = _mm256_add_epi16(_mm256_loadu_si256(p_s), d);
        _mm256_storeu_si256(p_s, v);
        _mm256_storeu_si256(o_s, v);
        x += 16;
    }
    while x < w {
        let v = prev[x].wrapping_add(u16::from_le_bytes([lo[x], hi[x]]));
        prev[x] = v;
        let b = v.to_ne_bytes();
        out[x * 2] = b[0];
        out[x * 2 + 1] = b[1];
        x += 1;
    }
}

#[attune(wrap, import_intrinsics)]
fn split16_gray_row_neon(_t: NeonToken, lo: &[u8], hi: &[u8], prev: &mut [u16], out: &mut [u8]) {
    let w = lo.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let l16 = vld1q_u8(lo[x..x + 16].try_into().unwrap());
        let h16 = vld1q_u8(hi[x..x + 16].try_into().unwrap());
        let d0 = vreinterpretq_u16_u8(vzip1q_u8(l16, h16));
        let d1 = vreinterpretq_u16_u8(vzip2q_u8(l16, h16));
        let (p0_s, p1_s) = prev[x..x + 16].split_at_mut(8);
        let p0: &mut [u16; 8] = p0_s.try_into().unwrap();
        let p1: &mut [u16; 8] = p1_s.try_into().unwrap();
        let v0 = vaddq_u16(vld1q_u16(p0), d0);
        let v1 = vaddq_u16(vld1q_u16(p1), d1);
        vst1q_u16(p0, v0);
        vst1q_u16(p1, v1);
        let xb = x * 2;
        vst1q_u8(
            (&mut out[xb..xb + 16]).try_into().unwrap(),
            vreinterpretq_u8_u16(v0),
        );
        vst1q_u8(
            (&mut out[xb + 16..xb + 32]).try_into().unwrap(),
            vreinterpretq_u8_u16(v1),
        );
        x += 16;
    }
    while x < w {
        let v = prev[x].wrapping_add(u16::from_le_bytes([lo[x], hi[x]]));
        prev[x] = v;
        let b = v.to_ne_bytes();
        out[x * 2] = b[0];
        out[x * 2 + 1] = b[1];
        x += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
fn split16_gray_row_wasm(_t: Wasm128Token, lo: &[u8], hi: &[u8], prev: &mut [u16], out: &mut [u8]) {
    let w = lo.len();
    let prev_b: &mut [u8] = bytemuck::cast_slice_mut(prev);
    let mut x = 0usize;
    while x + 16 <= w {
        let l16 = v128_load::<[u8; 16]>(lo[x..x + 16].try_into().unwrap());
        let h16 = v128_load::<[u8; 16]>(hi[x..x + 16].try_into().unwrap());
        let d0 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(l16, h16);
        let d1 =
            u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(l16, h16);
        let xb = x * 2;
        let (p0_s, p1_s) = prev_b[xb..xb + 32].split_at_mut(16);
        let p0: &mut [u8; 16] = p0_s.try_into().unwrap();
        let p1: &mut [u8; 16] = p1_s.try_into().unwrap();
        let v0 = i16x8_add(v128_load(p0), d0);
        let v1 = i16x8_add(v128_load(p1), d1);
        v128_store(p0, v0);
        v128_store(p1, v1);
        v128_store::<[u8; 16]>((&mut out[xb..xb + 16]).try_into().unwrap(), v0);
        v128_store::<[u8; 16]>((&mut out[xb + 16..xb + 32]).try_into().unwrap(), v1);
        x += 16;
    }
    while x < w {
        let v = prev[x].wrapping_add(u16::from_le_bytes([lo[x], hi[x]]));
        prev[x] = v;
        let b = v.to_ne_bytes();
        out[x * 2] = b[0];
        out[x * 2 + 1] = b[1];
        x += 1;
    }
}

fn decode_pgd_rgb16(
    planes: &[u8],
    width: usize,
    rows: usize,
    output: &mut [u8],
    stride: usize,
    prev16: &mut Vec<u16>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let n = width * rows;
    let p_gh = &planes[..n];
    let p_rh = &planes[n..2 * n];
    let p_bh = &planes[2 * n..3 * n];
    let p_gl = &planes[3 * n..4 * n];
    let p_rl = &planes[4 * n..5 * n];
    let p_bl = &planes[5 * n..6 * n];
    registry::ensure_zeroed(prev16, width * 3, 0)?;
    let (pg, rest) = prev16[..width * 3].split_at_mut(width);
    let (pr, pb) = rest.split_at_mut(width);

    #[cfg(target_arch = "x86_64")]
    let v3 = (!crate::v1::force_scalar())
        .then(archmage::X64V3Token::summon)
        .flatten();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let neon = (!crate::v1::force_scalar())
        .then(archmage::NeonToken::summon)
        .flatten();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm = (!crate::v1::force_scalar())
        .then(archmage::Wasm128Token::summon)
        .flatten();

    for y in 0..rows {
        check_row()?;
        let base = y * width;
        let gh = &p_gh[base..base + width];
        let rh = &p_rh[base..base + width];
        let bh = &p_bh[base..base + width];
        let gl = &p_gl[base..base + width];
        let rl = &p_rl[base..base + width];
        let bl = &p_bl[base..base + width];
        let out_row = &mut output[y * stride..][..width * 6];
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = v3 {
            pgd_rgb16_row_v3(tok, gl, gh, rl, rh, bl, bh, pg, pr, pb, out_row);
            continue;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = neon {
            pgd_rgb16_row_neon(tok, gl, gh, rl, rh, bl, bh, pg, pr, pb, out_row);
            continue;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = wasm {
            pgd_rgb16_row_wasm(tok, gl, gh, rl, rh, bl, bh, pg, pr, pb, out_row);
            continue;
        }
        for (x, dst) in out_row.as_chunks_mut::<6>().0.iter_mut().enumerate() {
            let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
            let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
            let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
            pg[x] = g;
            pr[x] = rg;
            pb[x] = bg;
            let r = rg.wrapping_add(g).to_ne_bytes();
            let gb = g.to_ne_bytes();
            let b = bg.wrapping_add(g).to_ne_bytes();
            dst[0] = r[0];
            dst[1] = r[1];
            dst[2] = gb[0];
            dst[3] = gb[1];
            dst[4] = b[0];
            dst[5] = b[1];
        }
    }
    Ok(())
}

fn decode_pgd_rgba16(
    planes: &[u8],
    width: usize,
    rows: usize,
    output: &mut [u8],
    stride: usize,
    prev16: &mut Vec<u16>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let n = width * rows;
    let p_gh = &planes[..n];
    let p_rh = &planes[n..2 * n];
    let p_bh = &planes[2 * n..3 * n];
    let p_ah = &planes[3 * n..4 * n];
    let p_gl = &planes[4 * n..5 * n];
    let p_rl = &planes[5 * n..6 * n];
    let p_bl = &planes[6 * n..7 * n];
    let p_al = &planes[7 * n..8 * n];
    registry::ensure_zeroed(prev16, width * 4, 0)?;
    let (pg, rest) = prev16[..width * 4].split_at_mut(width);
    let (pr, rest) = rest.split_at_mut(width);
    let (pb, pa) = rest.split_at_mut(width);

    #[cfg(target_arch = "x86_64")]
    let v3 = (!crate::v1::force_scalar())
        .then(archmage::X64V3Token::summon)
        .flatten();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let neon = (!crate::v1::force_scalar())
        .then(archmage::NeonToken::summon)
        .flatten();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm = (!crate::v1::force_scalar())
        .then(archmage::Wasm128Token::summon)
        .flatten();

    for y in 0..rows {
        check_row()?;
        let base = y * width;
        let gh = &p_gh[base..base + width];
        let rh = &p_rh[base..base + width];
        let bh = &p_bh[base..base + width];
        let ah = &p_ah[base..base + width];
        let gl = &p_gl[base..base + width];
        let rl = &p_rl[base..base + width];
        let bl = &p_bl[base..base + width];
        let al = &p_al[base..base + width];
        let out_row = &mut output[y * stride..][..width * 8];
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = v3 {
            pgd_rgba16_row_v3(tok, gl, gh, rl, rh, bl, bh, al, ah, pg, pr, pb, pa, out_row);
            continue;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = neon {
            pgd_rgba16_row_neon(tok, gl, gh, rl, rh, bl, bh, al, ah, pg, pr, pb, pa, out_row);
            continue;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = wasm {
            pgd_rgba16_row_wasm(tok, gl, gh, rl, rh, bl, bh, al, ah, pg, pr, pb, pa, out_row);
            continue;
        }
        for (x, dst) in out_row.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let g = pg[x].wrapping_add(u16::from_le_bytes([gl[x], gh[x]]));
            let rg = pr[x].wrapping_add(u16::from_le_bytes([rl[x], rh[x]]));
            let bg = pb[x].wrapping_add(u16::from_le_bytes([bl[x], bh[x]]));
            let a = pa[x].wrapping_add(u16::from_le_bytes([al[x], ah[x]]));
            pg[x] = g;
            pr[x] = rg;
            pb[x] = bg;
            pa[x] = a;
            let r = rg.wrapping_add(g).to_ne_bytes();
            let gb = g.to_ne_bytes();
            let b = bg.wrapping_add(g).to_ne_bytes();
            let ab = a.to_ne_bytes();
            dst[0] = r[0];
            dst[1] = r[1];
            dst[2] = gb[0];
            dst[3] = gb[1];
            dst[4] = b[0];
            dst[5] = b[1];
            dst[6] = ab[0];
            dst[7] = ab[1];
        }
    }
    Ok(())
}

fn decode_split16_gray(
    planes: &[u8],
    width: usize,
    rows: usize,
    output: &mut [u8],
    stride: usize,
    prev16: &mut Vec<u16>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let n = width * rows;
    let p_hi = &planes[..n];
    let p_lo = &planes[n..2 * n];
    registry::ensure_zeroed(prev16, width, 0)?;
    let prev = &mut prev16[..width];

    #[cfg(target_arch = "x86_64")]
    let v3 = (!crate::v1::force_scalar())
        .then(archmage::X64V3Token::summon)
        .flatten();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let neon = (!crate::v1::force_scalar())
        .then(archmage::NeonToken::summon)
        .flatten();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let wasm = (!crate::v1::force_scalar())
        .then(archmage::Wasm128Token::summon)
        .flatten();

    for y in 0..rows {
        check_row()?;
        let base = y * width;
        let hi = &p_hi[base..base + width];
        let lo = &p_lo[base..base + width];
        let out_row = &mut output[y * stride..][..width * 2];
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = v3 {
            split16_gray_row_v3(tok, lo, hi, prev, out_row);
            continue;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = neon {
            split16_gray_row_neon(tok, lo, hi, prev, out_row);
            continue;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = wasm {
            split16_gray_row_wasm(tok, lo, hi, prev, out_row);
            continue;
        }
        for (x, dst) in out_row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let v = prev[x].wrapping_add(u16::from_le_bytes([lo[x], hi[x]]));
            prev[x] = v;
            let b = v.to_ne_bytes();
            dst[0] = b[0];
            dst[1] = b[1];
        }
    }
    Ok(())
}

// =============================================================================
// Group Decoder Entry Point
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group(
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    scratch: &mut FastLzScratch,
    inter: bool,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let bpp = channels.count() * sample.bytes();
    if !supports_format(channels, sample) || !group_fits(width, rows, bpp) {
        return Err(Error::TooLarge);
    }
    check_extent(width, rows, bpp, stride, output.len())?;

    let (&header, payload) = bytes.split_first().ok_or(BAD_FAST_LZ)?;
    let codec = header & METHOD_MASK;
    if !matches!(codec, MISA | MINLZ) {
        return Err(BAD_FAST_LZ);
    }
    let (spec, max_cap) = registry::admit(header, width, rows, channels, sample, inter)?;
    let capacity = if codec == MISA {
        let exact = usize::try_from(misa77::decompressed_size(payload).map_err(|_| BAD_FAST_LZ)?)
            .map_err(|_| BAD_FAST_LZ)?;
        if spec.expanded_len.is_some() {
            if exact > max_cap {
                return Err(BAD_FAST_LZ);
            }
            exact
        } else {
            if exact != max_cap {
                return Err(BAD_FAST_LZ);
            }
            max_cap
        }
    } else {
        max_cap
    };

    if scratch.raw.capacity() < capacity {
        scratch.raw = Vec::new();
        scratch
            .raw
            .try_reserve_exact(capacity)
            .map_err(|_| Error::TooLarge)?;
    }
    if scratch.raw.len() < capacity {
        scratch.raw.resize(capacity, 0);
    }
    let raw = &mut scratch.raw[..capacity];

    let written = if codec == MISA {
        let outcome = scratch
            .decompressor
            .decompress(payload, raw, misa77::Unstoppable)
            .map_err(|_| BAD_FAST_LZ)?;
        if outcome.input_consumed != payload.len() {
            return Err(BAD_FAST_LZ);
        }
        outcome.output_written
    } else {
        // Exactly one MinLZ v1.1 block whose decoded size is the filter body's size.
        scratch
            .minlz
            .decode_into(raw, payload)
            .map_err(|_| BAD_FAST_LZ)?
    };
    spec.reconstruct(
        &raw[..written],
        width,
        rows,
        channels,
        sample,
        output,
        stride,
        &mut scratch.filter,
        check_row,
    )
}

// =============================================================================
// Direct V4 encoder for MinLZ and misa77
// =============================================================================

#[cfg(feature = "encode")]
fn fits_memory_limit(
    info: &ImageInfo,
    rows: usize,
    columns: usize,
    limit: Option<crate::DecoderMemoryLimit>,
    mixed: bool,
) -> bool {
    let Some(limit) = limit else {
        return true;
    };
    let w = u128::from(info.width);
    let h = u128::from(info.height);
    let gw = if columns == 0 {
        w
    } else {
        (columns as u128).min(w)
    };
    let gh = (rows as u128).max(1).min(h);
    let units = h.div_ceil(gh) * w.div_ceil(gw);
    let workers = (limit.threads.max(1) as u128).min(units);
    let bpp = info.bytes_per_pixel() as u128;
    let Ok((mut worker_state, _)) = execution_cost(gw, gh, bpp) else {
        return false;
    };
    if mixed {
        let Ok((rans_bytes, _)) =
            nctx::execution_cost(gw, gh, info.channels.count(), info.sample.bytes())
        else {
            return false;
        };
        // A worker retains both scratch buffers when it alternates group tags.
        worker_state += rans_bytes;
    }
    let scheduling = 64 * h * w.div_ceil(gw) + 512 * units;
    let total = 32 * units + workers.saturating_mul(worker_state) + scheduling;
    total <= u128::from(limit.max_bytes)
}

#[cfg(feature = "encode")]
pub(super) fn estimated_filter_cost(data: &[u8]) -> u64 {
    if data.is_empty() {
        return 0;
    }
    let mut counts = [0u32; 256];
    for &b in data {
        counts[usize::from(b)] += 1;
    }
    let n = data.len() as f64;
    let mut bits = 0.0;
    for &count in &counts {
        if count != 0 {
            let c = f64::from(count);
            bits += c * libm::log2(n / c);
        }
    }
    // Keep a small exact-length term so literal-only filters cannot win merely
    // by spreading the same bytes into a lower-zero-order-entropy layout.
    (bits / 8.0) as u64 + (data.len() as u64).div_ceil(32)
}

/// Selects and runs the forward byte filter for one group according to `mode`.
///
/// - `Single`: runs only the format's natural filter directly.
/// - `SampledFast`: runs `[PGD, RAW, Palette, PaletteRowMix]` (RGB8) or
///   `[PGD, RAW, PaletteRowMix]` (RGBA8) on a centered 8-row strip (`<=1024`
///   px wide), scores each candidate by its actual `misa77` compressed strip
///   size (zero-order entropy fallback only when no compressor is supplied),
///   tracks the best palette-gated and best unconditional candidates separately
///   so a `>256`-color full group falls straight to the winning unconditional
///   filter (`RAW` or `PGD`), and runs only the winner on the full group.
/// - `SampledAll`: runs all admitted candidates on a centered 16-row strip
///   using zero-order cost estimates, then runs only the winner on the full
///   group.
/// - `FullSearch`: runs all admitted candidates on the full group and keeps
///   the lowest zero-order cost estimate.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_selected_filter(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    planar: bool,
    mode: FilterSelectionMode,
    pulse: &dyn Pulse,
    filtered: &mut Vec<u8>,
    trial: &mut Vec<u8>,
    winner: &mut Vec<u8>,
    probe_comp: Option<&mut misa77::Compressor>,
    probe_minlz: Option<&mut super::minlz::encode::Encoder>,
    probe_buf: &mut Vec<u8>,
) -> Result<u8, Error> {
    let allow_zstd = mode != FilterSelectionMode::Single;
    let mut candidates = registry::encode_candidates(channels, sample, planar, allow_zstd);
    let first = candidates
        .next()
        .ok_or(Error::InvalidInput("V4 fast-LZ filter selection"))?;

    if mode == FilterSelectionMode::SampledFast {
        let ids = registry::sampled_fast_candidates(channels, sample);
        if ids.is_empty() || rows < 16 || width < 8 {
            filtered.clear();
            first.forward(
                pixels, stride, width, rows, channels, sample, filtered, pulse,
            )?;
            return Ok(first.id);
        }

        let sh = 8usize;
        let sw = width.min(1024) & !7;
        let y0 = ((rows - sh) / 3) & !7;
        let x0 = ((width - sw) / 2) & !7;
        let bpp = channels.count() * sample.bytes();
        let sample_pixels = &pixels[y0 * stride + x0 * bpp..];
        let stop = PulseStop(pulse);
        let mut probe_comp = probe_comp;
        let mut probe_minlz = probe_minlz;
        let mut score_strip = |buf: &[u8]| -> Result<u64, Error> {
            if let Some(comp) = probe_comp.as_deref_mut() {
                let bound = comp.bound(buf.len());
                if probe_buf.capacity() < bound {
                    *probe_buf = Vec::new();
                    probe_buf
                        .try_reserve_exact(bound)
                        .map_err(|_| Error::TooLarge)?;
                }
                probe_buf.resize(bound, 0);
                Ok(comp
                    .compress(buf, &mut probe_buf[..bound], &stop)
                    .map_err(|e| match e {
                        misa77::CompressionError::Stopped(_) => Error::Cancelled,
                        misa77::CompressionError::AllocationFailed
                        | misa77::CompressionError::InputTooLarge => Error::TooLarge,
                        _ => Error::InvalidInput("V4 fast-LZ strip probe failed"),
                    })? as u64)
            } else if let Some(enc) = probe_minlz.as_deref_mut() {
                let reserve =
                    super::minlz::encode::encoded_reserve_len(buf.len()).ok_or(Error::TooLarge)?;
                probe_buf.clear();
                if probe_buf.capacity() < reserve {
                    *probe_buf = Vec::new();
                    probe_buf
                        .try_reserve_exact(reserve)
                        .map_err(|_| Error::TooLarge)?;
                }
                encode_minlz_block(
                    enc,
                    probe_buf,
                    buf,
                    super::minlz::encode::Level::SuperFast,
                    pulse,
                )?;
                Ok(probe_buf.len() as u64)
            } else {
                Ok(estimated_filter_cost(buf))
            }
        };

        // Fast path for non-RGB8/RGBA8 formats: only probe the natural filter
        // on the strip if zero-alloc structural screening finds constant, copy,
        // masked, or sparse byte planes.
        if ids == [FILTER_BYTE_PLANES_SMART] {
            trial.clear();
            if smart_planes::try_forward_smart_planes(
                sample_pixels,
                stride,
                sw,
                sh,
                channels,
                sample,
                trial,
                pulse,
            )? {
                let smart_cost = score_strip(trial)?;
                trial.clear();
                first.forward(
                    sample_pixels,
                    stride,
                    sw,
                    sh,
                    channels,
                    sample,
                    trial,
                    pulse,
                )?;
                let natural_cost = score_strip(trial)?;
                if smart_cost < natural_cost {
                    filtered.clear();
                    if smart_planes::try_forward_smart_planes(
                        pixels, stride, width, rows, channels, sample, filtered, pulse,
                    )? && filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES
                    {
                        return Ok(FILTER_BYTE_PLANES_SMART);
                    }
                }
            }
            filtered.clear();
            first.forward(
                pixels, stride, width, rows, channels, sample, filtered, pulse,
            )?;
            return Ok(first.id);
        }

        let mut best_pal: Option<(&registry::FilterSpec, u64)> = None;
        let mut best_span8: Option<(&registry::FilterSpec, u64)> = None;
        let mut best_smart: Option<(&registry::FilterSpec, u64)> = None;
        let mut best_uncond: (&registry::FilterSpec, u64) = (first, u64::MAX);
        let mut pal_failed = false;

        for &id in ids {
            let is_pal = matches!(id, FILTER_PALETTE | FILTER_PALETTE_ROWMIX);
            if is_pal && pal_failed {
                continue;
            }
            let Some(spec) = registry::lookup(id) else {
                continue;
            };
            pulse.check().map_err(|_| Error::Cancelled)?;
            trial.clear();
            if id == FILTER_SPAN8_SKIP {
                if !span8::try_forward_span8_skip_u8(
                    sample_pixels,
                    stride,
                    sw,
                    sh,
                    channels,
                    sample,
                    trial,
                    pulse,
                )? {
                    continue;
                }
            } else if id == FILTER_BYTE_PLANES_SMART {
                if !smart_planes::try_forward_smart_planes(
                    sample_pixels,
                    stride,
                    sw,
                    sh,
                    channels,
                    sample,
                    trial,
                    pulse,
                )? {
                    continue;
                }
            } else {
                match spec.forward(
                    sample_pixels,
                    stride,
                    sw,
                    sh,
                    channels,
                    sample,
                    trial,
                    pulse,
                ) {
                    Ok(()) => {}
                    Err(Error::InvalidInput(_)) => {
                        if is_pal {
                            pal_failed = true;
                        }
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
            let cost = score_strip(trial)?;
            if is_pal {
                if best_pal.is_none_or(|(_, c)| cost < c) {
                    best_pal = Some((spec, cost));
                }
            } else if id == FILTER_SPAN8_SKIP {
                best_span8 = Some((spec, cost));
            } else if id == FILTER_BYTE_PLANES_SMART {
                best_smart = Some((spec, cost));
            } else if cost < best_uncond.1 {
                best_uncond = (spec, cost);
            }
        }

        // Try content-gated winners (Palette, Span8Skip, BytePlanesSmart) in
        // ascending strip cost order when they beat every unconditional
        // candidate. If a gated winner declines the full group, fall through
        // to the next gated winner or `best_uncond`.
        let mut gated = [None, None, None];
        let mut gated_len = 0usize;
        for cand in [best_pal, best_span8, best_smart].into_iter().flatten() {
            if cand.1 < best_uncond.1 {
                gated[gated_len] = Some(cand);
                gated_len += 1;
            }
        }
        for i in 1..gated_len {
            let mut j = i;
            while j > 0 && gated[j].unwrap().1 < gated[j - 1].unwrap().1 {
                gated.swap(j, j - 1);
                j -= 1;
            }
        }
        for (spec, _) in gated[..gated_len].iter().flatten() {
            pulse.check().map_err(|_| Error::Cancelled)?;
            filtered.clear();
            if spec.id == FILTER_SPAN8_SKIP {
                if span8::try_forward_span8_skip_u8(
                    pixels, stride, width, rows, channels, sample, filtered, pulse,
                )? && filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES
                {
                    return Ok(spec.id);
                }
            } else if spec.id == FILTER_BYTE_PLANES_SMART {
                if smart_planes::try_forward_smart_planes(
                    pixels, stride, width, rows, channels, sample, filtered, pulse,
                )? && filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES
                {
                    return Ok(spec.id);
                }
            } else {
                match spec.forward(
                    pixels, stride, width, rows, channels, sample, filtered, pulse,
                ) {
                    Ok(()) if filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES => return Ok(spec.id),
                    Ok(()) | Err(Error::InvalidInput(_)) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        for spec in [best_uncond.0, first] {
            pulse.check().map_err(|_| Error::Cancelled)?;
            filtered.clear();
            match spec.forward(
                pixels, stride, width, rows, channels, sample, filtered, pulse,
            ) {
                Ok(()) if filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES => return Ok(spec.id),
                Ok(()) | Err(Error::InvalidInput(_)) => {
                    if spec.id == first.id {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        return Err(Error::InvalidInput("V4 fast-LZ filter selection"));
    }

    let Some(second) = candidates.next() else {
        filtered.clear();
        first.forward(
            pixels, stride, width, rows, channels, sample, filtered, pulse,
        )?;
        return Ok(first.id);
    };

    if mode == FilterSelectionMode::SampledAll {
        if rows < 16 || width < 8 {
            filtered.clear();
            first.forward(
                pixels, stride, width, rows, channels, sample, filtered, pulse,
            )?;
            return Ok(first.id);
        }

        let sh = 16.min(rows / 2).max(8);
        let sw = width.min(1024) & !7;
        let y0 = ((rows - sh) / 3) & !7;
        let x0 = ((width - sw) / 2) & !7;
        let bpp = channels.count() * sample.bytes();
        let sample_pixels = &pixels[y0 * stride + x0 * bpp..];

        let mut best_spec = first;
        let mut best_cost = u64::MAX;
        let mut second_spec = first;
        let mut second_cost = u64::MAX;

        for spec in [first, second].into_iter().chain(candidates) {
            pulse.check().map_err(|_| Error::Cancelled)?;
            trial.clear();
            if spec.id == FILTER_BYTE_PLANES_SMART {
                if !smart_planes::try_forward_smart_planes(
                    sample_pixels,
                    stride,
                    sw,
                    sh,
                    channels,
                    sample,
                    trial,
                    pulse,
                )? {
                    continue;
                }
            } else {
                match spec.forward(
                    sample_pixels,
                    stride,
                    sw,
                    sh,
                    channels,
                    sample,
                    trial,
                    pulse,
                ) {
                    Ok(()) => {}
                    Err(Error::InvalidInput(_)) => continue,
                    Err(e) => return Err(e),
                }
            }
            let mut cost = estimated_filter_cost(trial);
            if spec.id == FILTER_ROWMIX_SG {
                // Light layout penalty on sampled packed row-mix (entropy tiers).
                cost += cost / 64;
            }
            if cost < best_cost {
                second_spec = best_spec;
                second_cost = best_cost;
                best_spec = spec;
                best_cost = cost;
            } else if cost < second_cost {
                second_spec = spec;
                second_cost = cost;
            }
        }

        // Run only the winning filter on the full group; fall back to runner-up
        // or natural only if a content-gated candidate (Palette) declines the
        // full group or exceeds MAX_FAST_LZ_GROUP_RAW_BYTES.
        let mut tried = [u8::MAX; 3];
        let mut tried_len = 0usize;
        for spec in [best_spec, second_spec, first] {
            if tried[..tried_len].contains(&spec.id) {
                continue;
            }
            tried[tried_len] = spec.id;
            tried_len += 1;
            pulse.check().map_err(|_| Error::Cancelled)?;
            filtered.clear();
            match spec.forward(
                pixels, stride, width, rows, channels, sample, filtered, pulse,
            ) {
                Ok(()) if filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES => return Ok(spec.id),
                Ok(()) | Err(Error::InvalidInput(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        return Err(Error::InvalidInput("V4 fast-LZ filter selection"));
    }

    let mut best = None;
    let mut best_cost = u64::MAX;
    winner.clear();
    for spec in [first, second].into_iter().chain(candidates) {
        pulse.check().map_err(|_| Error::Cancelled)?;
        trial.clear();
        if spec.id == FILTER_BYTE_PLANES_SMART {
            if !smart_planes::try_forward_smart_planes(
                pixels, stride, width, rows, channels, sample, trial, pulse,
            )? {
                continue;
            }
        } else {
            match spec.forward(pixels, stride, width, rows, channels, sample, trial, pulse) {
                Ok(()) => {}
                Err(Error::InvalidInput(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        // The bounded decode side admits at most `MAX_FAST_LZ_GROUP_RAW_BYTES`
        // across every codec before parsing variable-length filters.
        if trial.len() > MAX_FAST_LZ_GROUP_RAW_BYTES {
            continue;
        }
        let mut cost = estimated_filter_cost(trial);
        if spec.id == FILTER_ROWMIX_SG {
            // Zero-order entropy is layout-blind: it does not charge packed
            // row-mix for giving up the frozen filters' long planar match
            // distances. Keep row-mix conservative; large predictor wins still
            // clear this penalty, while marginal entropy wins do not regress
            // the actual LZ stream (the photo witness below was 3.6% worse
            // after compression at a 2.2% estimated margin).
            cost += cost / 16;
        }
        if best.is_none() || cost < best_cost {
            best = Some(spec.id);
            best_cost = cost;
            core::mem::swap(trial, winner);
        }
    }
    let id = best.ok_or(Error::InvalidInput("V4 fast-LZ filter selection"))?;
    core::mem::swap(filtered, winner);
    Ok(id)
}

#[cfg(feature = "encode")]
fn compress_misa_packet(
    comp: &mut misa77::Compressor,
    filtered: &[u8],
    filter: u8,
    stop: &PulseStop<'_>,
    pkt: &mut Vec<u8>,
) -> Result<(), Error> {
    let prefix = 1usize;
    let bound = comp.bound(filtered.len());
    let need = prefix.checked_add(bound).ok_or(Error::TooLarge)?;
    if pkt.capacity() < need {
        *pkt = Vec::new();
        pkt.try_reserve_exact(need).map_err(|_| Error::TooLarge)?;
    }
    pkt.resize(need, 0);
    pkt[0] = super::group_header(MISA, filter);
    let n = comp
        .compress(filtered, &mut pkt[prefix..], stop)
        .map_err(|e| match e {
            misa77::CompressionError::Stopped(_) => Error::Cancelled,
            misa77::CompressionError::AllocationFailed
            | misa77::CompressionError::InputTooLarge => Error::TooLarge,
            _ => Error::InvalidInput("V4 fast-LZ compression failed"),
        })?;
    pkt.truncate(prefix + n);
    Ok(())
}

/// Evaluates admitted filter candidates for one group under the active fast-LZ
/// backend (`misa77`, MinLZ, or `Auto`) and keeps the strictly smallest coded
/// packet (ties keep the earlier / faster-decoding candidate).
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn encode_group_exact(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    planar: bool,
    preset: FastLzPreset,
    backend: FastLzBackend,
    exhaustive: bool,
    use_ultra: bool,
    allow_filter: impl Fn(u8) -> bool,
    comp: &mut Option<misa77::Compressor>,
    minlz: &mut super::minlz::encode::Encoder,
    minlz_simd: &mut Vec<u8>,
    alt_pkt: &mut Vec<u8>,
    stop: &PulseStop<'_>,
    pulse: &dyn Pulse,
    filtered: &mut Vec<u8>,
    trial_pkt: &mut Vec<u8>,
) -> Result<Vec<u8>, Error> {
    let preferred = || registry::encode_candidates(channels, sample, planar, true);
    let mut candidates = preferred()
        .chain(registry::FILTERS.iter().filter(|spec| {
            exhaustive
                && !spec.inter_only
                && spec.admits(channels, sample)
                && !preferred().any(|p| p.id == spec.id)
        }))
        .filter(|spec| allow_filter(spec.id))
        .peekable();
    let first = candidates
        .next()
        .ok_or(Error::InvalidInput("V4 fast-LZ filter selection"))?;

    let refine_ultra = use_ultra
        && preset == FastLzPreset::Compact
        && matches!(backend, FastLzBackend::Auto | FastLzBackend::Minlz);

    pulse.check().map_err(|_| Error::Cancelled)?;
    filtered.clear();
    first.forward(
        pixels, stride, width, rows, channels, sample, filtered, pulse,
    )?;
    if filtered.len() > MAX_FAST_LZ_GROUP_RAW_BYTES {
        return Err(Error::InvalidInput("V4 fast-LZ filter selection"));
    }
    let mut best_pkt = Vec::new();
    compress_fast_lz_packet(
        filtered,
        first.id,
        preset,
        backend,
        comp,
        minlz,
        minlz_simd,
        alt_pkt,
        stop,
        pulse,
        &mut best_pkt,
    )?;
    let mut best_filter = first.id;
    let mut best_filtered = Vec::new();
    if refine_ultra {
        core::mem::swap(&mut best_filtered, filtered);
    }

    let natural_cost = candidates.peek().is_some().then(|| {
        let src = if refine_ultra {
            best_filtered.as_slice()
        } else {
            filtered.as_slice()
        };
        estimated_filter_cost(src)
    });

    if let Some(natural_cost) = natural_cost {
        for spec in candidates {
            pulse.check().map_err(|_| Error::Cancelled)?;
            filtered.clear();
            if !exhaustive && spec.id == FILTER_BYTE_PLANES_SMART {
                if !smart_planes::try_forward_smart_planes(
                    pixels, stride, width, rows, channels, sample, filtered, pulse,
                )? {
                    continue;
                }
            } else {
                match spec.forward(
                    pixels, stride, width, rows, channels, sample, filtered, pulse,
                ) {
                    Ok(()) => {}
                    Err(Error::InvalidInput(_)) => continue,
                    Err(e) => return Err(e),
                }
            }
            if filtered.len() > MAX_FAST_LZ_GROUP_RAW_BYTES {
                continue;
            }
            if !exhaustive
                && !matches!(
                    spec.id,
                    FILTER_PALETTE | FILTER_BYTE_PLANES_SMART | FILTER_RAW
                )
                && estimated_filter_cost(filtered) > natural_cost
            {
                continue;
            }
            compress_fast_lz_packet(
                filtered, spec.id, preset, backend, comp, minlz, minlz_simd, alt_pkt, stop, pulse,
                trial_pkt,
            )?;
            if trial_pkt.len() < best_pkt.len() {
                core::mem::swap(&mut best_pkt, trial_pkt);
                if refine_ultra {
                    best_filter = spec.id;
                    core::mem::swap(&mut best_filtered, filtered);
                }
            }
        }
    }

    if refine_ultra {
        compress_minlz_ultra(&best_filtered, best_filter, minlz, pulse, trial_pkt)?;
        if trial_pkt.len() < best_pkt.len() {
            core::mem::swap(&mut best_pkt, trial_pkt);
        }
    }
    Ok(best_pkt)
}

#[cfg(all(test, feature = "encode"))]
pub(crate) fn encode_single_group_for_test(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let mut filtered = Vec::new();
    let filter_id =
        encode_group_filtered(pixels, stride, width, rows, channels, sample, &mut filtered)?;
    let mut comp = misa77::Compressor::new().with_mode(misa77::CompressionMode::LightFast);
    let stop = PulseStop(pulse);
    let mut out = Vec::new();
    compress_misa_packet(&mut comp, &filtered, filter_id, &stop, &mut out)?;
    Ok(out)
}

#[cfg(feature = "encode")]
fn compress_minlz_ultra(
    filtered: &[u8],
    filter: u8,
    minlz: &mut super::minlz::encode::Encoder,
    pulse: &dyn Pulse,
    pkt: &mut Vec<u8>,
) -> Result<(), Error> {
    let prefix = 1usize;
    let reserve = super::minlz::encode::encoded_reserve_len(filtered.len())
        .and_then(|n| prefix.checked_add(n))
        .ok_or(Error::TooLarge)?;
    pkt.clear();
    if pkt.capacity() < reserve {
        *pkt = Vec::new();
        pkt.try_reserve_exact(reserve)
            .map_err(|_| Error::TooLarge)?;
    }
    pkt.resize(prefix, 0);
    pkt[0] = super::group_header(MINLZ, filter);
    minlz.set_simd_knobs(super::minlz::encode::SimdKnobs {
        no_overlap: false,
        split_cost: false,
        long_runs: false,
        shape_tables: true,
        small_chunks: false,
        literals_only: false,
        op_cost: 2,
    });
    encode_minlz_block(
        minlz,
        pkt,
        filtered,
        super::minlz::encode::Level::UltraSimd,
        pulse,
    )
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn compress_minlz_packet(
    filtered: &[u8],
    filter: u8,
    preset: FastLzPreset,
    minlz: &mut super::minlz::encode::Encoder,
    minlz_simd: &mut Vec<u8>,
    pulse: &dyn Pulse,
    pkt: &mut Vec<u8>,
) -> Result<(), Error> {
    let prefix = 1usize;
    let reserve = super::minlz::encode::encoded_reserve_len(filtered.len())
        .and_then(|n| prefix.checked_add(n))
        .ok_or(Error::TooLarge)?;
    pkt.clear();
    if pkt.capacity() < reserve {
        *pkt = Vec::new();
        pkt.try_reserve_exact(reserve)
            .map_err(|_| Error::TooLarge)?;
    }
    pkt.resize(prefix, 0);
    pkt[0] = super::group_header(MINLZ, filter);
    if let Some(level) = preset.minlz_level() {
        minlz.set_simd_knobs(preset.minlz_simd_knobs());
        encode_minlz_block(minlz, pkt, filtered, level, pulse)?;
        // On photo/continuous strips where classic SuperFast LZ77 saves <55%,
        // try a pure PivCo-Huffman literals-only SIMD block (~2.6 GB/s C, ~15 GB/s D).
        if matches!(preset, FastLzPreset::UltraFast | FastLzPreset::Light)
            && filtered.len() >= 32_768
            && (pkt.len() - prefix) * 100 >= filtered.len() * 45
        {
            minlz_simd.clear();
            encode_minlz_block(
                minlz,
                minlz_simd,
                filtered,
                super::minlz::encode::Level::SuperFastSimd,
                pulse,
            )?;
            if minlz_simd.len() * 100 < (pkt.len() - prefix) * 92 {
                pkt.truncate(prefix);
                pkt.extend_from_slice(minlz_simd);
            }
        }
        Ok(())
    } else if preset.minlz_adaptive() {
        encode_minlz_adaptive(minlz, pkt, minlz_simd, filtered, prefix, pulse).map(|_| ())
    } else {
        Err(Error::InvalidInput("V4 fast-LZ codec selection"))
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn compress_fast_lz_packet(
    filtered: &[u8],
    filter: u8,
    preset: FastLzPreset,
    backend: FastLzBackend,
    comp: &mut Option<misa77::Compressor>,
    minlz: &mut super::minlz::encode::Encoder,
    minlz_simd: &mut Vec<u8>,
    alt_pkt: &mut Vec<u8>,
    stop: &PulseStop<'_>,
    pulse: &dyn Pulse,
    pkt: &mut Vec<u8>,
) -> Result<(), Error> {
    match backend {
        FastLzBackend::Misa77 => {
            let c = comp
                .as_mut()
                .ok_or(Error::InvalidInput("V4 fast-LZ codec selection"))?;
            compress_misa_packet(c, filtered, filter, stop, pkt)
        }
        FastLzBackend::Minlz => {
            compress_minlz_packet(filtered, filter, preset, minlz, minlz_simd, pulse, pkt)
        }
        FastLzBackend::Auto => {
            if preset.auto_prefers_minlz() {
                compress_minlz_packet(filtered, filter, preset, minlz, minlz_simd, pulse, pkt)
            } else {
                let c = comp
                    .as_mut()
                    .ok_or(Error::InvalidInput("V4 fast-LZ codec selection"))?;
                compress_misa_packet(c, filtered, filter, stop, pkt)?;
                if preset.auto_compare_both() {
                    compress_minlz_packet(
                        filtered, filter, preset, minlz, minlz_simd, pulse, alt_pkt,
                    )?;
                    if alt_pkt.len() < pkt.len() {
                        core::mem::swap(pkt, alt_pkt);
                    }
                }
                Ok(())
            }
        }
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_direct_inter(
    image: ImageRef<'_>,
    meta: &Metadata,
    cfg: &EncodeConfig,
    preset: FastLzPreset,
    reference: Option<(&[u8], usize)>,
    previews: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
    probe_mode: super::inter_delta::InterProbeMode,
    pulse: &dyn Pulse,
) -> Result<(Vec<u8>, bool), Error> {
    pulse.check().map_err(|_| Error::Cancelled)?;
    let info = image.info;
    if !supports_format(info.channels, info.sample) || info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput(
            "V4 fast-LZ expects nonempty supported samples",
        ));
    }
    info.validate_precision()?;
    let bpp = info.bytes_per_pixel();
    let width = info.width as usize;
    let height = info.height as usize;
    check_extent(width, height, bpp, image.stride, image.pixels.len())?;
    if let Some((ref_px, ref_stride)) = reference {
        check_extent(width, height, bpp, ref_stride, ref_px.len())?;
    }

    let mixed =
        reference.is_none() && cfg.rans_nctx && nctx::supports_format(info.channels, info.sample);
    let adaptive_color = mixed
        && cfg.rans_nctx_adaptive_color
        && info.sample == SampleType::U8
        && info.channels.count() >= 3;
    let mut group_w = cfg
        .column_groups
        .map(|c| c as usize)
        .filter(|&c| c > 0 && c < width)
        .unwrap_or(width);
    if mixed {
        group_w = group_w.min(nctx::MAX_GROUP_WIDTH);
    }
    let gcols = if group_w == width { 0 } else { group_w };
    let mut max_rows = max_group_rows(group_w, bpp);
    if mixed {
        max_rows = max_rows.min(nctx::max_group_rows(group_w, info.channels.count()));
    }
    if max_rows == 0 {
        return Err(Error::TooLarge);
    }

    let mut stripe_rows = cfg
        .stripe_rows
        .map(|r| (r as usize).max(1))
        .unwrap_or_else(|| if height <= 512 { 64 } else { 128 })
        .min(max_rows)
        .min(height);

    // Shrink stripe height automatically when a DecoderMemoryLimit is tight.
    if let Some(limit) = cfg.decoder_memory_limit {
        while stripe_rows > 1 && !fits_memory_limit(info, stripe_rows, gcols, Some(limit), mixed) {
            stripe_rows /= 2;
        }
        if !fits_memory_limit(info, stripe_rows, gcols, Some(limit), mixed) {
            return Err(Error::InvalidInput(
                "V4 fast-LZ exceeds decoder memory limit",
            ));
        }
    }

    let groups_across = width.div_ceil(group_w);
    let stripes_down = height.div_ceil(stripe_rows);
    let total_groups = groups_across * stripes_down;
    let rects: Vec<(usize, usize, usize, usize)> = (0..total_groups)
        .map(|id| {
            let x = (id % groups_across) * group_w;
            let y = (id / groups_across) * stripe_rows;
            (x, y, group_w.min(width - x), stripe_rows.min(height - y))
        })
        .collect();

    let mode = preset.compression_mode();
    let backend = cfg.fast_lz_backend;
    let filters = cfg.fast_lz_filters;
    let threads = cfg.threads.max(1);
    let chunk = rects.len().div_ceil(threads).max(1);
    let jobs: Vec<_> = rects.chunks(chunk).collect();

    let encoded_chunks = crate::par::par_map(jobs, threads, |_, slice| {
        let planar_filters = preset.planar_filters();
        let selection_mode = preset.filter_selection(filters);
        let needs_misa = match backend {
            FastLzBackend::Misa77 => true,
            FastLzBackend::Minlz => false,
            FastLzBackend::Auto => !preset.auto_prefers_minlz(),
        };
        let mut comp = needs_misa.then(|| misa77::Compressor::new().with_mode(mode));
        let mut screen_comp = (reference.is_some()
            && selection_mode == FilterSelectionMode::ExactSearch
            && comp.is_some())
        .then(|| misa77::Compressor::new().with_mode(misa77::CompressionMode::LightFast));
        let mut minlz = crate::v4::minlz::encode::Encoder::new();
        let mut minlz_simd = Vec::new();
        let mut alt_pkt = Vec::new();
        let mut filtered = Vec::new();
        let mut filter_trial = Vec::new();
        let mut filter_winner = Vec::new();
        let mut probe_buf = Vec::new();
        let mut inter_trial_pkt = Vec::new();
        let mut out_units = Vec::with_capacity(slice.len());
        let mut chunk_used_inter = false;
        let stop = PulseStop(pulse);
        for &(x, y, w, h) in slice {
            pulse.check().map_err(|_| Error::Cancelled)?;
            let pixels = &image.pixels[y * image.stride + x * bpp..];
            let inter_ctx = reference.map(|(ref_px, ref_stride)| {
                let prev = &ref_px[y * ref_stride + x * bpp..];
                let probe = super::inter_delta::probe_inter_group(
                    pixels,
                    image.stride,
                    prev,
                    ref_stride,
                    w,
                    h,
                    info.channels,
                    info.sample,
                    probe_mode,
                );
                (prev, ref_stride, probe)
            });

            // Zero-change fast-exit: when every sampled span matches `prev` and
            // `TempSpan8Up` confirms 0 coded rows, emit the tiny skip packet
            // directly without running intra filter selection or compression.
            let mut precomputed_span8_up = false;
            if let Some((prev, ref_stride, probe)) = inter_ctx
                && probe.exact_spans == probe.sampled_spans
                && probe.sampled_spans > 0
                && super::inter_delta::supports_temp_span8(info.channels, info.sample)
            {
                let coded_rows = super::inter_delta::forward_temp_span8(
                    pixels,
                    image.stride,
                    prev,
                    ref_stride,
                    w,
                    h,
                    info.channels,
                    info.sample,
                    false,
                    &mut filtered,
                    pulse,
                )?;
                if coded_rows == 0 && filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES {
                    let mut pkt = Vec::new();
                    compress_fast_lz_packet(
                        &filtered,
                        FILTER_TEMP_SPAN8_UP,
                        preset,
                        backend,
                        &mut comp,
                        &mut minlz,
                        &mut minlz_simd,
                        &mut alt_pkt,
                        &stop,
                        pulse,
                        &mut pkt,
                    )?;
                    chunk_used_inter = true;
                    out_units.push(pkt);
                    continue;
                }
                precomputed_span8_up = true;
            }

            // On expensive ExactSearch (Compact/Heavy) groups where the probe
            // finds temporal correlation, screen gated inter filters at
            // `LightFast` first so we compress at most ONE inter winner with the
            // full optimal compressor, and skip exhaustive intra search when
            // inter is already >2x smaller at equal fast LZ level.
            if selection_mode == FilterSelectionMode::ExactSearch
                && let Some(screen) = &mut screen_comp
                && let Some((prev, ref_stride, probe)) = inter_ctx
                && probe.any()
            {
                let mut best_inter: Option<(u8, usize)> = None;
                let mut screen_candidate = |fid: u8,
                                            body: &mut Vec<u8>,
                                            winner: &mut Vec<u8>,
                                            trial_pkt: &mut Vec<u8>,
                                            best: &mut Option<(u8, usize)>|
                 -> Result<(), Error> {
                    if body.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES {
                        compress_misa_packet(screen, body, fid, &stop, trial_pkt)?;
                        let len = trial_pkt.len();
                        if best.is_none_or(|(_, bl)| len < bl) {
                            *best = Some((fid, len));
                            core::mem::swap(winner, body);
                        }
                    }
                    Ok(())
                };

                if probe.try_span8
                    && super::inter_delta::supports_temp_span8(info.channels, info.sample)
                {
                    if !precomputed_span8_up {
                        super::inter_delta::forward_temp_span8(
                            pixels,
                            image.stride,
                            prev,
                            ref_stride,
                            w,
                            h,
                            info.channels,
                            info.sample,
                            false,
                            &mut filtered,
                            pulse,
                        )?;
                    }
                    screen_candidate(
                        FILTER_TEMP_SPAN8_UP,
                        &mut filtered,
                        &mut filter_winner,
                        &mut inter_trial_pkt,
                        &mut best_inter,
                    )?;
                    super::inter_delta::forward_temp_span8(
                        pixels,
                        image.stride,
                        prev,
                        ref_stride,
                        w,
                        h,
                        info.channels,
                        info.sample,
                        true,
                        &mut filtered,
                        pulse,
                    )?;
                    screen_candidate(
                        FILTER_TEMP_SPAN8_DELTA,
                        &mut filtered,
                        &mut filter_winner,
                        &mut inter_trial_pkt,
                        &mut best_inter,
                    )?;
                }
                if probe.try_temp_sub {
                    super::inter_delta::forward_temp_sub(
                        pixels,
                        image.stride,
                        prev,
                        ref_stride,
                        w,
                        h,
                        bpp,
                        &mut filtered,
                        pulse,
                    )?;
                    screen_candidate(
                        FILTER_TEMP_SUB,
                        &mut filtered,
                        &mut filter_winner,
                        &mut inter_trial_pkt,
                        &mut best_inter,
                    )?;
                    if super::inter_delta::supports_temp_sub_sg_planar(info.channels, info.sample) {
                        super::inter_delta::forward_temp_sub_sg_planar(
                            pixels,
                            image.stride,
                            prev,
                            ref_stride,
                            w,
                            h,
                            info.channels,
                            &mut filtered,
                            pulse,
                        )?;
                        screen_candidate(
                            FILTER_TEMP_SUB_SG_PLANAR,
                            &mut filtered,
                            &mut filter_winner,
                            &mut inter_trial_pkt,
                            &mut best_inter,
                        )?;
                    }
                }

                let mut skip_exact_intra = false;
                if filters != FastLzFilterSearch::Exact
                    && let Some((_, best_inter_screen_len)) = best_inter
                    && probe.try_span8
                    && probe.exact_spans.saturating_mul(2) >= probe.sampled_spans
                {
                    let intra_fid = forward_selected_filter(
                        pixels,
                        image.stride,
                        w,
                        h,
                        info.channels,
                        info.sample,
                        planar_filters,
                        FilterSelectionMode::SampledFast,
                        pulse,
                        &mut filtered,
                        &mut filter_trial,
                        &mut probe_buf,
                        Some(screen),
                        None,
                        &mut inter_trial_pkt,
                    )?;
                    compress_misa_packet(
                        screen,
                        &filtered,
                        intra_fid,
                        &stop,
                        &mut inter_trial_pkt,
                    )?;
                    if best_inter_screen_len.saturating_mul(2) < inter_trial_pkt.len() {
                        skip_exact_intra = true;
                    }
                }

                let mut pkt = if skip_exact_intra {
                    let (best_fid, _) = best_inter.unwrap();
                    let mut p = Vec::new();
                    compress_fast_lz_packet(
                        &filter_winner,
                        best_fid,
                        preset,
                        backend,
                        &mut comp,
                        &mut minlz,
                        &mut minlz_simd,
                        &mut alt_pkt,
                        &stop,
                        pulse,
                        &mut p,
                    )?;
                    chunk_used_inter = true;
                    p
                } else {
                    let mut p = encode_group_exact(
                        pixels,
                        image.stride,
                        w,
                        h,
                        info.channels,
                        info.sample,
                        planar_filters,
                        preset,
                        backend,
                        filters == FastLzFilterSearch::Exact,
                        cfg.effort >= 8.0,
                        |_| true,
                        &mut comp,
                        &mut minlz,
                        &mut minlz_simd,
                        &mut alt_pkt,
                        &stop,
                        pulse,
                        &mut filtered,
                        &mut probe_buf,
                    )?;
                    if let Some((best_fid, _)) = best_inter {
                        compress_fast_lz_packet(
                            &filter_winner,
                            best_fid,
                            preset,
                            backend,
                            &mut comp,
                            &mut minlz,
                            &mut minlz_simd,
                            &mut alt_pkt,
                            &stop,
                            pulse,
                            &mut inter_trial_pkt,
                        )?;
                        if inter_trial_pkt.len() < p.len() {
                            core::mem::swap(&mut p, &mut inter_trial_pkt);
                            chunk_used_inter = true;
                        }
                    }
                    p
                };
                if mixed {
                    let mut rans = nctx::encode_group(
                        pixels,
                        image.stride,
                        (w, h),
                        info.channels,
                        info.sample,
                        adaptive_color,
                        pulse,
                    )?;
                    if rans.len() + 1 < pkt.len() {
                        rans.try_reserve(1).map_err(|_| Error::TooLarge)?;
                        rans.insert(0, GROUP_TAG_BASELINE);
                        core::mem::swap(&mut pkt, &mut rans);
                    }
                }
                out_units.push(pkt);
                continue;
            }

            let mut pkt = if cfg.raw_bytes_only
                && reference.is_none()
                && info.channels.count() == 1
                && info.sample == SampleType::U8
            {
                filtered.clear();
                filtered.try_reserve(w * h).map_err(|_| Error::TooLarge)?;
                for row in 0..h {
                    filtered.extend_from_slice(&pixels[row * image.stride..][..w]);
                }
                let mut pkt = Vec::new();
                compress_fast_lz_packet(
                    &filtered,
                    FILTER_RAW,
                    preset,
                    backend,
                    &mut comp,
                    &mut minlz,
                    &mut minlz_simd,
                    &mut alt_pkt,
                    &stop,
                    pulse,
                    &mut pkt,
                )?;
                pkt
            } else if selection_mode == FilterSelectionMode::ExactSearch {
                encode_group_exact(
                    pixels,
                    image.stride,
                    w,
                    h,
                    info.channels,
                    info.sample,
                    planar_filters,
                    preset,
                    backend,
                    filters == FastLzFilterSearch::Exact,
                    cfg.effort >= 8.0,
                    |_| true,
                    &mut comp,
                    &mut minlz,
                    &mut minlz_simd,
                    &mut alt_pkt,
                    &stop,
                    pulse,
                    &mut filtered,
                    &mut probe_buf,
                )?
            } else {
                let filter = forward_selected_filter(
                    pixels,
                    image.stride,
                    w,
                    h,
                    info.channels,
                    info.sample,
                    planar_filters,
                    selection_mode,
                    pulse,
                    &mut filtered,
                    &mut filter_trial,
                    &mut filter_winner,
                    comp.as_mut(),
                    Some(&mut minlz),
                    &mut probe_buf,
                )?;
                let mut pkt = Vec::new();
                if cfg.effort >= 8.0
                    && preset == FastLzPreset::Compact
                    && matches!(backend, FastLzBackend::Auto | FastLzBackend::Minlz)
                {
                    compress_minlz_ultra(&filtered, filter, &mut minlz, pulse, &mut pkt)?;
                } else {
                    compress_fast_lz_packet(
                        &filtered,
                        filter,
                        preset,
                        backend,
                        &mut comp,
                        &mut minlz,
                        &mut minlz_simd,
                        &mut alt_pkt,
                        &stop,
                        pulse,
                        &mut pkt,
                    )?;
                }
                pkt
            };
            if let Some((prev, ref_stride, probe)) = inter_ctx
                && probe.any()
            {
                let mut group_used_inter = false;
                let fast_preset = selection_mode == FilterSelectionMode::SampledFast;
                if probe.try_span8
                    && super::inter_delta::supports_temp_span8(info.channels, info.sample)
                {
                    let coded_rows = super::inter_delta::forward_temp_span8(
                        pixels,
                        image.stride,
                        prev,
                        ref_stride,
                        w,
                        h,
                        info.channels,
                        info.sample,
                        false,
                        &mut filtered,
                        pulse,
                    )?;
                    if filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES {
                        compress_fast_lz_packet(
                            &filtered,
                            FILTER_TEMP_SPAN8_UP,
                            preset,
                            backend,
                            &mut comp,
                            &mut minlz,
                            &mut minlz_simd,
                            &mut alt_pkt,
                            &stop,
                            pulse,
                            &mut inter_trial_pkt,
                        )?;
                        if inter_trial_pkt.len() < pkt.len() {
                            core::mem::swap(&mut pkt, &mut inter_trial_pkt);
                            group_used_inter = true;
                        }
                    }
                    if coded_rows > 0
                        && (!fast_preset
                            || probe.try_temp_sub
                            || probe.exact_spans.saturating_mul(10)
                                < probe.sampled_spans.saturating_mul(9))
                    {
                        super::inter_delta::forward_temp_span8(
                            pixels,
                            image.stride,
                            prev,
                            ref_stride,
                            w,
                            h,
                            info.channels,
                            info.sample,
                            true,
                            &mut filtered,
                            pulse,
                        )?;
                        if filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES {
                            compress_fast_lz_packet(
                                &filtered,
                                FILTER_TEMP_SPAN8_DELTA,
                                preset,
                                backend,
                                &mut comp,
                                &mut minlz,
                                &mut minlz_simd,
                                &mut alt_pkt,
                                &stop,
                                pulse,
                                &mut inter_trial_pkt,
                            )?;
                            if inter_trial_pkt.len() < pkt.len() {
                                core::mem::swap(&mut pkt, &mut inter_trial_pkt);
                                group_used_inter = true;
                            }
                        }
                    }
                }
                if probe.try_temp_sub && (!fast_preset || !group_used_inter) {
                    let has_sg =
                        super::inter_delta::supports_temp_sub_sg_planar(info.channels, info.sample);
                    if !fast_preset || !has_sg {
                        super::inter_delta::forward_temp_sub(
                            pixels,
                            image.stride,
                            prev,
                            ref_stride,
                            w,
                            h,
                            bpp,
                            &mut filtered,
                            pulse,
                        )?;
                        if filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES {
                            compress_fast_lz_packet(
                                &filtered,
                                FILTER_TEMP_SUB,
                                preset,
                                backend,
                                &mut comp,
                                &mut minlz,
                                &mut minlz_simd,
                                &mut alt_pkt,
                                &stop,
                                pulse,
                                &mut inter_trial_pkt,
                            )?;
                            if inter_trial_pkt.len() < pkt.len() {
                                core::mem::swap(&mut pkt, &mut inter_trial_pkt);
                                group_used_inter = true;
                            }
                        }
                    }
                    if has_sg {
                        super::inter_delta::forward_temp_sub_sg_planar(
                            pixels,
                            image.stride,
                            prev,
                            ref_stride,
                            w,
                            h,
                            info.channels,
                            &mut filtered,
                            pulse,
                        )?;
                        if filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES {
                            compress_fast_lz_packet(
                                &filtered,
                                FILTER_TEMP_SUB_SG_PLANAR,
                                preset,
                                backend,
                                &mut comp,
                                &mut minlz,
                                &mut minlz_simd,
                                &mut alt_pkt,
                                &stop,
                                pulse,
                                &mut inter_trial_pkt,
                            )?;
                            if inter_trial_pkt.len() < pkt.len() {
                                core::mem::swap(&mut pkt, &mut inter_trial_pkt);
                                group_used_inter = true;
                            }
                        }
                    }
                }
                chunk_used_inter |= group_used_inter;
            }
            if mixed {
                let mut rans = nctx::encode_group(
                    pixels,
                    image.stride,
                    (w, h),
                    info.channels,
                    info.sample,
                    adaptive_color,
                    pulse,
                )?;
                // The packet includes its selector. Keep the byte method
                // choice on ties for deterministic lower-cost decoding.
                if rans.len() + 1 < pkt.len() {
                    rans.try_reserve(1).map_err(|_| Error::TooLarge)?;
                    rans.insert(0, GROUP_TAG_BASELINE);
                    pkt = rans;
                }
            }
            out_units.push(pkt);
        }
        Ok::<(Vec<Vec<u8>>, bool), Error>((out_units, chunk_used_inter))
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    let mut used_inter = false;
    let mut units = Vec::with_capacity(total_groups);
    for (chunk_units, chunk_inter) in encoded_chunks {
        used_inter |= chunk_inter;
        units.extend(chunk_units);
    }

    let head = if mixed {
        nctx::build_nctx_head(info, stripe_rows, gcols, H_FAST_LZ)
    } else {
        let mut h = Vec::with_capacity(16);
        put_varint(&mut h, H_NO_RANS | H_FAST_LZ);
        h.push(1);
        put_varint(&mut h, stripe_rows as u64);
        put_varint(&mut h, gcols as u64);
        h
    };
    let mut features = crate::v1::head_features(info, &head);
    if mixed
        && units
            .iter()
            .any(|u| u.first() == Some(&GROUP_TAG_BASELINE) && u.get(1) == Some(&DECOR_ADAPT_PIX))
    {
        features = features.with(crate::Feature::AdaptiveColor);
    }
    let bytes = super::emit::encode_numeric_v4_file(
        info, meta, &head, &units, features, previews, checksum, pulse,
    )?;
    Ok((bytes, used_inter))
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{
        ImiEncoderConfig, StreamDecoder, decode, decode_into_threads,
        decode_resources::{DecodePolicy, DecodeSession},
        header,
    };
    use alloc::vec;
    use xxhash_rust::xxh3::{Xxh3, xxh3_128};

    fn sample_rgb8(w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 3);
        let mut s = 0x1234_5678_9abc_def0u64;
        for y in 0..h {
            for x in 0..w {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
                let g = ((x * 3 + y * 5) as u8).wrapping_add((v & 7) as u8);
                let r = g.wrapping_add(((x / 4) as u8).wrapping_add(((v >> 8) & 3) as u8));
                let b = g.wrapping_sub(((y / 4) as u8).wrapping_add(((v >> 16) & 3) as u8));
                out.extend_from_slice(&[r, g, b]);
            }
        }
        out
    }

    fn decode_raw_group(
        w: usize,
        h: usize,
        channels: Channels,
        sample: SampleType,
        bytes: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let bpp = channels.count() * sample.bytes();
        let mut out = vec![0u8; w * h * bpp];
        let mut scratch = FastLzScratch::default();
        decode_group(
            (w, h),
            channels,
            sample,
            bytes,
            &mut out,
            w * bpp,
            &mut scratch,
            false,
            &mut || Ok(()),
        )?;
        Ok(out)
    }

    fn assert_routes_xxh3(file: &[u8], info: &ImageInfo, expected: &[u8]) {
        let want = xxh3_128(expected);
        let rb = info.row_bytes();
        let h = info.height as usize;

        let (got_info, px) = decode(file).unwrap();
        assert_eq!(&got_info, info);
        assert_eq!(xxh3_128(&px), want, "serial pixel identity");

        for threads in [1usize, 2, 4, 8] {
            let stride = rb + 7;
            let mut out = vec![0xa5u8; stride * h];
            decode_into_threads(file, &mut out, stride, threads).unwrap();
            let mut hash = Xxh3::new();
            for y in 0..h {
                let row = &out[y * stride..y * stride + rb];
                hash.update(row);
                assert!(
                    out[y * stride + rb..(y + 1) * stride]
                        .iter()
                        .all(|&b| b == 0xa5)
                );
            }
            assert_eq!(hash.digest128(), want, "{threads}-thread pixel identity");
        }

        let mut session = DecodeSession::new(DecodePolicy::default());
        let (_, px) = session.decode_raw(file).unwrap();
        assert_eq!(xxh3_128(&px), want, "session pixel identity");
        drop(px);

        let mut stream = StreamDecoder::new(file).unwrap();
        let mut row = vec![0u8; rb];
        let mut hash = Xxh3::new();
        for _ in 0..h {
            assert!(stream.next_row(&mut row).unwrap());
            hash.update(&row);
        }
        assert!(!stream.next_row(&mut row).unwrap());
        assert_eq!(hash.digest128(), want, "row-stream pixel identity");
    }

    #[test]
    fn fast_lz_packed_participate_in_encode_selection() {
        let (w, h) = (32usize, 32usize);
        let colors = [
            [17u8, 31, 47],
            [201, 19, 73],
            [29, 181, 101],
            [230, 220, 40],
        ];
        let mut px = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                px.extend_from_slice(&colors[((x / 4) + (y / 4) * 2) % colors.len()]);
            }
        }
        let (mut filtered, mut trial, mut winner, mut probe_buf) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let id = forward_selected_filter(
            &px,
            w * 3,
            w,
            h,
            Channels::Rgb,
            SampleType::U8,
            false,
            FilterSelectionMode::FullSearch,
            &how_far::NoPulse,
            &mut filtered,
            &mut trial,
            &mut winner,
            None,
            None,
            &mut probe_buf,
        )
        .unwrap();
        assert!(
            matches!(
                id,
                FILTER_ROWMIX_SG | FILTER_PALETTE | FILTER_BYTE_PLANES_SMART
            ),
            "indexed witness selected legacy id {id}"
        );
        // Single-pass instant presets keep the natural legacy filter without searching Zstd candidates.
        let single_id = forward_selected_filter(
            &px,
            w * 3,
            w,
            h,
            Channels::Rgb,
            SampleType::U8,
            false,
            FilterSelectionMode::Single,
            &how_far::NoPulse,
            &mut filtered,
            &mut trial,
            &mut winner,
            None,
            None,
            &mut probe_buf,
        )
        .unwrap();
        assert_eq!(single_id, FILTER_PGD8);
        let id = forward_selected_filter(
            &px,
            w * 3,
            w,
            h,
            Channels::Rgb,
            SampleType::U8,
            false,
            FilterSelectionMode::FullSearch,
            &how_far::NoPulse,
            &mut filtered,
            &mut trial,
            &mut winner,
            None,
            None,
            &mut probe_buf,
        )
        .unwrap();
        let spec = registry::lookup(id).unwrap();
        let mut roundtrip = vec![0u8; px.len()];
        let mut scratch = registry::FilterScratch::default();
        (spec.inverse)(
            &filtered,
            w,
            h,
            Channels::Rgb,
            SampleType::U8,
            &mut roundtrip,
            w * 3,
            &mut scratch,
            &mut || Ok(()),
        )
        .unwrap();
        assert_eq!(roundtrip, px);
    }

    #[test]
    fn fast_lz_zstd_candidate_estimate_does_not_regress_lightfast_witnesses() {
        fn compressed_len(data: &[u8]) -> usize {
            let mut comp = misa77::Compressor::new().with_mode(misa77::CompressionMode::LightFast);
            let mut out = vec![0u8; comp.bound(data.len())];
            comp.compress(data, &mut out, misa77::Unstoppable).unwrap()
        }
        fn selected(px: &[u8], w: usize, h: usize) -> (u8, usize, usize, usize, usize) {
            let legacy_spec = registry::lookup(FILTER_PGD8).unwrap();
            let mut legacy = Vec::new();
            legacy_spec
                .forward(
                    px,
                    w * 3,
                    w,
                    h,
                    Channels::Rgb,
                    SampleType::U8,
                    &mut legacy,
                    &how_far::NoPulse,
                )
                .unwrap();
            let (mut filtered, mut trial, mut winner, mut probe_buf) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let id = forward_selected_filter(
                px,
                w * 3,
                w,
                h,
                Channels::Rgb,
                SampleType::U8,
                false,
                FilterSelectionMode::FullSearch,
                &how_far::NoPulse,
                &mut filtered,
                &mut trial,
                &mut winner,
                None,
                None,
                &mut probe_buf,
            )
            .unwrap();
            (
                id,
                compressed_len(&filtered),
                compressed_len(&legacy),
                estimated_filter_cost(&filtered) as usize,
                estimated_filter_cost(&legacy) as usize,
            )
        }

        let (w, h) = (67usize, 43usize);
        let photo = sample_rgb8(w, h);
        let (id, got, legacy, cost, legacy_cost) = selected(&photo, w, h);
        eprintln!(
            "photo witness filter {id}: LightFast {got}, legacy {legacy}, estimate {cost}, legacy estimate {legacy_cost}"
        );
        assert!(
            got <= legacy,
            "photo witness selected id {id}: LightFast {got} vs legacy {legacy}, cost {cost}"
        );

        let colors = [
            [17u8, 31, 47],
            [201, 19, 73],
            [29, 181, 101],
            [230, 220, 40],
        ];
        let mut indexed = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32usize {
            for x in 0..32usize {
                indexed.extend_from_slice(&colors[((x / 4) + (y / 4) * 2) % colors.len()]);
            }
        }
        let (id, got, legacy, cost, legacy_cost) = selected(&indexed, 32, 32);
        eprintln!(
            "indexed witness filter {id}: LightFast {got}, legacy {legacy}, estimate {cost}, legacy estimate {legacy_cost}"
        );
        assert!(
            got <= legacy,
            "indexed witness selected id {id}: LightFast {got} vs legacy {legacy}, cost {cost}"
        );
    }

    #[test]
    fn fast_lz_zstd_candidate_selection_respects_admitted_group_cap_and_hit_gate() {
        // Largest admitted RGB8 group (`1023 × 512 = 523,776 <= FILTER_LIMIT`).
        let (w, h) = (1023usize, 512usize);
        assert!(group_fits(w, h, 3));
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let px: Vec<u8> = (0..w * h * 3)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s >> 32) as u8
            })
            .collect();
        let (mut filtered, mut trial, mut winner, mut probe_buf) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut probe_comp =
            misa77::Compressor::new().with_mode(FastLzPreset::UltraFast.compression_mode());
        let id = forward_selected_filter(
            &px,
            w * 3,
            w,
            h,
            Channels::Rgb,
            SampleType::U8,
            false,
            FilterSelectionMode::FullSearch,
            &how_far::NoPulse,
            &mut filtered,
            &mut trial,
            &mut winner,
            None,
            None,
            &mut probe_buf,
        )
        .unwrap();
        assert_ne!(id, FILTER_PLANAR_PLAIN);
        assert!(filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES);

        // SampledFast & SampledAll must stay within admitted group cap on noise,
        // pick palette on indexed content, and handle tiny groups cleanly.
        for mode in [
            FilterSelectionMode::SampledFast,
            FilterSelectionMode::SampledAll,
        ] {
            let sid = forward_selected_filter(
                &px,
                w * 3,
                w,
                h,
                Channels::Rgb,
                SampleType::U8,
                mode == FilterSelectionMode::SampledAll,
                mode,
                &how_far::NoPulse,
                &mut filtered,
                &mut trial,
                &mut winner,
                Some(&mut probe_comp),
                None,
                &mut probe_buf,
            )
            .unwrap();
            assert_ne!(sid, FILTER_PLANAR_PLAIN);
            assert!(filtered.len() <= MAX_FAST_LZ_GROUP_RAW_BYTES);

            // 4-color 64x32 indexed pattern -> Palette.
            let mut idx_px = Vec::with_capacity(64 * 32 * 3);
            let pal = [[10u8, 20, 30], [200, 40, 80], [30, 190, 90], [240, 230, 50]];
            for y in 0..32usize {
                for x in 0..64usize {
                    idx_px.extend_from_slice(&pal[((x / 4) + (y / 4)) & 3]);
                }
            }
            let pid = forward_selected_filter(
                &idx_px,
                64 * 3,
                64,
                32,
                Channels::Rgb,
                SampleType::U8,
                mode == FilterSelectionMode::SampledAll,
                mode,
                &how_far::NoPulse,
                &mut filtered,
                &mut trial,
                &mut winner,
                Some(&mut probe_comp),
                None,
                &mut probe_buf,
            )
            .unwrap();
            assert_eq!(pid, FILTER_PALETTE);

            // Small group (<16 rows) -> falls straight to natural filter.
            let tiny = sample_rgb8(13, 9);
            let tid = forward_selected_filter(
                &tiny,
                13 * 3,
                13,
                9,
                Channels::Rgb,
                SampleType::U8,
                mode == FilterSelectionMode::SampledAll,
                mode,
                &how_far::NoPulse,
                &mut filtered,
                &mut trial,
                &mut winner,
                Some(&mut probe_comp),
                None,
                &mut probe_buf,
            )
            .unwrap();
            assert_eq!(
                tid,
                if mode == FilterSelectionMode::SampledAll {
                    FILTER_PLANAR8
                } else {
                    FILTER_PGD8
                }
            );
        }
        // Non-RGB8 execution_cost must not be inflated by RGB8 palette caps
        // (1-ch U8 still accounts for Filter 11 BYTE_PLANES_SMART: 1 * (1 + 131) = 132).
        let (gray_bytes, _) = execution_cost(1, 1, 1).unwrap();
        assert_eq!(
            gray_bytes,
            132 + 2 + MISA77_MAX_DECOMPRESS_SCRATCH.max(MINLZ_FIXED_DECOMPRESS_SCRATCH + 132)
        );
        let (rgba16_bytes, _) = execution_cost(512, 510, 8).unwrap();
        let rgba16_raw = 8u128 * (512 * 510 + 131);
        assert!(rgba16_raw <= MAX_FAST_LZ_GROUP_RAW_BYTES as u128);
        assert_eq!(
            rgba16_bytes,
            rgba16_raw
                + 512 * 8 * 2
                + MISA77_MAX_DECOMPRESS_SCRATCH.max(MINLZ_FIXED_DECOMPRESS_SCRATCH + rgba16_raw)
        );
    }

    #[cfg(feature = "extended")]
    #[test]
    fn fast_lz_wide_samples_roundtrip_ordered_and_planar_xxh3() {
        let (w, h) = (37usize, 19usize);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for channels in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
            for sample in [
                SampleType::U32,
                SampleType::I32,
                SampleType::F32,
                SampleType::U64,
                SampleType::I64,
                SampleType::F64,
            ] {
                let bpp = channels.count() * sample.bytes();
                let px: Vec<u8> = (0..w * h * bpp)
                    .map(|_| {
                        s ^= s >> 12;
                        s ^= s << 25;
                        s ^= s >> 27;
                        (s >> 32) as u8
                    })
                    .collect();
                let info = ImageInfo::new(w as u32, h as u32, channels, sample);
                for (preset, backend) in [
                    (FastLzPreset::UltraFast, FastLzBackend::Minlz),
                    (FastLzPreset::CompactFast, FastLzBackend::Misa77),
                ] {
                    let cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
                        t.fast_lz = Some(preset);
                        t.fast_lz_backend = backend;
                    });
                    let file = cfg
                        .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
                        .unwrap_or_else(|e| panic!("{channels:?} {sample:?} {preset:?}: {e}"));
                    assert!(
                        header(&file)
                            .unwrap()
                            .features
                            .contains(crate::Feature::FastLz)
                    );
                    assert_routes_xxh3(&file, &info, &px);
                }
            }
        }
    }

    #[cfg(feature = "extended")]
    #[test]
    fn fast_lz_with_rans_nctx_on_wide_samples_falls_back_cleanly_xxh3() {
        let (w, h) = (29usize, 17usize);
        let mut s = 0x517c_c1b7_2722_0a95u64;
        for sample in [
            SampleType::U32,
            SampleType::I32,
            SampleType::F32,
            SampleType::U64,
            SampleType::I64,
            SampleType::F64,
        ] {
            for channels in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
                let bpp = channels.count() * sample.bytes();
                let px: Vec<u8> = (0..w * h * bpp)
                    .map(|_| {
                        s ^= s >> 12;
                        s ^= s << 25;
                        s ^= s >> 27;
                        (s >> 32) as u8
                    })
                    .collect();
                let info = ImageInfo::new(w as u32, h as u32, channels, sample);
                for adaptive in [false, true] {
                    let cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
                        t.fast_lz = Some(FastLzPreset::CompactFast);
                        t.rans_nctx = true;
                        t.rans_nctx_adaptive_color = adaptive;
                    });
                    let file = cfg
                        .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
                        .unwrap_or_else(|e| {
                            panic!("{channels:?}/{sample:?} adaptive={adaptive}: {e}")
                        });
                    let feats = header(&file).unwrap().features;
                    assert!(feats.contains(crate::Feature::FastLz));
                    assert!(
                        !feats.contains(crate::Feature::AdaptiveModels),
                        "wide format must not emit H_ADAPTIVE_MODELS"
                    );
                    assert_routes_xxh3(&file, &info, &px);
                }
            }
        }
    }

    #[test]
    fn fast_lz_minlz_presets_decode_every_route_xxh3() {
        let (w, h) = (67usize, 43usize);
        let px = sample_rgb8(w, h);
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        for preset in [
            FastLzPreset::UltraFast,
            FastLzPreset::Heavy,
            FastLzPreset::CompactFast,
        ] {
            let cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
                t.fast_lz = Some(preset);
                t.fast_lz_backend = FastLzBackend::Minlz;
            });
            let file = cfg
                .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
                .unwrap();
            assert!(
                header(&file)
                    .unwrap()
                    .features
                    .contains(crate::Feature::FastLz)
            );
            assert_routes_xxh3(&file, &info, &px);
        }
    }

    #[test]
    fn fast_lz_minlz_adaptive_selects_simd_on_large_entropy_strip() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let src: Vec<u8> = (0..65_536)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = (s >> 32) as u8;
                // Skewed high-entropy literals: few LZ matches, but enough
                // zero-order redundancy for a PivCo/Huffman SIMD block.
                match v & 15 {
                    0..=6 => v & 7,
                    7..=10 => 32 + (v & 15),
                    11..=13 => 96 + (v & 31),
                    _ => 192 + (v & 63),
                }
            })
            .collect();
        let mut encoder = super::super::minlz::encode::Encoder::new();
        let mut pkt = vec![MINLZ | FILTER_RAW];
        let prefix = pkt.len();
        let mut simd = Vec::new();
        let used = encode_minlz_adaptive(
            &mut encoder,
            &mut pkt,
            &mut simd,
            &src,
            prefix,
            &how_far::NoPulse,
        )
        .unwrap();
        assert!(
            used,
            "adaptive MinLZ must exercise the SIMD branch: packet={}, classic-candidate-scratch={}",
            pkt.len(),
            simd.len()
        );
        assert_eq!(&pkt[..prefix], &[MINLZ | FILTER_RAW]);
        let mut out = vec![0u8; src.len()];
        let mut decoder = super::super::minlz::Decoder::new();
        let written = decoder.decode_into(&mut out, &pkt[prefix..]).unwrap();
        assert_eq!(written, src.len());
        assert_eq!(out, src);
    }

    #[test]
    fn fast_lz_minlz_literal_block_and_codec_byte_refusal() {
        let (w, h) = (5usize, 3usize);
        let px: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 + 11) as u8).collect();
        // filter RAW, codec MinLZ, MinLZ literal block: magic 0, uvarint 0, raw bytes.
        let mut group = vec![MINLZ | FILTER_RAW, 0, 0];
        group.extend_from_slice(&px);
        let got = decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &group).unwrap();
        assert_eq!(got, px);

        // Short and long literal payloads are refused.
        let short = &group[..group.len() - 1];
        assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, short).is_err());
        let mut long = group.clone();
        long.push(0);
        assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &long).is_err());

        // Reserved headers, disabled codecs and unassigned filters are refused.
        for codec in [0u8, 1, 2, 5, 6, 7, 0xff] {
            let mut bad = group.clone();
            bad[0] = codec;
            assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &bad).is_err());
        }
        for filter in [23u8, 30, 0x7f, 0xff] {
            let mut bad = group.clone();
            bad[0] = MINLZ | (filter << 3);
            assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &bad).is_err());
        }
        assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &[FILTER_RAW]).is_err());
        assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &[]).is_err());

        // A misa77 payload behind the MinLZ method bits is refused, and vice versa.
        let mut comp = misa77::Compressor::new().with_mode(misa77::CompressionMode::LightFast);
        let mut m77 = vec![0u8; comp.bound(px.len())];
        let n = comp.compress(&px, &mut m77, misa77::Unstoppable).unwrap();
        m77.truncate(n);
        let mut ok = vec![MISA | FILTER_RAW];
        ok.extend_from_slice(&m77);
        assert_eq!(
            decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &ok).unwrap(),
            px
        );
        let mut swapped = ok.clone();
        swapped[0] = MINLZ;
        assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &swapped).is_err());
        let mut swapped = group.clone();
        swapped[0] = MISA;
        assert!(decode_raw_group(w, h, Channels::Rgb, SampleType::U8, &swapped).is_err());
    }

    #[test]
    fn fast_lz_all_channel_layouts_and_signed_samples_roundtrip_1_2_4_8t_xxh3() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let layouts = [
            Channels::Gray,
            Channels::GrayAlpha,
            Channels::Rgb,
            Channels::Rgba,
            Channels::Cmyk,
            Channels::Oklab,
            Channels::OklabAlpha,
            Channels::Scalar,
        ];
        let mut samples = alloc::vec![SampleType::U8, SampleType::U16, SampleType::F16];
        #[cfg(feature = "extended")]
        samples.extend_from_slice(&[
            SampleType::I8,
            SampleType::I16,
            SampleType::U32,
            SampleType::I32,
            SampleType::F32,
            SampleType::U64,
            SampleType::I64,
            SampleType::F64,
        ]);
        let (w, h) = (71usize, 39usize);
        let presets = [
            (FastLzPreset::UltraFast, FastLzBackend::Misa77),
            (FastLzPreset::Compact, FastLzBackend::Auto),
            (FastLzPreset::Heavy, FastLzBackend::Minlz),
        ];
        for &channels in &layouts {
            for &sample in &samples {
                assert!(supports_format(channels, sample), "{channels:?}/{sample:?}");
                let info = ImageInfo::new(w as u32, h as u32, channels, sample);
                let bpp = info.bytes_per_pixel();
                let mut px = vec![0u8; w * h * bpp];
                let mut s =
                    0x517c_c1b7_2722_0a95u64 ^ ((channels as u64) << 16) ^ ((sample as u64) << 8);
                for (i, b) in px.iter_mut().enumerate() {
                    s ^= s >> 12;
                    s ^= s << 25;
                    s ^= s >> 27;
                    let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
                    // Mix smooth gradients with sign-boundary/edge patterns.
                    *b = if i % 29 == 0 {
                        [0x00, 0x7f, 0x80, 0xff][(v as usize) & 3]
                    } else {
                        ((i / bpp) as u8).wrapping_add((v & 0x1f) as u8)
                    };
                }
                for &(preset, backend) in &presets {
                    let file = ImiEncoderConfig::lossless()
                        .with_threads(2)
                        .with_column_groups(Some(23))
                        .tune_lossless(|t| {
                            t.fast_lz = Some(preset);
                            t.fast_lz_backend = backend;
                            t.stripe_rows = Some(8);
                        })
                        .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
                        .unwrap_or_else(|e| {
                            panic!("encode {channels:?}/{sample:?} {preset:?}: {e:?}")
                        });
                    let hdr = header(&file).unwrap();
                    assert!(
                        hdr.features.contains(crate::Feature::FastLz),
                        "{channels:?}/{sample:?} {preset:?} did not emit Feature::FastLz"
                    );
                    assert_routes_xxh3(&file, &info, &px);
                    if preset == FastLzPreset::Compact {
                        let want = xxh3_128(&px);
                        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                            let (_, dec) = decode(&file).unwrap();
                            assert_eq!(
                                xxh3_128(&dec),
                                want,
                                "tier parity {channels:?}/{sample:?} on {perm}"
                            );
                        });
                        assert!(report.permutations_run >= 1);
                    }
                }
            }
        }
    }

    #[test]
    fn fast_lz_presets_formats_and_malformed_refusal() {
        let presets = [
            (FastLzPreset::UltraFast, FastLzBackend::Misa77),
            (FastLzPreset::Light, FastLzBackend::Misa77),
            (FastLzPreset::Heavy, FastLzBackend::Misa77),
            (FastLzPreset::CompactFast, FastLzBackend::Misa77),
            (FastLzPreset::Compact, FastLzBackend::Auto),
            (FastLzPreset::UltraFast, FastLzBackend::Minlz),
            (FastLzPreset::Heavy, FastLzBackend::Minlz),
            (FastLzPreset::CompactFast, FastLzBackend::Minlz),
        ];
        let mut cases = Vec::new();

        // Odd and wide widths across all presets on RGB8.
        for &(w, h) in &[(7usize, 9usize), (67, 139)] {
            let px = sample_rgb8(w, h);
            let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
            for &(preset, backend) in &presets {
                let cfg = ImiEncoderConfig::lossless().tune_lossless(|t| {
                    t.fast_lz = Some(preset);
                    t.fast_lz_backend = backend;
                });
                let file = cfg
                    .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
                    .unwrap();
                assert!(
                    header(&file)
                        .unwrap()
                        .features
                        .contains(crate::Feature::FastLz)
                );
                cases.push((info.clone(), px.clone(), file));
            }
        }

        // Gray8, RGBA8, Gray16, RGB16, RGBA16, RGB F16.
        for (ch, st) in [
            (Channels::Gray, SampleType::U8),
            (Channels::Rgba, SampleType::U8),
            (Channels::Gray, SampleType::U16),
            (Channels::Rgb, SampleType::U16),
            (Channels::Rgba, SampleType::U16),
            (Channels::Rgb, SampleType::F16),
        ] {
            let (w, h) = (73usize, 59usize);
            let info = ImageInfo::new(w as u32, h as u32, ch, st);
            let bpp = info.bytes_per_pixel();
            let px: Vec<u8> = (0..w * h * bpp)
                .map(|i| ((i / bpp) * 7 + (i % bpp) * 29 + (i / (w * bpp)) * 11) as u8)
                .collect();
            let cfg = ImiEncoderConfig::lossless()
                .tune_lossless(|t| t.fast_lz = Some(FastLzPreset::CompactFast));
            let file = cfg
                .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
                .unwrap();
            assert!(
                header(&file)
                    .unwrap()
                    .features
                    .contains(crate::Feature::FastLz)
            );
            cases.push((info, px, file));
        }

        // Roundtrip every format and preset (cross-ISA token permutation runs in
        // tests/tier1_lossless.rs to avoid racing process-wide token toggles in --lib).
        for (info, expected, file) in &cases {
            let (got_info, got) = decode(file).unwrap_or_else(|e| panic!("{info:?}: {e}"));
            assert_eq!(&got_info, info);
            assert_eq!(&got, expected, "{info:?}");
            assert_eq!(
                xxh3_128(got.as_slice()),
                xxh3_128(expected),
                "{info:?} XXH3-128"
            );
        }

        // Strided multi-threaded decode + RegionReader + StreamDecoder + malformed refusal.
        let (ref info, ref expected, ref file) = cases[presets.len()];
        let rb = info.row_bytes();
        let pad_stride = rb + 19;
        let mut padded = vec![0x5au8; pad_stride * info.height as usize];
        decode_into_threads(file, &mut padded, pad_stride, 4).unwrap();
        for y in 0..info.height as usize {
            assert_eq!(
                &padded[y * pad_stride..y * pad_stride + rb],
                &expected[y * rb..(y + 1) * rb]
            );
            assert!(
                padded[y * pad_stride + rb..(y + 1) * pad_stride]
                    .iter()
                    .all(|&b| b == 0x5a)
            );
        }

        // RegionReader crop
        let mut region =
            crate::region::RegionReader::open(crate::planes::SliceReader::new(file)).unwrap();
        let crop = crate::planes::Rect::new(11, 20, 37, 45);
        let mut rout = vec![0u8; 37 * 45 * 3];
        region.decode_region(crop, &mut rout, 37 * 3).unwrap();
        for dy in 0..45usize {
            let src = ((20 + dy) * info.width as usize + 11) * 3;
            assert_eq!(
                &rout[dy * 37 * 3..(dy + 1) * 37 * 3],
                &expected[src..src + 37 * 3]
            );
        }

        // Truncated & corrupted streams must refuse cleanly without panicking.
        for cut in [0, 8, 24, file.len() / 2, file.len() - 1] {
            assert!(decode(&file[..cut]).is_err());
        }
        let mut corrupt = file.clone();
        let n = corrupt.len();
        corrupt[n - 1] ^= 0xff;
        corrupt[n - 5] ^= 0x55;
        assert!(decode(&corrupt).is_err());
    }

    #[test]
    fn sampled_fast_selects_raw_and_palette_rowmix_and_preserves_uncond_fallback() {
        let mut probe_comp =
            misa77::Compressor::new().with_mode(FastLzPreset::UltraFast.compression_mode());
        let (mut filtered, mut trial, mut winner, mut probe_buf) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());

        // 1. Indexed RGBA8 UI grid (16 colors with varying alpha) ->
        //    SampledFast must pick FILTER_PALETTE_ROWMIX (21) and round-trip.
        let (w, h) = (64usize, 32usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let idx = ((x / 4) + (y / 2) * 3) & 15;
                rgba.extend_from_slice(&[
                    (idx * 17) as u8,
                    (255 - idx * 13) as u8,
                    (idx * 29) as u8,
                    if (idx & 1) == 0 { 255 } else { 180 },
                ]);
            }
        }
        let rgba_id = forward_selected_filter(
            &rgba,
            w * 4,
            w,
            h,
            Channels::Rgba,
            SampleType::U8,
            false,
            FilterSelectionMode::SampledFast,
            &how_far::NoPulse,
            &mut filtered,
            &mut trial,
            &mut winner,
            Some(&mut probe_comp),
            None,
            &mut probe_buf,
        )
        .unwrap();
        assert_eq!(rgba_id, FILTER_PALETTE_ROWMIX);
        let rgba_info = ImageInfo::new(w as u32, h as u32, Channels::Rgba, SampleType::U8);
        for preset in [FastLzPreset::UltraFast, FastLzPreset::Light] {
            let file = ImiEncoderConfig::lossless()
                .with_threads(1)
                .tune_lossless(|t| t.fast_lz = Some(preset))
                .encode_samples_raw(ImageRef::packed(&rgba, &rgba_info), &Metadata::default())
                .unwrap();
            let (got_info, got) = decode(&file).unwrap();
            assert_eq!(got_info, rgba_info);
            assert_eq!(got, rgba);
        }

        // 2. RGB8 group whose centered 8-row strip (rows 16..24 of 64) has
        //    <=256 colors (so BOTH Palette 17 and PaletteRowMix 21 succeed on
        //    the strip) AND sharp repeated horizontal multi-color glyphs where
        //    RAW beats PGD on the strip, while rows 0..8 contain >256 unique
        //    colors so both palette filters decline the full group.
        //    SampledFast must fall back to FILTER_RAW (0), NOT FILTER_PGD8.
        let (gw, gh) = (256usize, 64usize);
        let palette = [
            [18u8, 22, 28],
            [240, 244, 248],
            [220, 60, 40],
            [40, 175, 230],
            [250, 200, 35],
            [140, 80, 210],
            [55, 195, 110],
            [245, 130, 170],
        ];
        let mut rgb = Vec::with_capacity(gw * gh * 3);
        for y in 0..gh {
            for x in 0..gw {
                if y < 8 {
                    // >256 unique RGB colors outside the strip (8 * 256 = 2048).
                    rgb.extend_from_slice(&[
                        (x & 0xff) as u8,
                        ((y * 31 + x / 8) & 0xff) as u8,
                        ((x * 7 + y * 13) & 0xff) as u8,
                    ]);
                } else {
                    // Repeating 13-px wide sharp horizontal UI glyphs alternating
                    // every row (prime period != 8 so Span8Skip declines) so
                    // vertical-delta PGD doubles transitions while packed RAW
                    // exposes exact 39-byte horizontal LZ77 matches.
                    let gx = x % 13;
                    let idx = if (y & 1) == 0 {
                        (gx * 3 + 1) & 7
                    } else {
                        ((gx ^ 5) + 2) & 7
                    };
                    rgb.extend_from_slice(&palette[idx]);
                }
            }
        }
        let fb_id = forward_selected_filter(
            &rgb,
            gw * 3,
            gw,
            gh,
            Channels::Rgb,
            SampleType::U8,
            false,
            FilterSelectionMode::SampledFast,
            &how_far::NoPulse,
            &mut filtered,
            &mut trial,
            &mut winner,
            Some(&mut probe_comp),
            None,
            &mut probe_buf,
        )
        .unwrap();
        assert_eq!(
            fb_id, FILTER_RAW,
            "SampledFast must preserve best unconditional fallback (RAW) when palette declines full group"
        );
        let rgb_info = ImageInfo::new(gw as u32, gh as u32, Channels::Rgb, SampleType::U8);
        for preset in [FastLzPreset::UltraFast, FastLzPreset::Light] {
            let file = ImiEncoderConfig::lossless()
                .with_threads(1)
                .tune_lossless(|t| t.fast_lz = Some(preset))
                .encode_samples_raw(ImageRef::packed(&rgb, &rgb_info), &Metadata::default())
                .unwrap();
            let (got_info, got) = decode(&file).unwrap();
            assert_eq!(got_info, rgb_info);
            assert_eq!(got, rgb);
        }
    }

    #[test]
    fn compact_exact_search_never_grows_when_losing_candidate_is_enabled() {
        // Construct a 64x32 RGB8 fixture with ~200 unique colors where
        // FILTER_PALETTE (17) succeeds and has strictly lower zero-order
        // estimated_filter_cost than FILTER_PLANAR8 (7) (so old FullSearch
        // would pick Palette), yet misa77 Compact compresses PLANAR_RGB8
        // strictly smaller than Palette (due to the raw 200x3 palette table +
        // unsorted first-seen indices vs planar residuals).
        let (w, h) = (64usize, 32usize);
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut next_byte = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s >> 40) as u8
        };
        let mut px = Vec::with_capacity(w * h * 3);
        // 200 smooth-ish colors with a small deterministic jitter so Palette
        // emits ~600 B of raw RGB entries + 2048 B of 8-bit indices (2649 B)
        // while PLANAR_RGB8 emits 6144 B with higher zero-order length cost.
        let mut pal = Vec::with_capacity(200);
        for i in 0..200usize {
            let g = (i as u8).wrapping_mul(1).wrapping_add(20);
            let r = g.wrapping_add((next_byte() & 15).wrapping_sub(7));
            let b = g.wrapping_add((next_byte() & 15).wrapping_sub(7));
            pal.push([r, g, b]);
        }
        for y in 0..h {
            for x in 0..w {
                // Smooth horizontal + vertical progression over 200 colors
                // with small jumps so planar residuals stay tiny & repeating,
                // while all 200 colors appear in the group.
                let idx = ((x * 3 + y * 2) / 2) % pal.len();
                px.extend_from_slice(&pal[idx]);
            }
        }

        let pulse: &dyn Pulse = &how_far::NoPulse;
        let stop = PulseStop(pulse);
        let mut comp =
            misa77::Compressor::new().with_mode(FastLzPreset::Compact.compression_mode());
        let planar_spec = registry::lookup(FILTER_PLANAR8).unwrap();
        let pal_spec = registry::lookup(FILTER_PALETTE).unwrap();
        let mut planar_raw = Vec::new();
        let mut pal_raw = Vec::new();
        planar_spec
            .forward(
                &px,
                w * 3,
                w,
                h,
                Channels::Rgb,
                SampleType::U8,
                &mut planar_raw,
                pulse,
            )
            .unwrap();
        pal_spec
            .forward(
                &px,
                w * 3,
                w,
                h,
                Channels::Rgb,
                SampleType::U8,
                &mut pal_raw,
                pulse,
            )
            .expect("fixture must have <=256 colors so Palette succeeds");

        let mut planar_pkt = Vec::new();
        let mut pal_pkt = Vec::new();
        compress_misa_packet(
            &mut comp,
            &planar_raw,
            FILTER_PLANAR8,
            &stop,
            &mut planar_pkt,
        )
        .unwrap();
        compress_misa_packet(&mut comp, &pal_raw, FILTER_PALETTE, &stop, &mut pal_pkt).unwrap();

        // Verify the fixture genuinely triggers the zero-order entropy illusion
        // where FullSearch picks Palette while Palette loses under misa77 L11.
        assert!(
            estimated_filter_cost(&pal_raw) < estimated_filter_cost(&planar_raw),
            "fixture must make Palette look cheaper under H0 ({} vs {})",
            estimated_filter_cost(&pal_raw),
            estimated_filter_cost(&planar_raw)
        );
        assert!(
            pal_pkt.len() > planar_pkt.len(),
            "fixture must make Palette lose under misa77 Compact ({} vs {})",
            pal_pkt.len(),
            planar_pkt.len()
        );

        let mut filtered = Vec::new();
        let mut trial_pkt = Vec::new();
        let mut comp_opt = Some(comp);
        let mut minlz = crate::v4::minlz::encode::Encoder::new();
        let mut minlz_simd = Vec::new();
        let mut alt_pkt = Vec::new();
        let with_all = encode_group_exact(
            &px,
            w * 3,
            w,
            h,
            Channels::Rgb,
            SampleType::U8,
            true,
            FastLzPreset::Compact,
            FastLzBackend::Misa77,
            false,
            false,
            |_| true,
            &mut comp_opt,
            &mut minlz,
            &mut minlz_simd,
            &mut alt_pkt,
            &stop,
            pulse,
            &mut filtered,
            &mut trial_pkt,
        )
        .unwrap();
        let natural_only = encode_group_exact(
            &px,
            w * 3,
            w,
            h,
            Channels::Rgb,
            SampleType::U8,
            true,
            FastLzPreset::Compact,
            FastLzBackend::Misa77,
            false,
            false,
            |id| id == FILTER_PLANAR8,
            &mut comp_opt,
            &mut minlz,
            &mut minlz_simd,
            &mut alt_pkt,
            &stop,
            pulse,
            &mut filtered,
            &mut trial_pkt,
        )
        .unwrap();
        assert_ne!(
            with_all[0] >> 3,
            FILTER_PALETTE,
            "ExactSearch must reject losing Palette candidate"
        );
        assert!(
            with_all.len() <= natural_only.len(),
            "enabling extra candidates grew group: {} > {}",
            with_all.len(),
            natural_only.len()
        );
        for excluded in [FILTER_ROWMIX_SG, FILTER_PALETTE, FILTER_BYTE_PLANES_SMART] {
            let without = encode_group_exact(
                &px,
                w * 3,
                w,
                h,
                Channels::Rgb,
                SampleType::U8,
                true,
                FastLzPreset::Compact,
                FastLzBackend::Misa77,
                false,
                false,
                |id| id != excluded,
                &mut comp_opt,
                &mut minlz,
                &mut minlz_simd,
                &mut alt_pkt,
                &stop,
                pulse,
                &mut filtered,
                &mut trial_pkt,
            )
            .unwrap();
            assert!(
                with_all.len() <= without.len(),
                "enabling filter {excluded} grew group: {} > {}",
                with_all.len(),
                without.len()
            );
        }

        // End-to-end Compact file must round-trip bit-exact and never exceed
        // the losing Palette packet + framing.
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        let file = ImiEncoderConfig::lossless()
            .with_threads(1)
            .tune_lossless(|t| t.fast_lz = Some(FastLzPreset::Compact))
            .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
            .unwrap();
        let (got_info, got) = decode(&file).unwrap();
        assert_eq!(got_info, info);
        assert_eq!(got, px);
        assert!(
            file.len() < pal_pkt.len() + 64,
            "Compact file ({}) should not pick losing Palette ({})",
            file.len(),
            pal_pkt.len()
        );
    }

    #[test]
    fn sampled_fast_selects_span8_skip_on_screen_content_rgb8_and_rgba8() {
        let mut probe_comp =
            misa77::Compressor::new().with_mode(FastLzPreset::UltraFast.compression_mode());
        let (mut filtered, mut trial, mut winner, mut probe_buf) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());

        // >256-color screen-style RGB8 and RGBA8 fixtures: solid margins +
        // repeated UI rows + colorful anti-aliased text/thumbnail strip so
        // Palette declines (>256 colors) while Span8Skip crushes PGD & RAW.
        let (w, h) = (256usize, 64usize);
        for ch in [Channels::Rgb, Channels::Rgba] {
            let bpp = ch.count();
            let mut px = vec![0u8; w * h * bpp];
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * bpp;
                    if x < 160 {
                        // Solid background with thin vertical UI rule at x=80..88.
                        let c = if (80..88).contains(&x) {
                            [220u8, 224, 230, 255]
                        } else {
                            [248u8, 249, 250, 255]
                        };
                        px[off..off + bpp].copy_from_slice(&c[..bpp]);
                    } else if y % 4 != 0 {
                        // Exact vertical repeat of the UI row above.
                        let src = ((y - 1) * w + x) * bpp;
                        px.copy_within(src..src + bpp, off);
                    } else {
                        // >256 unique RGB/RGBA colors across the right panel.
                        let c = [
                            ((x * 3 + y * 5) & 0xff) as u8,
                            ((x * 7 + y * 11) & 0xff) as u8,
                            ((x * 13 + y * 17) & 0xff) as u8,
                            if (x & 3) == 0 { 220 } else { 255 },
                        ];
                        px[off..off + bpp].copy_from_slice(&c[..bpp]);
                    }
                }
            }
            let id = forward_selected_filter(
                &px,
                w * bpp,
                w,
                h,
                ch,
                SampleType::U8,
                false,
                FilterSelectionMode::SampledFast,
                &how_far::NoPulse,
                &mut filtered,
                &mut trial,
                &mut winner,
                Some(&mut probe_comp),
                None,
                &mut probe_buf,
            )
            .unwrap();
            assert_eq!(
                id, FILTER_SPAN8_SKIP,
                "expected Span8Skip on {ch:?} screen fixture"
            );
            let info = ImageInfo::new(w as u32, h as u32, ch, SampleType::U8);
            for preset in [FastLzPreset::UltraFast, FastLzPreset::Light] {
                let file = ImiEncoderConfig::lossless()
                    .with_threads(1)
                    .tune_lossless(|t| t.fast_lz = Some(preset))
                    .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
                    .unwrap();
                let (got_info, got) = decode(&file).unwrap();
                assert_eq!(got_info, info);
                assert_eq!(got, px);
            }
        }
    }
}

pub(crate) fn expanded_bound(width: u128, rows: u128, bpp: u128) -> u128 {
    let n = width * rows;
    let pixels = n * bpp;
    let mut raw = (pixels + rows).max(bpp * (n + 131));
    if bpp <= 4 {
        let span8_cap = pixels + rows.div_ceil(8) + (rows * width.div_ceil(8)).div_ceil(4);
        raw = raw.max(span8_cap);
        if bpp >= 3 {
            let palette_cap = n + rows.div_ceil(4) + 1 + 256 * bpp;
            raw = raw.max(palette_cap);
            if bpp == 4 {
                let rgb_px = n * 3;
                let rgb_planar = rgb_px + (rows * 3).div_ceil(4);
                let rgb_pal = n + rows.div_ceil(4) + 1 + 768;
                let rgb_span8 = rgb_px + rows.div_ceil(8) + (rows * width.div_ceil(8)).div_ceil(4);
                let rgb_smart = 3 * (n + 131);
                let opaque_cap = 1 + rgb_planar.max(rgb_pal).max(rgb_span8).max(rgb_smart);
                raw = raw.max(opaque_cap);
            }
        }
    }
    raw.min(MAX_FAST_LZ_GROUP_RAW_BYTES as u128)
}
