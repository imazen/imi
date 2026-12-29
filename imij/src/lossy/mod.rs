//! Lossy mode: 8x8 DCT blocks in independent stripe/column-group units.
//! Design and measurements: `docs/LOSSY.md`.
//!
//! The `DATA` payload (SPEC 2.8) starts with the stripe/group geometry, the
//! parameter presence mask and quantizer scale with the parameters that
//! differ from their defaults (seed byte, entropy mode, matrix, DC steps,
//! color scales, floor, multipliers), the AC entropy tables, the head record
//! list (unit table hint, exact blocks, AQ, keep blocks, 32-bit DC, Lossy
//! 0.4 records, channel layouts) and the nested lossless DC, alpha and
//! exact heads. Unit records (SPEC 2.7: `id, len, payload`) follow in
//! stripe-major, column-group order: a DC record when a new nested DC stripe
//! begins, alpha, AC, then exact. The internal color is the header's
//! `coding`. See `parse_lossy_head_checked`, `parse_lossy` and docs/LOSSY.md.
//!
//! DC uses U16 or I32 as required; alpha preserves the original samples.
//! AC supports run-level rANS and split-Huffman; packed rANS and split rANS
//! are retired (SPEC 2.8 reserves wire values 1 and 2; see
//! [`coef::LossyEntropy`]).
//! Units are independent given their shared models
//! and corresponding DC/alpha data. Coded 8x8 blocks extend to the
//! right/bottom edge; output is clipped to the header's exact dimensions.
//!
//! U32 color is full-range RGB code data, with independently declared 1..32
//! significant bits. QYbr operates in normalized code-value units; XYB uses the
//! declared CICP transfer (table-free `SrgbPower` for sRGB, direct linear for
//! `tc = 8`, or the normative transfer table for PQ/HLG/BT.709/Gamma).
//! Conversion never allocates a 2^32 table or truncates through U16. The
//! existing f32 transforms/DCT and bounded inverse-transfer interpolation are
//! lossy even at maximum quality: U32 storage is not a promise of 32-bit color
//! precision. Alpha remains lossless.

#[cfg(feature = "encode")]
pub(crate) mod adaptive_rdo;
#[cfg(all(feature = "lab", feature = "std"))]
pub(crate) mod block_lab;
#[cfg(feature = "encode")]
pub(crate) mod bounded;
#[cfg(feature = "lab")]
pub mod chroma_lab;
#[allow(dead_code)]
pub(crate) mod coef;
pub(crate) mod color;
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod color_v4x;
mod compact;
pub(crate) mod dct;
pub(crate) mod dering;
#[cfg(feature = "encode")]
pub(crate) mod enc_simd;
#[cfg(target_arch = "x86_64")]
mod entropy_avx2;
#[cfg(target_arch = "x86_64")]
mod entropy_avx512;
#[cfg(target_arch = "aarch64")]
mod entropy_neon;
#[cfg(feature = "encode")]
pub(crate) mod exact;
#[cfg(feature = "encode")]
mod model_candidates;
#[cfg(feature = "encode")]
mod model_refs;
mod qybr;
mod reconstruction;
mod xyb_power;
use reconstruction::Reconstruction;
#[cfg(feature = "encode")]
pub(crate) use xyb_power::resolve_encoder_color_and_transfer;
pub(crate) mod v4;
#[cfg(feature = "std")]
#[cfg(feature = "encode")]
pub(crate) use bounded::bounded_working_bytes;
mod superblock;
pub(crate) use superblock::map::{decode_v4_partitions, joint as joint_settings};
// Callers are gated on wasm32 (the portable kernels' target); `test` also
// compiles it on other arches so its hostile-input sweeps exercise the
// generic scalar tier, and the items are dead there outside tests.
#[cfg(feature = "lab")]
mod aq_field_lab;
#[cfg(any(target_arch = "wasm32", all(test, feature = "encode")))]
#[allow(dead_code)]
mod entropy_portable;
mod envelope;
pub(crate) mod huf;
#[cfg(target_arch = "x86_64")]
mod kernel_choice;
mod quality_scale;
mod quality_scale_tables;
mod rawbits;
#[cfg(feature = "lab")]
mod rdoq_lab;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod recon_fused;
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod recon_v4;
mod small;
#[cfg(feature = "lab")]
pub(crate) mod small_lab;
pub(crate) mod ternary;
#[cfg(target_arch = "x86_64")]
mod ternary_avx2;
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod ternary_avx512;
#[cfg(target_arch = "aarch64")]
mod ternary_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod ternary_wasm;
#[cfg(feature = "encode")]
pub(crate) mod trellis;
#[cfg(all(test, feature = "encode"))]
#[cfg(feature = "encode")]
mod trellis_base;
#[cfg(feature = "lab")]
pub use trellis::LossyTrellis;
mod config;
#[cfg(feature = "encode")]
mod encode;
#[cfg(all(feature = "encode", feature = "zenpsy"))]
pub(crate) mod patch_rdo;
#[cfg(all(feature = "encode", feature = "zenpsy"))]
pub use patch_rdo::PatchRdoConfig;
#[cfg(feature = "encode")]
mod entropy_encode;
#[cfg(feature = "encode")]
mod partition;
mod qparams;
mod simd;
#[cfg(target_arch = "x86_64")]
mod split_avx2;
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod split_avx512;
#[cfg(target_arch = "aarch64")]
mod split_neon;
mod split_tables;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod split_wasm;
mod transfer;
#[cfg(feature = "encode")]
pub(crate) use config::{LossyConfig, adaptive_enabled, adaptive_mode};
#[cfg(feature = "lab")]
pub use config::{LossyLabSwitches, SmallLab};
#[cfg(all(test, feature = "encode"))]
pub(crate) use encode::encode_lossy;
#[cfg(all(feature = "lab", feature = "encode"))]
pub(crate) use encode::encode_lossy_coefs;
#[cfg(feature = "encode")]
pub(crate) use encode::encode_lossy_v4_frame_with_progress;
#[cfg(all(feature = "encode", feature = "zenpsy"))]
pub(crate) use encode::encode_lossy_v4_with_patch_rdo;
#[cfg(feature = "encode")]
pub(crate) use encode::{encode_lossy_v4_frame, encode_lossy_v4_with_progress};
#[cfg(all(test, feature = "encode"))]
use entropy_encode::ans_tables;
#[cfg(all(any(test, feature = "lab"), feature = "encode"))]
use entropy_encode::stripe_tokens;
#[cfg(feature = "encode")]
use entropy_encode::{
    Coded, HuffmanStripe, TokenHistogram, ans_tables_for_decisions, encode_ans_stripes,
    encode_huffman_stripes, encode_ternary_stripes, huffman_tables, seed_bank, seed_exact,
    split_units, stripe_counts_widths, stripe_raw_split, stripe_symbols,
};
#[cfg(feature = "encode")]
use partition::{small_on, superblocks_on};
use qparams::QParams;
pub(crate) use qparams::default_dc_step;
pub use quality_scale::{ButteraugliNorm, LossyQuality};

#[cfg(feature = "encode")]
use alloc::vec;
use alloc::vec::Vec;
#[cfg(all(feature = "encode", not(feature = "std")))]
use num_traits::Float as _;

#[cfg(all(feature = "encode", feature = "std"))]
use crate::Metadata;
#[cfg(feature = "encode")]
use crate::bits::BitWriter;
#[cfg(feature = "encode")]
use crate::put_varint;
#[cfg(feature = "encode")]
use crate::rans::{EncodeTables, Sym, encode_lanes_tables};
use crate::rans::{LOG_M, M, NL, RANS_L, Words};
use crate::{ByteReader, Channels, Error, ImageInfo, SampleType};
pub use coef::LossyEntropy;
#[cfg(feature = "encode")]
use coef::rl_token;
use coef::{NCH, Tables, ZIGZAG, ac_ctx, eob_ctx, rl_value};
pub use color::LossyColor;
#[cfg(feature = "encode")]
use how_far::Pulse;
pub use qybr::QYbrParams;

/// Validate a lossy plane-level encoder config using the exact same sample-aware
/// color and transfer resolution as whole-image and bounded streaming encoders.
#[cfg(feature = "encode")]
pub(crate) fn validate_plane_lossy_config(
    sample: SampleType,
    cicp: crate::Cicp,
    parametric_cicp: Option<crate::ParametricCicp>,
    cfg: &LossyConfig,
) -> Result<(), Error> {
    let mut probe = ImageInfo::new(1, 1, Channels::Rgb, sample).with_cicp(cicp);
    if let Some(p) = parametric_cicp {
        probe = probe.with_parametric_cicp(p);
    }
    let kind = InputKind::of(&probe).ok_or(Error::Unsupported("lossy plane sample type"))?;
    let _ = xyb_power::resolve_encoder_color_and_transfer(
        &probe,
        kind,
        cfg.color,
        cfg.color_explicit,
        cfg.decode_speed,
        cfg.qybr_params,
    )?;
    Ok(())
}

/// Entropy-work counts of the quantized image: [run-level tokens, coded
/// groups (split-Huffman), block-channels with any coded group].
///
/// Computed purely from the per-block-channel zigzag support mask `sc.nz`
/// without reading `sc.q` (each set bit at `k` after `start` produces
/// `1 + ((k - start) >> 2)` run-level tokens, matching `stripe_tokens`
/// identically).
#[cfg(feature = "encode")]
fn side_stats(stripes: &[StripeCoefs], bw: usize, threads: usize) -> [u64; 3] {
    let _ = bw;
    let per: Vec<[u64; 3]> =
        crate::par::par_map(stripes.iter().collect(), threads, |_, sc: &StripeCoefs| {
            let (mut tokens, mut groups, mut coded) = (0u64, 0u64, 0u64);
            for &m in &sc.nz {
                tokens += 1; // EOB token
                let mut ac = m & !1;
                if ac != 0 {
                    groups += (63 - ac.leading_zeros() as u64).div_ceil(4);
                    coded += 1;
                    let mut start = 1u32;
                    while ac != 0 {
                        let k = ac.trailing_zeros();
                        ac &= ac - 1;
                        tokens += 1 + u64::from((k - start) >> 2);
                        start = k + 1;
                    }
                }
            }
            [tokens, groups, coded]
        });
    per.iter()
        .fold([0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
}

/// [`side_stats`] totals when the token count is already known: column-
/// group splitting preserves the per-block `nz` multiset, so groups and
/// coded totals are a linear `nz` scan with no coefficient walk.
#[cfg(feature = "encode")]
fn side_stats_lanes(stripes: &[StripeCoefs], tokens: u64) -> [u64; 3] {
    let (mut groups, mut coded) = (0u64, 0u64);
    for sc in stripes {
        for &m in &sc.nz {
            let ac = m & !1;
            if ac != 0 {
                groups += (63 - ac.leading_zeros() as u64).div_ceil(4);
                coded += 1;
            }
        }
    }
    [tokens, groups, coded]
}

/// Images up to this many pixels code both ways under a tier and keep
/// split-Huffman when it is smaller.
#[cfg(feature = "encode")]
const SMALL_IMAGE: usize = 1 << 16;

/// Predicted decode time of split-Huffman over run-level from the
/// encoder's counts `[tokens, groups, coded block-channels]`: per-mode
/// linear models calibrated to post-sparse/half-block SplitHuf decode
/// timings (Zen 5 AVX-512, Apple M6 NEON, and wasm128relaxed).
///
/// The `+0.10 ns/px` and `+7.8 us` intercept delta in `sh` capture
/// split-Huffman's per-block count decoding and 3-section Huffman setup so
/// nearly flat images still stay on run-level, while sparse-to-dense photos
/// reflect the `~12 ns/bc` sparse/half-block unpack cost.
#[cfg(feature = "encode")]
fn predicted_huf_ratio(px: f64, st: &[u64; 3]) -> f64 {
    let [tok, grp, bc] = st.map(|v| v as f64);
    let rl = 36_200.0 + 1.40 * px + 4.18 * tok;
    let sh = 44_000.0 + 1.50 * px + 1.25 * grp + 12.0 * bc;
    sh / rl
}

/// Largest predicted time ratio at which a tier takes split-Huffman.
#[cfg(feature = "encode")]
fn huf_max_ratio(speed: crate::DecodeSpeed) -> Option<f64> {
    use crate::DecodeSpeed as D;
    match speed {
        D::Compact => None,
        D::Balanced => Some(0.85),
        D::Fast | D::Fastest => Some(0.93),
    }
}

/// Pixel formats the lossy mode accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputKind {
    U8,
    U16,
    U32,
    F16,
    F32,
}

impl InputKind {
    /// Sample kind of a supported layout (gray, gray+alpha, RGB, RGBA).
    fn of(info: &ImageInfo) -> Option<InputKind> {
        if info.channels.is_native_model() {
            return None;
        }
        match info.sample {
            SampleType::U8 => Some(InputKind::U8),
            SampleType::U16 => Some(InputKind::U16),
            SampleType::U32 => Some(InputKind::U32),
            SampleType::F16 => Some(InputKind::F16),
            SampleType::F32 => Some(InputKind::F32),
            _ => None,
        }
    }
}

/// Color samples of a pixel: gray replicates its one channel.
fn color_index(ch: Channels) -> [usize; 3] {
    if matches!(ch, Channels::Gray | Channels::GrayAlpha) {
        [0, 0, 0]
    } else {
        [0, 1, 2]
    }
}

/// Non-finite input samples are coded as 0.
#[inline]
#[cfg(feature = "encode")]
fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Deinterleave one source row and extend its last pixel to the coded width.
/// Typed sample iteration avoids repeated byte-offset arithmetic and slice
/// bounds checks in the per-component loop.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "encode")]
fn fill_color_row<const BPS: usize>(
    row: &[u8],
    planes: &mut [f32],
    pw: usize,
    y: usize,
    w: usize,
    channels: usize,
    indices: [usize; 3],
    read: impl Fn(usize, &[u8; BPS]) -> f32,
) {
    let samples = row.as_chunks::<BPS>().0;
    for (c, channel) in indices.into_iter().enumerate() {
        let dst = &mut planes[(c * 8 + y) * pw..][..pw];
        for (sample, value) in samples
            .iter()
            .skip(channel)
            .step_by(channels)
            .zip(&mut dst[..w])
        {
            *value = read(c, sample);
        }
        let last = dst[w - 1];
        dst[w..].fill(last);
    }
}

/// Single-pass RGB8 / RGBA8 -> planar `f32` row fill through a 256-entry LUT
/// (`ci == [0, 1, 2]`), avoiding 3 strided passes over the input row.
#[cfg(feature = "encode")]
fn fill_rgb8_lut_row(
    row: &[u8],
    planes: &mut [f32],
    pw: usize,
    y: usize,
    w: usize,
    channels: usize,
    lut: &[f32; 256],
) {
    let (p0_all, rest) = planes.split_at_mut(8 * pw);
    let (p1_all, p2_all) = rest.split_at_mut(8 * pw);
    let d0 = &mut p0_all[y * pw..][..pw];
    let d1 = &mut p1_all[y * pw..][..pw];
    let d2 = &mut p2_all[y * pw..][..pw];
    if channels == 3 {
        for (x, p) in row[..w * 3].as_chunks::<3>().0.iter().enumerate() {
            d0[x] = lut[p[0] as usize];
            d1[x] = lut[p[1] as usize];
            d2[x] = lut[p[2] as usize];
        }
    } else {
        for (x, p) in row[..w * 4].as_chunks::<4>().0.iter().enumerate() {
            d0[x] = lut[p[0] as usize];
            d1[x] = lut[p[1] as usize];
            d2[x] = lut[p[2] as usize];
        }
    }
    let (l0, l1, l2) = (d0[w - 1], d1[w - 1], d2[w - 1]);
    d0[w..].fill(l0);
    d1[w..].fill(l1);
    d2[w..].fill(l2);
}

/// Single-pass RGB8 / RGBA8 -> planar `f32` row fill without a LUT (`ci == [0, 1, 2]`).
#[cfg(feature = "encode")]
fn fill_rgb8_direct_row(
    row: &[u8],
    planes: &mut [f32],
    pw: usize,
    y: usize,
    w: usize,
    channels: usize,
) {
    let (p0_all, rest) = planes.split_at_mut(8 * pw);
    let (p1_all, p2_all) = rest.split_at_mut(8 * pw);
    let d0 = &mut p0_all[y * pw..][..pw];
    let d1 = &mut p1_all[y * pw..][..pw];
    let d2 = &mut p2_all[y * pw..][..pw];
    if channels == 3 {
        for (x, p) in row[..w * 3].as_chunks::<3>().0.iter().enumerate() {
            d0[x] = p[0] as f32;
            d1[x] = p[1] as f32;
            d2[x] = p[2] as f32;
        }
    } else {
        for (x, p) in row[..w * 4].as_chunks::<4>().0.iter().enumerate() {
            d0[x] = p[0] as f32;
            d1[x] = p[1] as f32;
            d2[x] = p[2] as f32;
        }
    }
    let (l0, l1, l2) = (d0[w - 1], d1[w - 1], d2[w - 1]);
    d0[w..].fill(l0);
    d1[w..].fill(l1);
    d2[w..].fill(l2);
}

/// The encoder's row pipeline (`fill_block_row` in the encoder):
/// `rows(by, planes, extremes)` writes block row `by`'s color-converted (and
/// deringed) planes for every column of the image, `NCH * 8 * pw` samples,
/// plane-major, and the row's white/black blocks into `extremes` (integer
/// inputs when needed; otherwise left untouched). Shared with the passes that
/// recompute rows (the trellis, lab RDOQ).
#[cfg(feature = "encode")]
type RowPlanes<'a> = &'a (dyn Fn(usize, &mut [f32], &mut Vec<(u64, bool)>) + Sync);

/// SWAR test: whether any byte in `w` equals `0xFF`.
#[cfg(feature = "encode")]
#[inline(always)]
fn has_byte_ff(w: u64) -> bool {
    let inv = !w;
    (inv.wrapping_sub(0x0101_0101_0101_0101) & w & 0x8080_8080_8080_8080) != 0
}

/// Per block of one block row: the mask of white samples (every color
/// channel at its maximum code, raster order) and whether every sample has
/// every color channel at code 0. Columns and rows past the image edge
/// repeat the edge, as the planes do.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "encode")]
fn block_extremes(
    g: &Geom,
    pixels: &[u8],
    stride: usize,
    y0: usize,
    nci: usize,
    ci: [usize; 3],
    kind: InputKind,
    white_code: &[u32; 3],
    out: &mut Vec<(u64, bool)>,
) {
    out.clear();
    if kind == InputKind::U8 && ci == [0, 1, 2] && *white_code == [255, 255, 255] && nci == 3 {
        let full_bx = g.w / 8;
        let row_ptrs: [&[u8]; 8] =
            core::array::from_fn(|y| &pixels[(y0 + y).min(g.h - 1) * stride..]);
        for bx in 0..full_bx {
            let off = bx * 24;
            let mut white = 0u64;
            let mut any_nz = 0u64;
            for (y, row) in row_ptrs.iter().enumerate() {
                let s = &row[off..off + 24];
                let w0 = u64::from_ne_bytes(s[0..8].try_into().unwrap());
                let w1 = u64::from_ne_bytes(s[8..16].try_into().unwrap());
                let w2 = u64::from_ne_bytes(s[16..24].try_into().unwrap());
                any_nz |= w0 | w1 | w2;
                if has_byte_ff(w0) || has_byte_ff(w1) || has_byte_ff(w2) {
                    let base = y * 8;
                    for (x, p) in s.as_chunks::<3>().0.iter().enumerate() {
                        if *p == [255, 255, 255] {
                            white |= 1u64 << (base + x);
                        }
                    }
                }
            }
            out.push((white, any_nz == 0));
        }
        for bx in full_bx..g.bw {
            let mut white = 0u64;
            let mut black = true;
            for (y, row) in row_ptrs.iter().enumerate() {
                for x in 0..8 {
                    let at = (bx * 8 + x).min(g.w - 1) * 3;
                    let p = [row[at], row[at + 1], row[at + 2]];
                    if p == [255, 255, 255] {
                        white |= 1u64 << (y * 8 + x);
                    }
                    black &= p == [0, 0, 0];
                }
            }
            out.push((white, black));
        }
        return;
    }
    if kind == InputKind::U8 && ci == [0, 1, 2] && *white_code == [255, 255, 255] && nci == 4 {
        const RGB_MASK: u64 = u64::from_ne_bytes([0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0]);
        let full_bx = g.w / 8;
        let row_ptrs: [&[u8]; 8] =
            core::array::from_fn(|y| &pixels[(y0 + y).min(g.h - 1) * stride..]);
        for bx in 0..full_bx {
            let off = bx * 32;
            let mut white = 0u64;
            let mut any_nz = 0u64;
            for (y, row) in row_ptrs.iter().enumerate() {
                let s = &row[off..off + 32];
                let w0 = u64::from_ne_bytes(s[0..8].try_into().unwrap()) & RGB_MASK;
                let w1 = u64::from_ne_bytes(s[8..16].try_into().unwrap()) & RGB_MASK;
                let w2 = u64::from_ne_bytes(s[16..24].try_into().unwrap()) & RGB_MASK;
                let w3 = u64::from_ne_bytes(s[24..32].try_into().unwrap()) & RGB_MASK;
                any_nz |= w0 | w1 | w2 | w3;
                if has_byte_ff(w0) || has_byte_ff(w1) || has_byte_ff(w2) || has_byte_ff(w3) {
                    let base = y * 8;
                    for (x, p) in s.as_chunks::<4>().0.iter().enumerate() {
                        if p[0] == 255 && p[1] == 255 && p[2] == 255 {
                            white |= 1u64 << (base + x);
                        }
                    }
                }
            }
            out.push((white, any_nz == 0));
        }
        for bx in full_bx..g.bw {
            let mut white = 0u64;
            let mut black = true;
            for (y, row) in row_ptrs.iter().enumerate() {
                for x in 0..8 {
                    let at = (bx * 8 + x).min(g.w - 1) * 4;
                    let p = [row[at], row[at + 1], row[at + 2]];
                    if p == [255, 255, 255] {
                        white |= 1u64 << (y * 8 + x);
                    }
                    black &= p == [0, 0, 0];
                }
            }
            out.push((white, black));
        }
        return;
    }
    let bps = match kind {
        InputKind::U8 => 1,
        _ => 2,
    };
    let code = |row: &[u8], x: usize, c: usize| -> u32 {
        let at = (x * nci + ci[c]) * bps;
        if bps == 1 {
            row[at] as u32
        } else {
            u16::from_ne_bytes([row[at], row[at + 1]]) as u32
        }
    };
    for bx in 0..g.bw {
        let mut white = 0u64;
        let mut black = true;
        for y in 0..8 {
            let row = &pixels[(y0 + y).min(g.h - 1) * stride..];
            for x in 0..8 {
                let sx = (bx * 8 + x).min(g.w - 1);
                let c = [code(row, sx, 0), code(row, sx, 1), code(row, sx, 2)];
                if c == *white_code {
                    white |= 1 << (y * 8 + x);
                }
                black &= c == [0, 0, 0];
            }
        }
        out.push((white, black));
    }
}

/// Deringing for one block row (dering.rs): reshapes each block's white
/// samples in plane 0.
#[cfg(feature = "encode")]
fn dering_row(plane0: &mut [f32], pw: usize, extremes: &[(u64, bool)], cap: f32) {
    for (bx, &(white, _)) in extremes.iter().enumerate() {
        if white == 0 {
            continue;
        }
        let i = white.trailing_zeros() as usize;
        let top = plane0[(i / 8) * pw + bx * 8 + i % 8];
        // 31/255 of the white level, as mozjpeg's 31 of 255 codes.
        let cap = cap.min(top.abs() * (31.0 / 255.0));
        dering::dering_block(plane0, pw, bx * 8, white, top, cap);
    }
}

/// DC quantization for one channel of a block row, replacing the shared
/// quantizer's dead-zone rounding (which pulls every block mean toward zero:
/// flat white came back as 253-254 in YCoCg) with rounding to nearest. With
/// `extremes` (luma, default layout), a block whose source is entirely at
/// the maximum code rounds its DC up and one entirely at code 0 rounds it
/// down, so the decoder's clamp returns exact white and black.
#[cfg(feature = "encode")]
fn dc_row(
    coefs: &[f32],
    bw: usize,
    ch: usize,
    inv_step: f32,
    extremes: Option<&[(u64, bool)]>,
    q: &mut [i32],
    nz: &mut [u64],
) {
    const CAP: f32 = ((1 << 22) - 1) as f32;
    for bx in 0..bw {
        let c = coefs[bx * 64] * inv_step;
        let v = match extremes.map(|e| e[bx]) {
            Some((u64::MAX, _)) => c.ceil(),
            Some((_, true)) => c.floor(),
            _ => c.round(),
        };
        let v = v.clamp(-CAP, CAP) as i32;
        q[(bx * NCH + ch) * 64] = v;
        let m = &mut nz[bx * NCH + ch];
        *m = (*m & !1) | u64::from(v != 0);
    }
}

/// Lab: encoder override of the DC step multipliers (1/64 units, luma then
/// chroma); 0 keeps the defaults. Written to the file, so it decodes anywhere.
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static DC_STEP_OVERRIDE: [core::sync::atomic::AtomicU8; 2] = [
    core::sync::atomic::AtomicU8::new(0),
    core::sync::atomic::AtomicU8::new(0),
];

/// Lab A/B switch for nearest and clamp-aware DC rounding (on by default).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static DC_NEAREST: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

#[cfg(feature = "encode")]
pub(crate) fn dc_nearest(cfg: &LossyConfig) -> bool {
    #[cfg(feature = "lab")]
    {
        cfg.lab
            .dc_nearest
            .unwrap_or_else(|| DC_NEAREST.load(core::sync::atomic::Ordering::Relaxed))
    }
    #[cfg(not(feature = "lab"))]
    {
        let _ = cfg;
        true
    }
}

/// Lab: the DC step override of an encode ([`LossyLabSwitches::dc_step`]).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
fn lab_dc_step(cfg: &LossyConfig) -> [u8; 2] {
    cfg.lab.dc_step.unwrap_or_else(|| {
        DC_STEP_OVERRIDE
            .each_ref()
            .map(|s| s.load(core::sync::atomic::Ordering::Relaxed))
    })
}

#[derive(Clone, Copy)]
pub(crate) struct Geom {
    w: usize,
    h: usize,
    bw: usize,
    bh: usize,
    sb: usize,
}

impl Geom {
    fn new(w: u32, h: u32, sb: u32) -> Geom {
        Geom {
            w: w as usize,
            h: h as usize,
            bw: (w as usize).div_ceil(8),
            bh: (h as usize).div_ceil(8),
            sb: sb as usize,
        }
    }
    #[cfg(feature = "encode")]
    fn stripes(&self) -> usize {
        self.bh.div_ceil(self.sb)
    }
    /// Block rows [by0, by1) of stripe s.
    fn rows(&self, s: usize) -> (usize, usize) {
        let by0 = s * self.sb;
        (by0, (by0 + self.sb).min(self.bh))
    }
    fn active_lanes(&self) -> usize {
        self.bw.min(NL)
    }
}

/// Quantized coefficients of one stripe: `[(block * 3 + ch) * 64 + raster]`,
/// block = (by - by0) * bw + bx.
#[derive(Clone)]
#[cfg(feature = "encode")]
struct StripeCoefs {
    by0: usize,
    nby: usize,
    /// Blocks per row (the image's, or a column group's).
    bw: usize,
    q: Vec<i32>,
    /// Per (block, ch): bit k set when zigzag coefficient k is nonzero.
    nz: Vec<u64>,
    /// Per block: `0 = coded, 1 = bypass` (exact or kept); empty when no
    /// 4th DC control channel is present.
    bypass: Vec<u8>,
    /// With superblocks, one merge role per parent; empty otherwise.
    modes: Vec<u8>,
    /// Small transforms: per parent the bits of its 4x4 planes (bit c =
    /// plane c); empty without them.
    splits: Vec<u8>,
}

/// Channels coded together in one set of lane streams: channels
/// `ch0..ch0 + nch` of each block, laid out `[(block * nch + c) * 64]`. The
/// first channel's EOB / count context uses the lane's previous value of
/// that channel; the others use this block's first-channel value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub ch0: usize,
    pub nch: usize,
}

impl Group {
    /// All three channels in one group (4:4:4).
    pub(crate) const ALL: Group = Group { ch0: 0, nch: NCH };
}

/// LAB: a lossy file's entropy-decoded coefficients (quantized DCs from the
/// nested DC image in slot 0) as (block width, block height, coefficients
/// at `(block * 3 + channel) * 64 + natural index`, AC record bytes, DC
/// record bytes), for coder comparisons on identical symbols. One column
/// group, default layouts.
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) fn quantized_lab(data: &[u8]) -> Result<(usize, usize, Vec<i32>, usize, usize), Error> {
    if crate::parse::header::header_version(data)? == crate::parse::header::HEADER_VERSION {
        return v4::inspect_quantized(data);
    }
    Err(Error::Unsupported("version"))
}

/// LAB: superblock statistics of a lossy file: [parents, parents of 16x16,
/// 16x8 and 8x16 blocks, settings bytes].
#[cfg(all(feature = "lab", feature = "encode"))]
pub(crate) fn superblock_stats_lab(data: &[u8]) -> Result<[u64; 5], Error> {
    v4::inspect_superblock_stats(data)
}

/// LAB: small-transform statistics of a lossy file: [parents, merged
/// parents, 4x4 planes of plane 0, 1 and 2, settings bytes, AC record bytes].
#[cfg(all(feature = "lab", feature = "encode"))]
pub(crate) fn small_stats_lab(data: &[u8]) -> Result<[u64; 7], Error> {
    v4::inspect_small_stats(data)
}

/// LAB: the nested DC image of a lossy file (its info, packed samples and
/// stripe height), for side-information studies and coefficient-parity tests.
#[cfg(all(feature = "encode", feature = "lab"))]
pub(crate) fn dc_image_lab(data: &[u8]) -> Result<(ImageInfo, Vec<u8>, u32), Error> {
    #[cfg(feature = "lab")]
    if crate::parse::header::header_version(data)? == crate::parse::header::HEADER_VERSION {
        return v4::inspect_dc_image(data);
    }
    Err(Error::Unsupported("version"))
}

/// LAB: replaces low-frequency AC coefficients by their difference from a
/// prediction made from neighbouring blocks' (dequantized) DCs, in the
/// quantized domain, so a decoder could add it back exactly. Ratios from
/// linear / quadratic / bilinear ramps through the orthonormal DCT.
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
fn lf_pred_lab(
    stripes: &mut [StripeCoefs],
    g: &Geom,
    steps: &[[f32; 64]; 3],
    mode: u8,
    dc_rows: usize,
) {
    let cm = dct::dct_matrix();
    let fdct = |f: &dyn Fn(f32, f32) -> f32, ox: f32, oy: f32| -> [f32; 64] {
        let mut out = [0.0f32; 64];
        for v in 0..8 {
            for u in 0..8 {
                let mut s = 0.0;
                for y in 0..8 {
                    for x in 0..8 {
                        s += cm[v][y] * cm[u][x] * f(ox + x as f32, oy + y as f32);
                    }
                }
                out[v * 8 + u] = s;
            }
        }
        out
    };
    let ramp = |x: f32, _: f32| x;
    let a01 = fdct(&ramp, 0.0, 0.0)[1] / (fdct(&ramp, 8.0, 0.0)[0] - fdct(&ramp, -8.0, 0.0)[0]);
    let quad = |x: f32, _: f32| (x - 3.5) * (x - 3.5);
    let b02 = fdct(&quad, 0.0, 0.0)[2]
        / (fdct(&quad, -8.0, 0.0)[0] + fdct(&quad, 8.0, 0.0)[0] - 2.0 * fdct(&quad, 0.0, 0.0)[0]);
    let bil = |x: f32, y: f32| (x - 3.5) * (y - 3.5);
    let c11 = fdct(&bil, 8.0, 8.0)[0] - fdct(&bil, -8.0, 8.0)[0] - fdct(&bil, 8.0, -8.0)[0]
        + fdct(&bil, -8.0, -8.0)[0];
    let g11 = fdct(&bil, 0.0, 0.0)[9] / c11;
    let (bw, bh) = (g.bw, g.bh);
    // Dequantized DC of every block and channel.
    let mut dc = vec![0.0f32; bw * bh * NCH];
    for sc in stripes.iter() {
        for b in 0..sc.nby * bw {
            for ch in 0..NCH {
                dc[(sc.by0 * bw + b) * NCH + ch] = sc.q[(b * NCH + ch) * 64] as f32 * steps[ch][0];
            }
        }
    }
    let local = mode & 4 != 0;
    let up_ok = |by: usize| by > 0 && !(local && by.is_multiple_of(dc_rows));
    let down_ok = |by: usize| by + 1 < bh && !(local && (by + 1).is_multiple_of(dc_rows));
    let zz_of = |k: usize| ZIGZAG.iter().position(|&z| z as usize == k).unwrap();
    let ks: &[usize] = if mode & 2 != 0 {
        &[1, 8, 2, 16, 9]
    } else {
        &[1, 8]
    };
    let gate = mode & 8 != 0;
    // Both one-sided slopes agree within 50% of the larger one.
    let smooth = |a: f32, c: f32, b: f32| {
        let (s1, s2) = (c - a, b - c);
        !gate || (s1 - s2).abs() <= 0.5 * s1.abs().max(s2.abs())
    };
    for sc in stripes.iter_mut() {
        for r in 0..sc.nby {
            let by = sc.by0 + r;
            for bx in 0..bw {
                let b = r * bw + bx;
                for ch in 0..NCH {
                    let at = |y: usize, x: usize| dc[(y * bw + x) * NCH + ch];
                    let c = at(by, bx);
                    let l = if bx > 0 { at(by, bx - 1) } else { c };
                    let rr = if bx + 1 < bw { at(by, bx + 1) } else { c };
                    let u = if up_ok(by) { at(by - 1, bx) } else { c };
                    let d = if down_ok(by) { at(by + 1, bx) } else { c };
                    let diag = up_ok(by) && down_ok(by) && bx > 0 && bx + 1 < bw;
                    for &k in ks {
                        let hs = smooth(l, c, rr);
                        let vs = smooth(u, c, d);
                        let p = match k {
                            1 if hs => a01 * (rr - l),
                            8 if vs => a01 * (d - u),
                            2 if hs => b02 * (l + rr - 2.0 * c),
                            16 if vs => b02 * (u + d - 2.0 * c),
                            1 | 8 | 2 | 16 => 0.0,
                            _ if diag && hs && vs => {
                                g11 * (at(by + 1, bx + 1) - at(by + 1, bx - 1) - at(by - 1, bx + 1)
                                    + at(by - 1, bx - 1))
                            }
                            _ => 0.0,
                        };
                        let pq = (p / steps[ch][k]).round() as i32;
                        let i = (b * NCH + ch) * 64 + k;
                        sc.q[i] -= pq;
                        let z = zz_of(k);
                        let m = &mut sc.nz[b * NCH + ch];
                        if sc.q[i] != 0 {
                            *m |= 1 << z;
                        } else {
                            *m &= !(1 << z);
                        }
                    }
                }
            }
        }
    }
}

/// Default lossy column group width in pixels; images wider than this get
/// groups. Zen 4, 12 threads: 43534x900 screenshots 2.3x, 32768x2048
/// photos +68%, 1 thread unchanged, +0.4..+1.0% bytes (4096-wide groups:
/// 2.6x / +70% for +0.9..+2.0% bytes and -2..-4% at 1 thread; each unit's
/// 16 lane states cost 64 bytes). benchmarks/lossy_column_groups_zen4_2026-10-03.md.
#[cfg(feature = "encode")]
const AUTO_GROUP_COLS: usize = 8192;

/// DC stripe height in block rows for lossy stripes `sb` block rows tall in
/// a `width` x `height` image: a multiple of the lossy stripe height (a DC
/// stripe covers whole lossy stripes), at least about 8 block rows, and
/// taller where the tier allows: `Balanced` (and no tier) keeps at least 32
/// DC stripes per image, `Compact` at least 8 (16 with a decoder memory
/// budget), as the largest power-of-two pixel height <= height / N, and one
/// for small images (`compact_one_dc_stripe`); `Fast`/`Fastest` stay at 8
/// block rows. Each DC boundary costs bytes, but a DC stripe is decoded
/// serially, so many-thread decode speed tracks the number of DC stripes
/// (benchmarks/lossy_stripe_decode_2026-10-07, lossy_dc_schedule_2026-10-07,
/// lossy_dc_limits_2026-10-07).
/// LAB: `set_lossy_dc_stripes` overrides the lossy stripes per DC stripe.
#[cfg(feature = "encode")]
pub(crate) fn dc_stripe_rows(cfg: &LossyConfig, sb: u32, width: u32, height: u32) -> usize {
    let sb = sb.max(1) as usize;
    #[cfg(feature = "lab")]
    match cfg
        .lab
        .dc_stripes
        .unwrap_or_else(|| DC_STRIPES_LAB.load(core::sync::atomic::Ordering::Relaxed))
    {
        0 => {}
        k => return (sb * k as usize).min(u32::MAX as usize),
    }
    let base = sb * (8 / sb).max(1);
    use crate::DecodeSpeed as D;
    let min_stripes = match cfg.decode_speed.unwrap_or(D::Balanced) {
        D::Compact if compact_one_dc_stripe(cfg, width, height) => {
            // Whole lossy stripes covering the image.
            return base.max((height as usize).div_ceil(8).div_ceil(sb) * sb);
        }
        // Without a memory budget at least 8 (benchmarks/lossy_dc_limits_2026-10-07).
        D::Compact if cfg.decoder_memory_limit.is_none() => 8,
        D::Compact => 16,
        D::Balanced => 32,
        D::Fast | D::Fastest => return base,
    };
    let target_px = (height as usize / min_stripes).max(1);
    // Largest power of two <= target, in block rows, whole lossy stripes.
    let rows = (1usize << target_px.ilog2()) / 8 / sb * sb;
    base.max(rows)
}

/// `Compact` codes images of up to `COMPACT_ONE_DC_PIXELS` with one DC
/// stripe. Each DC boundary costs bytes: one stripe instead of 2-4 saves
/// 3.2-4.3% at q5, 1.0-1.2% at q30 and 0.3-0.4% at q90 (128-256 tall).
/// One-thread decodes (`decode`), streaming and the first row stay within a
/// few percent up to 2048x2048, but with more threads one DC stripe is a
/// serial chain: at 256x256 up to -37% at 4-8 threads on M4 and N1 (at most
/// +37 / +156 us) and -20% on Zen 4; at 512x512 up to -50% (+152 / +465 us)
/// (benchmarks/lossy_dc_schedule_2026-10-07). A decoder memory budget keeps
/// the 16-stripe rule: one DC stripe raises the planner's estimate (2 x 64
/// bytes per block of a DC stripe per worker) far more than the decoder's
/// use.
#[cfg(feature = "encode")]
fn compact_one_dc_stripe(cfg: &LossyConfig, width: u32, height: u32) -> bool {
    cfg.decoder_memory_limit.is_none()
        && u64::from(width) * u64::from(height) <= COMPACT_ONE_DC_PIXELS
}

/// Largest image `Compact` codes with one DC stripe (256 x 256).
#[cfg(feature = "encode")]
const COMPACT_ONE_DC_PIXELS: u64 = 65_536;

/// LAB: lossy stripes per DC stripe (0 = automatic).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static DC_STRIPES_LAB: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

/// LAB (coefgap study): the decode-cost proxy of EOB block-bucket contexts
/// (see `eob_bucket_proxy`).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static EOB_BKT_PROXY: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// LAB: the proxy's mode (see `eob_bucket_proxy`), 1 by default.
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static EOB_BKT_PROXY_MODE: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(1);

/// LAB: an offset added to every proxy bucket (0; 1 only to check that the
/// proxy reaches the kernels: decodes then go wrong).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static EOB_BKT_PROBE: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

/// LAB (coefgap study): the decode work of an EOB context split by a
/// per-block bucket (a candidate format change, not implemented): per stripe
/// the luma DC gradient |DC - left DC| + |DC - above DC| of every block,
/// quantized by three thresholds into an EOB context offset (bucket x 24),
/// which the run-level kernels load at each block start and add to the EOB
/// context. The entropy decode has no DC values yet, so this proxy runs the
/// same arithmetic on a zero buffer and scales the offsets by a runtime zero:
/// the coefficients and pixels stay exact. Not modelled: moving the stripe's
/// DC rows ahead of its entropy decode in multi-threaded schedules.
#[cfg(feature = "lab")]
#[allow(dead_code)]
fn eob_bucket_proxy(nb: usize, bw: usize) -> Option<alloc::vec::Vec<u32>> {
    use core::sync::atomic::Ordering::Relaxed;
    // Modes: 0 off, 1 bucket pass and kernel loads, 2 the pass only (the
    // kernels get no buckets), 3 the kernel loads only (a zero array).
    let mode = EOB_BKT_PROXY_MODE.load(Relaxed);
    if !EOB_BKT_PROXY.load(Relaxed) || mode == 0 {
        return None;
    }
    let mut out = alloc::vec![0u32; nb + NL];
    if mode != 3 {
        let dc = alloc::vec![0i32; nb];
        let zero = core::hint::black_box(0u32);
        let probe = EOB_BKT_PROBE.load(Relaxed);
        let th = [4i32, 12, 32];
        let bucket = |g: i32| -> u32 {
            ((g > th[0]) as u32 + (g > th[1]) as u32 + (g > th[2]) as u32) * 24 * zero + probe
        };
        for (r, (row, o)) in dc.chunks(bw).zip(out[..nb].chunks_mut(bw)).enumerate() {
            // Left neighbours in the row; the row above inside the stripe.
            o[0] = bucket(if r > 0 {
                (row[0] - dc[(r - 1) * bw]).abs()
            } else {
                0
            });
            if r > 0 {
                let up = &dc[(r - 1) * bw..r * bw];
                for (((v, &d), &l), &u) in o[1..].iter_mut().zip(&row[1..]).zip(row).zip(&up[1..]) {
                    *v = bucket((d - l).abs() + (d - u).abs());
                }
            } else {
                for ((v, &d), &l) in o[1..].iter_mut().zip(&row[1..]).zip(row) {
                    *v = bucket((d - l).abs());
                }
            }
        }
        if mode == 2 {
            core::hint::black_box(&out);
            return None;
        }
    }
    Some(out)
}

// Called only from the x86 two-stripe decode path; other targets never use it.
#[cfg(not(feature = "lab"))]
#[allow(dead_code)]
fn eob_bucket_proxy(_: usize, _: usize) -> Option<alloc::vec::Vec<u32>> {
    None
}

/// LAB (coefgap study): an override of how the lossy encoder picks its
/// table counts ([`TABLE_K_DEFAULT`]: the production rule,
/// `coef::k_search_share`): 0 the effort's budgets, 1 the budgets' clusters
/// merged down to the count that codes smallest (`coef::merge_by_cost`), 2 the
/// counts whose seeded tables code smallest (`coef::KSearch`; split-Huffman:
/// `huf::HSearch`), 3 mode 2 only where the tables weigh
/// (`coef::K_SEARCH_MIN_SHARE`; the production rule from effort 7.5).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static TABLE_K_SEARCH: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(TABLE_K_DEFAULT);

/// LAB: [`TABLE_K_SEARCH`] without an override.
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) const TABLE_K_DEFAULT: u8 = u8::MAX;

/// LAB (coefgap study): lanes of the nested DC image (0 = the lossless
/// encoder's default, `default_lanes`).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) static DC_LANES_LAB: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

/// The lab table-count override of an encode
/// ([`LossyLabSwitches::table_k_mode`]; `u8::MAX`, none: the production rule,
/// always without `lab`).
#[cfg(feature = "encode")]
pub(crate) fn table_k_mode(cfg: &LossyConfig) -> u8 {
    #[cfg(feature = "lab")]
    {
        cfg.lab
            .table_k_mode
            .unwrap_or_else(|| TABLE_K_SEARCH.load(core::sync::atomic::Ordering::Relaxed))
    }
    #[cfg(not(feature = "lab"))]
    {
        let _ = cfg;
        u8::MAX
    }
}

/// LAB: the base tables of matrix `id` (`0` = XYB, `1` = QYbr, raster order).
#[cfg(feature = "lab")]
#[doc(hidden)]
#[cfg(feature = "encode")]
pub fn lab_base_tables(id: u8) -> Option<[[f32; 64]; 3]> {
    (id <= 1).then(|| {
        let qp = QParams::from_quality(90.0, LossyColor::QYbr, id);
        [0, 1, 2].map(|c| qp.base(c))
    })
}

/// The nested DC image's lane count (`None` = the lossless default).
#[cfg(feature = "encode")]
fn dc_lanes(cfg: &LossyConfig) -> Option<u32> {
    #[cfg(feature = "lab")]
    {
        let n = cfg
            .lab
            .dc_lanes
            .unwrap_or_else(|| DC_LANES_LAB.load(core::sync::atomic::Ordering::Relaxed));
        if n > 0 {
            return Some(n);
        }
    }
    let _ = cfg;
    None
}

/// Lossy column group width for an image `w` wide (0 = none; else a
/// multiple of 8 below `w`).
#[cfg(feature = "encode")]
pub(crate) fn lossy_group_cols(cfg: &LossyConfig, w: usize) -> usize {
    let g = match cfg.column_groups {
        Some(g) => g as usize & !7,
        None if w > AUTO_GROUP_COLS => AUTO_GROUP_COLS,
        None => 0,
    };
    if g == 0 || g >= w { 0 } else { g }
}

/// Lab: entropy mode and the independent bank/scope selection.
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) fn lab_entropy_seed(
    file: &[u8],
) -> Result<(LossyEntropy, crate::seeds::Selection), Error> {
    if crate::parse::header::header_version(file)? == crate::parse::header::HEADER_VERSION {
        return v4::inspect_models(file).map(|(coder, seed, _)| (coder, seed));
    }
    Err(Error::Unsupported("version"))
}

/// Lab: the entropy mode and AC entropy-table payload bytes of a lossy
/// file: the length-prefixed table section between the parameter envelope
/// and the head records / nested heads (what `Tables::write` /
/// `huf::HufTables::write` produced). Reads the same grammar as
/// [`lab_entropy_seed`].
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) fn lab_ac_table_bytes(file: &[u8]) -> Result<(LossyEntropy, u64), Error> {
    if crate::parse::header::header_version(file)? == crate::parse::header::HEADER_VERSION {
        return v4::inspect_models(file).map(|(coder, _, bytes)| (coder, bytes));
    }
    Err(Error::Unsupported("version"))
}

mod decode;
#[cfg(feature = "lab")]
pub(crate) use decode::IDCT_FMA;
#[cfg(feature = "encode")]
pub(crate) use decode::MapKind;
#[cfg(all(
    target_arch = "x86_64",
    any(test, all(feature = "lab", feature = "std"))
))]
pub(crate) use decode::force_gather;
#[cfg(all(target_arch = "x86_64", feature = "lab", feature = "std"))]
pub(crate) use decode::kernel_choice_str;
use decode::parse::RansTables;
use decode::recon::{
    RECON_CHUNK, color_chunk_block_rows, color_chunk_row, dc_values, decode_coefficient_unit,
    decode_split_side, decode_ternary_side, fill_dc, flat_run, pack_rows, recon_chunk_blocks,
    recon_stripe, recon_stripe_split_fused, recon_stripe_ternary_fused, split_unpack,
};
#[cfg(all(test, feature = "encode", feature = "lab", feature = "std"))]
pub(crate) use decode::scoped_recon_chunk_override;
#[cfg(all(feature = "std", feature = "lab"))]
pub(crate) use decode::set_keep_scratch;
pub(crate) use decode::{
    decoder_recon_bytes, decoder_table_bytes, decoder_transfer_table_bytes, prof,
};

/// Whether CICP + optional `ParametricCicp` defines a known transfer function
/// usable by integer XYB.
pub(crate) fn has_cicp_transfer(
    cicp: crate::Cicp,
    parametric: Option<&crate::ParametricCicp>,
) -> bool {
    transfer::Transfer::from_cicp(cicp.transfer_characteristics).is_some()
        || (cicp.transfer_characteristics == 2
            && parametric.and_then(|p| p.custom_gamma()).is_some())
}
#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
pub(crate) use decode::{set_dc_split, set_pairs, set_recon_chunk};
#[allow(unused_imports)]
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use decode::{split_group, split_unpack_bc};

#[cfg(all(test, feature = "encode"))]
pub(crate) mod tests;

#[cfg(all(test, feature = "encode"))]
mod color_precision_tests;

#[cfg(all(test, feature = "encode"))]
mod hdr_precision_lab_tests;

#[cfg(all(test, feature = "encode"))]
mod pack_tests;

#[cfg(all(test, feature = "std", feature = "encode"))]
mod bundle_tests;

mod precision;
