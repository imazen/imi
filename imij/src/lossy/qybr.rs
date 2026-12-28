//! Production `QYbr` (`LossyColor::QYbr`) quadratic constant-luminance
//! opponent color transform.
//!
//! `QYbr` codes RGB code values in normalized `[0, 1]` (scaled to `[0, full]`
//! for 8-bit / 16-bit integer grids) into `(Y_cl, By, Rg)`:
//! - `s_gam = w_r * r + w_g * g + w_b * b`
//! - `rg = r - g`, `by = b - s_gam`
//! - `q = k0 * rg^2 + k2 * by^2`
//! - `s_cl = (s_gam + q) / (1 + alpha * q)`
//!
//! The normative inverse is a branch-free, zero-`sqrt`, non-FMA IEEE binary32
//! polynomial (`15` non-FMA arithmetic ops/pixel plus `3` plane-unscale
//! multiplies) parameterized by 5 validated floats
//! `QYbrParams { g1, g2, k0, k2, alpha }`:
//! - `s_gam = s_cl - q * (1 - (alpha / full) * s_cl)`
//! - `b = s_gam + by`
//! - `g = (s_gam - g1 * rg) - g2 * by`
//! - `r = g + rg`
//!
//! The default sRGB / BT.709 parameter set occupies 0 extra wire bytes;
//! non-default sets (Display P3, BT.2020, BT.601, HLG, PQ, Linear, or
//! `ParametricCicp` custom primaries) carry 5 little-endian `f32` values
//! (20 bytes) under V4 quantizer bit 4 so decoding is 100% self-describing
//! and bit-identical across x86-64 AVX-512 VBMI, x86-64 AVX2, AArch64 NEON,
//! Wasm SIMD128 (strict and bit-exact relaxed-SIMD), and scalar.

#[cfg(test)]
use super::color::rne_pos;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::xyb_power::{
    clamp_v128, pack4_rgb8_wasm128, store4_rgb16_wasm128, store8_packed_rgb8_wasm128,
};
#[cfg(target_arch = "aarch64")]
use super::xyb_power::{store_rgb8_neon, store_rgb8x16_neon, store_rgb16_neon};
use super::xyb_power::{store_rgb8_scalar, store_rgb16_scalar};
#[cfg(target_arch = "x86_64")]
use super::xyb_power::{store_rgb8_v3, store_rgb16_v3};
use crate::{Cicp, ImageInfo, ParametricCicp};
use archmage::prelude::*;

/// V4 quantizer presence bit for explicit `QYbrParams` (5 x `f32`, 20 bytes).
/// Omitted when all 5 parameters bitwise match [`QYbrParams::SRGB`].
pub(super) const QUANTIZER_BIT: u64 = 1 << 4;

/// Default U8 / U32 plane scales (`p0 = s_cl`, `p1 = 0.5389094 * by`,
/// `p2 = 0.5 * rg`).
pub(super) const DEFAULT_SCALES_U8: [f32; 3] = [1.0, 0.538_909_4, 0.5];

/// Default U16 plane scales (`DEFAULT_SCALES_U8 / 257.0`), matching 0..255
/// DCT plane units so quality scales and matrix 5 map like 8-bit.
pub(super) const DEFAULT_SCALES_U16: [f32; 3] = [
    DEFAULT_SCALES_U8[0] / 257.0,
    DEFAULT_SCALES_U8[1] / 257.0,
    DEFAULT_SCALES_U8[2] / 257.0,
];

/// Validated 5-parameter specification of the [`crate::LossyColor::QYbr`]
/// constant-luminance opponent transform.
///
/// The inverse derives green from `(s_gam, rg, by)` using `(g1, g2)` where
/// `g1 = w_r / (w_r + w_g)` and `g2 = w_b / (w_r + w_g)`, and removes the
/// quadratic constant-luminance lift using `(k0, k2, alpha)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QYbrParams {
    g1: f32,
    g2: f32,
    k0: f32,
    k2: f32,
    alpha: f32,
}

impl Default for QYbrParams {
    fn default() -> Self {
        Self::SRGB
    }
}

impl QYbrParams {
    /// Default sRGB / BT.709 constant-luminance parameters (0 extra wire bytes).
    #[allow(clippy::excessive_precision)]
    pub const SRGB: Self = Self {
        g1: 0.229_146_36, // 0.2126 / (0.2126 + 0.7152)
        g2: 0.077_818_49, // 0.0722 / (0.2126 + 0.7152)
        k0: 0.447_567,
        k2: 0.265_320,
        alpha: 0.9,
    };

    /// Display P3 with sRGB / ~gamma-2.2 transfer.
    #[allow(clippy::excessive_precision)]
    pub const DISPLAY_P3: Self = Self {
        g1: 0.248_692_62, // 0.22897456 / (0.22897456 + 0.69173852)
        g2: 0.086_114_78, // 0.07928691 / (0.22897456 + 0.69173852)
        k0: 0.463,
        k2: 0.288,
        alpha: 0.9,
    };

    /// Rec. 2020 with SDR / ~gamma-2.2 transfer.
    #[allow(clippy::excessive_precision)]
    pub const BT2020: Self = Self {
        g1: 0.279_260_13, // 0.2627 / (0.2627 + 0.6780)
        g2: 0.063_038_16, // 0.0593 / (0.2627 + 0.6780)
        k0: 0.554,
        k2: 0.246,
        alpha: 1.0,
    };

    /// Rec. 601 with SDR transfer.
    #[allow(clippy::excessive_precision)]
    pub const BT601: Self = Self {
        g1: 0.337_471_78, // 0.299 / (0.299 + 0.587)
        g2: 0.128_668_17, // 0.114 / (0.299 + 0.587)
        k0: 0.447_567,
        k2: 0.265_320,
        alpha: 0.9,
    };

    /// Rec. 2100 HLG (BT.2020 primaries + HLG transfer).
    pub const BT2100_HLG: Self = Self {
        g1: Self::BT2020.g1,
        g2: Self::BT2020.g2,
        k0: 0.710,
        k2: 0.339,
        alpha: 0.7,
    };

    /// Rec. 2100 PQ (BT.2020 primaries + PQ transfer).
    pub const BT2100_PQ: Self = Self {
        g1: Self::BT2020.g1,
        g2: Self::BT2020.g2,
        k0: 1.474,
        k2: 1.178,
        alpha: 0.9,
    };

    /// Linear-light BT.709 (exact constant luminance: `k0 = k2 = alpha = 0`).
    pub const LINEAR_BT709: Self = Self {
        g1: Self::SRGB.g1,
        g2: Self::SRGB.g2,
        k0: 0.0,
        k2: 0.0,
        alpha: 0.0,
    };

    /// Construct validated `QYbrParams`.
    ///
    /// Rejects non-finite values and out-of-range coefficients (`g1, g2 in
    /// [0, 1]`, `k0, k2 in [0, 4]`, `alpha in [0, 2]`).
    #[must_use]
    pub const fn new(g1: f32, g2: f32, k0: f32, k2: f32, alpha: f32) -> Option<Self> {
        if !(g1.is_finite()
            && g2.is_finite()
            && k0.is_finite()
            && k2.is_finite()
            && alpha.is_finite())
        {
            return None;
        }
        if g1 < 0.0 || g1 > 1.0 || g2 < 0.0 || g2 > 1.0 {
            return None;
        }
        if k0 < 0.0 || k0 > 4.0 || k2 < 0.0 || k2 > 4.0 {
            return None;
        }
        if alpha < 0.0 || alpha > 2.0 {
            return None;
        }
        Some(Self {
            g1,
            g2,
            k0,
            k2,
            alpha,
        })
    }

    /// Derive optimal `QYbrParams` from an image's CICP and optional
    /// parametric CICP metadata.
    #[must_use]
    pub fn from_image_info(info: &ImageInfo) -> Self {
        Self::from_cicp(info.cicp(), info.parametric_cicp())
    }

    /// Derive optimal `QYbrParams` from CICP and optional parametric CICP.
    #[must_use]
    pub fn from_cicp(cicp: Cicp, parametric: Option<&ParametricCicp>) -> Self {
        let custom_prim = parametric.and_then(|p| p.custom_primaries());
        let custom_gamma = parametric.and_then(|p| p.custom_gamma());
        let (g1, g2, has_custom_weights) = if let Some(cp) = custom_prim {
            let [wr, wg, wb] = cp.luminance_weights();
            let rg = wr + wg;
            if wr >= 0.0 && wg >= 0.0 && wb >= 0.0 && rg > 0.1 {
                let g1 = (wr / rg) as f32;
                let g2 = (wb / rg) as f32;
                if (0.0..=1.0).contains(&g1) && (0.0..=1.0).contains(&g2) {
                    (g1, g2, true)
                } else {
                    (Self::SRGB.g1, Self::SRGB.g2, false)
                }
            } else {
                (Self::SRGB.g1, Self::SRGB.g2, false)
            }
        } else {
            let pair = match cicp.color_primaries {
                1 | 2 => (Self::SRGB.g1, Self::SRGB.g2),
                11 | 12 => (Self::DISPLAY_P3.g1, Self::DISPLAY_P3.g2),
                9 => (Self::BT2020.g1, Self::BT2020.g2),
                5 | 6 => (Self::BT601.g1, Self::BT601.g2),
                _ => (Self::SRGB.g1, Self::SRGB.g2),
            };
            (pair.0, pair.1, false)
        };

        let (k0, k2, alpha) = match cicp.transfer_characteristics {
            // Linear light: exact zero-error constant luminance.
            8 => (0.0, 0.0, 0.0),
            // SMPTE ST 2084 PQ.
            16 => (
                Self::BT2100_PQ.k0,
                Self::BT2100_PQ.k2,
                Self::BT2100_PQ.alpha,
            ),
            // ARIB STD-B67 HLG.
            18 => (
                Self::BT2100_HLG.k0,
                Self::BT2100_HLG.k2,
                Self::BT2100_HLG.alpha,
            ),
            // Parametric custom gamma (TC=2) or explicit Gamma 2.8 (TC=5) or
            // custom primaries: analytically fit (k0, k2, alpha) over the RGB cube.
            2 if custom_gamma.is_some() => {
                Self::fit_gamma_params(g1, g2, f64::from(custom_gamma.unwrap().exponent()))
            }
            5 => Self::fit_gamma_params(g1, g2, 2.8),
            // SDR transfers (sRGB, BT.709, Gamma 2.2, Unspecified).
            _ if has_custom_weights => Self::fit_gamma_params(g1, g2, 2.2),
            _ => match cicp.color_primaries {
                11 | 12 => (
                    Self::DISPLAY_P3.k0,
                    Self::DISPLAY_P3.k2,
                    Self::DISPLAY_P3.alpha,
                ),
                9 => (Self::BT2020.k0, Self::BT2020.k2, Self::BT2020.alpha),
                _ => (Self::SRGB.k0, Self::SRGB.k2, Self::SRGB.alpha),
            },
        };

        Self {
            g1,
            g2,
            k0,
            k2,
            alpha,
        }
    }

    /// Analytical 27-point RGB-cube least-squares fit of `(k0, k2, alpha)` for
    /// arbitrary primary weights `(g1, g2)` and decoding exponent `gamma`.
    fn fit_gamma_params(g1: f32, g2: f32, gamma: f64) -> (f32, f32, f32) {
        if !gamma.is_finite() || gamma <= 1.001 {
            return (0.0, 0.0, 0.0);
        }
        let inv_sum = 1.0 / (1.0 + f64::from(g2));
        let wr = f64::from(g1) * inv_sum;
        let wg = (1.0 - f64::from(g1)) * inv_sum;
        let wb = f64::from(g2) * inv_sum;
        let alpha = ((gamma - 1.0) / 1.2).clamp(0.0, 1.0) * 0.9;
        let inv_g = 1.0 / gamma;
        let grid = [0.0f64, 0.5, 1.0];
        let (mut a00, mut a01, mut a11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &r in &grid {
            for &g in &grid {
                for &b in &grid {
                    let s_gam = wr * r + wg * g + wb * b;
                    let rg = r - g;
                    let by = b - s_gam;
                    let x0 = rg * rg;
                    let x1 = by * by;
                    if x0 + x1 < 1e-12 {
                        continue;
                    }
                    let y_lin = wr * super::transfer::pow(r, gamma)
                        + wg * super::transfer::pow(g, gamma)
                        + wb * super::transfer::pow(b, gamma);
                    let y_cl = super::transfer::pow(y_lin, inv_g);
                    let denom = 1.0 - alpha * y_cl;
                    if denom <= 1e-6 {
                        continue;
                    }
                    let q_target = (y_cl - s_gam) / denom;
                    a00 += x0 * x0;
                    a01 += x0 * x1;
                    a11 += x1 * x1;
                    b0 += x0 * q_target;
                    b1 += x1 * q_target;
                }
            }
        }
        let det = a00 * a11 - a01 * a01;
        if det.abs() < 1e-12 {
            return (Self::SRGB.k0, Self::SRGB.k2, Self::SRGB.alpha);
        }
        let k0 = ((a11 * b0 - a01 * b1) / det).clamp(0.0, 4.0) as f32;
        let k2 = ((-a01 * b0 + a00 * b1) / det).clamp(0.0, 4.0) as f32;
        (k0, k2, alpha as f32)
    }

    #[inline]
    #[must_use]
    pub const fn g1(self) -> f32 {
        self.g1
    }

    #[inline]
    #[must_use]
    pub const fn g2(self) -> f32 {
        self.g2
    }

    #[inline]
    #[must_use]
    pub const fn k0(self) -> f32 {
        self.k0
    }

    #[inline]
    #[must_use]
    pub const fn k2(self) -> f32 {
        self.k2
    }

    #[inline]
    #[must_use]
    pub const fn alpha(self) -> f32 {
        self.alpha
    }

    #[cfg(feature = "encode")]
    #[inline]
    pub(super) const fn to_array(self) -> [f32; 5] {
        [self.g1, self.g2, self.k0, self.k2, self.alpha]
    }

    #[cfg(any(test, feature = "encode"))]
    #[inline]
    pub(super) fn is_default_bits(self) -> bool {
        [self.g1, self.g2, self.k0, self.k2, self.alpha]
            .into_iter()
            .zip([
                Self::SRGB.g1,
                Self::SRGB.g2,
                Self::SRGB.k0,
                Self::SRGB.k2,
                Self::SRGB.alpha,
            ])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Forward luma weights `[w_r, w_g, w_b]` derived algebraically from
    /// `(g1, g2)` so forward + inverse cancel to IEEE f32 precision.
    #[cfg(feature = "encode")]
    #[inline]
    pub(super) fn luma_weights(self) -> [f32; 3] {
        let inv = 1.0 / (1.0 + self.g2 as f64);
        let wr = (self.g1 as f64 * inv) as f32;
        let wg = ((1.0 - self.g1 as f64) * inv) as f32;
        let wb = (self.g2 as f64 * inv) as f32;
        [wr, wg, wb]
    }
}

/// Row-invariant pre-scaled `QYbr` constants hoisted outside per-block loops.
#[derive(Clone, Copy)]
pub(super) struct ScaledParams {
    pub g1: f32,
    pub g2: f32,
    pub k0_s: f32,
    pub k2_s: f32,
    pub alpha_s: f32,
    pub full: f32,
    pub hi_cl: f32,
    pub lo_c: f32,
    pub hi_c: f32,
}

impl ScaledParams {
    #[inline]
    pub(super) fn new(params: QYbrParams, full: f32) -> Self {
        Self {
            g1: params.g1,
            g2: params.g2,
            k0_s: params.k0 / full,
            k2_s: params.k2 / full,
            alpha_s: params.alpha / full,
            full,
            hi_cl: full * 1.2,
            lo_c: -full * 2.0,
            hi_c: full * 2.0,
        }
    }
}

#[cfg(all(feature = "encode", target_arch = "x86_64", feature = "avx512"))]
#[arcane]
#[allow(clippy::too_many_arguments)]
fn forward_rows_v4(
    token: X64V4Token,
    wr: f32,
    wg: f32,
    wb: f32,
    k0_s: f32,
    k2_s: f32,
    alpha_s: f32,
    scale: [f32; 3],
    p0: &mut [f32],
    p1: &mut [f32],
    p2: &mut [f32],
) -> usize {
    use magetypes::simd::generic::f32x16;

    let n = p0.len().min(p1.len()).min(p2.len());
    let done = n / 16 * 16;
    let vwr = f32x16::splat_t(token, wr);
    let vwg = f32x16::splat_t(token, wg);
    let vwb = f32x16::splat_t(token, wb);
    let vk0 = f32x16::splat_t(token, k0_s);
    let vk2 = f32x16::splat_t(token, k2_s);
    let valpha = f32x16::splat_t(token, alpha_s);
    let one = f32x16::splat_t(token, 1.0);
    let vs0 = f32x16::splat_t(token, scale[0]);
    let vs1 = f32x16::splat_t(token, scale[1]);
    let vs2 = f32x16::splat_t(token, scale[2]);
    let (c0, _) = p0[..done].as_chunks_mut::<16>();
    let (c1, _) = p1[..done].as_chunks_mut::<16>();
    let (c2, _) = p2[..done].as_chunks_mut::<16>();
    for ((a, b), c) in c0.iter_mut().zip(c1).zip(c2) {
        let r = f32x16::load_t(token, a);
        let g = f32x16::load_t(token, b);
        let bl = f32x16::load_t(token, c);
        let s_gam = (vwr * r + vwg * g) + vwb * bl;
        let rg = r - g;
        let by = bl - s_gam;
        let q = vk0 * (rg * rg) + vk2 * (by * by);
        let s_cl = (s_gam + q) / (one + valpha * q);
        (s_cl * vs0).store(a);
        (by * vs1).store(b);
        (rg * vs2).store(c);
    }
    done
}

#[cfg(feature = "encode")]
#[magetypes(define(f32x8), v3, neon, wasm128, scalar)]
#[allow(clippy::too_many_arguments)]
fn forward_rows_impl(
    token: Token,
    wr: f32,
    wg: f32,
    wb: f32,
    k0_s: f32,
    k2_s: f32,
    alpha_s: f32,
    scale: [f32; 3],
    p0: &mut [f32],
    p1: &mut [f32],
    p2: &mut [f32],
) {
    let n = p0.len().min(p1.len()).min(p2.len());
    let vwr = f32x8::splat_t(token, wr);
    let vwg = f32x8::splat_t(token, wg);
    let vwb = f32x8::splat_t(token, wb);
    let vk0 = f32x8::splat_t(token, k0_s);
    let vk2 = f32x8::splat_t(token, k2_s);
    let valpha = f32x8::splat_t(token, alpha_s);
    let one = f32x8::splat_t(token, 1.0);
    let vs0 = f32x8::splat_t(token, scale[0]);
    let vs1 = f32x8::splat_t(token, scale[1]);
    let vs2 = f32x8::splat_t(token, scale[2]);
    let (c0, r0) = p0[..n].as_chunks_mut::<8>();
    let (c1, r1) = p1[..n].as_chunks_mut::<8>();
    let (c2, r2) = p2[..n].as_chunks_mut::<8>();
    for ((a, b), c) in c0.iter_mut().zip(c1).zip(c2) {
        let r = f32x8::load_t(token, a);
        let g = f32x8::load_t(token, b);
        let bl = f32x8::load_t(token, c);
        let s_gam = (vwr * r + vwg * g) + vwb * bl;
        let rg = r - g;
        let by = bl - s_gam;
        let q = vk0 * (rg * rg) + vk2 * (by * by);
        let s_cl = (s_gam + q) / (one + valpha * q);
        (s_cl * vs0).store(a);
        (by * vs1).store(b);
        (rg * vs2).store(c);
    }
    let [s0, s1, s2] = scale;
    for ((a, b), c) in r0.iter_mut().zip(r1).zip(r2) {
        let r = *a;
        let g = *b;
        let bl = *c;
        let s_gam = (wr * r + wg * g) + wb * bl;
        let rg = r - g;
        let by = bl - s_gam;
        let q = k0_s * (rg * rg) + k2_s * (by * by);
        let s_cl = (s_gam + q) / (1.0 + alpha_s * q);
        *a = s_cl * s0;
        *b = by * s1;
        *c = rg * s2;
    }
}

/// Forward `QYbr` conversion in place on plane slices holding RGB code values
/// in `[0.0, full]` (`full = 255.0` for U8/U32, `65535.0` for U16).
#[cfg(feature = "encode")]
pub(super) fn forward_rows(
    params: QYbrParams,
    full: f32,
    scale: [f32; 3],
    p0: &mut [f32],
    p1: &mut [f32],
    p2: &mut [f32],
) {
    let [wr, wg, wb] = params.luma_weights();
    let k0_s = params.k0 / full;
    let k2_s = params.k2 / full;
    let alpha_s = params.alpha / full;
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let done = if !crate::v1::force_scalar()
        && !crate::v1::force_avx2()
        && let Some(t) = X64V4Token::summon()
    {
        forward_rows_v4(t, wr, wg, wb, k0_s, k2_s, alpha_s, scale, p0, p1, p2)
    } else {
        0
    };
    #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
    let done = 0;
    let n = p0.len().min(p1.len()).min(p2.len());
    if done < n {
        incant!(
            forward_rows_impl(
                wr,
                wg,
                wb,
                k0_s,
                k2_s,
                alpha_s,
                scale,
                &mut p0[done..n],
                &mut p1[done..n],
                &mut p2[done..n],
            ),
            [v3, neon, wasm128, scalar]
        );
    }
}

/// Shared non-FMA binary32 `QYbr` inverse graph producing unrounded RGB codes
/// clamped to `[0.0, full]` from pre-scaled constants.
macro_rules! qybr_codes {
    ($vector:ty, $splat:expr, $clamp:expr, $planes:expr, $inv:expr, $sp:expr) => {{
        let splat = $splat;
        let clamp = $clamp;
        let [p0, p1, p2] = $planes;
        let [i0, i1, i2] = $inv;
        let zero = splat(0.0);
        let max_v = splat($sp.full);
        let s_cl = clamp(p0 * splat(i0), zero, splat($sp.hi_cl));
        let by = clamp(p1 * splat(i1), splat($sp.lo_c), splat($sp.hi_c));
        let rg = clamp(p2 * splat(i2), splat($sp.lo_c), splat($sp.hi_c));
        let k0_s = splat($sp.k0_s);
        let k2_s = splat($sp.k2_s);
        let alpha_s = splat($sp.alpha_s);
        let g1 = splat($sp.g1);
        let g2 = splat($sp.g2);
        let q = k0_s * (rg * rg) + k2_s * (by * by);
        let s_gam = s_cl - q * (splat(1.0) - alpha_s * s_cl);
        let b = s_gam + by;
        let g = (s_gam - g1 * rg) - g2 * by;
        let r = g + rg;
        [
            clamp(r, zero, max_v),
            clamp(g, zero, max_v),
            clamp(b, zero, max_v),
        ]
    }};
}

/// Normative scalar `QYbr` inverse returning unrounded clamped RGB in
/// `[0.0, full]` (`full = 255.0` for U8/U32, `65535.0` for U16).
#[inline]
pub(super) fn inverse_px(params: QYbrParams, full: f32, inv: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    let sp = ScaledParams::new(params, full);
    let clamp = |x: f32, lo: f32, hi: f32| x.max(lo).min(hi);
    qybr_codes!(f32, |x: f32| x, clamp, v, inv, sp)
}

// ============================================================================
// Portable 8-px/iter SIMD kernels (AVX2, NEON, Scalar)
// ============================================================================

#[magetypes(define(f32x8), v3, neon, scalar)]
fn row_u8_impl(
    token: Token,
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    let splat = |a| f32x8::splat_t(token, a);
    let clamp = |v: f32x8, lo: f32x8, hi: f32x8| incant!(crate::wasm_relaxed::clamp_f32x8(token, v, lo, hi) without token);
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        qybr_codes!(f32x8, splat, clamp, planes, inv, sp)
    };
    let mut planes = p0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(p1.as_chunks::<8>().0)
        .zip(p2.as_chunks::<8>().0);
    let (blocks, tail) = dst[..width * 3].as_chunks_mut::<24>();
    for block in blocks {
        let ((a, b), c) = planes.next().unwrap();
        let [r, g, b] = conv(a, b, c);
        incant!(store_rgb8(token, r, g, b, block) without token);
    }
    if !tail.is_empty() {
        let ((a, b), c) = planes.next().unwrap();
        let [r, g, b] = conv(a, b, c);
        let mut block = [0u8; 24];
        incant!(store_rgb8(token, r, g, b, &mut block) without token);
        tail.copy_from_slice(&block[..tail.len()]);
    }
}

#[magetypes(define(f32x8), v3, neon, scalar)]
fn row_u16_impl(
    token: Token,
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    let splat = |a| f32x8::splat_t(token, a);
    let clamp = |v: f32x8, lo: f32x8, hi: f32x8| incant!(crate::wasm_relaxed::clamp_f32x8(token, v, lo, hi) without token);
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        qybr_codes!(f32x8, splat, clamp, planes, inv, sp)
    };
    let mut planes = p0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(p1.as_chunks::<8>().0)
        .zip(p2.as_chunks::<8>().0);
    let (blocks, tail) = dst[..width * 6].as_chunks_mut::<48>();
    for block in blocks {
        let ((a, b), c) = planes.next().unwrap();
        let [r, g, b] = conv(a, b, c);
        incant!(store_rgb16(token, r, g, b, block) without token);
    }
    if !tail.is_empty() {
        let ((a, b), c) = planes.next().unwrap();
        let [r, g, b] = conv(a, b, c);
        let mut block = [0u8; 48];
        incant!(store_rgb16(token, r, g, b, &mut block) without token);
        tail.copy_from_slice(&block[..tail.len()]);
    }
}

// ============================================================================
// AArch64 NEON 16-pixel RGB8 fast path (vqtbl3q_u8 interleave)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[arcane]
fn row_u8_neon_x16(
    token: NeonToken,
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    use magetypes::simd::generic::f32x8;

    let splat = |a| f32x8::splat_t(token, a);
    let clamp = |v: f32x8<NeonToken>, lo: f32x8<NeonToken>, hi: f32x8<NeonToken>| v.clamp(lo, hi);
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        qybr_codes!(f32x8<NeonToken>, splat, clamp, planes, inv, sp)
    };

    let n16 = width / 16;
    let a16 = p0.as_chunks::<16>().0;
    let b16 = p1.as_chunks::<16>().0;
    let c16 = p2.as_chunks::<16>().0;
    for (g, o) in dst[..n16 * 48]
        .as_chunks_mut::<48>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (a, b, c) = (&a16[g], &b16[g], &c16[g]);
        let [r0, g0, b0] = conv(
            a[0..8].try_into().unwrap(),
            b[0..8].try_into().unwrap(),
            c[0..8].try_into().unwrap(),
        );
        let [r1, g1, b1] = conv(
            a[8..16].try_into().unwrap(),
            b[8..16].try_into().unwrap(),
            c[8..16].try_into().unwrap(),
        );
        let [ra, rb] = r0.into_repr();
        let [rc, rd] = r1.into_repr();
        let [ga, gb] = g0.into_repr();
        let [gc, gd] = g1.into_repr();
        let [ba, bb] = b0.into_repr();
        let [bc, bd] = b1.into_repr();
        store_rgb8x16_neon(
            token,
            [ra, rb, rc, rd],
            [ga, gb, gc, gd],
            [ba, bb, bc, bd],
            o,
        );
    }
    let done = n16 * 16;
    if done < width {
        row_u8_impl_neon(
            token,
            sp,
            &p0[done..],
            &p1[done..],
            &p2[done..],
            inv,
            &mut dst[done * 3..],
            width - done,
        );
    }
}

// ============================================================================
// Wasm128 4-lane hoisted fast paths (+2^23 RNE RGB8 & +1.5*2^23 RNE RGB16)
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_row_u8_wasm128<const RGBA: bool, const UNIT_Y_RG2: bool>(
    token: Wasm128Token,
    i0: core::arch::wasm32::v128,
    i1: core::arch::wasm32::v128,
    i2: core::arch::wasm32::v128,
    zero: core::arch::wasm32::v128,
    max255: core::arch::wasm32::v128,
    hi_cl: core::arch::wasm32::v128,
    lo_c: core::arch::wasm32::v128,
    hi_c: core::arch::wasm32::v128,
    k0: core::arch::wasm32::v128,
    k2: core::arch::wasm32::v128,
    alpha: core::arch::wasm32::v128,
    one: core::arch::wasm32::v128,
    g1: core::arch::wasm32::v128,
    g2: core::arch::wasm32::v128,
    magic: core::arch::wasm32::v128,
    alpha_ff: core::arch::wasm32::v128,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{f32x4, u8x16};

    let eval4 = |a: &[f32; 4], b: &[f32; 4], c: &[f32; 4]| -> v128 {
        let s_raw = f32x4::load_t(token, a).into_repr();
        let s_cl = clamp_v128(
            if UNIT_Y_RG2 {
                s_raw
            } else {
                f32x4_mul(s_raw, i0)
            },
            zero,
            hi_cl,
        );
        let by = clamp_v128(
            f32x4_mul(f32x4::load_t(token, b).into_repr(), i1),
            lo_c,
            hi_c,
        );
        let c_raw = f32x4::load_t(token, c).into_repr();
        let rg = clamp_v128(
            if UNIT_Y_RG2 {
                f32x4_add(c_raw, c_raw)
            } else {
                f32x4_mul(c_raw, i2)
            },
            lo_c,
            hi_c,
        );
        let q = f32x4_add(
            f32x4_mul(k0, f32x4_mul(rg, rg)),
            f32x4_mul(k2, f32x4_mul(by, by)),
        );
        let s_gam = f32x4_sub(s_cl, f32x4_mul(q, f32x4_sub(one, f32x4_mul(alpha, s_cl))));
        let bv = clamp_v128(f32x4_add(s_gam, by), zero, max255);
        let gv_raw = f32x4_sub(f32x4_sub(s_gam, f32x4_mul(g1, rg)), f32x4_mul(g2, by));
        let rv = clamp_v128(f32x4_add(gv_raw, rg), zero, max255);
        let gv = clamp_v128(gv_raw, zero, max255);
        if RGBA {
            // Schedule B (ready earliest) with alpha_ff, then G, then R (ready last).
            let ba = v128_or(i32x4_shl(f32x4_add(bv, magic), 16), alpha_ff);
            let gba = v128_or(i32x4_shl(f32x4_add(gv, magic), 8), ba);
            v128_or(f32x4_add(rv, magic), gba)
        } else {
            pack4_rgb8_wasm128(rv, gv, bv, magic)
        }
    };

    if RGBA {
        let n4 = width / 4;
        let a4 = &p0.as_chunks::<4>().0[..n4];
        let b4 = &p1.as_chunks::<4>().0[..n4];
        let c4 = &p2.as_chunks::<4>().0[..n4];
        let (blocks, tail) = dst[..width * 4].as_chunks_mut::<16>();
        let d4 = &mut blocks[..n4];
        for i in 0..n4 {
            let px = eval4(&a4[i], &b4[i], &c4[i]);
            u8x16::from_repr_t(token, px).store(&mut d4[i]);
        }
        if !tail.is_empty() {
            let a = &p0.as_chunks::<4>().0[n4];
            let b = &p1.as_chunks::<4>().0[n4];
            let c = &p2.as_chunks::<4>().0[n4];
            let mut block = [0u8; 16];
            let px = eval4(a, b, c);
            u8x16::from_repr_t(token, px).store(&mut block);
            tail.copy_from_slice(&block[..tail.len()]);
        }
        return;
    }

    let n8 = width / 8;
    let a4 = &p0.as_chunks::<4>().0[..n8 * 2];
    let b4 = &p1.as_chunks::<4>().0[..n8 * 2];
    let c4 = &p2.as_chunks::<4>().0[..n8 * 2];
    let (blocks, tail) = dst[..width * 3].as_chunks_mut::<24>();
    let d8 = &mut blocks[..n8];
    for i in 0..n8 {
        let lo = eval4(&a4[i * 2], &b4[i * 2], &c4[i * 2]);
        let hi = eval4(&a4[i * 2 + 1], &b4[i * 2 + 1], &c4[i * 2 + 1]);
        store8_packed_rgb8_wasm128(token, lo, hi, &mut d8[i]);
    }
    if !tail.is_empty() {
        let a = p0.as_chunks::<4>().0;
        let b = p1.as_chunks::<4>().0;
        let c = p2.as_chunks::<4>().0;
        let lo = eval4(&a[n8 * 2], &b[n8 * 2], &c[n8 * 2]);
        let hi = eval4(&a[n8 * 2 + 1], &b[n8 * 2 + 1], &c[n8 * 2 + 1]);
        let mut block = [0u8; 24];
        store8_packed_rgb8_wasm128(token, lo, hi, &mut block);
        tail.copy_from_slice(&block[..tail.len()]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn row_u8_wasm128_general<const RGBA: bool>(
    token: Wasm128Token,
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::wasm32::*;
    let hoist = |v: f32| f32x4_splat(core::hint::black_box(v));
    let zero = f32x4_splat(0.0);
    let alpha_ff = if RGBA {
        u32x4_splat(core::hint::black_box(0xff00_0000))
    } else {
        zero
    };
    eval_row_u8_wasm128::<RGBA, false>(
        token,
        f32x4_splat(inv[0]),
        f32x4_splat(inv[1]),
        f32x4_splat(inv[2]),
        zero,
        hoist(sp.full),
        hoist(sp.hi_cl),
        hoist(sp.lo_c),
        hoist(sp.hi_c),
        f32x4_splat(sp.k0_s),
        f32x4_splat(sp.k2_s),
        f32x4_splat(sp.alpha_s),
        hoist(1.0),
        f32x4_splat(sp.g1),
        f32x4_splat(sp.g2),
        hoist(8_388_608.0),
        alpha_ff,
        p0,
        p1,
        p2,
        dst,
        width,
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn row_u8_wasm128<const RGBA: bool>(
    token: Wasm128Token,
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::wasm32::*;

    if inv[0] != 1.0 || inv[2] != 2.0 {
        row_u8_wasm128_general::<RGBA>(token, sp, p0, p1, p2, inv, dst, width);
        return;
    }
    let hoist = |v: f32| f32x4_splat(core::hint::black_box(v));
    let zero = f32x4_splat(0.0);
    let alpha_ff = if RGBA {
        u32x4_splat(core::hint::black_box(0xff00_0000))
    } else {
        zero
    };
    eval_row_u8_wasm128::<RGBA, true>(
        token,
        zero,
        f32x4_splat(inv[1]),
        zero,
        zero,
        hoist(sp.full),
        hoist(sp.hi_cl),
        hoist(sp.lo_c),
        hoist(sp.hi_c),
        f32x4_splat(sp.k0_s),
        f32x4_splat(sp.k2_s),
        f32x4_splat(sp.alpha_s),
        hoist(1.0),
        f32x4_splat(sp.g1),
        f32x4_splat(sp.g2),
        hoist(8_388_608.0),
        alpha_ff,
        p0,
        p1,
        p2,
        dst,
        width,
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn block_rows_u8_wasm128_general<const RGBA: bool>(
    token: Wasm128Token,
    sp: ScaledParams,
    planes: &[f32],
    ps: usize,
    xb: usize,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    width: usize,
) {
    let bpp = if RGBA { 4 } else { 3 };
    let rb = width * bpp;
    let pw_need = width.next_multiple_of(8);
    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..pw_need];
        let p1 = &planes[(8 + y) * ps + xb..][..pw_need];
        let p2 = &planes[(16 + y) * ps + xb..][..pw_need];
        let dst = &mut dst_row[x0 * bpp..][..rb];
        row_u8_wasm128_general::<RGBA>(token, sp, p0, p1, p2, inv, dst, width);
    }
}

/// Converts up to 8 rows of a chunk in one call on `wasm32 + simd128`,
/// hoisting `ScaledParams` division and SIMD constants once per block row.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_rows_u8_wasm128<const RGBA: bool>(
    token: Wasm128Token,
    params: QYbrParams,
    planes: &[f32],
    ps: usize,
    xb: usize,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    width: usize,
) {
    use core::arch::wasm32::*;

    let sp = ScaledParams::new(params, 255.0);
    if inv[0] != 1.0 || inv[2] != 2.0 {
        block_rows_u8_wasm128_general::<RGBA>(
            token, sp, planes, ps, xb, inv, out, r0, x0, rows, width,
        );
        return;
    }
    let hoist = |v: f32| f32x4_splat(core::hint::black_box(v));
    let i1 = f32x4_splat(inv[1]);
    let zero = f32x4_splat(0.0);
    let max255 = hoist(sp.full);
    let hi_cl = hoist(sp.hi_cl);
    let hi_c = hoist(sp.hi_c);
    let lo_c = f32x4_neg(hi_c);
    let k0 = f32x4_splat(sp.k0_s);
    let k2 = f32x4_splat(sp.k2_s);
    let alpha = f32x4_splat(sp.alpha_s);
    let one = hoist(1.0);
    let g1 = f32x4_splat(sp.g1);
    let g2 = f32x4_splat(sp.g2);
    let magic = hoist(8_388_608.0);
    let alpha_ff = if RGBA {
        u32x4_splat(core::hint::black_box(0xff00_0000))
    } else {
        zero
    };
    let bpp = if RGBA { 4 } else { 3 };
    let rb = width * bpp;
    let pw_need = width.next_multiple_of(8);

    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..pw_need];
        let p1 = &planes[(8 + y) * ps + xb..][..pw_need];
        let p2 = &planes[(16 + y) * ps + xb..][..pw_need];
        let dst = &mut dst_row[x0 * bpp..][..rb];
        eval_row_u8_wasm128::<RGBA, true>(
            token, zero, i1, zero, zero, max255, hi_cl, lo_c, hi_c, k0, k2, alpha, one, g1, g2,
            magic, alpha_ff, p0, p1, p2, dst, width,
        );
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn row_u16_wasm128(
    token: Wasm128Token,
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::f32x4;

    let hoist = |v: f32| f32x4_splat(core::hint::black_box(v));
    let i0 = f32x4_splat(inv[0]);
    let i1 = f32x4_splat(inv[1]);
    let i2 = f32x4_splat(inv[2]);
    let zero = f32x4_splat(0.0);
    let max16 = hoist(sp.full);
    let hi_cl = hoist(sp.hi_cl);
    let hi_c = hoist(sp.hi_c);
    let lo_c = f32x4_neg(hi_c);
    let k0 = f32x4_splat(sp.k0_s);
    let k2 = f32x4_splat(sp.k2_s);
    let alpha = f32x4_splat(sp.alpha_s);
    let one = hoist(1.0);
    let g1 = f32x4_splat(sp.g1);
    let g2 = f32x4_splat(sp.g2);
    let magic = hoist(12_582_912.0);
    let bias = i32x4_splat(core::hint::black_box(0x4b40_0000));

    let eval4 = |a: &[f32; 4], b: &[f32; 4], c: &[f32; 4], out: &mut [u8; 24]| {
        let s_cl = clamp_v128(
            f32x4_mul(f32x4::load_t(token, a).into_repr(), i0),
            zero,
            hi_cl,
        );
        let by = clamp_v128(
            f32x4_mul(f32x4::load_t(token, b).into_repr(), i1),
            lo_c,
            hi_c,
        );
        let rg = clamp_v128(
            f32x4_mul(f32x4::load_t(token, c).into_repr(), i2),
            lo_c,
            hi_c,
        );
        let q = f32x4_add(
            f32x4_mul(k0, f32x4_mul(rg, rg)),
            f32x4_mul(k2, f32x4_mul(by, by)),
        );
        let s_gam = f32x4_sub(s_cl, f32x4_mul(q, f32x4_sub(one, f32x4_mul(alpha, s_cl))));
        let bv = f32x4_add(s_gam, by);
        let gv = f32x4_sub(f32x4_sub(s_gam, f32x4_mul(g1, rg)), f32x4_mul(g2, by));
        let rv = f32x4_add(gv, rg);
        store4_rgb16_wasm128(
            token,
            clamp_v128(rv, zero, max16),
            clamp_v128(gv, zero, max16),
            clamp_v128(bv, zero, max16),
            magic,
            bias,
            out,
        );
    };

    let mut planes = p0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(p1.as_chunks::<4>().0)
        .zip(p2.as_chunks::<4>().0);
    let (blocks, tail) = dst[..width * 6].as_chunks_mut::<24>();
    for block in blocks {
        let ((a, b), c) = planes.next().unwrap();
        eval4(a, b, c, block);
    }
    if !tail.is_empty() {
        let ((a, b), c) = planes.next().unwrap();
        let mut block = [0u8; 24];
        eval4(a, b, c, &mut block);
        tail.copy_from_slice(&block[..tail.len()]);
    }
}

// ============================================================================
// AVX-512 16-lane helpers called from color_v4x
// ============================================================================

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
#[inline(always)]
pub(super) fn codes16_vec(
    token: X64V4xToken,
    sp: ScaledParams,
    planes: [core::arch::x86_64::__m512; 3],
    inv: [f32; 3],
) -> [core::arch::x86_64::__m512; 3] {
    use magetypes::simd::generic::f32x16;

    let splat = |a| f32x16::splat_t(token, a);
    let clamp = |v: f32x16<X64V4xToken>, lo, hi| v.clamp(lo, hi);
    let planes = planes.map(|v| f32x16::<X64V4xToken>::from_raw_t(token, v));
    qybr_codes!(f32x16<X64V4xToken>, splat, clamp, planes, inv, sp).map(|v| v.raw())
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
pub(super) fn codes16(
    token: X64V4xToken,
    sp: ScaledParams,
    planes: [&[f32; 16]; 3],
    inv: [f32; 3],
) -> [core::arch::x86_64::__m512; 3] {
    use magetypes::simd::generic::f32x16;

    let splat = |a| f32x16::splat_t(token, a);
    let clamp = |v: f32x16<X64V4xToken>, lo, hi| v.clamp(lo, hi);
    let planes = planes.map(|p| f32x16::load_t(token, p));
    qybr_codes!(f32x16<X64V4xToken>, splat, clamp, planes, inv, sp).map(|v| v.raw())
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_rows_u8_neon(
    token: NeonToken,
    params: QYbrParams,
    planes: &[f32],
    ps: usize,
    xb: usize,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    width: usize,
) {
    let sp = ScaledParams::new(params, 255.0);
    let rb = width * 3;
    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..ps - xb];
        let p1 = &planes[(8 + y) * ps + xb..][..ps - xb];
        let p2 = &planes[(16 + y) * ps + xb..][..ps - xb];
        row_u8_neon_x16(
            token,
            sp,
            p0,
            p1,
            p2,
            inv,
            &mut dst_row[x0 * 3..][..rb],
            width,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_rows_u8_v3(
    token: X64V3Token,
    params: QYbrParams,
    planes: &[f32],
    ps: usize,
    xb: usize,
    inv: [f32; 3],
    out: &mut [&mut [u8]],
    r0: usize,
    x0: usize,
    rows: usize,
    width: usize,
) {
    let sp = ScaledParams::new(params, 255.0);
    let rb = width * 3;
    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..ps - xb];
        let p1 = &planes[(8 + y) * ps + xb..][..ps - xb];
        let p2 = &planes[(16 + y) * ps + xb..][..ps - xb];
        row_u8_impl_v3(
            token,
            sp,
            p0,
            p1,
            p2,
            inv,
            &mut dst_row[x0 * 3..][..rb],
            width,
        );
    }
}

// ============================================================================
// Public row entry points
// ============================================================================

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn row_u8_scalar_cold(
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    row_u8_impl_scalar(ScalarToken, sp, p0, p1, p2, inv, dst, width);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn row_u16_scalar_cold(
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    row_u16_impl_scalar(ScalarToken, sp, p0, p1, p2, inv, dst, width);
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn row_u8(
    simd: bool,
    params: QYbrParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    let sp = ScaledParams::new(params, 255.0);
    if !simd || crate::v1::force_scalar() {
        row_u8_scalar_cold(sp, p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = Wasm128Token::summon() {
        row_u8_wasm128::<false>(t, sp, p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        #[cfg(target_arch = "aarch64")]
        if let Some(t) = NeonToken::summon() {
            row_u8_neon_x16(t, sp, p0, p1, p2, inv, dst, width);
            return;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let done = if !crate::v1::force_avx2()
            && let Some(t) = X64V4xToken::summon()
        {
            super::color_v4x::qybr_row_u8(t, sp, p0, p1, p2, inv, dst, width)
        } else {
            0
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let done = 0;
        if done < width {
            incant!(
                row_u8_impl(
                    sp,
                    &p0[done..],
                    &p1[done..],
                    &p2[done..],
                    inv,
                    &mut dst[3 * done..],
                    width - done
                ),
                [v3, neon, scalar]
            );
        }
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn row_rgba8(
    simd: bool,
    params: QYbrParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if simd
        && !crate::v1::force_scalar()
        && let Some(t) = Wasm128Token::summon()
    {
        let sp = ScaledParams::new(params, 255.0);
        row_u8_wasm128::<true>(t, sp, p0, p1, p2, inv, dst, width);
        return;
    }
    row_u8(simd, params, p0, p1, p2, inv, &mut dst[..width * 3], width);
    super::decode::expand_rgb8_to_rgba8_in_place(dst, width);
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn row_u16(
    simd: bool,
    params: QYbrParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    let sp = ScaledParams::new(params, 65535.0);
    if !simd || crate::v1::force_scalar() {
        row_u16_scalar_cold(sp, p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = Wasm128Token::summon() {
        row_u16_wasm128(t, sp, p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let done = if !crate::v1::force_avx2()
            && let Some(t) = X64V4xToken::summon()
        {
            super::color_v4x::qybr_row_u16(t, sp, p0, p1, p2, inv, dst, width)
        } else {
            0
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let done = 0;
        if done < width {
            incant!(
                row_u16_impl(
                    sp,
                    &p0[done..],
                    &p1[done..],
                    &p2[done..],
                    inv,
                    &mut dst[6 * done..],
                    width - done
                ),
                [v3, neon, scalar]
            );
        }
    }
}

#[magetypes(define(f32x8), v3, neon, scalar)]
#[allow(clippy::too_many_arguments)]
fn row_range_impl(
    token: Token,
    sp: ScaledParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    ranges: [f32; 3],
    bps: usize,
    dst: &mut [u8],
    width: usize,
) {
    let splat = |a| f32x8::splat_t(token, a);
    let clamp = |v: f32x8, lo: f32x8, hi: f32x8| v.clamp(lo, hi);
    let zero = splat(0.0);
    let hi = ranges.map(splat);
    let factors = ranges.map(|r| splat(r / sp.full));
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| -> [f32x8; 3] {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        let [r, g, b] = qybr_codes!(f32x8, splat, clamp, planes, inv, sp);
        [
            clamp(r * factors[0], zero, hi[0]),
            clamp(g * factors[1], zero, hi[1]),
            clamp(b * factors[2], zero, hi[2]),
        ]
    };
    let mut planes = p0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(p1.as_chunks::<8>().0)
        .zip(p2.as_chunks::<8>().0);
    if bps == 1 {
        let (blocks, tail) = dst[..width * 3].as_chunks_mut::<24>();
        for block in blocks {
            let ((a, b), c) = planes.next().unwrap();
            let [r, g, b] = conv(a, b, c);
            incant!(store_rgb8(token, r, g, b, block) without token);
        }
        if !tail.is_empty() {
            let ((a, b), c) = planes.next().unwrap();
            let [r, g, b] = conv(a, b, c);
            let mut block = [0u8; 24];
            incant!(store_rgb8(token, r, g, b, &mut block) without token);
            tail.copy_from_slice(&block[..tail.len()]);
        }
    } else {
        let (blocks, tail) = dst[..width * 6].as_chunks_mut::<48>();
        for block in blocks {
            let ((a, b), c) = planes.next().unwrap();
            let [r, g, b] = conv(a, b, c);
            incant!(store_rgb16(token, r, g, b, block) without token);
        }
        if !tail.is_empty() {
            let ((a, b), c) = planes.next().unwrap();
            let [r, g, b] = conv(a, b, c);
            let mut block = [0u8; 48];
            incant!(store_rgb16(token, r, g, b, &mut block) without token);
            tail.copy_from_slice(&block[..tail.len()]);
        }
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn row_range(
    simd: bool,
    params: QYbrParams,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    ranges: [f32; 3],
    full: f32,
    bps: usize,
    dst: &mut [u8],
    width: usize,
) {
    let sp = ScaledParams::new(params, full);
    if !simd || crate::v1::force_scalar() {
        row_range_impl_scalar(ScalarToken, sp, p0, p1, p2, inv, ranges, bps, dst, width);
        return;
    }
    incant!(
        row_range_impl(sp, p0, p1, p2, inv, ranges, bps, dst, width),
        [v3, neon, scalar]
    );
}

/// Round scalar `inverse_px` to U8 RGB (test/reference helper).
#[cfg(test)]
fn inverse_u8_px(params: QYbrParams, inv: [f32; 3], v: [f32; 3]) -> [u8; 3] {
    inverse_px(params, 255.0, inv, v).map(|c| rne_pos(c).min(255.0) as u8)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::CustomPrimaries;
    use alloc::vec;

    #[test]
    fn params_validation_and_cicp_derivation() {
        assert!(QYbrParams::SRGB.is_default_bits());
        assert!(!QYbrParams::DISPLAY_P3.is_default_bits());
        assert!(!QYbrParams::BT2020.is_default_bits());
        assert!(!QYbrParams::BT2100_HLG.is_default_bits());
        assert!(!QYbrParams::BT2100_PQ.is_default_bits());
        assert!(!QYbrParams::LINEAR_BT709.is_default_bits());

        // Reject NaN, inf, negative, out-of-range.
        assert!(QYbrParams::new(f32::NAN, 0.1, 0.4, 0.2, 0.9).is_none());
        assert!(QYbrParams::new(0.2, f32::INFINITY, 0.4, 0.2, 0.9).is_none());
        assert!(QYbrParams::new(-0.01, 0.1, 0.4, 0.2, 0.9).is_none());
        assert!(QYbrParams::new(1.01, 0.1, 0.4, 0.2, 0.9).is_none());
        assert!(QYbrParams::new(0.2, 0.1, 4.01, 0.2, 0.9).is_none());
        assert!(QYbrParams::new(0.2, 0.1, 0.4, 0.2, 2.01).is_none());
        assert!(QYbrParams::new(0.0, 0.0, 0.0, 0.0, 0.0).is_some());

        // CICP derivation covers standard spaces and custom primaries.
        assert_eq!(QYbrParams::from_cicp(Cicp::SRGB, None), QYbrParams::SRGB);
        assert_eq!(
            QYbrParams::from_cicp(Cicp::UNSPECIFIED, None),
            QYbrParams::SRGB
        );
        assert_eq!(
            QYbrParams::from_cicp(Cicp::BT2100_HLG, None),
            QYbrParams::BT2100_HLG
        );
        assert_eq!(
            QYbrParams::from_cicp(Cicp::BT2100_PQ, None),
            QYbrParams::BT2100_PQ
        );
        let p3 = Cicp {
            color_primaries: 12,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        };
        assert_eq!(QYbrParams::from_cicp(p3, None), QYbrParams::DISPLAY_P3);
        let lin = Cicp {
            color_primaries: 1,
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        };
        assert_eq!(QYbrParams::from_cicp(lin, None), QYbrParams::LINEAR_BT709);

        // Parametric custom primaries: Adobe RGB & ProPhoto & ACES AP0 (negative y_B fallback).
        let adobe = ParametricCicp::from_custom_primaries(CustomPrimaries::ADOBE_RGB);
        let p_adobe = QYbrParams::from_cicp(Cicp::UNSPECIFIED, Some(&adobe));
        assert!(
            QYbrParams::new(
                p_adobe.g1(),
                p_adobe.g2(),
                p_adobe.k0(),
                p_adobe.k2(),
                p_adobe.alpha()
            )
            .is_some()
        );
        assert!(!p_adobe.is_default_bits());

        let ap0 = ParametricCicp::from_custom_primaries(CustomPrimaries::ACES_AP0);
        let p_ap0 = QYbrParams::from_cicp(Cicp::UNSPECIFIED, Some(&ap0));
        assert_eq!(p_ap0, QYbrParams::SRGB);
    }

    #[test]
    fn exact_roundtrip_u8_and_u16_across_presets() {
        let presets = [
            QYbrParams::SRGB,
            QYbrParams::DISPLAY_P3,
            QYbrParams::BT2020,
            QYbrParams::BT601,
            QYbrParams::BT2100_HLG,
            QYbrParams::BT2100_PQ,
            QYbrParams::LINEAR_BT709,
        ];
        // U8: 16x16x16 full RGB cube + all 256 grays.
        for params in presets {
            let mut p0 = Vec::new();
            let mut p1 = Vec::new();
            let mut p2 = Vec::new();
            let mut expected = Vec::new();
            for r in (0..=255u16).step_by(17) {
                for g in (0..=255u16).step_by(17) {
                    for b in (0..=255u16).step_by(17) {
                        p0.push(r as f32);
                        p1.push(g as f32);
                        p2.push(b as f32);
                        expected.push([r as u8, g as u8, b as u8]);
                    }
                }
            }
            for k in 0..=255u8 {
                p0.push(k as f32);
                p1.push(k as f32);
                p2.push(k as f32);
                expected.push([k, k, k]);
            }
            let scale = DEFAULT_SCALES_U8;
            let inv = scale.map(|s| 1.0 / s);
            forward_rows(params, 255.0, scale, &mut p0, &mut p1, &mut p2);
            for (i, exp) in expected.iter().enumerate() {
                let got = inverse_u8_px(params, inv, [p0[i], p1[i], p2[i]]);
                assert_eq!(got, *exp, "U8 roundtrip failed params={params:?} idx={i}");
            }
        }

        // U16: all 65,536 grays + saturated RGB corners/edges.
        for params in [
            QYbrParams::SRGB,
            QYbrParams::BT2100_PQ,
            QYbrParams::BT2100_HLG,
            QYbrParams::LINEAR_BT709,
        ] {
            let mut p0 = Vec::with_capacity(65600);
            let mut p1 = Vec::with_capacity(65600);
            let mut p2 = Vec::with_capacity(65600);
            let mut expected = Vec::with_capacity(65600);
            for k in 0..=65535u16 {
                p0.push(k as f32);
                p1.push(k as f32);
                p2.push(k as f32);
                expected.push([k, k, k]);
            }
            for r in [0u16, 16384, 32768, 49152, 65535] {
                for g in [0u16, 16384, 32768, 49152, 65535] {
                    for b in [0u16, 16384, 32768, 49152, 65535] {
                        p0.push(r as f32);
                        p1.push(g as f32);
                        p2.push(b as f32);
                        expected.push([r, g, b]);
                    }
                }
            }
            let scale = DEFAULT_SCALES_U16;
            let inv = scale.map(|s| 1.0 / s);
            forward_rows(params, 65535.0, scale, &mut p0, &mut p1, &mut p2);
            for (i, exp) in expected.iter().enumerate() {
                let rgb = inverse_px(params, 65535.0, inv, [p0[i], p1[i], p2[i]]);
                let got = rgb.map(|c| rne_pos(c).min(65535.0) as u16);
                for c in 0..3 {
                    assert!(
                        got[c].abs_diff(exp[c]) <= 1,
                        "U16 roundtrip params={params:?} idx={i} ch={c}: got={} exp={}",
                        got[c],
                        exp[c]
                    );
                }
            }
        }
    }

    #[test]
    fn simd_matches_scalar_u8_and_u16_across_widths_and_presets() {
        let specials: [f32; 16] = [
            0.0, -0.0, -50.0, 350.0, 255.0, 128.0, 0.5, 254.5, 1.5, 127.5, -300.0, 300.0, -1e6,
            1e6, 42.25, 199.75,
        ];
        for params in [
            QYbrParams::SRGB,
            QYbrParams::BT2100_PQ,
            QYbrParams::LINEAR_BT709,
        ] {
            for width in [1usize, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131] {
                let cap = width.div_ceil(32) * 32;
                let mut p0 = vec![0.0f32; cap];
                let mut p1 = vec![0.0f32; cap];
                let mut p2 = vec![0.0f32; cap];
                for i in 0..cap {
                    if i < specials.len() {
                        p0[i] = specials[i];
                        p1[i] = specials[(i * 3 + 1) % specials.len()] * 0.5;
                        p2[i] = specials[(i * 7 + 5) % specials.len()] * 0.5;
                    } else {
                        p0[i] = ((i * 73) % 1009) as f32 / 1008.0 * 320.0 - 20.0;
                        p1[i] = ((i * 197) % 503) as f32 / 502.0 * 280.0 - 140.0;
                        p2[i] = ((i * 313) % 701) as f32 / 700.0 * 280.0 - 140.0;
                    }
                }
                let inv8 = DEFAULT_SCALES_U8.map(|s| 1.0 / s);
                let mut u8_simd = vec![0xa5u8; width * 3 + 7];
                let mut u8_scalar = vec![0xa5u8; width * 3 + 7];
                row_u8(true, params, &p0, &p1, &p2, inv8, &mut u8_simd, width);
                row_u8(false, params, &p0, &p1, &p2, inv8, &mut u8_scalar, width);
                assert_eq!(u8_simd, u8_scalar, "QYbr U8 mismatch width={width}");

                let inv16 = DEFAULT_SCALES_U16.map(|s| 1.0 / s);
                let mut u16_simd = vec![0x5au8; width * 6 + 7];
                let mut u16_scalar = vec![0x5au8; width * 6 + 7];
                row_u16(true, params, &p0, &p1, &p2, inv16, &mut u16_simd, width);
                row_u16(false, params, &p0, &p1, &p2, inv16, &mut u16_scalar, width);
                assert_eq!(u16_simd, u16_scalar, "QYbr U16 mismatch width={width}");
            }
        }
    }

    #[test]
    fn forward_rows_simd_matches_scalar_across_lengths_and_presets() {
        for params in [
            QYbrParams::SRGB,
            QYbrParams::DISPLAY_P3,
            QYbrParams::BT2100_PQ,
            QYbrParams::LINEAR_BT709,
        ] {
            let [wr, wg, wb] = params.luma_weights();
            for (full, scale) in [(255.0f32, DEFAULT_SCALES_U8), (65535.0, DEFAULT_SCALES_U16)] {
                let k0_s = params.k0 / full;
                let k2_s = params.k2 / full;
                let alpha_s = params.alpha / full;
                for len in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 65, 131] {
                    let r: Vec<f32> = (0..len)
                        .map(|i| ((i * 73) % 1009) as f32 / 1008.0 * full)
                        .collect();
                    let g: Vec<f32> = (0..len)
                        .map(|i| ((i * 197 + 13) % 503) as f32 / 502.0 * full)
                        .collect();
                    let b: Vec<f32> = (0..len)
                        .map(|i| ((i * 313 + 7) % 701) as f32 / 700.0 * full)
                        .collect();
                    let (mut a_s, mut b_s, mut c_s) = (r.clone(), g.clone(), b.clone());
                    forward_rows_impl_scalar(
                        ScalarToken,
                        wr,
                        wg,
                        wb,
                        k0_s,
                        k2_s,
                        alpha_s,
                        scale,
                        &mut a_s,
                        &mut b_s,
                        &mut c_s,
                    );
                    let (mut a_d, mut b_d, mut c_d) = (r, g, b);
                    forward_rows(params, full, scale, &mut a_d, &mut b_d, &mut c_d);
                    for i in 0..len {
                        assert_eq!(a_d[i].to_bits(), a_s[i].to_bits(), "p0 len={len} i={i}");
                        assert_eq!(b_d[i].to_bits(), b_s[i].to_bits(), "p1 len={len} i={i}");
                        assert_eq!(c_d[i].to_bits(), c_s[i].to_bits(), "p2 len={len} i={i}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod decode_conformance_tests {
    use super::*;
    use alloc::vec;

    /// Pins normative QYbr positive chroma overshoot (>255 up to 510),
    /// unclamped green before adding rg (both lower and upper
    /// overshoots), signed excursions around 255 and 510, RGB/RGBA parity,
    /// alpha=255, tail widths 1/3/4/7/8/15/16/17/32/33, and untouched padding.
    #[test]
    fn qybr_p0_chroma_overshoot_unclamped_green_and_forced_tiers() {
        let inv = [1.0f32, 1.0, 1.0];
        let params = QYbrParams::SRGB;
        let sp8 = ScaledParams::new(params, 255.0);

        // Exact independent integer conformance vectors:
        // 1) Positive chroma overshoot (> 255, <= 510): scalar & SIMD MUST agree on [43, 43, 255].
        assert_eq!(
            inverse_u8_px(params, inv, [120.0, 300.0, 0.0]),
            [43, 43, 255]
        );
        // 2) Lower green overshoot: g_raw ~ -40.4663, r_raw = g_raw + 100 ~ 59.5337 -> 60 (NOT 100).
        assert_eq!(inverse_u8_px(params, inv, [0.0, 0.0, 100.0]), [60, 0, 0]);
        // 3) Upper green overshoot: s_gam ~ 253.02, rg = -100, by = 0 ->
        //    g_raw = s_gam - g1 * (-100) ~ 275.89 -> g = 255, b = 253,
        //    r_raw = g_raw - 100 ~ 175.89 -> r = 176 (NOT 155 from clipped green).
        let expected_upper = inverse_u8_px(params, inv, [255.0, 0.0, -100.0]);
        assert_eq!(expected_upper, [176, 255, 253]);

        let vectors: [([f32; 3], Option<[u8; 3]>); 24] = [
            ([120.0, 300.0, 0.0], Some([43, 43, 255])),
            ([0.0, 0.0, 100.0], Some([60, 0, 0])),
            ([255.0, 0.0, -100.0], Some(expected_upper)),
            ([120.0, 254.0, 0.0], None),
            ([120.0, 255.0, 0.0], None),
            ([120.0, 256.0, 0.0], None),
            ([120.0, 509.0, 0.0], None),
            ([120.0, 510.0, 0.0], None),
            ([120.0, 511.0, 0.0], None),
            ([120.0, 600.0, 0.0], None),
            ([120.0, -254.0, 0.0], None),
            ([120.0, -255.0, 0.0], None),
            ([120.0, -256.0, 0.0], None),
            ([120.0, -300.0, 0.0], None),
            ([120.0, -509.0, 0.0], None),
            ([120.0, -510.0, 0.0], None),
            ([120.0, -511.0, 0.0], None),
            ([120.0, 0.0, 300.0], None),
            ([120.0, 0.0, -300.0], None),
            ([0.5, -0.0, 0.5], None),
            ([1.5, 1e-40, -1e-40], None),
            ([127.5, 254.5, -254.5], None),
            ([1e6, 1e6, -1e6], None),
            ([-1e6, -1e6, 1e6], None),
        ];

        for width in [1usize, 3, 4, 7, 8, 15, 16, 17, 32, 33] {
            let cap = width.div_ceil(32) * 32;
            let mut p0 = vec![0.0f32; cap];
            let mut p1 = vec![0.0f32; cap];
            let mut p2 = vec![0.0f32; cap];
            for i in 0..width {
                let v = vectors[i % vectors.len()].0;
                p0[i] = v[0];
                p1[i] = v[1];
                p2[i] = v[2];
            }

            let mut rgb_scalar = vec![0xa5u8; width * 3 + 11];
            let mut rgb_simd = vec![0xa5u8; width * 3 + 11];
            let mut rgba_scalar = vec![0x5au8; width * 4 + 11];
            let mut rgba_simd = vec![0x5au8; width * 4 + 11];
            row_u8(false, params, &p0, &p1, &p2, inv, &mut rgb_scalar, width);
            row_u8(true, params, &p0, &p1, &p2, inv, &mut rgb_simd, width);
            row_rgba8(false, params, &p0, &p1, &p2, inv, &mut rgba_scalar, width);
            row_rgba8(true, params, &p0, &p1, &p2, inv, &mut rgba_simd, width);

            assert_eq!(rgb_simd, rgb_scalar, "QYbr RGB8 SIMD!=scalar width={width}");
            assert_eq!(
                rgba_simd, rgba_scalar,
                "QYbr RGBA8 SIMD!=scalar width={width}"
            );
            // Untouched sentinel padding bytes.
            assert!(rgb_simd[width * 3..].iter().all(|&b| b == 0xa5));
            assert!(rgba_simd[width * 4..].iter().all(|&b| b == 0x5a));
            // Per-pixel exact oracle + alpha == 255.
            for i in 0..width {
                let exp = inverse_u8_px(params, inv, [p0[i], p1[i], p2[i]]);
                if let Some(pinned) = vectors[i % vectors.len()].1 {
                    assert_eq!(exp, pinned, "pinned vector i={i}");
                }
                assert_eq!(&rgb_simd[i * 3..i * 3 + 3], &exp, "RGB width={width} i={i}");
                assert_eq!(
                    &rgba_simd[i * 4..i * 4 + 4],
                    &[exp[0], exp[1], exp[2], 255],
                    "RGBA width={width} i={i}"
                );
            }

            // Force every available ISA tier directly (independent of incant! dispatch).
            #[cfg(target_arch = "x86_64")]
            if let Some(t) = archmage::X64V3Token::summon() {
                let mut v3 = vec![0xa5u8; width * 3 + 11];
                row_u8_impl_v3(t, sp8, &p0, &p1, &p2, inv, &mut v3, width);
                assert_eq!(v3, rgb_scalar, "QYbr U8 forced v3 mismatch width={width}");
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            if let Some(t) = archmage::X64V4xToken::summon()
                && width >= 32
            {
                let mut v4 = vec![0xa5u8; width * 3 + 11];
                let done = super::super::color_v4x::qybr_row_u8(
                    t, sp8, &p0, &p1, &p2, inv, &mut v4, width,
                );
                assert_eq!(done, (width / 32) * 32);
                assert_eq!(
                    &v4[..done * 3],
                    &rgb_scalar[..done * 3],
                    "QYbr U8 forced v4x mismatch width={width}"
                );
                assert!(v4[done * 3..].iter().all(|&b| b == 0xa5));
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(t) = archmage::NeonToken::summon() {
                let mut neon = vec![0xa5u8; width * 3 + 11];
                row_u8_neon_x16(t, sp8, &p0, &p1, &p2, inv, &mut neon, width);
                assert_eq!(
                    neon, rgb_scalar,
                    "QYbr U8 forced neon mismatch width={width}"
                );
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if let Some(t) = archmage::Wasm128Token::summon() {
                let mut w_rgb = vec![0xa5u8; width * 3 + 11];
                row_u8_wasm128::<false>(t, sp8, &p0, &p1, &p2, inv, &mut w_rgb, width);
                assert_eq!(
                    w_rgb, rgb_scalar,
                    "QYbr U8 forced wasm128 RGB mismatch width={width}"
                );
                let mut w_rgba = vec![0x5au8; width * 4 + 11];
                row_u8_wasm128::<true>(t, sp8, &p0, &p1, &p2, inv, &mut w_rgba, width);
                assert_eq!(
                    w_rgba, rgba_scalar,
                    "QYbr U8 forced wasm128 RGBA mismatch width={width}"
                );
            }
        }
    }
}
