//! V4 XYB table-free `SrgbPower` and linear reconstruction transfers:
//! - `u8_dsqrt_d4` and `u16_dsqrt_d6` Estrin polynomials in `t = sqrt(sqrt(a))`
//!   for unsigned integer sRGB-transfer (`tc == 13`, full-range RGB, any
//!   primaries) XYB across U8, U16, U32, and custom significant bits.
//! - Direct linear (`tc == 8`) integer row inverse (`row_range_linear`).
//!
//! Every transfer uses explicit separate multiply and add (no FMA contraction),
//! producing bit-identical outputs across x86-64 AVX-512 VBMI, x86-64 AVX2,
//! AArch64 NEON, Wasm SIMD128 (strict and bit-exact relaxed-SIMD), and scalar.

use super::color::{CBRT_BIAS, LossyColor, OPSIN_BIAS, rne_pos};
use crate::{ImageInfo, SampleType};
use archmage::prelude::*;

const TOE: f32 = 0.003_130_8;
const SLOPE_U8: f32 = 3294.6;
const SLOPE_U16: f32 = 846_712.2;

// Pre-scaled by 255.0. C0 = -16.476618 (0xc183_d01d) gives 0 quantized U8
// monotonicity reversals across all 109,051,905 binary32 inputs in [0, 1],
// max continuous error 0.00886 codes, and 0/256 sRGB8 roundtrip errors.
#[allow(clippy::excessive_precision)]
const D4_U8: [f32; 5] = [-16.476_618, 50.019_123, 286.274, -85.544_365, 20.736_712];

// Pre-scaled by 65535.0. Gives 0/65,536 sRGB16 exact roundtrip errors and
// max continuous error 0.10433 U16 codes.
#[allow(clippy::excessive_precision)]
const D6_U16: [f32; 7] = [
    -3902.434, 9149.475, 89513.41, -55893.758, 43063.316, -20864.195, 4469.2793,
];

/// Whether table-free `SrgbPower` (`u8_dsqrt_d4` / `u16_dsqrt_d6`) applies to
/// this image declaration: unsigned integer XYB (U8, U16, U32, full or custom
/// significant bits) with sRGB transfer (`tc == 13`, full-range RGB, no
/// parametric transfer override), for ANY color primaries (sRGB/BT.709,
/// Display P3, BT.2020, Unspecified, or `ParametricCicp` custom primaries).
pub(super) fn supports(info: &ImageInfo, color: LossyColor) -> bool {
    color == LossyColor::Xyb
        && matches!(
            info.sample,
            SampleType::U8 | SampleType::U16 | SampleType::U32
        )
        && info.cicp.transfer_characteristics == 13
        && info.cicp.full_range
        && info.cicp.matrix_coefficients == 0
        && info
            .parametric_cicp()
            .is_none_or(|p| p.custom_gamma().is_none())
}

/// Shared encoder resolution of `(LossyColor, QYbrParams, Option<Transfer>)`
/// used identically by whole-image, bounded streaming, and plane-set writers.
/// Resolves implicit tier and unknown-transfer defaults after the sample type
/// is known, then validates every explicit override against the resolved color.
#[cfg(feature = "encode")]
pub(crate) fn resolve_encoder_color_and_transfer(
    info: &ImageInfo,
    kind: super::InputKind,
    cfg_color: LossyColor,
    color_explicit: bool,
    decode_speed: Option<crate::DecodeSpeed>,
    cfg_qybr_params: Option<super::qybr::QYbrParams>,
) -> Result<
    (
        LossyColor,
        super::qybr::QYbrParams,
        Option<super::transfer::Transfer>,
    ),
    crate::Error,
> {
    use super::{InputKind, qybr::QYbrParams, transfer::Transfer};
    use crate::Error;

    // 1. Resolve implicit tier/default color once the sample type is known:
    // - Explicit `Balanced` / `Fast` / `Compact` default to XYB when color was
    //   not explicitly selected (keeps raw `LossyConfig` consistent with
    //   `ImiEncoderConfig::with_decode_speed`).
    // - Implicit `None` / `Fastest` default to QYbr on unsigned integers,
    //   falling back to XYB on float samples where QYbr is undefined.
    // Explicit `set_color(...)` never overrides or falls back.
    let mut resolved_color = if !color_explicit {
        match decode_speed {
            Some(
                crate::DecodeSpeed::Balanced
                | crate::DecodeSpeed::Fast
                | crate::DecodeSpeed::Compact,
            ) => LossyColor::Xyb,
            None | Some(crate::DecodeSpeed::Fastest)
                if matches!(kind, InputKind::F16 | InputKind::F32)
                    && cfg_color != LossyColor::Xyb =>
            {
                LossyColor::Xyb
            }
            _ => cfg_color,
        }
    } else {
        cfg_color
    };

    // 2. For Auto color on unsigned integer samples with an unknown CICP
    // transfer, resolve to QYbr before validating `qybr_params`. Explicit XYB
    // fails closed with `Unsupported`.
    let mut known_xfer = None;
    if resolved_color == LossyColor::Xyb && !matches!(kind, InputKind::F16 | InputKind::F32) {
        match Transfer::from_info(info) {
            Some(t) => known_xfer = Some(t),
            None if color_explicit => {
                return Err(Error::Unsupported(
                    "XYB requires a known CICP transfer (use QYbr for unspecified transfer)",
                ));
            }
            None => {
                resolved_color = LossyColor::QYbr;
            }
        }
    }

    // 3. Validate explicit overrides against the resolved color.
    if cfg_qybr_params.is_some() && resolved_color != LossyColor::QYbr {
        return Err(Error::InvalidInput("qybr_params requires LossyColor::QYbr"));
    }
    if !resolved_color.supports_sample(info.sample) {
        return Err(Error::Unsupported(match resolved_color {
            LossyColor::QYbr => "QYbr requires unsigned integer samples",
            LossyColor::Xyb => "unsupported sample type for XYB",
        }));
    }

    match resolved_color {
        LossyColor::QYbr => {
            let qybr = cfg_qybr_params.unwrap_or_else(|| QYbrParams::from_image_info(info));
            Ok((LossyColor::QYbr, qybr, None))
        }
        LossyColor::Xyb => {
            if matches!(kind, InputKind::F16 | InputKind::F32) {
                return Ok((LossyColor::Xyb, QYbrParams::SRGB, None));
            }
            let t = known_xfer.expect("known CICP transfer validated for integer XYB");
            let xfer16 = match kind {
                InputKind::U16 => Some(t),
                InputKind::U8 => (t != Transfer::Srgb).then_some(t),
                _ => None,
            };
            Ok((LossyColor::Xyb, QYbrParams::SRGB, xfer16))
        }
    }
}

/// Fallible 65,536-entry U16 encoder LUT builder with periodic cancellation
/// polling (checks `poll` every 4,096 entries).
#[cfg(feature = "encode")]
pub(crate) fn build_u16_lut(
    xfer: Option<super::transfer::Transfer>,
    mut poll: impl FnMut() -> Result<(), crate::Error>,
) -> Result<alloc::vec::Vec<f32>, crate::Error> {
    let Some(t) = xfer else {
        return Ok(alloc::vec::Vec::new());
    };
    let mut out = alloc::vec::Vec::new();
    out.try_reserve_exact(65536)
        .map_err(|_| crate::Error::TooLarge)?;
    for c in 0..65536u32 {
        if (c & 4095) == 0 {
            poll()?;
        }
        out.push(t.decode(f64::from(c) / 65535.0) as f32);
    }
    Ok(out)
}

/// Shared non-FMA binary32 factored XYB -> linear sRGB inverse.
macro_rules! xyb_linear_rgb {
    ($vector:ty, $splat:expr, $clamp:expr, $planes:expr, $inv:expr) => {{
        let splat = $splat;
        let clamp = $clamp;
        let [y, x, z] = $planes;
        let [iy, ix, iz] = $inv;
        let base = y * splat(iy) + splat(CBRT_BIAS);
        let x = x * splat(ix);
        let lo64 = splat(-64.0);
        let hi64 = splat(64.0);
        let cube = |v: $vector| {
            let v = clamp(v, lo64, hi64);
            (v * v) * v
        };
        let m = cube(base - x);
        let u = cube(base + x) - m;
        let v = cube(base + z * splat(iz)) - m;
        let q = m - splat(OPSIN_BIAS);
        let rg = q - splat(0.164_623) * v;
        [
            rg + splat(11.031_567) * u,
            rg - splat(3.254_147_3) * u,
            (q + splat(1.945_928_2) * v) - splat(3.658_851_2) * u,
        ]
    }};
}
pub(super) use xyb_linear_rgb;

/// Normative scalar `SrgbPower` (`u16_dsqrt_d6`) inverse returning unrounded
/// code values in `[0.0, 65535.09]` for custom-precision and U32 reconstruction.
#[inline]
#[allow(clippy::manual_clamp)]
pub(super) fn srgb_power_d6_px(inv: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    let clamp = |x: f32, lo: f32, hi: f32| x.max(lo).min(hi);
    let rgb = xyb_linear_rgb!(f32, |x: f32| x, clamp, v, inv);
    rgb.map(|lin| {
        let a = lin.max(0.0).min(1.0);
        if a < TOE {
            a * SLOPE_U16
        } else {
            let s = libm::sqrtf(a);
            let t = libm::sqrtf(s);
            let p01 = D6_U16[0] + D6_U16[1] * t;
            let p23 = D6_U16[2] + D6_U16[3] * t;
            let p45 = D6_U16[4] + D6_U16[5] * t;
            let p03 = p01 + p23 * s;
            let p46 = p45 + D6_U16[6] * s;
            p03 + p46 * a
        }
    })
}

/// Normative scalar linear XYB inverse (factored `xyb_linear_rgb!` form) for
/// `tc == 8` integer linear reconstruction (matches `row_range_linear` to 0 ULP).
#[inline]
#[allow(clippy::manual_clamp)]
pub(super) fn linear_px(inv: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    let clamp = |x: f32, lo: f32, hi: f32| x.max(lo).min(hi);
    xyb_linear_rgb!(f32, |x: f32| x, clamp, v, inv)
}

/// Binary32 graph for `u8_dsqrt_d4` (non-FMA, 0 B table, 0 U8 reversals).
/// Output lanes are finite in `[0.0, 255.009]` (`[0, 255]` after RNE).
macro_rules! power_u8_codes {
    ($vector:ty, $splat:expr, $clamp:expr, $select:expr, $planes:expr, $inv:expr) => {{
        let rgb = xyb_linear_rgb!($vector, $splat, $clamp, $planes, $inv);
        let splat = $splat;
        let clamp = $clamp;
        let zero = splat(0.0);
        let one = splat(1.0);
        let toe = splat(TOE);
        let slope = splat(SLOPE_U8);
        let c0 = splat(D4_U8[0]);
        let c1 = splat(D4_U8[1]);
        let c2 = splat(D4_U8[2]);
        let c3 = splat(D4_U8[3]);
        let c4 = splat(D4_U8[4]);
        let [r_lin, g_lin, b_lin] = rgb;
        let a0 = clamp(r_lin, zero, one);
        let a1 = clamp(g_lin, zero, one);
        let a2 = clamp(b_lin, zero, one);
        // Overlap independent channel sqrts across execution units (bit-identical).
        let s0 = a0.sqrt();
        let s1 = a1.sqrt();
        let s2 = a2.sqrt();
        let t0 = s0.sqrt();
        let t1 = s1.sqrt();
        let t2 = s2.sqrt();
        let eval = |a: $vector, s: $vector, t: $vector| {
            let p01 = c0 + c1 * t;
            let p23 = c2 + c3 * t;
            let gamma = (p01 + p23 * s) + c4 * a;
            $select(a.simd_lt(toe), a * slope, gamma)
        };
        [eval(a0, s0, t0), eval(a1, s1, t1), eval(a2, s2, t2)]
    }};
}

/// Binary32 graph for `u16_dsqrt_d6` (non-FMA, 0 B table, 0/65536 RT misses).
/// Output lanes are finite in `[0.0, 65535.09]` (`[0, 65535]` after RNE).
macro_rules! power_u16_codes {
    ($vector:ty, $splat:expr, $clamp:expr, $select:expr, $planes:expr, $inv:expr) => {{
        let rgb = xyb_linear_rgb!($vector, $splat, $clamp, $planes, $inv);
        let splat = $splat;
        let clamp = $clamp;
        let zero = splat(0.0);
        let one = splat(1.0);
        let toe = splat(TOE);
        let slope = splat(SLOPE_U16);
        let c0 = splat(D6_U16[0]);
        let c1 = splat(D6_U16[1]);
        let c2 = splat(D6_U16[2]);
        let c3 = splat(D6_U16[3]);
        let c4 = splat(D6_U16[4]);
        let c5 = splat(D6_U16[5]);
        let c6 = splat(D6_U16[6]);
        let [r_lin, g_lin, b_lin] = rgb;
        let a0 = clamp(r_lin, zero, one);
        let a1 = clamp(g_lin, zero, one);
        let a2 = clamp(b_lin, zero, one);
        let s0 = a0.sqrt();
        let s1 = a1.sqrt();
        let s2 = a2.sqrt();
        let t0 = s0.sqrt();
        let t1 = s1.sqrt();
        let t2 = s2.sqrt();
        let eval = |a: $vector, s: $vector, t: $vector| {
            let p01 = c0 + c1 * t;
            let p23 = c2 + c3 * t;
            let p45 = c4 + c5 * t;
            let p03 = p01 + p23 * s;
            let p46 = p45 + c6 * s;
            let gamma = p03 + p46 * a;
            $select(a.simd_lt(toe), a * slope, gamma)
        };
        [eval(a0, s0, t0), eval(a1, s1, t1), eval(a2, s2, t2)]
    }};
}

// ============================================================================
// Per-tier safe RGB8 and RGB16 pack/store helpers (8 pixels/iter)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[rite(import_intrinsics)]
pub(super) fn store_rgb8_v3(
    _t: X64V3Token,
    r: magetypes::simd::generic::f32x8<X64V3Token>,
    g: magetypes::simd::generic::f32x8<X64V3Token>,
    b: magetypes::simd::generic::f32x8<X64V3Token>,
    out: &mut [u8; 24],
) {
    let ri = _mm256_cvtps_epi32(r.into_repr());
    let gi = _mm256_cvtps_epi32(g.into_repr());
    let bi = _mm256_cvtps_epi32(b.into_repr());
    let rg16 = _mm256_packs_epi32(ri, gi);
    let b16 = _mm256_packs_epi32(bi, _mm256_setzero_si256());
    let rgb8 = _mm256_packus_epi16(rg16, b16);
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1, 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11,
        -1, -1, -1, -1,
    );
    let packed = _mm256_shuffle_epi8(rgb8, shuf);
    let lo12 = _mm256_castsi256_si128(packed);
    let hi12 = _mm256_extracti128_si256::<1>(packed);
    let lo16 = _mm_or_si128(lo12, _mm_slli_si128::<12>(hi12));
    let hi8 = _mm_srli_si128::<4>(hi12);
    _mm_storeu_si128(out.first_chunk_mut::<16>().unwrap(), lo16);
    out.last_chunk_mut::<8>()
        .unwrap()
        .copy_from_slice(&(_mm_cvtsi128_si64(hi8) as u64).to_ne_bytes());
}

#[cfg(target_arch = "x86_64")]
#[rite(import_intrinsics)]
pub(super) fn store_rgb16_v3(
    _t: X64V3Token,
    r: magetypes::simd::generic::f32x8<X64V3Token>,
    g: magetypes::simd::generic::f32x8<X64V3Token>,
    b: magetypes::simd::generic::f32x8<X64V3Token>,
    out: &mut [u8; 48],
) {
    let ri = _mm256_cvtps_epi32(r.into_repr());
    let gi = _mm256_cvtps_epi32(g.into_repr());
    let bi = _mm256_cvtps_epi32(b.into_repr());
    let rg = _mm256_packus_epi32(ri, gi);
    let bz = _mm256_packus_epi32(bi, _mm256_setzero_si256());
    let sh_rg0 = _mm256_setr_epi8(
        0, 1, 8, 9, -1, -1, 2, 3, 10, 11, -1, -1, 4, 5, 12, 13, 0, 1, 8, 9, -1, -1, 2, 3, 10, 11,
        -1, -1, 4, 5, 12, 13,
    );
    let sh_b0 = _mm256_setr_epi8(
        -1, -1, -1, -1, 0, 1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1,
        -1, -1, 2, 3, -1, -1, -1, -1,
    );
    let sh_rg1 = _mm256_setr_epi8(
        -1, -1, 6, 7, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 6, 7, 14, 15, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let sh_b1 = _mm256_setr_epi8(
        4, 5, -1, -1, -1, -1, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1, -1, -1, 6, 7, -1,
        -1, -1, -1, -1, -1, -1, -1,
    );
    let p0 = _mm256_or_si256(
        _mm256_shuffle_epi8(rg, sh_rg0),
        _mm256_shuffle_epi8(bz, sh_b0),
    );
    let p1 = _mm256_or_si256(
        _mm256_shuffle_epi8(rg, sh_rg1),
        _mm256_shuffle_epi8(bz, sh_b1),
    );
    _mm_storeu_si128(
        <&mut [u8; 16]>::try_from(&mut out[0..16]).unwrap(),
        _mm256_castsi256_si128(p0),
    );
    out[16..24]
        .copy_from_slice(&(_mm_cvtsi128_si64(_mm256_castsi256_si128(p1)) as u64).to_ne_bytes());
    _mm_storeu_si128(
        <&mut [u8; 16]>::try_from(&mut out[24..40]).unwrap(),
        _mm256_extracti128_si256::<1>(p0),
    );
    out[40..48].copy_from_slice(
        &(_mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(p1)) as u64).to_ne_bytes(),
    );
}

#[cfg(target_arch = "aarch64")]
#[rite(import_intrinsics)]
pub(super) fn store_rgb8_neon(
    _t: NeonToken,
    r: magetypes::simd::generic::f32x8<NeonToken>,
    g: magetypes::simd::generic::f32x8<NeonToken>,
    b: magetypes::simd::generic::f32x8<NeonToken>,
    out: &mut [u8; 24],
) {
    let to8 = |v: [float32x4_t; 2]| {
        let a = vcvtnq_s32_f32(v[0]);
        let c = vcvtnq_s32_f32(v[1]);
        vqmovun_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(c)))
    };
    const IDX_LO: [u8; 16] = [0, 8, 16, 1, 9, 17, 2, 10, 18, 3, 11, 19, 4, 12, 20, 5];
    const IDX_HI: [u8; 16] = [
        13, 21, 6, 14, 22, 7, 15, 23, 255, 255, 255, 255, 255, 255, 255, 255,
    ];
    let r8 = to8(r.into_repr());
    let g8 = to8(g.into_repr());
    let b8 = to8(b.into_repr());
    let tbl = uint8x16x2_t(vcombine_u8(r8, g8), vcombine_u8(b8, b8));
    let lo = vqtbl2q_u8(tbl, vld1q_u8(&IDX_LO));
    let hi = vqtbl2q_u8(tbl, vld1q_u8(&IDX_HI));
    vst1q_u8(out.first_chunk_mut::<16>().unwrap(), lo);
    vst1_u8(out.last_chunk_mut::<8>().unwrap(), vget_low_u8(hi));
}

/// Packs 16 pixels of finite R, G, B floats (each <= 255.0) into 48 interleaved
/// RGB8 bytes via 3x `vqtbl3q_u8` and 3x 16-byte `vst1q_u8`. Values < 0 (and
/// NaN) saturate to 0 through `vcvtnq_s32_f32` -> `vqmovn_s32` -> `vqmovun_s16`.
#[cfg(target_arch = "aarch64")]
#[rite(import_intrinsics)]
pub(super) fn store_rgb8x16_neon(
    _t: NeonToken,
    r: [float32x4_t; 4],
    g: [float32x4_t; 4],
    b: [float32x4_t; 4],
    out: &mut [u8; 48],
) {
    const I0: [u8; 16] = [0, 16, 32, 1, 17, 33, 2, 18, 34, 3, 19, 35, 4, 20, 36, 5];
    const I1: [u8; 16] = [21, 37, 6, 22, 38, 7, 23, 39, 8, 24, 40, 9, 25, 41, 10, 26];
    const I2: [u8; 16] = [
        42, 11, 27, 43, 12, 28, 44, 13, 29, 45, 14, 30, 46, 15, 31, 47,
    ];
    let to16 = |v: [float32x4_t; 4]| {
        let x0 = vqmovn_s32(vcvtnq_s32_f32(v[0]));
        let x1 = vqmovn_s32(vcvtnq_s32_f32(v[1]));
        let x2 = vqmovn_s32(vcvtnq_s32_f32(v[2]));
        let x3 = vqmovn_s32(vcvtnq_s32_f32(v[3]));
        vcombine_u8(
            vqmovun_s16(vcombine_s16(x0, x1)),
            vqmovun_s16(vcombine_s16(x2, x3)),
        )
    };
    let tbl = uint8x16x3_t(to16(r), to16(g), to16(b));
    let (o0, rest) = out.split_at_mut(16);
    let (o1, o2) = rest.split_at_mut(16);
    vst1q_u8(
        <&mut [u8; 16]>::try_from(o0).unwrap(),
        vqtbl3q_u8(tbl, vld1q_u8(&I0)),
    );
    vst1q_u8(
        <&mut [u8; 16]>::try_from(o1).unwrap(),
        vqtbl3q_u8(tbl, vld1q_u8(&I1)),
    );
    vst1q_u8(
        <&mut [u8; 16]>::try_from(o2).unwrap(),
        vqtbl3q_u8(tbl, vld1q_u8(&I2)),
    );
}

#[cfg(target_arch = "aarch64")]
#[rite(import_intrinsics)]
pub(super) fn store_rgb16_neon(
    _t: NeonToken,
    r: magetypes::simd::generic::f32x8<NeonToken>,
    g: magetypes::simd::generic::f32x8<NeonToken>,
    b: magetypes::simd::generic::f32x8<NeonToken>,
    out: &mut [u8; 48],
) {
    let to16 = |v: [float32x4_t; 2]| {
        let a = vcvtnq_s32_f32(v[0]);
        let c = vcvtnq_s32_f32(v[1]);
        vcombine_u16(vqmovun_s32(a), vqmovun_s32(c))
    };
    const IDX0: [u8; 16] = [0, 1, 16, 17, 32, 33, 2, 3, 18, 19, 34, 35, 4, 5, 20, 21];
    const IDX1: [u8; 16] = [36, 37, 6, 7, 22, 23, 38, 39, 8, 9, 24, 25, 40, 41, 10, 11];
    const IDX2: [u8; 16] = [
        26, 27, 42, 43, 12, 13, 28, 29, 44, 45, 14, 15, 30, 31, 46, 47,
    ];
    let tbl = uint8x16x3_t(
        vreinterpretq_u8_u16(to16(r.into_repr())),
        vreinterpretq_u8_u16(to16(g.into_repr())),
        vreinterpretq_u8_u16(to16(b.into_repr())),
    );
    vst1q_u8(
        <&mut [u8; 16]>::try_from(&mut out[0..16]).unwrap(),
        vqtbl3q_u8(tbl, vld1q_u8(&IDX0)),
    );
    vst1q_u8(
        <&mut [u8; 16]>::try_from(&mut out[16..32]).unwrap(),
        vqtbl3q_u8(tbl, vld1q_u8(&IDX1)),
    );
    vst1q_u8(
        <&mut [u8; 16]>::try_from(&mut out[32..48]).unwrap(),
        vqtbl3q_u8(tbl, vld1q_u8(&IDX2)),
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) fn clamp_v128(
    v: core::arch::wasm32::v128,
    lo: core::arch::wasm32::v128,
    hi: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    #[cfg(target_feature = "relaxed-simd")]
    {
        f32x4_relaxed_min(f32x4_relaxed_max(v, lo), hi)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        f32x4_pmin(f32x4_pmax(v, lo), hi)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) fn sel_v128(
    m: core::arch::wasm32::v128,
    a: core::arch::wasm32::v128,
    b: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    #[cfg(target_feature = "relaxed-simd")]
    {
        i32x4_relaxed_laneselect(a, b, m)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        v128_bitselect(a, b, m)
    }
}

/// Packs 4 pixels of finite R, G, B floats in `[0.0, 255.009]` into one `v128`
/// with bytes `[R0,G0,B0,0x4b, R1,G1,B1,0x4b, R2,G2,B2,0x4b, R3,G3,B3,0x4b]`,
/// using `magic = f32x4_splat(8_388_608.0)` (`0x4b00_0000`) for exact IEEE RNE.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) fn pack4_rgb8_wasm128(
    r: core::arch::wasm32::v128,
    g: core::arch::wasm32::v128,
    b: core::arch::wasm32::v128,
    magic: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    v128_or(
        v128_or(f32x4_add(r, magic), i32x4_shl(f32x4_add(g, magic), 8)),
        i32x4_shl(f32x4_add(b, magic), 16),
    )
}

/// Strips byte 3 (`0x4b`) from two `pack4_rgb8_wasm128` vectors and stores 8
/// interleaved RGB8 pixels (24 bytes). `out1` reads solely from `p1`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) fn store8_packed_rgb8_wasm128(
    token: Wasm128Token,
    p0: core::arch::wasm32::v128,
    p1: core::arch::wasm32::v128,
    out: &mut [u8; 24],
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u8x16;

    let out0 = i8x16_shuffle::<0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20>(p0, p1);
    let out1 = i8x16_shuffle::<5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0, 0, 0, 0, 0>(p1, p1);
    u8x16::from_repr_t(token, out0).store(out.first_chunk_mut::<16>().unwrap());
    let tail8 = i64x2_extract_lane::<0>(out1) as u64;
    out.last_chunk_mut::<8>()
        .unwrap()
        .copy_from_slice(&tail8.to_ne_bytes());
}

/// Packs and stores 4 pixels of finite R, G, B floats in `[0.0, 65535.09]`
/// into 24 interleaved little-endian RGB16 bytes using exact IEEE RNE via
/// `magic = f32x4_splat(12_582_912.0)` (`1.5 * 2^23`) and
/// `bias = i32x4_splat(0x4b40_0000)`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) fn store4_rgb16_wasm128(
    token: Wasm128Token,
    r: core::arch::wasm32::v128,
    g: core::arch::wasm32::v128,
    b: core::arch::wasm32::v128,
    magic: core::arch::wasm32::v128,
    bias: core::arch::wasm32::v128,
    out: &mut [u8; 24],
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u8x16;

    let ri = i32x4_sub(f32x4_add(r, magic), bias);
    let gi = i32x4_sub(f32x4_add(g, magic), bias);
    let bi = i32x4_sub(f32x4_add(b, magic), bias);
    let rg = u16x8_narrow_i32x4(ri, gi);
    let bb = u16x8_narrow_i32x4(bi, bi);
    let out0 = i8x16_shuffle::<0, 1, 8, 9, 16, 17, 2, 3, 10, 11, 18, 19, 4, 5, 12, 13>(rg, bb);
    let out1 = i8x16_shuffle::<20, 21, 6, 7, 14, 15, 22, 23, 0, 0, 0, 0, 0, 0, 0, 0>(rg, bb);
    u8x16::from_repr_t(token, out0).store(out.first_chunk_mut::<16>().unwrap());
    let tail8 = i64x2_extract_lane::<0>(out1) as u64;
    out.last_chunk_mut::<8>()
        .unwrap()
        .copy_from_slice(&tail8.to_ne_bytes());
}

#[inline(always)]
pub(super) fn store_rgb8_scalar(
    _t: ScalarToken,
    r: magetypes::simd::generic::f32x8<ScalarToken>,
    g: magetypes::simd::generic::f32x8<ScalarToken>,
    b: magetypes::simd::generic::f32x8<ScalarToken>,
    out: &mut [u8; 24],
) {
    let (ra, ga, ba) = (r.to_array(), g.to_array(), b.to_array());
    for i in 0..8 {
        out[i * 3] = rne_pos(ra[i].clamp(0.0, 255.0)).min(255.0) as u8;
        out[i * 3 + 1] = rne_pos(ga[i].clamp(0.0, 255.0)).min(255.0) as u8;
        out[i * 3 + 2] = rne_pos(ba[i].clamp(0.0, 255.0)).min(255.0) as u8;
    }
}

#[inline(always)]
pub(super) fn store_rgb16_scalar(
    _t: ScalarToken,
    r: magetypes::simd::generic::f32x8<ScalarToken>,
    g: magetypes::simd::generic::f32x8<ScalarToken>,
    b: magetypes::simd::generic::f32x8<ScalarToken>,
    out: &mut [u8; 48],
) {
    let (ra, ga, ba) = (r.to_array(), g.to_array(), b.to_array());
    for i in 0..8 {
        let rv = rne_pos(ra[i].clamp(0.0, 65535.0)).min(65535.0) as u16;
        let gv = rne_pos(ga[i].clamp(0.0, 65535.0)).min(65535.0) as u16;
        let bv = rne_pos(ba[i].clamp(0.0, 65535.0)).min(65535.0) as u16;
        out[i * 6..i * 6 + 2].copy_from_slice(&rv.to_ne_bytes());
        out[i * 6 + 2..i * 6 + 4].copy_from_slice(&gv.to_ne_bytes());
        out[i * 6 + 4..i * 6 + 6].copy_from_slice(&bv.to_ne_bytes());
    }
}

// ============================================================================
// Portable 8-px/iter row kernels (AVX2, NEON, Scalar)
// ============================================================================

#[magetypes(define(f32x8), v3, neon, scalar)]
fn row_u8_impl(
    token: Token,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    let splat = |a| f32x8::splat_t(token, a);
    let clamp = |v: f32x8, lo: f32x8, hi: f32x8| incant!(crate::wasm_relaxed::clamp_f32x8(token, v, lo, hi) without token);
    let select = |m: f32x8, linear: f32x8, gamma: f32x8| incant!(crate::wasm_relaxed::sel_f32x8(token, m, linear, gamma) without token);
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        power_u8_codes!(f32x8, splat, clamp, select, planes, inv)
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
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    let splat = |a| f32x8::splat_t(token, a);
    let clamp = |v: f32x8, lo: f32x8, hi: f32x8| incant!(crate::wasm_relaxed::clamp_f32x8(token, v, lo, hi) without token);
    let select = |m: f32x8, linear: f32x8, gamma: f32x8| incant!(crate::wasm_relaxed::sel_f32x8(token, m, linear, gamma) without token);
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        power_u16_codes!(f32x8, splat, clamp, select, planes, inv)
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

#[cfg(target_arch = "aarch64")]
#[arcane]
fn row_u8_neon_x16(
    token: NeonToken,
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
    let select = |m: f32x8<NeonToken>, linear: f32x8<NeonToken>, gamma: f32x8<NeonToken>| {
        f32x8::blend(m, linear, gamma)
    };
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        power_u8_codes!(f32x8<NeonToken>, splat, clamp, select, planes, inv)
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
            &p0[done..],
            &p1[done..],
            &p2[done..],
            inv,
            &mut dst[done * 3..],
            width - done,
        );
    }
}

/// Stage-1 row pass (`#[inline(never)]` so its 12 live constants never collide
/// with Stage 2's 9 constants): converts `n4` 4-pixel groups (`n4 <= 64`) from
/// XYB planes into clamped linear RGB `[0, 1]` in L1 (3 KiB). Bit-identical to
/// scalar `power_u8_codes!`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn xyb_stage1_chunk_wasm128<const EQ_YZ: bool>(
    token: Wasm128Token,
    a4: &[[f32; 4]],
    b4: &[[f32; 4]],
    c4: &[[f32; 4]],
    n4: usize,
    inv: [f32; 3],
    lin_r: &mut [core::arch::wasm32::v128; 64],
    lin_g: &mut [core::arch::wasm32::v128; 64],
    lin_b: &mut [core::arch::wasm32::v128; 64],
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::f32x4;

    let hoist = |v: f32| f32x4_splat(core::hint::black_box(v));
    let iy = f32x4_splat(inv[0]);
    let ix = f32x4_splat(inv[1]);
    let iz = if EQ_YZ { iy } else { f32x4_splat(inv[2]) };
    let cbrt_bias = hoist(CBRT_BIAS);
    let hi64 = hoist(64.0);
    let lo64 = f32x4_neg(hi64);
    let opsin_bias = hoist(OPSIN_BIAS);
    let m_v = hoist(0.164_623);
    let m_ru = hoist(11.031_567);
    let m_gu = hoist(3.254_147_3);
    let m_bv = hoist(1.945_928_2);
    let m_bu = hoist(3.658_851_2);
    let zero = f32x4_splat(0.0);
    let one = hoist(1.0);

    let a4 = &a4[..n4];
    let b4 = &b4[..n4];
    let c4 = &c4[..n4];
    for j in 0..n4 {
        let base = f32x4_add(
            f32x4_mul(f32x4::load_t(token, &a4[j]).into_repr(), iy),
            cbrt_bias,
        );
        let x = f32x4_mul(f32x4::load_t(token, &b4[j]).into_repr(), ix);
        let c0 = clamp_v128(f32x4_sub(base, x), lo64, hi64);
        let m = f32x4_mul(f32x4_mul(c0, c0), c0);
        let c1 = clamp_v128(f32x4_add(base, x), lo64, hi64);
        let u = f32x4_sub(f32x4_mul(f32x4_mul(c1, c1), c1), m);
        let c2 = clamp_v128(
            f32x4_add(
                base,
                f32x4_mul(f32x4::load_t(token, &c4[j]).into_repr(), iz),
            ),
            lo64,
            hi64,
        );
        let v = f32x4_sub(f32x4_mul(f32x4_mul(c2, c2), c2), m);
        let q = f32x4_sub(m, opsin_bias);
        let rg = f32x4_sub(q, f32x4_mul(m_v, v));
        lin_r[j] = clamp_v128(f32x4_add(rg, f32x4_mul(m_ru, u)), zero, one);
        lin_g[j] = clamp_v128(f32x4_sub(rg, f32x4_mul(m_gu, u)), zero, one);
        lin_b[j] = clamp_v128(
            f32x4_sub(f32x4_add(q, f32x4_mul(m_bv, v)), f32x4_mul(m_bu, u)),
            zero,
            one,
        );
    }
}

/// Stage-2 row pass (`#[inline(never)]`): applies `u8_dsqrt_d4` to clamped
/// linear RGB `[0, 1]` vectors and stores RGBA8 or RGB8. Only 9 `v128`
/// constants are live, eliminating spills on both x86-64 and ARM64.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn xyb_stage2_chunk_wasm128<const RGBA: bool>(
    token: Wasm128Token,
    lin_r: &[core::arch::wasm32::v128; 64],
    lin_g: &[core::arch::wasm32::v128; 64],
    lin_b: &[core::arch::wasm32::v128; 64],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::u8x16;

    let hoist = |v: f32| f32x4_splat(core::hint::black_box(v));
    let toe = hoist(TOE);
    let slope = hoist(SLOPE_U8);
    let c0 = hoist(D4_U8[0]);
    let c1 = hoist(D4_U8[1]);
    let c2 = hoist(D4_U8[2]);
    let c3 = hoist(D4_U8[3]);
    let c4 = hoist(D4_U8[4]);
    let magic = hoist(8_388_608.0);
    let alpha_ff = if RGBA {
        u32x4_splat(core::hint::black_box(0xff00_0000))
    } else {
        f32x4_splat(0.0)
    };

    let eval_ch = |a: v128| {
        let s = f32x4_sqrt(a);
        let t = f32x4_sqrt(s);
        let p01 = f32x4_add(c0, f32x4_mul(c1, t));
        let p23 = f32x4_add(c2, f32x4_mul(c3, t));
        let gamma = f32x4_add(f32x4_add(p01, f32x4_mul(p23, s)), f32x4_mul(c4, a));
        sel_v128(f32x4_lt(a, toe), f32x4_mul(a, slope), gamma)
    };

    let eval_pack = |ar: v128, ag: v128, ab: v128| -> v128 {
        if RGBA {
            let bv = eval_ch(ab);
            let ba = v128_or(i32x4_shl(f32x4_add(bv, magic), 16), alpha_ff);
            let gv = eval_ch(ag);
            let gba = v128_or(i32x4_shl(f32x4_add(gv, magic), 8), ba);
            let rv = eval_ch(ar);
            v128_or(f32x4_add(rv, magic), gba)
        } else {
            let bv = eval_ch(ab);
            let b_sh = i32x4_shl(f32x4_add(bv, magic), 16);
            let gv = eval_ch(ag);
            let gb = v128_or(i32x4_shl(f32x4_add(gv, magic), 8), b_sh);
            let rv = eval_ch(ar);
            v128_or(f32x4_add(rv, magic), gb)
        }
    };

    let n4 = if RGBA {
        width.div_ceil(4).min(64)
    } else {
        (width.div_ceil(8) * 2).min(64)
    };
    let lr = &lin_r[..n4];
    let lg = &lin_g[..n4];
    let lb = &lin_b[..n4];

    if RGBA {
        let (blocks, tail) = dst[..width * 4].as_chunks_mut::<16>();
        for (j, blk) in blocks.iter_mut().enumerate() {
            u8x16::from_repr_t(token, eval_pack(lr[j], lg[j], lb[j])).store(blk);
        }
        if !tail.is_empty() {
            let j = blocks.len();
            let mut blk = [0u8; 16];
            u8x16::from_repr_t(token, eval_pack(lr[j], lg[j], lb[j])).store(&mut blk);
            tail.copy_from_slice(&blk[..tail.len()]);
        }
    } else {
        let (blocks, tail) = dst[..width * 3].as_chunks_mut::<24>();
        for (j, blk) in blocks.iter_mut().enumerate() {
            let lo = eval_pack(lr[j * 2], lg[j * 2], lb[j * 2]);
            let hi = eval_pack(lr[j * 2 + 1], lg[j * 2 + 1], lb[j * 2 + 1]);
            store8_packed_rgb8_wasm128(token, lo, hi, blk);
        }
        if !tail.is_empty() {
            let j = blocks.len();
            let lo = eval_pack(lr[j * 2], lg[j * 2], lb[j * 2]);
            let hi = eval_pack(lr[j * 2 + 1], lg[j * 2 + 1], lb[j * 2 + 1]);
            let mut blk = [0u8; 24];
            store8_packed_rgb8_wasm128(token, lo, hi, &mut blk);
            tail.copy_from_slice(&blk[..tail.len()]);
        }
    }
}

/// Converts up to 8 rows of a chunk in one call on `wasm32 + simd128` for
/// `XYB SrgbPower` (`u8_dsqrt_d4`), splitting Stage 1 (XYB -> linear) from
/// Stage 2 (`dsqrt_d4` -> RGBA8/RGB8) across an L1-resident 3 KiB row buffer
/// (up to 256 pixels per chunk) to eliminate register spilling.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_rows_u8_wasm128<const RGBA: bool>(
    token: Wasm128Token,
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
    use core::arch::wasm32::f32x4_splat;

    let eq_yz = inv[0] == inv[2];
    let bpp = if RGBA { 4 } else { 3 };
    let zero = f32x4_splat(0.0);
    let mut lin_r = [zero; 64];
    let mut lin_g = [zero; 64];
    let mut lin_b = [zero; 64];

    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let mut col = 0usize;
        while col < width {
            let cw = (width - col).min(256);
            let pw_need = cw.next_multiple_of(8);
            let p0 = &planes[y * ps + xb + col..][..pw_need];
            let p1 = &planes[(8 + y) * ps + xb + col..][..pw_need];
            let p2 = &planes[(16 + y) * ps + xb + col..][..pw_need];
            let n4 = if RGBA {
                cw.div_ceil(4)
            } else {
                cw.div_ceil(8) * 2
            };
            if eq_yz {
                xyb_stage1_chunk_wasm128::<true>(
                    token,
                    p0.as_chunks::<4>().0,
                    p1.as_chunks::<4>().0,
                    p2.as_chunks::<4>().0,
                    n4,
                    inv,
                    &mut lin_r,
                    &mut lin_g,
                    &mut lin_b,
                );
            } else {
                xyb_stage1_chunk_wasm128::<false>(
                    token,
                    p0.as_chunks::<4>().0,
                    p1.as_chunks::<4>().0,
                    p2.as_chunks::<4>().0,
                    n4,
                    inv,
                    &mut lin_r,
                    &mut lin_g,
                    &mut lin_b,
                );
            }
            let dst = &mut dst_row[(x0 + col) * bpp..][..cw * bpp];
            xyb_stage2_chunk_wasm128::<RGBA>(token, &lin_r, &lin_g, &lin_b, dst, cw);
            col += cw;
        }
    }
}

/// 4-lane (`f32x4`) `u8_dsqrt_d4` kernel for `wasm32`: evaluates 4 pixels at a
/// time so live vectors fit in x86-64's 16 XMM registers, and hoists non-zero
/// constants outside the loop to avoid V8 TurboFan's per-use `v128.const`
/// rematerialization (`movq + vmovq + vpunpcklqdq`). Bit-identical to scalar.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn row_u8_wasm128<const RGBA: bool>(
    token: Wasm128Token,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    use core::arch::wasm32::*;
    use magetypes::simd::generic::{f32x4, u8x16};

    let hoist = |v: f32| f32x4_splat(core::hint::black_box(v));
    let iy = f32x4_splat(inv[0]);
    let ix = f32x4_splat(inv[1]);
    let iz = f32x4_splat(inv[2]);
    let cbrt_bias = hoist(CBRT_BIAS);
    let hi64 = hoist(64.0);
    let lo64 = f32x4_neg(hi64);
    let opsin_bias = hoist(OPSIN_BIAS);
    let m_v = hoist(0.164_623);
    let m_ru = hoist(11.031_567);
    let m_gu = hoist(3.254_147_3);
    let m_bv = hoist(1.945_928_2);
    let m_bu = hoist(3.658_851_2);
    let zero = f32x4_splat(0.0);
    let one = hoist(1.0);
    let toe = hoist(TOE);
    let slope = hoist(SLOPE_U8);
    let c0 = hoist(D4_U8[0]);
    let c1 = hoist(D4_U8[1]);
    let c2 = hoist(D4_U8[2]);
    let c3 = hoist(D4_U8[3]);
    let c4 = hoist(D4_U8[4]);
    let magic = hoist(8_388_608.0);

    let eval4 = |a: &[f32; 4], b: &[f32; 4], c: &[f32; 4]| -> v128 {
        let base = f32x4_add(
            f32x4_mul(f32x4::load_t(token, a).into_repr(), iy),
            cbrt_bias,
        );
        let x = f32x4_mul(f32x4::load_t(token, b).into_repr(), ix);
        let cube = |v: v128| {
            let v = clamp_v128(v, lo64, hi64);
            f32x4_mul(f32x4_mul(v, v), v)
        };
        let m = cube(f32x4_sub(base, x));
        let u = f32x4_sub(cube(f32x4_add(base, x)), m);
        let v = f32x4_sub(
            cube(f32x4_add(
                base,
                f32x4_mul(f32x4::load_t(token, c).into_repr(), iz),
            )),
            m,
        );
        let q = f32x4_sub(m, opsin_bias);
        let rg = f32x4_sub(q, f32x4_mul(m_v, v));
        let a0 = clamp_v128(f32x4_add(rg, f32x4_mul(m_ru, u)), zero, one);
        let a1 = clamp_v128(f32x4_sub(rg, f32x4_mul(m_gu, u)), zero, one);
        let a2 = clamp_v128(
            f32x4_sub(f32x4_add(q, f32x4_mul(m_bv, v)), f32x4_mul(m_bu, u)),
            zero,
            one,
        );
        let s0 = f32x4_sqrt(a0);
        let s1 = f32x4_sqrt(a1);
        let s2 = f32x4_sqrt(a2);
        let t0 = f32x4_sqrt(s0);
        let t1 = f32x4_sqrt(s1);
        let t2 = f32x4_sqrt(s2);
        let eval_ch = |a: v128, s: v128, t: v128| {
            let p01 = f32x4_add(c0, f32x4_mul(c1, t));
            let p23 = f32x4_add(c2, f32x4_mul(c3, t));
            let gamma = f32x4_add(f32x4_add(p01, f32x4_mul(p23, s)), f32x4_mul(c4, a));
            sel_v128(f32x4_lt(a, toe), f32x4_mul(a, slope), gamma)
        };
        pack4_rgb8_wasm128(
            eval_ch(a0, s0, t0),
            eval_ch(a1, s1, t1),
            eval_ch(a2, s2, t2),
            magic,
        )
    };

    if RGBA {
        let alpha_ff = u32x4_splat(core::hint::black_box(0xff00_0000));
        let mut planes = p0
            .as_chunks::<4>()
            .0
            .iter()
            .zip(p1.as_chunks::<4>().0)
            .zip(p2.as_chunks::<4>().0);
        let (blocks, tail) = dst[..width * 4].as_chunks_mut::<16>();
        for block in blocks {
            let ((a, b), c) = planes.next().unwrap();
            let px = v128_or(eval4(a, b, c), alpha_ff);
            u8x16::from_repr_t(token, px).store(block);
        }
        if !tail.is_empty() {
            let ((a, b), c) = planes.next().unwrap();
            let mut block = [0u8; 16];
            let px = v128_or(eval4(a, b, c), alpha_ff);
            u8x16::from_repr_t(token, px).store(&mut block);
            tail.copy_from_slice(&block[..tail.len()]);
        }
        return;
    }

    let mut planes = p0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(p1.as_chunks::<8>().0)
        .zip(p2.as_chunks::<8>().0);
    let (blocks, tail) = dst[..width * 3].as_chunks_mut::<24>();
    for block in blocks {
        let ((a, b), c) = planes.next().unwrap();
        let lo = eval4(
            a[0..4].try_into().unwrap(),
            b[0..4].try_into().unwrap(),
            c[0..4].try_into().unwrap(),
        );
        let hi = eval4(
            a[4..8].try_into().unwrap(),
            b[4..8].try_into().unwrap(),
            c[4..8].try_into().unwrap(),
        );
        store8_packed_rgb8_wasm128(token, lo, hi, block);
    }
    if !tail.is_empty() {
        let ((a, b), c) = planes.next().unwrap();
        let lo = eval4(
            a[0..4].try_into().unwrap(),
            b[0..4].try_into().unwrap(),
            c[0..4].try_into().unwrap(),
        );
        let hi = eval4(
            a[4..8].try_into().unwrap(),
            b[4..8].try_into().unwrap(),
            c[4..8].try_into().unwrap(),
        );
        let mut block = [0u8; 24];
        store8_packed_rgb8_wasm128(token, lo, hi, &mut block);
        tail.copy_from_slice(&block[..tail.len()]);
    }
}

/// 4-lane (`f32x4`) `u16_dsqrt_d6` kernel for `wasm32`: evaluates 4 pixels per
/// iteration with hoisted constants and direct 4-pixel RGB16 packing.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn row_u16_wasm128(
    token: Wasm128Token,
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
    let iy = f32x4_splat(inv[0]);
    let ix = f32x4_splat(inv[1]);
    let iz = f32x4_splat(inv[2]);
    let cbrt_bias = hoist(CBRT_BIAS);
    let hi64 = hoist(64.0);
    let lo64 = f32x4_neg(hi64);
    let opsin_bias = hoist(OPSIN_BIAS);
    let m_v = hoist(0.164_623);
    let m_ru = hoist(11.031_567);
    let m_gu = hoist(3.254_147_3);
    let m_bv = hoist(1.945_928_2);
    let m_bu = hoist(3.658_851_2);
    let zero = f32x4_splat(0.0);
    let one = hoist(1.0);
    let toe = hoist(TOE);
    let slope = hoist(SLOPE_U16);
    let c0 = hoist(D6_U16[0]);
    let c1 = hoist(D6_U16[1]);
    let c2 = hoist(D6_U16[2]);
    let c3 = hoist(D6_U16[3]);
    let c4 = hoist(D6_U16[4]);
    let c5 = hoist(D6_U16[5]);
    let c6 = hoist(D6_U16[6]);
    let magic = hoist(12_582_912.0);
    let bias = i32x4_splat(core::hint::black_box(0x4b40_0000));

    let eval4 = |a: &[f32; 4], b: &[f32; 4], c: &[f32; 4], out: &mut [u8; 24]| {
        let base = f32x4_add(
            f32x4_mul(f32x4::load_t(token, a).into_repr(), iy),
            cbrt_bias,
        );
        let x = f32x4_mul(f32x4::load_t(token, b).into_repr(), ix);
        let cube = |v: v128| {
            let v = clamp_v128(v, lo64, hi64);
            f32x4_mul(f32x4_mul(v, v), v)
        };
        let m = cube(f32x4_sub(base, x));
        let u = f32x4_sub(cube(f32x4_add(base, x)), m);
        let v = f32x4_sub(
            cube(f32x4_add(
                base,
                f32x4_mul(f32x4::load_t(token, c).into_repr(), iz),
            )),
            m,
        );
        let q = f32x4_sub(m, opsin_bias);
        let rg = f32x4_sub(q, f32x4_mul(m_v, v));
        let a0 = clamp_v128(f32x4_add(rg, f32x4_mul(m_ru, u)), zero, one);
        let a1 = clamp_v128(f32x4_sub(rg, f32x4_mul(m_gu, u)), zero, one);
        let a2 = clamp_v128(
            f32x4_sub(f32x4_add(q, f32x4_mul(m_bv, v)), f32x4_mul(m_bu, u)),
            zero,
            one,
        );
        let s0 = f32x4_sqrt(a0);
        let s1 = f32x4_sqrt(a1);
        let s2 = f32x4_sqrt(a2);
        let t0 = f32x4_sqrt(s0);
        let t1 = f32x4_sqrt(s1);
        let t2 = f32x4_sqrt(s2);
        let eval_ch = |a: v128, s: v128, t: v128| {
            let p01 = f32x4_add(c0, f32x4_mul(c1, t));
            let p23 = f32x4_add(c2, f32x4_mul(c3, t));
            let p45 = f32x4_add(c4, f32x4_mul(c5, t));
            let p03 = f32x4_add(p01, f32x4_mul(p23, s));
            let p46 = f32x4_add(p45, f32x4_mul(c6, s));
            let gamma = f32x4_add(p03, f32x4_mul(p46, a));
            sel_v128(f32x4_lt(a, toe), f32x4_mul(a, slope), gamma)
        };
        store4_rgb16_wasm128(
            token,
            eval_ch(a0, s0, t0),
            eval_ch(a1, s1, t1),
            eval_ch(a2, s2, t2),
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

#[cold]
#[inline(never)]
fn row_u8_scalar_cold(
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    row_u8_impl_scalar(ScalarToken, p0, p1, p2, inv, dst, width);
}

#[cold]
#[inline(never)]
fn row_u16_scalar_cold(
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    row_u16_impl_scalar(ScalarToken, p0, p1, p2, inv, dst, width);
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn row_u8(
    simd: bool,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    if !simd || crate::v1::force_scalar() {
        row_u8_scalar_cold(p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = Wasm128Token::summon() {
        row_u8_wasm128::<false>(t, p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        #[cfg(target_arch = "aarch64")]
        if let Some(t) = NeonToken::summon() {
            row_u8_neon_x16(t, p0, p1, p2, inv, dst, width);
            return;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let done = if !crate::v1::force_avx2()
            && let Some(t) = X64V4xToken::summon()
        {
            super::color_v4x::xyb_row(t, p0, p1, p2, inv, dst, width)
        } else {
            0
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let done = 0;
        if done < width {
            incant!(
                row_u8_impl(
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
        row_u8_wasm128::<true>(t, p0, p1, p2, inv, dst, width);
        return;
    }
    row_u8(simd, p0, p1, p2, inv, &mut dst[..width * 3], width);
    super::decode::expand_rgb8_to_rgba8_in_place(dst, width);
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn row_u16(
    simd: bool,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    dst: &mut [u8],
    width: usize,
) {
    if !simd || crate::v1::force_scalar() {
        row_u16_scalar_cold(p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = Wasm128Token::summon() {
        row_u16_wasm128(t, p0, p1, p2, inv, dst, width);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let done = if !crate::v1::force_avx2()
            && let Some(t) = X64V4xToken::summon()
        {
            super::color_v4x::xyb_row_u16(t, p0, p1, p2, inv, dst, width)
        } else {
            0
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let done = 0;
        if done < width {
            incant!(
                row_u16_impl(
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

// ============================================================================
// AVX-512 16-lane helpers called from color_v4x
// ============================================================================

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
#[inline(always)]
pub(super) fn codes16_u8_vec(
    token: X64V4xToken,
    planes: [core::arch::x86_64::__m512; 3],
    inv: [f32; 3],
) -> [core::arch::x86_64::__m512; 3] {
    use magetypes::simd::generic::f32x16;

    let splat = |a| f32x16::splat_t(token, a);
    let clamp = |v: f32x16<X64V4xToken>, lo, hi| v.clamp(lo, hi);
    let select = |m: f32x16<X64V4xToken>, linear, gamma| f32x16::blend(m, linear, gamma);
    let planes = planes.map(|v| f32x16::<X64V4xToken>::from_raw_t(token, v));
    power_u8_codes!(f32x16<X64V4xToken>, splat, clamp, select, planes, inv).map(|v| v.raw())
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_rows_u8_neon(
    token: NeonToken,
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
    let rb = width * 3;
    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..ps - xb];
        let p1 = &planes[(8 + y) * ps + xb..][..ps - xb];
        let p2 = &planes[(16 + y) * ps + xb..][..ps - xb];
        row_u8_neon_x16(token, p0, p1, p2, inv, &mut dst_row[x0 * 3..][..rb], width);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn block_rows_u8_v3(
    token: X64V3Token,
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
    let rb = width * 3;
    for (y, dst_row) in out[r0..r0 + rows].iter_mut().enumerate() {
        let p0 = &planes[y * ps + xb..][..ps - xb];
        let p1 = &planes[(8 + y) * ps + xb..][..ps - xb];
        let p2 = &planes[(16 + y) * ps + xb..][..ps - xb];
        row_u8_impl_v3(token, p0, p1, p2, inv, &mut dst_row[x0 * 3..][..rb], width);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
pub(super) fn codes16_u16(
    token: X64V4xToken,
    planes: [&[f32; 16]; 3],
    inv: [f32; 3],
) -> [core::arch::x86_64::__m512; 3] {
    use magetypes::simd::generic::f32x16;

    let splat = |a| f32x16::splat_t(token, a);
    let clamp = |v: f32x16<X64V4xToken>, lo, hi| v.clamp(lo, hi);
    let select = |m: f32x16<X64V4xToken>, linear, gamma| f32x16::blend(m, linear, gamma);
    let planes = planes.map(|p| f32x16::load_t(token, p));
    power_u16_codes!(f32x16<X64V4xToken>, splat, clamp, select, planes, inv).map(|v| v.raw())
}

#[magetypes(define(f32x8), v3, neon, scalar)]
#[allow(clippy::too_many_arguments)]
fn row_range_impl<const LINEAR: bool>(
    token: Token,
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
    let select = |m: f32x8, linear: f32x8, gamma: f32x8| f32x8::blend(m, linear, gamma);
    let zero = splat(0.0);
    let hi = ranges.map(splat);
    let factors = if LINEAR {
        hi
    } else {
        ranges.map(|r| splat(r / 65535.0))
    };
    let conv = |a: &[f32; 8], b: &[f32; 8], c: &[f32; 8]| -> [f32x8; 3] {
        let planes = [a, b, c].map(|p| f32x8::load_t(token, p));
        let raw = if LINEAR {
            xyb_linear_rgb!(f32x8, splat, clamp, planes, inv)
        } else {
            power_u16_codes!(f32x8, splat, clamp, select, planes, inv)
        };
        [
            clamp(raw[0] * factors[0], zero, hi[0]),
            clamp(raw[1] * factors[1], zero, hi[1]),
            clamp(raw[2] * factors[2], zero, hi[2]),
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
pub(super) fn row_range_srgb_power(
    simd: bool,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    ranges: [f32; 3],
    bps: usize,
    dst: &mut [u8],
    width: usize,
) {
    if !simd || crate::v1::force_scalar() {
        row_range_impl_scalar::<false>(ScalarToken, p0, p1, p2, inv, ranges, bps, dst, width);
        return;
    }
    incant!(
        row_range_impl::<false>(p0, p1, p2, inv, ranges, bps, dst, width),
        [v3, neon, scalar]
    );
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn row_range_linear(
    simd: bool,
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    inv: [f32; 3],
    ranges: [f32; 3],
    bps: usize,
    dst: &mut [u8],
    width: usize,
) {
    if !simd || crate::v1::force_scalar() {
        row_range_impl_scalar::<true>(ScalarToken, p0, p1, p2, inv, ranges, bps, dst, width);
        return;
    }
    incant!(
        row_range_impl::<true>(p0, p1, p2, inv, ranges, bps, dst, width),
        [v3, neon, scalar]
    );
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;

    fn eval_scalar_u8(a: f32) -> u8 {
        let a = a.clamp(0.0, 1.0);
        let y = if a < TOE {
            a * SLOPE_U8
        } else {
            let s = libm::sqrtf(a);
            let t = libm::sqrtf(s);
            let p01 = D4_U8[0] + D4_U8[1] * t;
            let p23 = D4_U8[2] + D4_U8[3] * t;
            (p01 + p23 * s) + D4_U8[4] * a
        };
        rne_pos(y.clamp(0.0, 255.0)).min(255.0) as u8
    }

    fn eval_scalar_u16(a: f32) -> u16 {
        let a = a.clamp(0.0, 1.0);
        let y = if a < TOE {
            a * SLOPE_U16
        } else {
            let s = libm::sqrtf(a);
            let t = libm::sqrtf(s);
            let p01 = D6_U16[0] + D6_U16[1] * t;
            let p23 = D6_U16[2] + D6_U16[3] * t;
            let p45 = D6_U16[4] + D6_U16[5] * t;
            (p01 + p23 * s) + (p45 + D6_U16[6] * s) * a
        };
        rne_pos(y.clamp(0.0, 65535.0)).min(65535.0) as u16
    }

    #[test]
    fn u8_d4_constant_bits_and_256_srgb8_exact_roundtrip() {
        assert_eq!(D4_U8[0].to_bits(), 0xc183_d01d);
        for k in 0u16..=255 {
            let s = f64::from(k) / 255.0;
            let lin = if s <= 0.04045 {
                s / 12.92
            } else {
                libm::pow((s + 0.055) / 1.055, 2.4)
            };
            assert_eq!(eval_scalar_u8(lin as f32), k as u8, "sRGB8 code {k}");
        }
    }

    #[test]
    fn u16_d6_65536_srgb16_exact_roundtrip() {
        for k in 0u32..=65535 {
            let s = f64::from(k) / 65535.0;
            let lin = if s <= 0.04045 {
                s / 12.92
            } else {
                libm::pow((s + 0.055) / 1.055, 2.4)
            };
            assert_eq!(eval_scalar_u16(lin as f32), k as u16, "sRGB16 code {k}");
        }
    }

    #[test]
    fn simd_matches_scalar_across_widths_and_adversarial_inputs() {
        let specials: [f32; 16] = [
            0.0,
            -0.0,
            -1e-30,
            1e-30,
            -0.25,
            -65.0,
            65.0,
            0.003_130_8,
            f32::from_bits(TOE.to_bits() - 1),
            f32::from_bits(TOE.to_bits() + 1),
            0.5,
            0.826_820_8,
            1.0,
            1.5,
            -1e10,
            1e10,
        ];
        for width in [1usize, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131] {
            let cap = width.div_ceil(32) * 32;
            let mut p0 = vec![0.0f32; cap];
            let mut p1 = vec![0.0f32; cap];
            let mut p2 = vec![0.0f32; cap];
            for i in 0..cap {
                if i < specials.len() {
                    p0[i] = specials[i];
                    p1[i] = specials[(i * 3 + 1) % specials.len()] * 0.02;
                    p2[i] = specials[(i * 7 + 5) % specials.len()] * 0.05;
                } else {
                    let f = i as f32;
                    p0[i] = ((i * 73) % 1009) as f32 / 1008.0 * 1.2 - 0.1;
                    p1[i] = ((i * 197) % 503) as f32 / 502.0 * 0.14 - 0.07;
                    p2[i] = ((i * 313) % 701) as f32 / 700.0 * 0.8 - 0.4 + (f * 1e-6);
                }
            }
            for inv in [[1.0, 1.0, 1.0], [1.0 / 128.0, 1.0 / 512.0, 1.0 / 64.0]] {
                let mut u8_simd = vec![0xa5u8; width * 3 + 7];
                let mut u8_scalar = vec![0xa5u8; width * 3 + 7];
                row_u8(true, &p0, &p1, &p2, inv, &mut u8_simd, width);
                row_u8(false, &p0, &p1, &p2, inv, &mut u8_scalar, width);
                assert_eq!(u8_simd, u8_scalar, "U8 mismatch width={width} inv={inv:?}");

                let mut u16_simd = vec![0x5au8; width * 6 + 7];
                let mut u16_scalar = vec![0x5au8; width * 6 + 7];
                row_u16(true, &p0, &p1, &p2, inv, &mut u16_simd, width);
                row_u16(false, &p0, &p1, &p2, inv, &mut u16_scalar, width);
                assert_eq!(
                    u16_simd, u16_scalar,
                    "U16 mismatch width={width} inv={inv:?}"
                );
            }
        }
    }

    #[test]
    fn srgb_power_accepts_any_primaries_with_srgb_transfer() {
        for cp in [1u8, 2, 9, 12] {
            let mut info = ImageInfo::new(16, 16, crate::Channels::Rgb, SampleType::U8);
            info.cicp = crate::Cicp {
                color_primaries: cp,
                transfer_characteristics: 13,
                matrix_coefficients: 0,
                full_range: true,
            };
            assert!(supports(&info, LossyColor::Xyb), "U8 cp={cp}");
            info.sample = SampleType::U16;
            assert!(supports(&info, LossyColor::Xyb), "U16 cp={cp}");
        }
        // Limited range or non-RGB matrix must still be rejected.
        let mut lim = ImageInfo::new(16, 16, crate::Channels::Rgb, SampleType::U8);
        lim.cicp = crate::Cicp {
            color_primaries: 1,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: false,
        };
        assert!(!supports(&lim, LossyColor::Xyb));
    }
}

#[cfg(test)]
mod decode_conformance_tests {
    use super::*;
    use alloc::vec;

    /// Pins the independent normative integer boundary for custom-precision
    /// `SrgbPower` (12-bit max 4095, inv = 1/[300, 2400, 300]), plus
    /// forced-tier (scalar / AVX2 / AVX-512 / NEON / wasm128) parity across
    /// half ties, signed zero, subnormals, and large finite excursions.
    #[test]
    fn custom_precision_12bit_boundary_vectors_and_forced_tiers() {
        let inv = [1.0f32 / 300.0, 1.0f32 / 2400.0, 1.0f32 / 300.0];
        let ranges = [4095.0f32, 4095.0, 4095.0];

        // SrgbPower pre-rounded factor (max / 65535): (41.714f32, 0, 0) -> R = 654 (NOT 653).
        let d6 = srgb_power_d6_px(inv, [41.714f32, 0.0, 0.0]);
        let sp_r = rne_pos(d6[0] * (4095.0f32 / 65535.0)).min(4095.0) as u16;
        assert_eq!(
            sp_r, 654,
            "SrgbPower 12-bit pre-rounded factor boundary R must be 654"
        );

        let mut p0 = vec![0.0f32; 32];
        let mut p1 = vec![0.0f32; 32];
        let mut p2 = vec![0.0f32; 32];
        p0[0] = 41.714f32;
        p1[0] = 0.0;
        p2[0] = 0.0;
        let mut sp_sc = vec![0x5au8; 32 * 6];
        let mut sp_sm = vec![0x5au8; 32 * 6];
        row_range_srgb_power(false, &p0, &p1, &p2, inv, ranges, 2, &mut sp_sc, 1);
        row_range_srgb_power(true, &p0, &p1, &p2, inv, ranges, 2, &mut sp_sm, 1);
        assert_eq!(&sp_sc[..6], &sp_sm[..6]);
        assert_eq!(u16::from_ne_bytes([sp_sm[0], sp_sm[1]]), 654);

        // Forced ISA tier parity on adversarial finite inputs across U8 RGB, U8 RGBA, U16.
        let specials: [f32; 16] = [
            0.0,
            -0.0,
            -1e-40,
            1e-40,
            -0.5,
            0.5,
            1.5,
            127.5,
            f32::from_bits(TOE.to_bits() - 1),
            f32::from_bits(TOE.to_bits() + 1),
            41.714,
            60.0,
            254.5,
            1e6,
            -1e6,
            1e10,
        ];
        for width in [1usize, 3, 4, 7, 8, 15, 16, 17, 32, 33] {
            let cap = width.div_ceil(32) * 32;
            let mut a = vec![0.0f32; cap];
            let mut b = vec![0.0f32; cap];
            let mut c = vec![0.0f32; cap];
            for i in 0..width {
                a[i] = specials[i % specials.len()];
                b[i] = specials[(i * 3 + 1) % specials.len()] * 0.1;
                c[i] = specials[(i * 7 + 5) % specials.len()] * 0.25;
            }
            let mut u8_sp_sc = vec![0xa5u8; width * 3 + 7];
            let mut rgba_sp_sc = vec![0x5au8; width * 4 + 7];
            row_u8(false, &a, &b, &c, inv, &mut u8_sp_sc, width);
            row_rgba8(false, &a, &b, &c, inv, &mut rgba_sp_sc, width);

            let mut u8_sp_sm = vec![0xa5u8; width * 3 + 7];
            let mut rgba_sp_sm = vec![0x5au8; width * 4 + 7];
            row_u8(true, &a, &b, &c, inv, &mut u8_sp_sm, width);
            row_rgba8(true, &a, &b, &c, inv, &mut rgba_sp_sm, width);

            assert_eq!(u8_sp_sm, u8_sp_sc, "SrgbPower RGB8 width={width}");
            assert_eq!(rgba_sp_sm, rgba_sp_sc, "SrgbPower RGBA8 width={width}");
            for i in 0..width {
                assert_eq!(rgba_sp_sm[i * 4 + 3], 255);
                assert_eq!(&rgba_sp_sm[i * 4..i * 4 + 3], &u8_sp_sm[i * 3..i * 3 + 3]);
            }

            #[cfg(target_arch = "x86_64")]
            if let Some(t) = archmage::X64V3Token::summon() {
                let mut v3_sp = vec![0xa5u8; width * 3 + 7];
                row_u8_impl_v3(t, &a, &b, &c, inv, &mut v3_sp, width);
                assert_eq!(v3_sp, u8_sp_sc, "SrgbPower U8 forced v3 width={width}");
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            if let Some(t) = archmage::X64V4xToken::summon()
                && width >= 32
            {
                let mut v4_sp = vec![0xa5u8; width * 3 + 7];
                let d1 = super::super::color_v4x::xyb_row(t, &a, &b, &c, inv, &mut v4_sp, width);
                assert_eq!(d1, (width / 32) * 32);
                assert_eq!(&v4_sp[..d1 * 3], &u8_sp_sc[..d1 * 3]);
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if let Some(t) = archmage::Wasm128Token::summon() {
                let mut w_sp = vec![0xa5u8; width * 3 + 7];
                let mut w_sp_a = vec![0x5au8; width * 4 + 7];
                row_u8_wasm128::<false>(t, &a, &b, &c, inv, &mut w_sp, width);
                row_u8_wasm128::<true>(t, &a, &b, &c, inv, &mut w_sp_a, width);
                assert_eq!(w_sp, u8_sp_sc, "SrgbPower U8 wasm128 width={width}");
                assert_eq!(w_sp_a, rgba_sp_sc, "SrgbPower RGBA8 wasm128 width={width}");
            }
        }
    }
}
