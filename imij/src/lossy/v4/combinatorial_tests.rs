//! Combinatorial integration tests for the 2-space lossy color architecture:
//! - `LossyColor::{Xyb, QYbr}` (`coding_byte` 1 and 2)
//! - Unconditional table-free `SrgbPower` inverse for sRGB XYB and CICP transfer
//!   tables for HDR/custom transfers
//! - Orthogonal dimensions: U8 / U16 / custom significant bits / U32,
//!   CICP primaries & transfers & `ParametricCicp`, channels (RGB/RGBA/Gray/GrayAlpha),
//!   whole-image vs bounded streaming parity, region & threaded decode parity,
//!   cross-SIMD tier bit-exact parity, and strict wire/config rejection tests.

use super::super::*;
use super::*;
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::v4::TileLimits;

fn tile_limits() -> TileLimits {
    TileLimits {
        max_object_bytes: 8 << 20,
        max_tile_bytes: 64 << 20,
    }
}
use crate::{
    Channels, Cicp, CustomPrimaries, ImageInfo, ImageRef, ImiEncoderConfig, Metadata,
    ParametricCicp, SampleType,
};
use alloc::vec;
use alloc::vec::Vec;

fn pattern_u8(w: usize, h: usize, nch: usize, max: [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; w * h * nch];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * nch;
            let r = ((x * 7 + y * 3) % (max[0] as usize + 1)) as u8;
            let g = ((x * 5 + y * 11 + 17) % (max[1] as usize + 1)) as u8;
            let b = ((x * 13 + y * 2 + 29) % (max[2] as usize + 1)) as u8;
            let a = if (x + y) % 7 == 0 { max[3] / 2 } else { max[3] };
            let vals = [r, g, b, a];
            out[p..p + nch].copy_from_slice(&vals[..nch]);
        }
    }
    out
}

fn pattern_u16(w: usize, h: usize, nch: usize, max: [u16; 4]) -> Vec<u8> {
    let mut out = vec![0u8; w * h * nch * 2];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * nch * 2;
            let r = (((x * 919 + y * 571) % (max[0] as usize + 1)) as u16).min(max[0]);
            let g = (((x * 431 + y * 1129 + 137) % (max[1] as usize + 1)) as u16).min(max[1]);
            let b = (((x * 1601 + y * 277 + 503) % (max[2] as usize + 1)) as u16).min(max[2]);
            let a = if (x + y) % 5 == 0 { max[3] / 2 } else { max[3] };
            let vals = [r, g, b, a];
            for c in 0..nch {
                out[p + c * 2..p + c * 2 + 2].copy_from_slice(&vals[c].to_ne_bytes());
            }
        }
    }
    out
}

#[cfg(feature = "extended")]
fn pattern_u32(w: usize, h: usize, nch: usize, max: [u32; 4]) -> Vec<u8> {
    let mut out = vec![0u8; w * h * nch * 4];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * nch * 4;
            let vals = [
                (((x * 257 + y * 131) & 0xff) as u64 * u64::from(max[0]) / 255) as u32,
                (((x * 193 + y * 317 + 19) & 0xff) as u64 * u64::from(max[1]) / 255) as u32,
                (((x * 419 + y * 73 + 61) & 0xff) as u64 * u64::from(max[2]) / 255) as u32,
                max[3],
            ];
            for c in 0..nch {
                out[p + c * 4..p + c * 4 + 4].copy_from_slice(&vals[c].to_ne_bytes());
            }
        }
    }
    out
}

/// Multi-route entry-point parity under runtime dispatch (`v1::decode`,
/// `LossyFile::decode_into`, `RegionReader`). Explicit per-ISA kernel forcing
/// (scalar, AVX2, AVX-512, NEON, wasm128) is tested directly in `qybr::tests`
/// and `xyb_power::tests`.
fn decode_tier_parity(encoded: &[u8]) -> (ImageInfo, Vec<u8>) {
    let (info, simd) = crate::v1::decode(encoded).unwrap();
    // Verify V4 LossyFile decode agrees bit-identically with v1::decode.
    let session = DecodeSession::new(DecodePolicy::default());
    let opened = LossyFile::open(encoded, tile_limits(), &session).unwrap();
    let mut out = vec![0u8; info.checked_buffer_len().unwrap()];
    opened.decode_into(&mut out, info.row_bytes()).unwrap();
    assert_eq!(simd, out, "v1::decode vs LossyFile::decode_into mismatch");
    // Also verify RegionReader full-image decode matches whole decode bit-for-bit.
    let mut region_out = vec![0u8; info.checked_buffer_len().unwrap()];
    let mut rr =
        crate::region::RegionReader::open(crate::planes::SliceReader::new(encoded)).unwrap();
    rr.decode_region(
        crate::planes::Rect::new(0, 0, info.width, info.height),
        &mut region_out,
        info.row_bytes(),
    )
    .unwrap();
    assert_eq!(simd, region_out, "v1::decode vs RegionReader mismatch");
    (info, simd)
}

#[test]
fn qybr_combinatorial_cicp_channels_and_bit_depths() {
    let (w, h) = (37, 29);
    let meta = Metadata::default();
    let p3 = Cicp {
        color_primaries: 12,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };
    let bt2020_sdr = Cicp {
        color_primaries: 9,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };
    let lin709 = Cicp {
        color_primaries: 1,
        transfer_characteristics: 8,
        matrix_coefficients: 0,
        full_range: true,
    };

    // 1. All CICP presets + ParametricCicp on U8 RGB.
    let cicp_cases: &[(&str, Cicp, Option<ParametricCicp>, QYbrParams)] = &[
        ("srgb", Cicp::SRGB, None, QYbrParams::SRGB),
        ("p3", p3, None, QYbrParams::DISPLAY_P3),
        ("bt2020", bt2020_sdr, None, QYbrParams::BT2020),
        ("hlg", Cicp::BT2100_HLG, None, QYbrParams::BT2100_HLG),
        ("pq", Cicp::BT2100_PQ, None, QYbrParams::BT2100_PQ),
        ("linear", lin709, None, QYbrParams::LINEAR_BT709),
        ("unspec", Cicp::UNSPECIFIED, None, QYbrParams::SRGB),
        (
            "adobe_param",
            Cicp::UNSPECIFIED,
            Some(ParametricCicp::from_custom_primaries(
                CustomPrimaries::ADOBE_RGB,
            )),
            QYbrParams::from_cicp(
                Cicp::UNSPECIFIED,
                Some(&ParametricCicp::from_custom_primaries(
                    CustomPrimaries::ADOBE_RGB,
                )),
            ),
        ),
    ];

    let src8 = pattern_u8(w, h, 3, [255; 4]);
    for &(label, cicp, param, expected_qybr) in cicp_cases {
        let mut info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        info.cicp = cicp;
        if let Some(p) = param {
            info = info.with_parametric_cicp(p);
        }
        for entropy in [LossyEntropy::RunLevel, LossyEntropy::SplitHuf] {
            let cfg = ImiEncoderConfig::lossy(88.0).tune_lossy(|t| {
                t.set_color(LossyColor::QYbr);
                t.set_entropy(entropy);
            });
            let encoded = cfg
                .encode_samples_raw(ImageRef::packed(&src8, &info), &meta)
                .unwrap_or_else(|e| panic!("QYbr {label} {entropy:?} encode failed: {e:?}"));
            let session = DecodeSession::new(DecodePolicy::default());
            let file = LossyFile::open(&encoded, tile_limits(), &session).unwrap();
            assert_eq!(file.inspection_setup().color, LossyColor::QYbr);
            assert_eq!(file.inspection_setup().parameters.qybr, expected_qybr);
            assert!(file.inspection_setup().parameters.xfer16.is_none());
            let (dec_info, dec) = decode_tier_parity(&encoded);
            assert_eq!(dec_info.cicp(), cicp);
            assert_eq!(dec.len(), src8.len());
            let mae: f64 = src8
                .iter()
                .zip(dec.iter())
                .map(|(&a, &b)| a.abs_diff(b) as f64)
                .sum::<f64>()
                / src8.len() as f64;
            assert!(
                mae < 10.0,
                "QYbr {label} {entropy:?} sawtooth q88 MAE too high: {mae:.2}"
            );
        }
        // High-quality check (q104): proves exact algebraic forward/inverse match end-to-end.
        let cfg_hi = ImiEncoderConfig::lossy(104.0).tune_lossy(|t| t.set_color(LossyColor::QYbr));
        let enc_hi = cfg_hi
            .encode_samples_raw(ImageRef::packed(&src8, &info), &meta)
            .unwrap();
        let (_, dec_hi) = decode_tier_parity(&enc_hi);
        let mae_hi: f64 = src8
            .iter()
            .zip(dec_hi.iter())
            .map(|(&a, &b)| a.abs_diff(b) as f64)
            .sum::<f64>()
            / src8.len() as f64;
        assert!(
            mae_hi < 0.5,
            "QYbr {label} q104 end-to-end MAE too high: {mae_hi:.3}"
        );
    }

    // 2. All channel layouts (RGB, RGBA, Gray, GrayAlpha) + effort 9.0 (trellis + DC RDO).
    for channels in [
        Channels::Rgb,
        Channels::Rgba,
        Channels::Gray,
        Channels::GrayAlpha,
    ] {
        let info = ImageInfo::new(w as u32, h as u32, channels, SampleType::U8);
        let src = pattern_u8(w, h, channels.count(), [255; 4]);
        let cfg = ImiEncoderConfig::lossy(85.0)
            .with_effort(9.0)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr));
        let encoded = cfg
            .encode_samples_raw(ImageRef::packed(&src, &info), &meta)
            .unwrap();
        let (_, dec) = decode_tier_parity(&encoded);
        assert_eq!(dec.len(), src.len());
    }

    // 3. U16 full-precision across sRGB, PQ, HLG, Linear, Unspecified.
    let src16 = pattern_u16(w, h, 3, [65535; 4]);
    for cicp in [
        Cicp::SRGB,
        Cicp::BT2100_PQ,
        Cicp::BT2100_HLG,
        lin709,
        Cicp::UNSPECIFIED,
    ] {
        let mut info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16);
        info.cicp = cicp;
        let cfg = ImiEncoderConfig::lossy(90.0).tune_lossy(|t| t.set_color(LossyColor::QYbr));
        let encoded = cfg
            .encode_samples_raw(ImageRef::packed(&src16, &info), &meta)
            .unwrap();
        let (_, dec) = decode_tier_parity(&encoded);
        let mae: f64 = src16
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dec.as_chunks::<2>().0)
            .map(|(a, b)| u16::from_ne_bytes(*a).abs_diff(u16::from_ne_bytes(*b)) as f64)
            .sum::<f64>()
            / (w * h * 3) as f64;
        assert!(
            mae < 3000.0,
            "QYbr U16 {cicp:?} sawtooth q90 MAE too high: {mae:.1}"
        );
        // High-quality check (q108): verifies full 16-bit precision roundtrip end-to-end.
        let enc16_hi = ImiEncoderConfig::lossy(108.0)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr))
            .encode_samples_raw(ImageRef::packed(&src16, &info), &meta)
            .unwrap();
        let (_, dec16_hi) = decode_tier_parity(&enc16_hi);
        let mae16_hi: f64 = src16
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dec16_hi.as_chunks::<2>().0)
            .map(|(a, b)| u16::from_ne_bytes(*a).abs_diff(u16::from_ne_bytes(*b)) as f64)
            .sum::<f64>()
            / (w * h * 3) as f64;
        assert!(
            mae16_hi < 80.0,
            "QYbr U16 {cicp:?} q108 end-to-end MAE too high: {mae16_hi:.1}"
        );
    }

    // 4. Custom significant bits: U8 [5, 6, 5] and U16 [10, 10, 10] & [12, 12, 12].
    let info565 = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8)
        .with_significant_bits(&[5, 6, 5])
        .unwrap();
    let src565 = pattern_u8(w, h, 3, [31, 63, 31, 255]);
    let cfg = ImiEncoderConfig::lossy(92.0).tune_lossy(|t| t.set_color(LossyColor::QYbr));
    let enc565 = cfg
        .encode_samples_raw(ImageRef::packed(&src565, &info565), &meta)
        .unwrap();
    let (_, dec565) = decode_tier_parity(&enc565);
    for px in dec565.as_chunks::<3>().0 {
        assert!(px[0] <= 31 && px[1] <= 63 && px[2] <= 31);
    }

    for bits in [10u8, 12u8] {
        let max = ((1u32 << bits) - 1) as u16;
        let mut info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
            .with_significant_bits(&[bits, bits, bits])
            .unwrap();
        info.cicp = Cicp::BT2100_PQ;
        let src = pattern_u16(w, h, 3, [max; 4]);
        let enc = cfg
            .encode_samples_raw(ImageRef::packed(&src, &info), &meta)
            .unwrap();
        let (_, dec) = decode_tier_parity(&enc);
        for s in dec.as_chunks::<2>().0 {
            assert!(u16::from_ne_bytes(*s) <= max);
        }
    }

    // 5. Explicit QYbrParams override roundtrips bit-exact.
    let custom = QYbrParams::new(0.3, 0.1, 0.8, 0.4, 0.5).unwrap();
    let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
    let cfg = LossyConfig::new(88.0)
        .with_color(LossyColor::QYbr)
        .with_qybr_params(Some(custom));
    let enc = encode_lossy(&src8, info.row_bytes(), &info, &meta, &cfg).unwrap();
    let session = DecodeSession::new(DecodePolicy::default());
    let file = LossyFile::open(&enc, tile_limits(), &session).unwrap();
    assert_eq!(file.inspection_setup().parameters.qybr, custom);
    decode_tier_parity(&enc);

    // 6. U32 QYbr (extended feature).
    #[cfg(feature = "extended")]
    {
        let mut info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U32)
            .with_significant_bits(&[20, 20, 20])
            .unwrap();
        info.cicp = Cicp::UNSPECIFIED;
        let src32 = pattern_u32(w, h, 3, [(1 << 20) - 1; 4]);
        let enc32 = ImiEncoderConfig::lossy(90.0)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr))
            .encode_samples_raw(ImageRef::packed(&src32, &info), &meta)
            .unwrap();
        let (_, dec32) = decode_tier_parity(&enc32);
        for s in dec32.as_chunks::<4>().0 {
            assert!(u32::from_ne_bytes(*s) < (1 << 20));
        }
    }
}

#[test]
fn generalized_srgb_power_supports_wide_gamut_srgb_transfer() {
    let (w, h) = (33, 27);
    let meta = Metadata::default();
    let src8 = pattern_u8(w, h, 3, [255; 4]);
    let src16 = pattern_u16(w, h, 3, [65535; 4]);
    for cp in [1u8, 2, 9, 12] {
        let cicp = Cicp {
            color_primaries: cp,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        };
        for (sample, src) in [(SampleType::U8, &src8), (SampleType::U16, &src16)] {
            let mut info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, sample);
            info.cicp = cicp;
            // sRGB transfer unconditionally uses table-free SrgbPower (0 B LUT) across all primaries.
            let enc = ImiEncoderConfig::lossy(90.0)
                .tune_lossy(|t| t.set_color(LossyColor::Xyb))
                .encode_samples_raw(ImageRef::packed(src, &info), &meta)
                .unwrap();
            let session = DecodeSession::new(DecodePolicy::default());
            let file = LossyFile::open(&enc, tile_limits(), &session).unwrap();
            assert_eq!(file.inspection_setup().color, LossyColor::Xyb);
            assert!(xyb_power::supports(&info, LossyColor::Xyb));
            assert!(file.inspection_setup().parameters.xfer16.is_none());
            decode_tier_parity(&enc);
        }
    }
    // Custom primaries-only ParametricCicp with tc=13 also uses unconditional SrgbPower.
    let mut param_info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
        .with_cicp(Cicp {
            color_primaries: 2,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        })
        .with_parametric_cicp(ParametricCicp::from_custom_primaries(
            CustomPrimaries::ADOBE_RGB,
        ));
    let enc_param = ImiEncoderConfig::lossy(90.0)
        .encode_samples_raw(ImageRef::packed(&src16, &param_info), &meta)
        .unwrap();
    let session = DecodeSession::new(DecodePolicy::default());
    let file_param = LossyFile::open(&enc_param, tile_limits(), &session).unwrap();
    assert!(xyb_power::supports(&param_info, LossyColor::Xyb));
    assert!(file_param.inspection_setup().parameters.xfer16.is_none());
    decode_tier_parity(&enc_param);
    // Limited-range tc=13 is rejected by SrgbPower (integer XYB requires full-range RGB).
    param_info.cicp.full_range = false;
    assert!(!xyb_power::supports(&param_info, LossyColor::Xyb));
}

#[cfg(feature = "std")]
#[test]
fn whole_image_and_bounded_streaming_match_bit_identically_for_qybr_and_xyb() {
    let (w, h) = (41, 33);
    let meta = Metadata::default();
    let p3 = Cicp {
        color_primaries: 12,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };

    let cases: Vec<(&str, ImageInfo, Vec<u8>, LossyColor)> = vec![
        (
            "qybr_u8_srgb",
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8),
            pattern_u8(w, h, 3, [255; 4]),
            LossyColor::QYbr,
        ),
        (
            "qybr_u8_p3",
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8).with_cicp(p3),
            pattern_u8(w, h, 3, [255; 4]),
            LossyColor::QYbr,
        ),
        (
            "qybr_u16_pq",
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
                .with_cicp(Cicp::BT2100_PQ),
            pattern_u16(w, h, 3, [65535; 4]),
            LossyColor::QYbr,
        ),
        (
            "qybr_u16_12bit",
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
                .with_significant_bits(&[12, 12, 12])
                .unwrap(),
            pattern_u16(w, h, 3, [4095; 4]),
            LossyColor::QYbr,
        ),
        (
            "srgb_power_u8_srgb",
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8),
            pattern_u8(w, h, 3, [255; 4]),
            LossyColor::Xyb,
        ),
        (
            "srgb_power_u16_p3",
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16).with_cicp(p3),
            pattern_u16(w, h, 3, [65535; 4]),
            LossyColor::Xyb,
        ),
        (
            "pq_u16_xyb",
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
                .with_cicp(Cicp::BT2100_PQ),
            pattern_u16(w, h, 3, [65535; 4]),
            LossyColor::Xyb,
        ),
    ];

    for (label, info, src, color) in cases {
        let cfg = ImiEncoderConfig::lossy(86.0)
            .with_effort(7.5)
            .tune_lossy(|t| {
                t.set_color(color);
                t.set_stripe_block_rows(2);
            });
        let whole = cfg
            .encode_samples_raw(ImageRef::packed(&src, &info), &meta)
            .unwrap_or_else(|e| panic!("whole {label}: {e:?}"));
        let rb = info.row_bytes();
        let mut source = std::io::Cursor::new(&src);
        let (bounded, _, _) = crate::v4::encode_lossy_bounded(
            &mut source,
            Vec::new(),
            std::io::Cursor::new(Vec::new()),
            None,
            info.clone(),
            &meta,
            &cfg,
            crate::v4::BoundedLossyConfig::new(rb as u64, 1 << 20),
            &how_far::NoPulse,
        )
        .unwrap_or_else(|e| panic!("bounded {label}: {e:?}"));

        let (_, dec_whole) = decode_tier_parity(&whole);
        let (_, dec_bounded) = decode_tier_parity(&bounded);
        assert_eq!(
            dec_whole, dec_bounded,
            "whole vs bounded pixel mismatch for {label}"
        );

        // Also check region decode & multi-threaded decode parity on whole.
        let mut threaded = vec![0u8; dec_whole.len()];
        crate::v1::decode_into_threads(&whole, &mut threaded, rb, 4).unwrap();
        assert_eq!(threaded, dec_whole, "threaded decode mismatch for {label}");

        let rect = crate::planes::Rect::new(5, 3, 21, 17);
        let bpp = info.bytes_per_pixel();
        let rstride = rect.width() as usize * bpp + 7;
        let mut region = vec![0x55u8; rstride * rect.height() as usize];
        crate::region::decode_region(&whole, rect, &mut region, rstride).unwrap();
        for (ry, row) in region.chunks_exact(rstride).enumerate() {
            let off = (rect.y() as usize + ry) * rb + rect.x() as usize * bpp;
            assert_eq!(
                &row[..rect.width() as usize * bpp],
                &dec_whole[off..off + rect.width() as usize * bpp],
                "region decode mismatch for {label} row {ry}"
            );
        }
    }
}

#[test]
fn explicit_invalid_config_and_malformed_wire_bits_are_rejected() {
    let meta = Metadata::default();
    let f32_info = ImageInfo::new(8, 8, Channels::Rgb, SampleType::F32);
    let f32_src = vec![0u8; 8 * 8 * 12];
    // QYbr on F32 must fail loudly (never silently downgrade).
    assert!(matches!(
        ImiEncoderConfig::lossy(90.0)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr))
            .encode_samples_raw(ImageRef::packed(&f32_src, &f32_info), &meta),
        Err(Error::Unsupported(_))
    ));

    let u8_info = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
    let u8_src = vec![0u8; 8 * 8 * 3];
    // qybr_params on Xyb must fail loudly.
    assert!(matches!(
        ImiEncoderConfig::lossy(90.0)
            .tune_lossy(|t| {
                t.set_color(LossyColor::Xyb);
                t.set_qybr_params(Some(QYbrParams::DISPLAY_P3));
            })
            .encode_samples_raw(ImageRef::packed(&u8_src, &u8_info), &meta),
        Err(Error::InvalidInput(_))
    ));
    // Explicit XYB on unknown-transfer U8/U16 must fail loudly.
    let u8_unk = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8).with_cicp(Cicp::UNSPECIFIED);
    assert!(matches!(
        ImiEncoderConfig::lossy(90.0)
            .tune_lossy(|t| t.set_color(LossyColor::Xyb))
            .encode_samples_raw(ImageRef::packed(&u8_src, &u8_unk), &meta),
        Err(Error::Unsupported(_))
    ));

    // Malformed V4 quantizer blobs.
    let session = DecodeSession::new(DecodePolicy::default());
    let declared = crate::Features::EMPTY;

    // 1. Unknown/reserved quantizer bit 5+ must be rejected as Unsupported on both Xyb and QYbr.
    for bit in [1u64 << 5, 1 << 6] {
        let mut bad_bit = Vec::new();
        crate::put_varint(&mut bad_bit, bit);
        bad_bit.extend_from_slice(&1.0f32.to_le_bytes());
        assert!(matches!(
            setup::parameters(&u8_info, LossyColor::Xyb, &bad_bit, declared, &session),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            setup::parameters(&u8_info, LossyColor::QYbr, &bad_bit, declared, &session),
            Err(Error::Unsupported(_))
        ));
    }

    // 2. Unknown-transfer integer XYB must be rejected on decode.
    let mut plain_q = Vec::new();
    crate::put_varint(&mut plain_q, 0);
    plain_q.extend_from_slice(&1.0f32.to_le_bytes());
    assert!(matches!(
        setup::parameters(&u8_unk, LossyColor::Xyb, &plain_q, declared, &session),
        Err(Error::Corrupt(_))
    ));

    // 3. Bit 4 (QYbrParams) on Xyb must fail.
    let mut qbit = Vec::new();
    crate::put_varint(&mut qbit, qybr::QUANTIZER_BIT);
    qbit.extend_from_slice(&1.0f32.to_le_bytes());
    for v in QYbrParams::DISPLAY_P3.to_array() {
        qbit.extend_from_slice(&v.to_le_bytes());
    }
    assert!(matches!(
        setup::parameters(&u8_info, LossyColor::Xyb, &qbit, declared, &session),
        Err(Error::Corrupt(_))
    ));
    // Valid on QYbr without extra feature bits.
    let parsed = setup::parameters(&u8_info, LossyColor::QYbr, &qbit, declared, &session).unwrap();
    assert_eq!(parsed.qybr, QYbrParams::DISPLAY_P3);

    // 4. Bit 4 with NaN / out-of-range QYbrParams must fail.
    for bad in [
        [f32::NAN, 0.1, 0.4, 0.2, 0.9],
        [0.2, f32::INFINITY, 0.4, 0.2, 0.9],
        [-0.1, 0.1, 0.4, 0.2, 0.9],
        [0.2, 0.1, 5.0, 0.2, 0.9],
        [0.2, 0.1, 0.4, 0.2, 3.0],
    ] {
        let mut blob = Vec::new();
        crate::put_varint(&mut blob, qybr::QUANTIZER_BIT);
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        for v in bad {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        assert!(matches!(
            setup::parameters(&u8_info, LossyColor::QYbr, &blob, declared, &session),
            Err(Error::Corrupt(_))
        ));
    }
}

#[test]
fn decode_speed_does_not_clobber_explicit_color() {
    let (w, h) = (32, 32);
    let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
    let src = pattern_u8(w, h, 3, [255; 4]);
    let meta = Metadata::default();
    let session = DecodeSession::new(DecodePolicy::default());

    for speed in [
        crate::DecodeSpeed::Compact,
        crate::DecodeSpeed::Balanced,
        crate::DecodeSpeed::Fast,
        crate::DecodeSpeed::Fastest,
    ] {
        for color in [LossyColor::Xyb, LossyColor::QYbr] {
            let cfg = ImiEncoderConfig::lossy(85.0)
                .with_decode_speed(speed)
                .tune_lossy(|t| t.set_color(color));
            let enc = cfg
                .encode_samples_raw(ImageRef::packed(&src, &info), &meta)
                .unwrap();
            let file = LossyFile::open(&enc, tile_limits(), &session).unwrap();
            assert_eq!(
                file.inspection_setup().color,
                color,
                "speed={speed:?} clobbered explicit color={color:?}"
            );
        }
    }
    // Without explicit set_color, DecodeSpeed::Fastest selects QYbr by default
    // on unsigned integer samples and falls back to Xyb on float samples.
    let fastest_default = ImiEncoderConfig::lossy(85.0)
        .with_decode_speed(crate::DecodeSpeed::Fastest)
        .encode_samples_raw(ImageRef::packed(&src, &info), &meta)
        .unwrap();
    let file = LossyFile::open(&fastest_default, tile_limits(), &session).unwrap();
    assert_eq!(file.inspection_setup().color, LossyColor::QYbr);

    let f16_info = ImageInfo::new(16, 16, Channels::Rgb, SampleType::F16);
    let f16_src = vec![0u8; 16 * 16 * 6];
    let fastest_f16 = ImiEncoderConfig::lossy(85.0)
        .with_decode_speed(crate::DecodeSpeed::Fastest)
        .encode_samples_raw(ImageRef::packed(&f16_src, &f16_info), &meta)
        .unwrap();
    let f16_file = LossyFile::open(&fastest_f16, tile_limits(), &session).unwrap();
    assert_eq!(f16_file.inspection_setup().color, LossyColor::Xyb);
    // Explicit QYbr on Fastest + float still fails loudly.
    assert!(matches!(
        ImiEncoderConfig::lossy(85.0)
            .with_decode_speed(crate::DecodeSpeed::Fastest)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr))
            .encode_samples_raw(ImageRef::packed(&f16_src, &f16_info), &meta),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn extended_cicp_transfers_srgb_power_custom_bits_and_qybr_float_rejection() {
    let (w, h) = (33, 25);
    let meta = Metadata::default();
    let session = DecodeSession::new(DecodePolicy::default());

    // 1. Explicit QYbr on F16 / F32 must fail loudly (never silently switch to Xyb).
    for sample in [SampleType::F16, SampleType::F32] {
        let info = ImageInfo::new(8, 8, Channels::Rgb, sample);
        let src = vec![0u8; 8 * 8 * 3 * sample.bytes()];
        assert!(matches!(
            ImiEncoderConfig::lossy(90.0)
                .tune_lossy(|t| t.set_color(LossyColor::QYbr))
                .encode_samples_raw(ImageRef::packed(&src, &info), &meta),
            Err(Error::Unsupported(_))
        ));
    }

    // 2. New CICP transfers (Linear tc=8, BT.709 tc=1, Gamma22 tc=4, Gamma28 tc=5,
    //    ParametricCicp::Gamma tc=2) work on U8, U16, and 12-bit XYB with 0-bit tier parity.
    let src8 = pattern_u8(w, h, 3, [255; 4]);
    let src16 = pattern_u16(w, h, 3, [65535; 4]);
    let src12 = pattern_u16(w, h, 3, [4095; 4]);
    let gamma18 = crate::ParametricCicp::from_gamma(crate::Gamma::new(1.8).unwrap());
    let transfer_cases: [(&str, Cicp, Option<crate::ParametricCicp>, bool); 5] = [
        (
            "linear",
            Cicp {
                color_primaries: 1,
                transfer_characteristics: 8,
                matrix_coefficients: 0,
                full_range: true,
            },
            None,
            false,
        ),
        (
            "bt709",
            Cicp {
                color_primaries: 1,
                transfer_characteristics: 1,
                matrix_coefficients: 0,
                full_range: true,
            },
            None,
            true,
        ),
        (
            "gamma22",
            Cicp {
                color_primaries: 1,
                transfer_characteristics: 4,
                matrix_coefficients: 0,
                full_range: true,
            },
            None,
            true,
        ),
        (
            "gamma28",
            Cicp {
                color_primaries: 1,
                transfer_characteristics: 5,
                matrix_coefficients: 0,
                full_range: true,
            },
            None,
            true,
        ),
        ("param_gamma18", Cicp::UNSPECIFIED, Some(gamma18), true),
    ];
    for (label, cicp, param, uses_table) in transfer_cases {
        for (tag, sample, sig, src) in [
            ("u8", SampleType::U8, None, &src8),
            ("u16", SampleType::U16, None, &src16),
            ("u12", SampleType::U16, Some([12u8, 12, 12]), &src12),
        ] {
            let mut info =
                ImageInfo::new(w as u32, h as u32, Channels::Rgb, sample).with_cicp(cicp);
            if let Some(p) = param {
                info = info.with_parametric_cicp(p);
            }
            if let Some(bits) = sig {
                info = info.with_significant_bits(&bits).unwrap();
            }
            let enc = ImiEncoderConfig::lossy(90.0)
                .tune_lossy(|t| t.set_color(LossyColor::Xyb))
                .encode_samples_raw(ImageRef::packed(src, &info), &meta)
                .unwrap_or_else(|e| panic!("{label}/{tag}: {e:?}"));
            let file = LossyFile::open(&enc, tile_limits(), &session).unwrap();
            assert_eq!(file.inspection_setup().color, LossyColor::Xyb);
            assert_eq!(
                file.inspection_setup().parameters.xfer16.is_some(),
                uses_table,
                "{label}/{tag} table expectation"
            );
            decode_tier_parity(&enc);
        }
    }

    // 3. Unconditional SrgbPower on custom sig-bits (6b U8, 12b U16) & U32 (0 B LUT).
    let info6 = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8)
        .with_significant_bits(&[6, 6, 6])
        .unwrap();
    let src6 = pattern_u8(w, h, 3, [63; 4]);
    let enc6 = ImiEncoderConfig::lossy(90.0)
        .encode_samples_raw(ImageRef::packed(&src6, &info6), &meta)
        .unwrap();
    let f6 = LossyFile::open(&enc6, tile_limits(), &session).unwrap();
    assert!(xyb_power::supports(&info6, LossyColor::Xyb));
    assert!(f6.inspection_setup().parameters.xfer16.is_none());
    let (_, dec6) = decode_tier_parity(&enc6);
    assert!(dec6.iter().all(|&v| v <= 63));

    let info12 = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
        .with_significant_bits(&[12, 12, 12])
        .unwrap();
    let enc12 = ImiEncoderConfig::lossy(90.0)
        .encode_samples_raw(ImageRef::packed(&src12, &info12), &meta)
        .unwrap();
    let f12 = LossyFile::open(&enc12, tile_limits(), &session).unwrap();
    assert!(xyb_power::supports(&info12, LossyColor::Xyb));
    assert!(f12.inspection_setup().parameters.xfer16.is_none());
    let (_, dec12) = decode_tier_parity(&enc12);
    for s in dec12.as_chunks::<2>().0 {
        assert!(u16::from_ne_bytes(*s) <= 4095);
    }

    #[cfg(feature = "extended")]
    {
        let info32 = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U32)
            .with_significant_bits(&[20, 20, 20])
            .unwrap();
        let src32 = pattern_u32(w, h, 3, [(1 << 20) - 1; 4]);
        let enc32 = ImiEncoderConfig::lossy(90.0)
            .encode_samples_raw(ImageRef::packed(&src32, &info32), &meta)
            .unwrap();
        let f32_file = LossyFile::open(&enc32, tile_limits(), &session).unwrap();
        assert!(xyb_power::supports(&info32, LossyColor::Xyb));
        assert!(f32_file.inspection_setup().parameters.xfer16.is_none());
        let (_, dec32) = decode_tier_parity(&enc32);
        for s in dec32.as_chunks::<4>().0 {
            assert!(u32::from_ne_bytes(*s) < (1 << 20));
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn bounded_inter_all_channels_and_u16_hdr_compact_superblocks() {
    let meta = Metadata::default();
    let session = DecodeSession::new(DecodePolicy::default());

    // 1. Bounded streaming matches whole-image bit-identically across Xyb & QYbr.
    let (w, h) = (41, 33);
    let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
    let src = pattern_u8(w, h, 3, [255; 4]);
    let rb = info.row_bytes();
    for color in [LossyColor::Xyb, LossyColor::QYbr] {
        let cfg = ImiEncoderConfig::lossy(82.0)
            .with_effort(7.5)
            .tune_lossy(|t| {
                t.set_color(color);
                t.set_stripe_block_rows(2);
            });
        let whole = cfg
            .encode_samples_raw(ImageRef::packed(&src, &info), &meta)
            .unwrap();
        let mut reader = std::io::Cursor::new(&src);
        let (bounded, _, _) = crate::v4::encode_lossy_bounded(
            &mut reader,
            Vec::new(),
            std::io::Cursor::new(Vec::new()),
            None,
            info.clone(),
            &meta,
            &cfg,
            crate::v4::BoundedLossyConfig::new(rb as u64, 1 << 20),
            &how_far::NoPulse,
        )
        .unwrap();
        let (_, dec_w) = decode_tier_parity(&whole);
        let (_, dec_b) = decode_tier_parity(&bounded);
        assert_eq!(dec_w, dec_b, "whole vs bounded mismatch for {color:?}");
    }

    // 2. Inter keep blocks work on Gray, GrayAlpha, Rgb, Rgba for BOTH Xyb (SrgbPower) and QYbr,
    //    using decoded frame 0 as the base so unchanged blocks are genuinely kept (11/12 bypass=1).
    for color in [LossyColor::Xyb, LossyColor::QYbr] {
        for ch in [
            Channels::Gray,
            Channels::GrayAlpha,
            Channels::Rgb,
            Channels::Rgba,
        ] {
            let i_info = ImageInfo::new(32, 24, ch, SampleType::U8);
            let i_rb = i_info.row_bytes();
            let f0 = pattern_u8(32, 24, ch.count(), [255; 4]);
            let cfg = LossyConfig::new(88.0).with_color(color);
            let enc0 = encode_lossy(&f0, i_rb, &i_info, &meta, &cfg).unwrap();
            let (_, dec0) = crate::v1::decode(&enc0).unwrap();
            // Build frame 1 directly from decoded frame 0 so the 11 untouched
            // 8x8 blocks are byte-identical to the reference canvas and MUST
            // emit keep codes (`1`) rather than re-encoding.
            let mut f1 = dec0.clone();
            for y in 0..8 {
                for x in 0..8 * ch.count() {
                    f1[y * i_rb + x] = f1[y * i_rb + x].wrapping_add(37);
                }
            }
            let enc1 = crate::lossy::encode_lossy_v4_frame(
                &f1,
                i_rb,
                &i_info,
                &meta,
                &cfg,
                Some((&dec0, i_rb)),
            )
            .unwrap();
            let lf = LossyFile::open(&enc1, tile_limits(), &session).unwrap();
            assert_eq!(
                lf.inspection_setup().control,
                2,
                "inter frame should emit keep control 2 on {color:?}/{ch:?}"
            );
            assert_eq!(
                lf.inspection_setup().color,
                color,
                "inter frame color on {color:?}/{ch:?}"
            );
            assert!(
                lf.inspection_setup().parameters.xfer16.is_none(),
                "sRGB XYB and QYbr inter frames must require 0 B transfer table on {color:?}/{ch:?}"
            );
            // Inspect actual wire keep codes via LossyAcScratch::value().skip:
            // 32x24 = 4x3 = 12 blocks -> 11 bypass (1) keep codes and 1 coded (0) block.
            let canvas = dec0.clone();
            let mut dec_buf = vec![0u8; canvas.len()];
            let mut keep_count = 0usize;
            let mut coded_count = 0usize;
            {
                let mut scratch = super::LossyAcScratch::default();
                let lf_inspect = LossyFile::open(&enc1, tile_limits(), &session).unwrap();
                lf_inspect
                    .visit_checked(|event| {
                        if let crate::v4::decode::ImageEvent::Group(
                            crate::v4::decode::GroupWork::Lossy(work),
                        ) = event
                        {
                            let rect = work.rect()?;
                            let at = rect.y() as usize * i_rb
                                + rect.x() as usize * i_info.bytes_per_pixel();
                            let mut local = i_info.clone();
                            local.width = rect.width();
                            local.height = rect.height();
                            let ref_view = ImageRef::new(
                                &canvas[rect.y() as usize * i_rb
                                    + rect.x() as usize * i_info.bytes_per_pixel()..],
                                i_rb,
                                &local,
                            );
                            work.decode_with_reference_with_scratch(
                                &mut dec_buf[at..],
                                i_rb,
                                Some(ref_view),
                                &session,
                                &mut scratch,
                            )?;
                            let blocks =
                                (rect.width().div_ceil(8) * rect.height().div_ceil(8)) as usize;
                            for &s in &scratch.value().skip[..blocks] {
                                if s != 0 {
                                    keep_count += 1;
                                } else {
                                    coded_count += 1;
                                }
                            }
                        }
                        Ok(())
                    })
                    .unwrap();
            }
            assert_eq!(
                (keep_count, coded_count),
                (11, 1),
                "expected 11 keep codes and 1 changed block on {color:?}/{ch:?}"
            );
            let mut dec_ref = vec![0u8; canvas.len()];
            lf.decode_with_reference(&mut dec_ref, i_rb, Some(ImageRef::packed(&canvas, &i_info)))
                .unwrap();
            assert_eq!(dec_buf, dec_ref);
            let mut via_inter = canvas.clone();
            crate::v1::decode_into_inter(&enc1, &mut via_inter, i_rb, true, None, true).unwrap();
            assert_eq!(
                dec_buf, via_inter,
                "inter decode_with_reference vs decode_into_inter on {color:?}/{ch:?}"
            );
            // All 11 unchanged blocks (rows 8..24 AND cols 8..32 on rows 0..8)
            // must stay bit-exact with reference canvas, including alpha, while
            // the mutated top-left 8x8 block must actually differ from canvas.
            let bpp = ch.count();
            let mut changed_pixels = 0usize;
            for y in 0..24 {
                for x in 0..32 {
                    let off = y * i_rb + x * bpp;
                    if x < 8 && y < 8 {
                        if dec_buf[off..off + bpp] != canvas[off..off + bpp] {
                            changed_pixels += 1;
                        }
                        continue;
                    }
                    assert_eq!(
                        &dec_buf[off..off + bpp],
                        &canvas[off..off + bpp],
                        "kept pixel ({x},{y}) must match reference on {color:?}/{ch:?}"
                    );
                }
            }
            assert!(
                changed_pixels > 0,
                "mutated top-left 8x8 block must differ from reference on {color:?}/{ch:?}"
            );
            // Deterministic delayed cancellation strictly inside the late kept-block
            // reference copy loop (`for by in 0..bh { session.adapter_work(0)?; ... }`).
            // Measure the exact poll count at the moment `decode_with_reference_with_scratch`
            // finishes (excluding any post-work tile/structure polls). Its very last
            // poll is `by == bh - 1 == 2` of the keep loop. Supply a distinct `0xA5`
            // sentinel reference and cancel at `n >= work_end_polls`:
            // - kept blocks in `by == 1` MUST already hold `0xA5` (proving the keep
            //   loop started and copied rows 0..16),
            // - kept blocks in `by == 2` MUST NOT hold `0xA5` and MUST NOT hold the
            //   untouched `0x5A` init fill (proving packing finished and cancellation
            //   stopped strictly before `by == 2`'s reference copy).
            let ref_sentinel = vec![0xA5u8; canvas.len()];
            let count_polls = core::sync::atomic::AtomicUsize::new(0);
            let counting_session = DecodeSession::with_cancel(DecodePolicy::default(), || {
                count_polls.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                false
            });
            let lf_count = LossyFile::open(&enc1, tile_limits(), &counting_session).unwrap();
            let open_polls = count_polls.load(core::sync::atomic::Ordering::Relaxed);
            let mut probe_buf = vec![0u8; canvas.len()];
            let mut work_end_polls = 0usize;
            {
                let mut scratch = super::LossyAcScratch::default();
                lf_count
                    .visit_checked(|event| {
                        if let crate::v4::decode::ImageEvent::Group(
                            crate::v4::decode::GroupWork::Lossy(work),
                        ) = event
                        {
                            let rect = work.rect()?;
                            let at = rect.y() as usize * i_rb
                                + rect.x() as usize * i_info.bytes_per_pixel();
                            let mut local = i_info.clone();
                            local.width = rect.width();
                            local.height = rect.height();
                            let ref_view = ImageRef::new(
                                &ref_sentinel[rect.y() as usize * i_rb
                                    + rect.x() as usize * i_info.bytes_per_pixel()..],
                                i_rb,
                                &local,
                            );
                            work.decode_with_reference_with_scratch(
                                &mut probe_buf[at..],
                                i_rb,
                                Some(ref_view),
                                &counting_session,
                                &mut scratch,
                            )?;
                            work_end_polls =
                                count_polls.load(core::sync::atomic::Ordering::Relaxed);
                        }
                        Ok(())
                    })
                    .unwrap();
            }
            assert!(
                work_end_polls >= open_polls + 24 + 3,
                "expected row (24) + keep (3) polls on {color:?}/{ch:?}: open={open_polls} work_end={work_end_polls}"
            );
            let trigger_polls = core::sync::atomic::AtomicUsize::new(0);
            let delayed_session = DecodeSession::with_cancel(DecodePolicy::default(), || {
                let n = trigger_polls.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1;
                n >= work_end_polls
            });
            let mut cancelled_buf = vec![0x5Au8; canvas.len()];
            let cancel_res =
                LossyFile::open(&enc1, tile_limits(), &delayed_session).and_then(|f| {
                    let mut scratch = super::LossyAcScratch::default();
                    f.visit_checked(|event| {
                        if let crate::v4::decode::ImageEvent::Group(
                            crate::v4::decode::GroupWork::Lossy(work),
                        ) = event
                        {
                            let rect = work.rect()?;
                            let at = rect.y() as usize * i_rb
                                + rect.x() as usize * i_info.bytes_per_pixel();
                            let mut local = i_info.clone();
                            local.width = rect.width();
                            local.height = rect.height();
                            let ref_view = ImageRef::new(
                                &ref_sentinel[rect.y() as usize * i_rb
                                    + rect.x() as usize * i_info.bytes_per_pixel()..],
                                i_rb,
                                &local,
                            );
                            work.decode_with_reference_with_scratch(
                                &mut cancelled_buf[at..],
                                i_rb,
                                Some(ref_view),
                                &delayed_session,
                                &mut scratch,
                            )?;
                        }
                        Ok(())
                    })
                });
            assert!(
                matches!(cancel_res, Err(Error::Cancelled)),
                "delayed cancel inside late keep loop must fail on {color:?}/{ch:?}: {cancel_res:?}"
            );
            assert_eq!(
                trigger_polls.load(core::sync::atomic::Ordering::Relaxed),
                work_end_polls
            );
            // Block (0, 1) (rows 8..16, cols 0..8) is a kept block in `by == 1` and
            // MUST already hold the `0xA5` sentinel copied from reference before
            // cancellation at `by == 2`.
            for y in 8..16usize {
                let row_slice = &cancelled_buf[y * i_rb..y * i_rb + 8 * bpp];
                assert!(
                    row_slice.iter().all(|&b| b == 0xA5),
                    "expected partial keep copy at by=1 (row {y}) on {color:?}/{ch:?}"
                );
            }
            // Block (0, 2) (rows 16..24, cols 0..8) is a kept block in `by == 2` and
            // MUST NOT hold the `0xA5` sentinel (and must not still be the untouched
            // `0x5A` init fill: it holds freshly unpacked pixels before the cancelled
            // keep copy).
            for y in 16..24usize {
                let row_slice = &cancelled_buf[y * i_rb..y * i_rb + 8 * bpp];
                assert!(
                    row_slice.iter().all(|&b| b != 0xA5 && b != 0x5A),
                    "cancellation at by=2 must stop before copying block row 2 (row {y}) on {color:?}/{ch:?}: {:?}",
                    &row_slice[..bpp.min(row_slice.len())]
                );
            }
        }
    }

    // 3. U16 & F16 HDR Compact superblocks + 4x4 small transforms unlocked.
    let (sw, sh) = (136u32, 136u32);
    for (label, sample, cicp) in [
        ("u16_srgb", SampleType::U16, Cicp::SRGB),
        ("u16_pq", SampleType::U16, Cicp::BT2100_PQ),
        ("f16_lin", SampleType::F16, Cicp::SRGB),
    ] {
        let s_info = ImageInfo::new(sw, sh, Channels::Rgb, sample).with_cicp(cicp);
        let s_rb = s_info.row_bytes();
        let src_bytes = if sample == SampleType::U16 {
            pattern_u16(sw as usize, sh as usize, 3, [65535; 4])
        } else {
            (0..(sw * sh * 3) as usize)
                .flat_map(|i| {
                    let v = ((i * 53) % 1009) as f32 / 1008.0;
                    color::f32_to_f16_rne(v).to_ne_bytes()
                })
                .collect()
        };
        let cfg = ImiEncoderConfig::lossy(80.0)
            .with_decode_speed(crate::DecodeSpeed::Compact)
            .with_effort(7.5);
        let whole = cfg
            .encode_samples_raw(ImageRef::packed(&src_bytes, &s_info), &meta)
            .unwrap_or_else(|e| panic!("{label} compact whole: {e:?}"));
        let mut cursor = std::io::Cursor::new(&src_bytes);
        let (bounded, _, _) = crate::v4::encode_lossy_bounded(
            &mut cursor,
            Vec::new(),
            std::io::Cursor::new(Vec::new()),
            None,
            s_info.clone(),
            &meta,
            &cfg,
            crate::v4::BoundedLossyConfig::new(s_rb as u64, 4 << 20),
            &how_far::NoPulse,
        )
        .unwrap_or_else(|e| panic!("{label} compact bounded: {e:?}"));
        let (_, dw) = decode_tier_parity(&whole);
        let (_, db) = decode_tier_parity(&bounded);
        assert_eq!(dw, db, "{label} compact whole vs bounded mismatch");
    }
}

/// Full-precision U8 XYB with bits 5 & 6 clear honors the declared CICP
/// transfer (Linear tc=8, BT.2100 PQ, BT.2100 HLG) consistently with U16 and
/// custom precision, with and without pSUM checks.
#[test]
fn full_u8_xyb_honors_declared_cicp_transfers_with_and_without_psum() {
    let (w, h) = (32usize, 24usize);
    let meta = Metadata::default();
    let session = DecodeSession::new(DecodePolicy::default());

    // 1) Linear tc=8: uniform linear value ~0.214 (55 / 255) MUST decode near 55, NOT sRGB ~128!
    let linear_cicp = Cicp {
        color_primaries: 1,
        transfer_characteristics: 8,
        matrix_coefficients: 0,
        full_range: true,
    };
    let lin_info =
        ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8).with_cicp(linear_cicp);
    let lin_src = vec![55u8; w * h * 3];
    let enc_lin = ImiEncoderConfig::lossy(92.0)
        .tune_lossy(|t| t.set_color(LossyColor::Xyb))
        .encode_samples_raw(ImageRef::packed(&lin_src, &lin_info), &meta)
        .unwrap();
    let f_lin = LossyFile::open(&enc_lin, tile_limits(), &session).unwrap();
    assert_eq!(f_lin.inspection_setup().color, LossyColor::Xyb);
    assert!(f_lin.inspection_setup().parameters.xfer16.is_none());
    let (_, dec_lin) = decode_tier_parity(&enc_lin);
    let center = dec_lin[(h / 2 * w + w / 2) * 3];
    assert!(
        center.abs_diff(55) <= 2,
        "full U8 XYB tc=8 linear ~0.214 must decode near 55 (not sRGB ~128): got {center}"
    );
    let enc_lin_psum = crate::pixelsum::add_pixel_checksum(enc_lin).unwrap();
    let (_, dec_lin_psum) = decode_tier_parity(&enc_lin_psum);
    assert_eq!(dec_lin, dec_lin_psum);

    // 2) BT.2100 PQ & BT.2100 HLG full-U8 XYB roundtrips with & without pSUM.
    let src = pattern_u8(w, h, 3, [255; 4]);
    for (name, cicp) in [("pq", Cicp::BT2100_PQ), ("hlg", Cicp::BT2100_HLG)] {
        let info =
            ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8).with_cicp(cicp);
        let enc = ImiEncoderConfig::lossy(90.0)
            .tune_lossy(|t| t.set_color(LossyColor::Xyb))
            .encode_samples_raw(ImageRef::packed(&src, &info), &meta)
            .unwrap();
        let file = LossyFile::open(&enc, tile_limits(), &session).unwrap();
        assert_eq!(file.inspection_setup().color, LossyColor::Xyb, "{name}");
        assert!(
            file.inspection_setup().parameters.xfer16.is_some(),
            "{name} should attach CICP transfer table"
        );
        let (_, dec) = decode_tier_parity(&enc);
        let enc_psum = crate::pixelsum::add_pixel_checksum(enc).unwrap();
        let (_, dec_psum) = decode_tier_parity(&enc_psum);
        assert_eq!(dec, dec_psum, "{name} pSUM parity");
    }
}

/// Shared sample-aware resolver agrees across whole, bounded, and
/// PlaneSetBuilder writers — including Fastest on float, parameter-only
/// qybr_params overrides, and explicit XYB + Auto on unknown-transfer U16.
#[cfg(feature = "std")]
#[test]
fn shared_color_resolver_parity_across_whole_bounded_and_planes() {
    use crate::planes::{LevelDescriptor, PlaneDescriptor, PlaneSetBuilder};

    let meta = Metadata::default();
    let session = DecodeSession::new(DecodePolicy::default());
    let (w, h) = (16u32, 16u32);

    // Minimal valid primary for PlaneSetBuilder.
    let p_info = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
    let primary = ImiEncoderConfig::lossless()
        .encode_samples_raw(ImageRef::packed(&[0u8; 8 * 8 * 3], &p_info), &meta)
        .unwrap();

    let try_all_three = |info: &ImageInfo,
                         src: &[u8],
                         cfg: &ImiEncoderConfig|
     -> (
        Result<LossyColor, Error>,
        Result<LossyColor, crate::stream_encode::StreamEncodeError>,
        Result<(), Error>,
    ) {
        let rb = info.row_bytes();
        let whole = cfg
            .encode_samples_raw(ImageRef::packed(src, info), &meta)
            .map(|b| {
                LossyFile::open(&b, tile_limits(), &session)
                    .unwrap()
                    .inspection_setup()
                    .color
            });
        let mut cursor = std::io::Cursor::new(src);
        let bounded = crate::v4::encode_lossy_bounded(
            &mut cursor,
            Vec::new(),
            std::io::Cursor::new(Vec::new()),
            None,
            info.clone(),
            &meta,
            cfg,
            crate::v4::BoundedLossyConfig::new(rb as u64, 1 << 20),
            &how_far::NoPulse,
        )
        .map(|(b, _, _)| {
            LossyFile::open(&b, tile_limits(), &session)
                .unwrap()
                .inspection_setup()
                .color
        });
        let mut pb = PlaneSetBuilder::new(&primary).unwrap();
        let ids = [
            pb.add_plane(PlaneDescriptor::new("R", info.sample).with_cicp(info.cicp))
                .unwrap(),
            pb.add_plane(PlaneDescriptor::new("G", info.sample).with_cicp(info.cicp))
                .unwrap(),
            pb.add_plane(PlaneDescriptor::new("B", info.sample).with_cicp(info.cicp))
                .unwrap(),
        ];
        let plane = pb
            .add_color_level(
                &ids,
                LevelDescriptor::new(info.width, info.height, info.width, info.height),
                src,
                rb,
                info.channels,
                cfg.clone(),
            )
            .map(|_| ());
        (whole, bounded, plane)
    };

    // 1) Implicit DecodeSpeed::Fastest on linear F16 and F32 succeeds as Xyb everywhere.
    let linear_cicp = Cicp {
        color_primaries: 1,
        transfer_characteristics: 8,
        matrix_coefficients: 0,
        full_range: true,
    };
    for sample in [SampleType::F16, SampleType::F32] {
        let info = ImageInfo::new(w, h, Channels::Rgb, sample).with_cicp(linear_cicp);
        let src = vec![0u8; (w * h) as usize * 3 * sample.bytes()];
        let fastest = ImiEncoderConfig::lossy(85.0).with_decode_speed(crate::DecodeSpeed::Fastest);
        let (rw, rb, rp) = try_all_three(&info, &src, &fastest);
        assert_eq!(rw.unwrap(), LossyColor::Xyb, "whole Fastest on {sample:?}");
        assert_eq!(
            rb.unwrap(),
            LossyColor::Xyb,
            "bounded Fastest on {sample:?}"
        );
        rp.unwrap_or_else(|e| panic!("plane Fastest on {sample:?} failed: {e:?}"));

        // 2) Parameter-only set_qybr_params with Fastest on float MUST fail loudly everywhere!
        let bad_param = ImiEncoderConfig::lossy(85.0)
            .with_decode_speed(crate::DecodeSpeed::Fastest)
            .tune_lossy(|t| t.set_qybr_params(Some(qybr::QYbrParams::SRGB)));
        let (rw, rb, rp) = try_all_three(&info, &src, &bad_param);
        assert!(
            matches!(rw, Err(Error::InvalidInput(_))),
            "whole param-only on {sample:?}: {rw:?}"
        );
        assert!(
            matches!(
                rb,
                Err(crate::stream_encode::StreamEncodeError::Codec(
                    Error::InvalidInput(_)
                ))
            ),
            "bounded param-only on {sample:?}: {rb:?}"
        );
        assert!(
            matches!(rp, Err(Error::InvalidInput(_))),
            "plane param-only on {sample:?}: {rp:?}"
        );
    }

    // 3) Explicit set_color(Xyb) on unknown-transfer U8 and U16 MUST fail loudly
    //    (not silently fall back), while Auto color uniformly selects QYbr.
    for (tag, sample, src) in [
        (
            "u8",
            SampleType::U8,
            pattern_u8(w as usize, h as usize, 3, [255; 4]),
        ),
        (
            "u16",
            SampleType::U16,
            pattern_u16(w as usize, h as usize, 3, [65535; 4]),
        ),
    ] {
        let unk = ImageInfo::new(w, h, Channels::Rgb, sample).with_cicp(Cicp::UNSPECIFIED);
        let explicit_xyb =
            ImiEncoderConfig::lossy(85.0).tune_lossy(|t| t.set_color(LossyColor::Xyb));
        let (rw, rb, rp) = try_all_three(&unk, &src, &explicit_xyb);
        assert!(
            matches!(rw, Err(Error::Unsupported(_))),
            "whole explicit XYB unk {tag}: {rw:?}"
        );
        assert!(
            matches!(
                rb,
                Err(crate::stream_encode::StreamEncodeError::Codec(
                    Error::Unsupported(_)
                ))
            ),
            "bounded explicit XYB unk {tag}: {rb:?}"
        );
        assert!(
            matches!(rp, Err(Error::Unsupported(_))),
            "plane explicit XYB unk {tag}: {rp:?}"
        );

        let auto_color = ImiEncoderConfig::lossy(85.0);
        let (rw, rb, rp) = try_all_three(&unk, &src, &auto_color);
        assert_eq!(rw.unwrap(), LossyColor::QYbr, "whole auto unk {tag}");
        assert_eq!(rb.unwrap(), LossyColor::QYbr, "bounded auto unk {tag}");
        rp.unwrap_or_else(|e| panic!("plane auto unk {tag}: {e:?}"));
    }
}

/// Unequal custom bit depths, parametric primaries, U32 extremes, and
/// cancellation during transfer/LUT table construction.
#[test]
fn unequal_depths_parametric_primaries_and_table_cancellation() {
    let meta = Metadata::default();

    // 1) Unequal custom bit depths [10, 12, 8] under QYbr, SrgbPower XYB, and PQ XYB.
    let (w, h) = (25usize, 19usize);
    let info_unequal_srgb = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16)
        .with_significant_bits(&[10, 12, 8])
        .unwrap();
    let info_unequal_pq = info_unequal_srgb.clone().with_cicp(Cicp::BT2100_PQ);
    let src_unequal = pattern_u16(w, h, 3, [1023, 4095, 255, 65535]);
    for (info_case, cfg) in [
        (
            &info_unequal_srgb,
            ImiEncoderConfig::lossy(88.0).tune_lossy(|t| t.set_color(LossyColor::QYbr)),
        ),
        (
            &info_unequal_srgb,
            ImiEncoderConfig::lossy(88.0).tune_lossy(|t| t.set_color(LossyColor::Xyb)),
        ),
        (
            &info_unequal_pq,
            ImiEncoderConfig::lossy(88.0).tune_lossy(|t| t.set_color(LossyColor::Xyb)),
        ),
    ] {
        let enc = cfg
            .encode_samples_raw(ImageRef::packed(&src_unequal, info_case), &meta)
            .unwrap();
        let (_, dec) = decode_tier_parity(&enc);
        for px in dec.as_chunks::<6>().0 {
            let r = u16::from_ne_bytes([px[0], px[1]]);
            let g = u16::from_ne_bytes([px[2], px[3]]);
            let b = u16::from_ne_bytes([px[4], px[5]]);
            assert!(
                r <= 1023 && g <= 4095 && b <= 255,
                "unequal bounds: {:?}",
                [r, g, b]
            );
        }
    }

    // 2) Custom parametric primaries + gamma with QYbr and XYB.
    let custom_prim =
        CustomPrimaries::new((0.68, 0.32), (0.265, 0.69), (0.15, 0.06), (0.3127, 0.3290)).unwrap();
    let param = ParametricCicp::from_gamma(crate::Gamma::new(2.2).unwrap())
        .with_custom_primaries(custom_prim);
    let info_param = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8)
        .with_cicp(Cicp::UNSPECIFIED)
        .with_parametric_cicp(param);
    let src8 = pattern_u8(w, h, 3, [255; 4]);
    for color in [LossyColor::QYbr, LossyColor::Xyb] {
        let enc = ImiEncoderConfig::lossy(88.0)
            .tune_lossy(|t| t.set_color(color))
            .encode_samples_raw(ImageRef::packed(&src8, &info_param), &meta)
            .unwrap();
        decode_tier_parity(&enc);
    }

    // 3) Deterministic delayed cancellation inside table construction loops:
    //    each test triggers STRICTLY AFTER the baseline non-table poll count so
    //    removing the inner loop poll turns `Err(Error::Cancelled)` into `Ok`.
    struct DelayedStop {
        polls: core::sync::atomic::AtomicUsize,
        cancel_at: usize,
    }
    impl how_far::Stop for DelayedStop {
        fn check(&self) -> Result<(), how_far::StopReason> {
            let n = self
                .polls
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed)
                + 1;
            if n >= self.cancel_at {
                Err(how_far::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    // 3a) Decoder U16 PQ transfer table (`Transfer::try_table_checked`):
    //     compare `LossyFile::open` polls against an equal-size U16 SrgbPower file
    //     (no transfer table) and cancel strictly after `srgb_polls`.
    let srgb_u16_info = ImageInfo::new(16, 16, Channels::Rgb, SampleType::U16);
    let pq_info = ImageInfo::new(16, 16, Channels::Rgb, SampleType::U16).with_cicp(Cicp::BT2100_PQ);
    let u16_src = pattern_u16(16, 16, 3, [65535; 4]);
    let enc_srgb16 = ImiEncoderConfig::lossy(85.0)
        .tune_lossy(|t| t.set_color(LossyColor::Xyb))
        .encode_samples_raw(ImageRef::packed(&u16_src, &srgb_u16_info), &meta)
        .unwrap();
    let enc_pq = ImiEncoderConfig::lossy(85.0)
        .tune_lossy(|t| t.set_color(LossyColor::Xyb))
        .encode_samples_raw(ImageRef::packed(&u16_src, &pq_info), &meta)
        .unwrap();
    let srgb_open_polls = core::sync::atomic::AtomicUsize::new(0);
    let srgb_cnt = DecodeSession::with_cancel(DecodePolicy::default(), || {
        srgb_open_polls.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        false
    });
    LossyFile::open(&enc_srgb16, tile_limits(), &srgb_cnt).unwrap();
    let base_open = srgb_open_polls.load(core::sync::atomic::Ordering::Relaxed);

    let pq_open_polls = core::sync::atomic::AtomicUsize::new(0);
    let pq_cnt = DecodeSession::with_cancel(DecodePolicy::default(), || {
        pq_open_polls.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        false
    });
    LossyFile::open(&enc_pq, tile_limits(), &pq_cnt).unwrap();
    let pq_total = pq_open_polls.load(core::sync::atomic::Ordering::Relaxed);
    assert!(
        pq_total >= base_open + 3,
        "PQ transfer table must poll inside try_table_checked: base={base_open} pq={pq_total}"
    );
    let pq_cancel_at = base_open + 2;
    let pq_seen = core::sync::atomic::AtomicUsize::new(0);
    let pq_delayed = DecodeSession::with_cancel(DecodePolicy::default(), || {
        let n = pq_seen.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1;
        n >= pq_cancel_at
    });
    assert!(matches!(
        LossyFile::open(&enc_pq, tile_limits(), &pq_delayed),
        Err(Error::Cancelled)
    ));
    assert_eq!(
        pq_seen.load(core::sync::atomic::Ordering::Relaxed),
        pq_cancel_at
    );

    // 3b) Whole encoder U16 `build_u16_lut` AND unequal custom-depth `precision::Input::new_checked`:
    //     identical all-zero pixels at effort 0 with exact_blocks off keep all downstream
    //     DCT/DC/AC coding identical, isolating `build_u16_lut` (16 polls) and `Input::new_checked` (28 polls).
    let tiny_u8 = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
    let tiny_u8_src = vec![0u8; tiny_u8.checked_buffer_len().unwrap()];
    let tiny_u16 = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U16);
    let tiny_u16_src = vec![0u8; tiny_u16.checked_buffer_len().unwrap()];
    let tiny_unequal = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U16)
        .with_significant_bits(&[14, 15, 16])
        .unwrap();
    let tiny_unequal_src = vec![0u8; tiny_unequal.checked_buffer_len().unwrap()];
    let tiny_unequal_pq = tiny_unequal.clone().with_cicp(Cicp::BT2100_PQ);

    let base_whole_stop = DelayedStop {
        polls: core::sync::atomic::AtomicUsize::new(0),
        cancel_at: usize::MAX,
    };
    let base_whole_pulse = how_far::WithStop::borrowed(&how_far::NoPulse, &base_whole_stop);
    let mut xyb_cfg = LossyConfig::new(85.0)
        .with_effort(0.0)
        .with_color(LossyColor::Xyb);
    xyb_cfg.exact_blocks = Some(0.0);
    crate::lossy::encode::encode_lossy_v4_frame_with_progress(
        &tiny_u8_src,
        tiny_u8.row_bytes(),
        &tiny_u8,
        &meta,
        &xyb_cfg,
        None,
        &base_whole_pulse,
    )
    .unwrap();
    let base_whole_polls = base_whole_stop
        .polls
        .load(core::sync::atomic::Ordering::Relaxed);

    for (label, info_case, src_case, cfg_case, min_extra_polls) in [
        ("whole_u16_srgb_lut", &tiny_u16, &tiny_u16_src, &xyb_cfg, 16),
        (
            "whole_custom_srgb_lut",
            &tiny_unequal,
            &tiny_unequal_src,
            &xyb_cfg,
            28,
        ),
        (
            "whole_custom_pq_lut",
            &tiny_unequal_pq,
            &tiny_unequal_src,
            &xyb_cfg,
            28,
        ),
    ] {
        let count_stop = DelayedStop {
            polls: core::sync::atomic::AtomicUsize::new(0),
            cancel_at: usize::MAX,
        };
        let count_pulse = how_far::WithStop::borrowed(&how_far::NoPulse, &count_stop);
        crate::lossy::encode::encode_lossy_v4_frame_with_progress(
            src_case,
            info_case.row_bytes(),
            info_case,
            &meta,
            cfg_case,
            None,
            &count_pulse,
        )
        .unwrap();
        let total = count_stop.polls.load(core::sync::atomic::Ordering::Relaxed);
        assert!(
            total >= base_whole_polls + min_extra_polls,
            "{label}: expected >= {} extra LUT polls (base={base_whole_polls}, total={total})",
            min_extra_polls
        );
        // Cancel strictly after `base_whole_polls`: removing the LUT inner poll
        // would drop `total` down to `base_whole_polls` and return `Ok`.
        let cancel_at = base_whole_polls + 4;
        let delayed = DelayedStop {
            polls: core::sync::atomic::AtomicUsize::new(0),
            cancel_at,
        };
        let delayed_pulse = how_far::WithStop::borrowed(&how_far::NoPulse, &delayed);
        let res = crate::lossy::encode::encode_lossy_v4_frame_with_progress(
            src_case,
            info_case.row_bytes(),
            info_case,
            &meta,
            cfg_case,
            None,
            &delayed_pulse,
        );
        assert!(
            matches!(res, Err(Error::Cancelled)),
            "{label}: expected Error::Cancelled at poll {cancel_at}, got {res:?}"
        );
        assert_eq!(
            delayed.polls.load(core::sync::atomic::Ordering::Relaxed),
            cancel_at
        );
    }

    // 3c) Bounded encoder (`encode_lossy_bounded`) U16 LUT and unequal custom-depth LUT:
    #[cfg(feature = "std")]
    {
        let xyb_enc_cfg = ImiEncoderConfig::lossy(85.0)
            .with_effort(0.0)
            .tune_lossy(|t| {
                t.set_color(LossyColor::Xyb);
                t.set_exact_blocks(Some(0.0));
            });
        let base_bnd_stop = DelayedStop {
            polls: core::sync::atomic::AtomicUsize::new(0),
            cancel_at: usize::MAX,
        };
        let base_bnd_pulse = how_far::WithStop::borrowed(&how_far::NoPulse, &base_bnd_stop);
        crate::v4::encode_lossy_bounded(
            &mut std::io::Cursor::new(&tiny_u8_src),
            Vec::new(),
            std::io::Cursor::new(Vec::new()),
            None,
            tiny_u8.clone(),
            &meta,
            &xyb_enc_cfg,
            crate::v4::BoundedLossyConfig::new(tiny_u8.row_bytes() as u64, 1 << 20),
            &base_bnd_pulse,
        )
        .unwrap();
        let base_bnd_polls = base_bnd_stop
            .polls
            .load(core::sync::atomic::Ordering::Relaxed);

        for (label, info_case, src_case, cfg_case, min_extra_polls) in [
            (
                "bounded_u16_srgb_lut",
                &tiny_u16,
                &tiny_u16_src,
                &xyb_enc_cfg,
                16,
            ),
            (
                "bounded_custom_srgb_lut",
                &tiny_unequal,
                &tiny_unequal_src,
                &xyb_enc_cfg,
                28,
            ),
            (
                "bounded_custom_pq_lut",
                &tiny_unequal_pq,
                &tiny_unequal_src,
                &xyb_enc_cfg,
                28,
            ),
        ] {
            let count_stop = DelayedStop {
                polls: core::sync::atomic::AtomicUsize::new(0),
                cancel_at: usize::MAX,
            };
            let count_pulse = how_far::WithStop::borrowed(&how_far::NoPulse, &count_stop);
            crate::v4::encode_lossy_bounded(
                &mut std::io::Cursor::new(src_case),
                Vec::new(),
                std::io::Cursor::new(Vec::new()),
                None,
                info_case.clone(),
                &meta,
                cfg_case,
                crate::v4::BoundedLossyConfig::new(info_case.row_bytes() as u64, 1 << 20),
                &count_pulse,
            )
            .unwrap();
            let total = count_stop.polls.load(core::sync::atomic::Ordering::Relaxed);
            assert!(
                total >= base_bnd_polls + min_extra_polls,
                "{label}: expected >= {} extra LUT polls (base={base_bnd_polls}, total={total})",
                min_extra_polls
            );
            let cancel_at = base_bnd_polls + 4;
            let delayed = DelayedStop {
                polls: core::sync::atomic::AtomicUsize::new(0),
                cancel_at,
            };
            let delayed_pulse = how_far::WithStop::borrowed(&how_far::NoPulse, &delayed);
            let res = crate::v4::encode_lossy_bounded(
                &mut std::io::Cursor::new(src_case),
                Vec::new(),
                std::io::Cursor::new(Vec::new()),
                None,
                info_case.clone(),
                &meta,
                cfg_case,
                crate::v4::BoundedLossyConfig::new(info_case.row_bytes() as u64, 1 << 20),
                &delayed_pulse,
            );
            assert!(
                matches!(
                    res,
                    Err(crate::stream_encode::StreamEncodeError::Codec(
                        Error::Cancelled
                    ))
                ),
                "{label}: expected Codec(Cancelled) at poll {cancel_at}, got {res:?}"
            );
            assert_eq!(
                delayed.polls.load(core::sync::atomic::Ordering::Relaxed),
                cancel_at
            );
        }
    }

    // 4) Cheap geometry/stride check rejects tiny buffer before U16 lut16 allocation.
    let xyb_u16 = ImageInfo::new(32, 32, Channels::Rgb, SampleType::U16);
    let tiny = [0u8; 4];
    let bad_cfg = ImiEncoderConfig::lossy(85.0).tune_lossy(|t| t.set_color(LossyColor::Xyb));
    assert!(matches!(
        crate::lossy::encode_lossy(
            &tiny,
            xyb_u16.row_bytes(),
            &xyb_u16,
            &meta,
            &bad_cfg.lossy_config()
        ),
        Err(Error::InvalidInput(_))
    ));
}

#[cfg(feature = "std")]
#[test]
fn auto_unknown_transfer_honors_qybr_params_across_whole_bounded_planes_and_lab() {
    use crate::planes::{
        LevelDescriptor, PlaneDescriptor, PlaneSetBuilder, PlaneSetLimits, PlaneSetReader,
        SliceReader,
    };
    use qybr::QYbrParams;

    let meta = Metadata::default();
    let session = DecodeSession::new(DecodePolicy::default());
    let (w, h) = (16u32, 16u32);
    let info_unk = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8).with_cicp(Cicp::UNSPECIFIED);
    let src = pattern_u8(w as usize, h as usize, 3, [255; 4]);
    let rb = info_unk.row_bytes();
    let want = QYbrParams::DISPLAY_P3;

    // Auto color + set_qybr_params(Some(DISPLAY_P3)) on unspecified-transfer RGB8
    // resolves to QYbr first, then applies the explicit QYbrParams override and
    // emits V4 quantizer bit 5 across whole, bounded, and PlaneSet writers.
    let auto_p3 = ImiEncoderConfig::lossy(85.0).tune_lossy(|t| t.set_qybr_params(Some(want)));

    let whole = auto_p3
        .encode_samples_raw(ImageRef::packed(&src, &info_unk), &meta)
        .unwrap();
    let lf_whole = LossyFile::open(&whole, tile_limits(), &session).unwrap();
    assert_eq!(lf_whole.inspection_setup().color, LossyColor::QYbr);
    assert_ne!(
        lf_whole.inspection_setup().parameters.quantizer_present & qybr::QUANTIZER_BIT,
        0,
        "whole Auto+DISPLAY_P3 must set V4 quantizer bit 5"
    );
    assert_eq!(
        lf_whole.inspection_setup().parameters.qybr.to_array(),
        want.to_array()
    );
    let (_, dec_whole) = crate::decode(&whole).unwrap();

    let (bounded, _, _) = crate::v4::encode_lossy_bounded(
        &mut std::io::Cursor::new(&src),
        Vec::new(),
        std::io::Cursor::new(Vec::new()),
        None,
        info_unk.clone(),
        &meta,
        &auto_p3,
        crate::v4::BoundedLossyConfig::new(rb as u64, 1 << 20),
        &how_far::NoPulse,
    )
    .unwrap();
    let lf_bnd = LossyFile::open(&bounded, tile_limits(), &session).unwrap();
    assert_eq!(lf_bnd.inspection_setup().color, LossyColor::QYbr);
    assert_ne!(
        lf_bnd.inspection_setup().parameters.quantizer_present & qybr::QUANTIZER_BIT,
        0,
        "bounded Auto+DISPLAY_P3 must set V4 quantizer bit 5"
    );
    assert_eq!(
        lf_bnd.inspection_setup().parameters.qybr.to_array(),
        want.to_array()
    );
    let (_, dec_bnd) = crate::decode(&bounded).unwrap();
    assert_eq!(dec_whole, dec_bnd);

    // PlaneSet writer: verify wire tile carries bit 5 + exact DISPLAY_P3 values
    // and PlaneSetReader decodes bit-identically to whole.
    let p_info = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
    let primary = ImiEncoderConfig::lossless()
        .encode_samples_raw(ImageRef::packed(&[0u8; 8 * 8 * 3], &p_info), &meta)
        .unwrap();
    let mut pb = PlaneSetBuilder::new(&primary).unwrap();
    let ids = [
        pb.add_plane(PlaneDescriptor::new("R", SampleType::U8).with_cicp(Cicp::UNSPECIFIED))
            .unwrap(),
        pb.add_plane(PlaneDescriptor::new("G", SampleType::U8).with_cicp(Cicp::UNSPECIFIED))
            .unwrap(),
        pb.add_plane(PlaneDescriptor::new("B", SampleType::U8).with_cicp(Cicp::UNSPECIFIED))
            .unwrap(),
    ];
    let lvl = pb
        .add_color_level(
            &ids,
            LevelDescriptor::new(w, h, w, h),
            &src,
            rb,
            Channels::Rgb,
            auto_p3.clone(),
        )
        .unwrap();
    let ps_bytes = pb.finish().unwrap();
    let mut reader =
        PlaneSetReader::open(SliceReader::new(&ps_bytes), PlaneSetLimits::default()).unwrap();
    let tile_raw = reader.read_raw_record_for_test(0).unwrap();
    let lf_ps = LossyFile::open(&tile_raw, tile_limits(), &session).unwrap();
    assert_eq!(lf_ps.inspection_setup().color, LossyColor::QYbr);
    assert_ne!(
        lf_ps.inspection_setup().parameters.quantizer_present & qybr::QUANTIZER_BIT,
        0,
        "PlaneSet Auto+DISPLAY_P3 must set V4 quantizer bit 5"
    );
    assert_eq!(
        lf_ps.inspection_setup().parameters.qybr.to_array(),
        want.to_array()
    );
    let mut ps_dec = vec![0u8; dec_whole.len()];
    reader
        .decode_color_region(
            &ids,
            lvl[0],
            crate::planes::Rect::new(0, 0, w, h),
            &mut ps_dec,
            rb,
        )
        .unwrap();
    assert_eq!(ps_dec, dec_whole);

    // Conversely, an XYB-resolving tier (`Balanced` / `Compact`) + qybr_params MUST still fail with InvalidInput.
    let info_srgb = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    assert!(matches!(
        auto_p3
            .clone()
            .with_decode_speed(crate::DecodeSpeed::Balanced)
            .encode_samples_raw(ImageRef::packed(&src, &info_srgb), &meta),
        Err(Error::InvalidInput(_))
    ));

    // Coefficient import (`imij::lab::encode_lossy_quantized`) must apply the same
    // shared color resolver across Auto, explicit XYB, explicit QYbr, and qybr_params.
    #[cfg(feature = "lab")]
    {
        let info8 =
            ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8).with_cicp(Cicp::UNSPECIFIED);
        let q = [0i32; 192];
        let base = ImiEncoderConfig::lossy(50.0)
            .with_checksum(false)
            .with_column_groups(Some(0))
            .tune_lossy(|t| {
                t.set_exact_blocks(Some(0.0));
                t.lab_mut().switches.superblocks = Some(false);
            });

        // 1. Auto on unspecified CICP -> QYbr (valid, decodes cleanly).
        let auto_coef = crate::lab::encode_lossy_quantized(&info8, &meta, &base, &q).unwrap();
        let lf_auto = LossyFile::open(&auto_coef, tile_limits(), &session).unwrap();
        assert_eq!(lf_auto.inspection_setup().color, LossyColor::QYbr);
        crate::decode(&auto_coef).unwrap();

        // 2. Auto + set_qybr_params(DISPLAY_P3) on unspecified CICP -> QYbr with bit 5.
        let auto_coef_p3 = base.clone().tune_lossy(|t| t.set_qybr_params(Some(want)));
        let auto_p3_bytes =
            crate::lab::encode_lossy_quantized(&info8, &meta, &auto_coef_p3, &q).unwrap();
        let lf_auto_p3 = LossyFile::open(&auto_p3_bytes, tile_limits(), &session).unwrap();
        assert_eq!(lf_auto_p3.inspection_setup().color, LossyColor::QYbr);
        assert_ne!(
            lf_auto_p3.inspection_setup().parameters.quantizer_present & qybr::QUANTIZER_BIT,
            0
        );
        assert_eq!(
            lf_auto_p3.inspection_setup().parameters.qybr.to_array(),
            want.to_array()
        );
        crate::decode(&auto_p3_bytes).unwrap();

        // 3. Explicit XYB on unspecified CICP -> Unsupported (never emits unreadable XYB).
        let xyb_cfg = base.clone().tune_lossy(|t| t.set_color(LossyColor::Xyb));
        assert!(matches!(
            crate::lab::encode_lossy_quantized(&info8, &meta, &xyb_cfg, &q),
            Err(Error::Unsupported(_))
        ));

        // 4. Explicit QYbr on unspecified CICP -> QYbr, decodes cleanly.
        let qybr_cfg = base.clone().tune_lossy(|t| t.set_color(LossyColor::QYbr));
        let qybr_bytes = crate::lab::encode_lossy_quantized(&info8, &meta, &qybr_cfg, &q).unwrap();
        let lf_qybr = LossyFile::open(&qybr_bytes, tile_limits(), &session).unwrap();
        assert_eq!(lf_qybr.inspection_setup().color, LossyColor::QYbr);
        crate::decode(&qybr_bytes).unwrap();

        // 5. Known sRGB: default Auto selects QYbr, Compact Auto and explicit XYB select XYB.
        let info8_srgb = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
        let compact_cfg = base.clone().with_decode_speed(crate::DecodeSpeed::Compact);
        for (cfg, want_color) in [
            (&base, LossyColor::QYbr),
            (&compact_cfg, LossyColor::Xyb),
            (&xyb_cfg, LossyColor::Xyb),
        ] {
            let b = crate::lab::encode_lossy_quantized(&info8_srgb, &meta, cfg, &q).unwrap();
            let lf = LossyFile::open(&b, tile_limits(), &session).unwrap();
            assert_eq!(lf.inspection_setup().color, want_color);
            crate::decode(&b).unwrap();
        }
    }
}
