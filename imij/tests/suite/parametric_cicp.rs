//! Parametric CICP (`Feature::ParametricCicp = 37`, `HEADER_PARAMETRIC_CICP = 31`,
//! `Channels::Perceptual` / `PerceptualAlpha`, `gMAP` bit 2, `PlaneSet` parity) and
//! `HEADER_RESOURCE_HINT = 8` / `SecurityProfile` tests.
use crate::common;

use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::{
    Channels, Chromaticity, Cicp, CustomPrimaries, Error, Feature, GainMap, GainMapChannels,
    GainMapColorSpace, GainMapComponent, GainMapMetadata, Gamma, HlgRendering, ImageInfo, ImageRef,
    ImiEncoderConfig, Metadata, MetadataLimits, ParametricCicp, PerceptualSpace, ResourceHint,
    ResourceProfileTier, SampleType, SecurityProfile,
};

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

/// Inject or replace a raw header record `(id, payload)` directly into an encoded file's header,
/// optionally mutating the header feature mask bits.
fn patch_header_record(
    file: &[u8],
    id: u64,
    rec_payload: Option<&[u8]>,
    feature_mask_override: Option<u64>,
) -> Vec<u8> {
    let mut pos = 8usize; // signature
    let read_varint = |buf: &[u8], p: &mut usize| -> u64 {
        let mut v = 0u64;
        let mut s = 0u32;
        loop {
            let b = buf[*p];
            *p += 1;
            v |= u64::from(b & 0x7f) << s;
            if b < 0x80 {
                return v;
            }
            s += 7;
        }
    };
    let hlen = read_varint(file, &mut pos) as usize;
    let hstart = pos;
    let hend = hstart + hlen;
    let head = &file[hstart..hend];

    let mut hp = 0usize;
    let version = head[hp];
    hp += 1;
    let present = read_varint(head, &mut hp);
    let orig_features = if present & (1 << 2) != 0 {
        read_varint(head, &mut hp)
    } else {
        0
    };
    let after_features = hp;
    // Skip fixed fields to locate existing header records.
    if present & (1 << 0) != 0 {
        hp += 1;
    }
    let sample = if present & (1 << 1) != 0 {
        let s = head[hp];
        hp += 1;
        s
    } else {
        0
    };
    let _ = sample;
    let channels = if present & (1 << 3) != 0 {
        let c = head[hp];
        hp += 1;
        c
    } else {
        3
    };
    if present & (1 << 4) != 0 {
        hp += 1;
    }
    if present & (1 << 5) != 0 {
        hp += 1;
    }
    if present & (1 << 6) != 0 {
        hp += 4;
    }
    if present & (1 << 7) != 0 {
        let ch_count = match channels {
            1 | 8 => 1,
            2 => 2,
            3 | 6 | 9 => 3,
            _ => 4,
        };
        hp += ch_count;
    }
    if present & (1 << 8) != 0 {
        hp += 1;
    }
    let _w = read_varint(head, &mut hp);
    let _h = read_varint(head, &mut hp);
    let records_start = hp;

    let mut recs: Vec<(u64, Vec<u8>)> = Vec::new();
    while hp < head.len() {
        let rid = read_varint(head, &mut hp);
        let rlen = read_varint(head, &mut hp) as usize;
        let rbytes = head[hp..hp + rlen].to_vec();
        hp += rlen;
        if rid != id {
            recs.push((rid, rbytes));
        }
    }
    if let Some(p) = rec_payload {
        let idx = recs.partition_point(|(rid, _)| *rid < id);
        recs.insert(idx, (id, p.to_vec()));
    }

    let mut new_head = Vec::new();
    new_head.push(version);
    let new_features = feature_mask_override.unwrap_or(orig_features);
    let new_present = if new_features != 0 {
        present | (1 << 2)
    } else {
        present & !(1 << 2)
    };
    put_varint(&mut new_head, new_present);
    if new_present & (1 << 2) != 0 {
        put_varint(&mut new_head, new_features);
    }
    new_head.extend_from_slice(&head[after_features..records_start]);
    for (rid, rbytes) in recs {
        put_varint(&mut new_head, rid);
        put_varint(&mut new_head, rbytes.len() as u64);
        new_head.extend_from_slice(&rbytes);
    }

    let mut out = Vec::new();
    out.extend_from_slice(&file[..8]);
    put_varint(&mut out, new_head.len() as u64);
    out.extend_from_slice(&new_head);
    out.extend_from_slice(&file[hend..]);
    out
}

#[test]
fn zenpixels_0_6_0_cicp_tag_extension_byte_exact_vectors() {
    // Exact s15Fixed16Number vectors matching `zenpixels 0.6.0` `CustomPrimaries::to_cicp_extension_bytes`
    // (`round(v * 65536.0)` in big-endian i32 order: [xR, yR, xG, yG, xB, yB, xw, yw]).
    let expected_s15 = |coords: [f32; 8]| -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, v) in coords.into_iter().enumerate() {
            let scaled = (v as f64) * 65536.0;
            let fixed = if scaled >= 0.0 {
                (scaled + 0.5) as i32
            } else {
                (scaled - 0.5) as i32
            };
            out[i * 4..i * 4 + 4].copy_from_slice(&fixed.to_be_bytes());
        }
        out
    };

    // ACES2065-1 AP0 (includes negative y_B = -0.0770 -> -5046 = 0xFFFF_EC4A).
    let ap0_bytes = CustomPrimaries::ACES_AP0.to_cicp_extension_bytes();
    assert_eq!(
        ap0_bytes,
        expected_s15([0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.0770, 0.32168, 0.33767])
    );
    assert_eq!(&ap0_bytes[20..24], &(-5046i32).to_be_bytes());
    let ap0_rt = CustomPrimaries::from_cicp_extension_bytes(ap0_bytes).unwrap();
    assert_eq!(ap0_rt.to_cicp_extension_bytes(), ap0_bytes);

    // ACEScg AP1.
    let cg_bytes = CustomPrimaries::ACES_CG.to_cicp_extension_bytes();
    assert_eq!(
        cg_bytes,
        expected_s15([0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767])
    );
    assert_eq!(
        CustomPrimaries::from_cicp_extension_bytes(cg_bytes)
            .unwrap()
            .to_cicp_extension_bytes(),
        cg_bytes
    );

    // ProPhoto RGB.
    let pp_bytes = CustomPrimaries::PROPHOTO_RGB.to_cicp_extension_bytes();
    assert_eq!(
        pp_bytes,
        expected_s15([
            0.7347, 0.2653, 0.1596, 0.8404, 0.0366, 0.0001, 0.3457, 0.3585
        ])
    );
    assert_eq!(
        CustomPrimaries::from_cicp_extension_bytes(pp_bytes)
            .unwrap()
            .to_cicp_extension_bytes(),
        pp_bytes
    );

    // Adobe RGB (1998).
    let adobe_bytes = CustomPrimaries::ADOBE_RGB.to_cicp_extension_bytes();
    assert_eq!(
        adobe_bytes,
        expected_s15([0.64, 0.33, 0.21, 0.71, 0.15, 0.06, 0.3127, 0.3290])
    );
    assert_eq!(
        CustomPrimaries::from_cicp_extension_bytes(adobe_bytes)
            .unwrap()
            .to_cicp_extension_bytes(),
        adobe_bytes
    );
}

#[test]
fn parametric_cicp_all_five_bits_roundtrip_and_authoritative_icc() {
    let px_rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 19 + 7) as u8).collect();
    let px_gray: Vec<u8> = (0..4 * 3).map(|i| (i * 23 + 3) as u8).collect();
    let px_rgba: Vec<u8> = (0..4 * 3 * 4).map(|i| (i * 13 + 5) as u8).collect();

    // 1. Adobe RGB (custom primaries + custom gamma 563/256) with CP=2, TC=2.
    {
        let mut info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
        info.set_cicp(Cicp::UNSPECIFIED);
        let param = ParametricCicp::from_custom_primaries(CustomPrimaries::ADOBE_RGB)
            .with_custom_gamma(Gamma::ADOBE_RGB);
        info.set_parametric_cicp(Some(param));
        assert!(info.has_specified_cicp());
        let file = ImiEncoderConfig::default()
            .encode_samples(ImageRef::new(&px_rgb, info.row_bytes(), &info), &{
                let mut _m = Metadata::default();
                _m.set_icc(Some(vec![0x55; 32]));
                _m
            })
            .unwrap();
        let hdr = imij::header(&file).unwrap();
        assert!(hdr.features.contains(Feature::ParametricCicp));
        let (dec_info, dec_px) = imij::decode(&file).unwrap();
        assert_eq!(dec_px, px_rgb);
        assert!(dec_info.has_specified_cicp());
        let pc = dec_info.parametric_cicp().unwrap();
        assert_eq!(
            pc.custom_primaries().unwrap().to_cicp_extension_bytes(),
            CustomPrimaries::ADOBE_RGB.to_cicp_extension_bytes()
        );
        assert_eq!(pc.custom_gamma(), Some(Gamma::ADOBE_RGB));
        // Authoritative CICP: even with Cicp::UNSPECIFIED base + ancillary iCCP,
        // parametric CICP makes CICP authoritative!
        use std::borrow::Cow;
        use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
        let out = imij::codec::DecodeConfig::default()
            .job()
            .decoder(Cow::Borrowed(&file), &[])
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(
            out.info().source_color.color_authority,
            zencodec::color::ColorAuthority::Cicp
        );
    }

    // 2. ACES AP0 (negative y_B), ACEScg, ProPhoto, pure gamma 2.6 & 1.8.
    for (cp, tc, param) in [
        (
            2,
            8,
            ParametricCicp::from_custom_primaries(CustomPrimaries::ACES_AP0),
        ),
        (
            2,
            8,
            ParametricCicp::from_custom_primaries(CustomPrimaries::ACES_CG),
        ),
        (
            2,
            2,
            ParametricCicp::from_custom_primaries(CustomPrimaries::PROPHOTO_RGB)
                .with_custom_gamma(Gamma::GAMMA_1_8),
        ),
        (11, 2, ParametricCicp::from_gamma(Gamma::DCI_2_6)),
    ] {
        let mut info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
        info.set_cicp(Cicp {
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: 0,
            full_range: true,
        });
        info.set_parametric_cicp(Some(param));
        let file = ImiEncoderConfig::default()
            .encode_samples(
                ImageRef::new(&px_rgb, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        let (dec_info, dec_px) = imij::decode(&file).unwrap();
        assert_eq!(dec_px, px_rgb);
        let got = dec_info.parametric_cicp().unwrap();
        if let Some(want_cp) = param.custom_primaries() {
            assert_eq!(
                got.custom_primaries().unwrap().to_cicp_extension_bytes(),
                want_cp.to_cicp_extension_bytes()
            );
        }
        assert_eq!(got.custom_gamma(), param.custom_gamma());
    }

    // 3. HLG rendering (bit 2, TC=18) — both REFERENCE_1000_NIT and custom peak/black/gamma.
    for hlg in [
        HlgRendering::REFERENCE_1000_NIT,
        HlgRendering::new(600.0, 0.05, 1.15).unwrap(),
    ] {
        let mut info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
        info.set_cicp(Cicp::BT2100_HLG);
        info.set_parametric_cicp(Some(ParametricCicp::from_hlg_rendering(hlg)));
        let file = ImiEncoderConfig::default()
            .encode_samples(
                ImageRef::new(&px_rgb, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        let (dec_info, dec_px) = imij::decode(&file).unwrap();
        assert_eq!(dec_px, px_rgb);
        assert_eq!(
            dec_info.parametric_cicp().unwrap().hlg_rendering(),
            Some(hlg)
        );
    }

    // 4. White point (bit 3): XYZ (CP=10, TC=8) with D65/D50/Custom, and Gray (CP=2) with white point.
    for wp in [
        Chromaticity::D65,
        Chromaticity::D50,
        Chromaticity::new(0.33, 0.34).unwrap(),
    ] {
        let mut xyz_info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
        xyz_info.set_cicp(Cicp {
            color_primaries: 10,
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        });
        xyz_info.set_parametric_cicp(Some(ParametricCicp::from_white_point(wp)));
        let file = ImiEncoderConfig::default()
            .encode_samples(
                ImageRef::new(&px_rgb, xyz_info.row_bytes(), &xyz_info),
                &Metadata::default(),
            )
            .unwrap();
        let (dec_info, dec_px) = imij::decode(&file).unwrap();
        assert_eq!(dec_px, px_rgb);
        assert_eq!(
            dec_info
                .parametric_cicp()
                .unwrap()
                .white_point()
                .unwrap()
                .to_wire_bytes(),
            wp.to_wire_bytes()
        );

        let mut gray_info = ImageInfo::new(4, 3, Channels::Gray, SampleType::U8);
        gray_info.set_cicp(Cicp {
            color_primaries: 2,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        });
        gray_info.set_parametric_cicp(Some(ParametricCicp::from_white_point(wp)));
        let gfile = ImiEncoderConfig::default()
            .encode_samples(
                ImageRef::new(&px_gray, gray_info.row_bytes(), &gray_info),
                &Metadata::default(),
            )
            .unwrap();
        let (gdec, gpx) = imij::decode(&gfile).unwrap();
        assert_eq!(gpx, px_gray);
        assert_eq!(
            gdec.parametric_cicp()
                .unwrap()
                .white_point()
                .unwrap()
                .to_wire_bytes(),
            wp.to_wire_bytes()
        );
    }

    // 5. All 7 PerceptualSpace variants on Channels::Perceptual and Channels::PerceptualAlpha.
    for space in [
        PerceptualSpace::Oklch,
        PerceptualSpace::CieLab,
        PerceptualSpace::CieLch,
        PerceptualSpace::Jzazbz,
        PerceptualSpace::Jzczhz,
        PerceptualSpace::Hsl,
        PerceptualSpace::Hsv,
    ] {
        for (ch, px) in [
            (Channels::Perceptual, &px_rgb),
            (Channels::PerceptualAlpha, &px_rgba),
        ] {
            let info = ImageInfo::new(4, 3, ch, SampleType::U8)
                .with_parametric_cicp(ParametricCicp::from_perceptual_space(space));
            let file = ImiEncoderConfig::default()
                .encode_samples(
                    ImageRef::new(px, info.row_bytes(), &info),
                    &Metadata::default(),
                )
                .unwrap();
            let hdr = imij::header(&file).unwrap();
            assert!(hdr.features.contains(Feature::PixelModels));
            assert!(hdr.features.contains(Feature::ParametricCicp));
            let (dec_info, dec_px) = imij::decode(&file).unwrap();
            assert_eq!(dec_px, *px);
            assert_eq!(dec_info.channels(), ch);
            assert_eq!(
                dec_info.parametric_cicp().unwrap().perceptual_space(),
                Some(space)
            );
        }
    }
}

#[test]
fn parametric_cicp_negative_validation() {
    let px = vec![12u8; 4 * 3 * 3];
    let info_rgb = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
    let base_rgb = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, info_rgb.row_bytes(), &info_rgb),
            &Metadata::default(),
        )
        .unwrap();

    // 1. Missing Feature::ParametricCicp gate -> Corrupt.
    let mut adobe_info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
    adobe_info.set_cicp(Cicp::UNSPECIFIED);
    adobe_info.set_parametric_cicp(Some(ParametricCicp::from_custom_primaries(
        CustomPrimaries::ADOBE_RGB,
    )));
    let adobe_file = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, adobe_info.row_bytes(), &adobe_info),
            &Metadata::default(),
        )
        .unwrap();
    let hdr_bits = imij::header(&adobe_file).unwrap().features.bits();
    let feat_bit = 1u64 << imij::Feature::ParametricCicp.id();
    let stripped_feat = patch_header_record(&adobe_file, 999, None, Some(hdr_bits & !feat_bit));
    assert!(matches!(
        imij::header(&stripped_feat).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    let with_feat37 = Some(hdr_bits | feat_bit);
    // 2. flags == 0 -> Corrupt.
    let bad_empty = patch_header_record(&base_rgb, 31, Some(&[0]), with_feat37);
    assert!(matches!(
        imij::header(&bad_empty).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 3. Unknown flag bit (0x20) -> Unsupported.
    let bad_flag = patch_header_record(&base_rgb, 31, Some(&[0x20]), with_feat37);
    assert!(matches!(
        imij::header(&bad_flag).map_err(|err| err.decompose().0),
        Err(Error::Unsupported(_))
    ));

    // 4. Trailing bytes -> Corrupt.
    let mut gamma_payload = vec![0x02];
    gamma_payload.extend_from_slice(&2.2f32.to_be_bytes());
    gamma_payload.push(0x00); // trailing byte
    let mut tc2_info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
    let mut cicp = tc2_info.cicp();
    cicp.transfer_characteristics = 2;
    tc2_info.set_cicp(cicp);
    let tc2_file = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, tc2_info.row_bytes(), &tc2_info),
            &Metadata::default(),
        )
        .unwrap();
    let bad_trail = patch_header_record(&tc2_file, 31, Some(&gamma_payload), with_feat37);
    assert!(matches!(
        imij::header(&bad_trail).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 5. Mutual exclusions: bit0 + bit3, bit1 + bit2, bit4 + bit0 -> Corrupt.
    let mut b0_b3 = vec![0x01 | 0x08];
    b0_b3.extend_from_slice(&CustomPrimaries::ADOBE_RGB.to_cicp_extension_bytes());
    b0_b3.extend_from_slice(&Chromaticity::D65.to_wire_bytes());
    assert!(matches!(
        imij::header(&patch_header_record(
            &adobe_file,
            31,
            Some(&b0_b3),
            with_feat37
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
    let mut b1_b2 = vec![0x02 | 0x04];
    b1_b2.extend_from_slice(&2.2f32.to_be_bytes());
    b1_b2.extend_from_slice(&HlgRendering::REFERENCE_1000_NIT.to_wire_bytes());
    assert!(matches!(
        imij::header(&patch_header_record(
            &adobe_file,
            31,
            Some(&b1_b2),
            with_feat37
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 6. custom_primaries requires CP == 2; custom_gamma requires TC == 2; hlg requires TC == 18.
    let mut cp_rec = vec![0x01];
    cp_rec.extend_from_slice(&CustomPrimaries::ADOBE_RGB.to_cicp_extension_bytes());
    assert!(matches!(
        imij::header(&patch_header_record(
            &base_rgb,
            31,
            Some(&cp_rec),
            with_feat37
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
    let mut g_rec = vec![0x02];
    g_rec.extend_from_slice(&2.2f32.to_be_bytes());
    assert!(matches!(
        imij::header(&patch_header_record(
            &base_rgb,
            31,
            Some(&g_rec),
            with_feat37
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
    let mut hlg_rec = vec![0x04];
    hlg_rec.extend_from_slice(&HlgRendering::REFERENCE_1000_NIT.to_wire_bytes());
    assert!(matches!(
        imij::header(&patch_header_record(
            &base_rgb,
            31,
            Some(&hlg_rec),
            with_feat37
        ))
        .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 7. Invalid HLG black_nits = -0.0, black_nits > 0.01*peak, gamma out of [0.5, 3.0].
    assert!(HlgRendering::new(1000.0, -0.0, 1.2).is_none());
    assert!(HlgRendering::new(1000.0, 10.1, 1.2).is_none());
    assert!(HlgRendering::new(1000.0, 0.0, 0.49).is_none());
    assert!(HlgRendering::new(1000.0, 0.0, 3.01).is_none());
    assert!(HlgRendering::new(0.0, 0.0, 1.2).is_none());
    // Invalid Gamma & collinear/degenerate CustomPrimaries & non-physical Chromaticity.
    assert!(Gamma::new(0.0).is_none());
    assert!(Gamma::new(-1.0).is_none());
    assert!(Gamma::new(100.1).is_none());
    assert!(Gamma::new(f32::NAN).is_none());
    assert!(CustomPrimaries::new((0.5, 0.5), (0.5, 0.5), (0.5, 0.5), (0.3127, 0.3290)).is_none());
    assert!(Chromaticity::new(0.6, 0.5).is_none());
    assert!(Chromaticity::new(0.0, 0.3).is_none());

    // 8. Unknown PerceptualSpace (> 6) -> Unsupported.
    let p_info = ImageInfo::new(4, 3, Channels::Perceptual, SampleType::U8).with_parametric_cicp(
        ParametricCicp::from_perceptual_space(PerceptualSpace::Oklch),
    );
    let p_file = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, p_info.row_bytes(), &p_info),
            &Metadata::default(),
        )
        .unwrap();
    let p_bits = imij::header(&p_file).unwrap().features.bits();
    let bad_ps = patch_header_record(&p_file, 31, Some(&[0x10, 7]), Some(p_bits));
    assert!(matches!(
        imij::header(&bad_ps).map_err(|err| err.decompose().0),
        Err(Error::Unsupported("unknown perceptual color space"))
    ));
    // Perceptual channels without HEADER_PARAMETRIC_CICP -> Corrupt.
    let missing_ps = patch_header_record(&p_file, 31, None, Some(p_bits));
    assert!(matches!(
        imij::header(&missing_ps).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    // 9. Scalar/Cmyk/Oklab reject HEADER_PARAMETRIC_CICP.
    let s_info = ImageInfo::new(4, 3, Channels::Scalar, SampleType::U8)
        .with_parametric_cicp(ParametricCicp::from_gamma(Gamma::GAMMA_2_2));
    assert!(matches!(
        ImiEncoderConfig::default()
            .encode_samples(
                ImageRef::new(&[0u8; 12], s_info.row_bytes(), &s_info),
                &Metadata::default(),
            )
            .map_err(|err| err.decompose().0),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn gain_map_and_planeset_parametric_cicp_parity() {
    let px = vec![33u8; 4 * 3 * 3];
    let base_info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);
    let gm_img = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, base_info.row_bytes(), &base_info),
            &Metadata::default(),
        )
        .unwrap();
    let params = GainMapMetadata::new(
        GainMapChannels::Shared(
            GainMapComponent::new(
                zenpixels::SignedFraction::ZERO,
                zenpixels::SignedFraction::try_new(2, 1).unwrap(),
                zenpixels::UnsignedFraction::ONE,
                zenpixels::SignedFraction::ONE_64TH,
                zenpixels::SignedFraction::ONE_64TH,
            )
            .unwrap(),
        ),
        zenpixels::UnsignedFraction::ZERO,
        zenpixels::UnsignedFraction::try_new(2, 1).unwrap(),
        GainMapColorSpace::Base,
    )
    .unwrap();
    let alt_param = ParametricCicp::from_custom_primaries(CustomPrimaries::ACES_AP0);
    let meta = {
        let mut _m = Metadata::default();
        _m.set_gain_map(Some(GainMap {
            params: params.clone(),
            alt_cicp: Some(Cicp {
                color_primaries: 2,
                transfer_characteristics: 8,
                matrix_coefficients: 0,
                full_range: true,
            }),
            alt_parametric_cicp: Some(alt_param),
            alt_icc: Some(vec![1, 2, 3, 4]),
            image: gm_img.clone(),
        }));
        _m
    };
    let encoded = ImiEncoderConfig::default()
        .encode_samples(ImageRef::new(&px, base_info.row_bytes(), &base_info), &meta)
        .unwrap();
    let (_, probed_meta) = imij::probe(&encoded).unwrap();
    let gm = probed_meta.gain_map().unwrap();
    assert_eq!(
        gm.alt_parametric_cicp
            .unwrap()
            .custom_primaries()
            .unwrap()
            .to_cicp_extension_bytes(),
        CustomPrimaries::ACES_AP0.to_cicp_extension_bytes()
    );
    assert_eq!(gm.alt_icc.as_deref(), Some(&[1u8, 2, 3, 4][..]));

    #[cfg(feature = "std")]
    let validate = |bytes: &[u8]| {
        imij::validation::validate(
            &mut imij::planes::SliceReader::new(bytes),
            &mut std::io::Cursor::new(Vec::new()),
            &imij::validation::ValidationLimits::default(),
        )
    };
    #[cfg(feature = "std")]
    assert_eq!(validate(&encoded).unwrap().images, 2);

    // gMAP bit 2 without bit 0 -> Corrupt.
    let (head, mut chunks) = common::parts(&encoded);
    let gmap_chunk = chunks.iter_mut().find(|(t, _)| t == b"gMAP").unwrap();
    // Construct a minimal gMAP with version 0, valid params, flags = 0x04 (bit 2 without bit 0).
    let meta_bin = zenmeta::gainmap::serialize_iso21496_metadata(
        &params,
        zenmeta::gainmap::Iso21496Format::JxlJhgm,
    )
    .unwrap();
    let mut bad_gmap = vec![0u8];
    put_varint(&mut bad_gmap, meta_bin.len() as u64);
    bad_gmap.extend_from_slice(&meta_bin);
    put_varint(&mut bad_gmap, 0x04);
    bad_gmap.extend_from_slice(&gm_img);
    gmap_chunk.1 = bad_gmap;
    let bad_file = common::join(&head, &chunks, false);
    assert!(matches!(
        imij::probe(&bad_file).map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));

    #[cfg(feature = "std")]
    assert!(matches!(validate(&bad_file), Err(Error::Corrupt(_))));

    // PlaneSet per-plane parametric_cicp + YCbCr-role planes with MC != 0.
    let mut pb = imij::planes::PlaneSetBuilder::new(&gm_img).unwrap();
    let y_cicp = Cicp {
        color_primaries: 2,
        transfer_characteristics: 18,
        matrix_coefficients: 9,
        full_range: true,
    };
    let hlg_param = ParametricCicp::from_custom_primaries(CustomPrimaries::PROPHOTO_RGB)
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT);
    let y_id = pb
        .add_plane(
            imij::planes::PlaneDescriptor::new("Y", SampleType::U8)
                .with_role(imij::planes::PlaneRole::Luma)
                .with_cicp(y_cicp)
                .with_parametric_cicp(hlg_param),
        )
        .unwrap();
    let cb_id = pb
        .add_plane(
            imij::planes::PlaneDescriptor::new("Cb", SampleType::U8)
                .with_role(imij::planes::PlaneRole::ChromaCb)
                .with_cicp(y_cicp),
        )
        .unwrap();
    let cr_id = pb
        .add_plane(
            imij::planes::PlaneDescriptor::new("Cr", SampleType::U8)
                .with_role(imij::planes::PlaneRole::ChromaCr)
                .with_cicp(y_cicp),
        )
        .unwrap();
    let level = imij::planes::LevelDescriptor::new(4, 4, 4, 4);
    pb.add_level(
        y_id,
        level.clone(),
        &[7u8; 16],
        4,
        ImiEncoderConfig::default(),
    )
    .unwrap();
    pb.add_level(
        cb_id,
        level.clone(),
        &[128u8; 16],
        4,
        ImiEncoderConfig::default(),
    )
    .unwrap();
    pb.add_level(cr_id, level, &[128u8; 16], 4, ImiEncoderConfig::default())
        .unwrap();
    let pset = pb.finish().unwrap();
    let mut reader = imij::planes::PlaneSetReader::open(
        imij::planes::SliceReader::new(&pset),
        imij::planes::PlaneSetLimits::default(),
    )
    .unwrap();
    let y_plane = &reader.planes()[0];
    assert_eq!(y_plane.cicp(), y_cicp);
    assert_eq!(
        y_plane
            .parametric_cicp()
            .unwrap()
            .custom_primaries()
            .unwrap()
            .to_cicp_extension_bytes(),
        CustomPrimaries::PROPHOTO_RGB.to_cicp_extension_bytes()
    );
    assert_eq!(
        y_plane.parametric_cicp().unwrap().hlg_rendering(),
        Some(HlgRendering::REFERENCE_1000_NIT)
    );
    let mut out = [0u8; 16];
    reader
        .decode_region(y_id, 0, imij::planes::Rect::new(0, 0, 4, 4), &mut out, 4)
        .unwrap();
    assert_eq!(out, [7u8; 16]);
}

#[test]
fn header_resource_hint_roundtrip_admission_and_anti_deception() {
    let px = vec![9u8; 4 * 3 * 3];
    let info = ImageInfo::new(4, 3, Channels::Rgb, SampleType::U8);

    // 1. Round-trip all 4 flag bits cleanly (WebCompact fits default probe; Extended triggers O(1) TooLarge).
    let compact_hint = ResourceHint::new()
        .with_total_metadata_raw_bytes(1024)
        .with_max_single_metadata_raw_bytes(512)
        .with_max_cbor_depth(16)
        .with_profile_tier(ResourceProfileTier::WebCompact);
    let compact_file = ImiEncoderConfig::default()
        .encode_samples(ImageRef::new(&px, info.row_bytes(), &info), &{
            let mut _m = Metadata::default();
            _m.set_icc(Some(vec![1u8; 128]));
            _m.set_resource_hint(Some(compact_hint));
            _m
        })
        .unwrap();
    assert_eq!(
        imij::header(&compact_file).unwrap().resource_hint,
        Some(compact_hint)
    );
    assert_eq!(
        imij::probe(&compact_file).unwrap().1.resource_hint(),
        Some(compact_hint)
    );

    let hint = ResourceHint::new()
        .with_total_metadata_raw_bytes(20 << 20)
        .with_max_single_metadata_raw_bytes(18 << 20)
        .with_max_cbor_depth(48)
        .with_profile_tier(ResourceProfileTier::Extended);
    let meta = {
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![1u8; 128]));
        _m.set_resource_hint(Some(hint));
        _m
    };
    let file = ImiEncoderConfig::default()
        .encode_samples(ImageRef::new(&px, info.row_bytes(), &info), &meta)
        .unwrap();
    let hdr = imij::header(&file).unwrap();
    assert_eq!(hdr.resource_hint, Some(hint));
    // Default probe uses WebUntrusted 16 MiB budget -> O(1) TooLarge!
    assert_eq!(imij::probe(&file), Err(Error::TooLarge.into()));
    assert_eq!(
        imij::probe_indexed_nested(&file, &hdr),
        Err(Error::TooLarge)
    );

    // 2. O(1) header-time Error::TooLarge under WebUntrusted, passes under LocalTrusted / Unbounded.
    let mut web_session = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::WebUntrusted),
    );
    assert_eq!(web_session.decode(&file), Err(Error::TooLarge.into()));
    // Verify O(1) rejection happened before reading any metadata chunk!
    assert_eq!(web_session.usage().chunks, 0);
    assert_eq!(web_session.usage().metadata_bytes, 0);

    let mut local_session = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::LocalTrusted),
    );
    let (_, dec_px) = local_session.decode(&file).unwrap();
    assert_eq!(dec_px, px);

    let mut unbounded_session = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::Unbounded),
    );
    assert_eq!(unbounded_session.decode(&file).unwrap().1, px);

    // Custom MetadataLimits with tighter CBOR depth rejects in O(1) with TooLarge.
    let mut cbor_session = DecodeSession::new(DecodePolicy::default().with_metadata_limits(
        MetadataLimits::from_profile(SecurityProfile::LocalTrusted).with_max_cbor_depth(16),
    ));
    assert_eq!(cbor_session.decode(&file), Err(Error::TooLarge.into()));
    assert_eq!(cbor_session.usage().chunks, 0);

    // 3. Anti-deception: understated total_metadata_raw_bytes -> Error::Corrupt!
    let deceptive_total = {
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![7u8; 256]));
        _m.set_resource_hint(Some(ResourceHint::new().with_total_metadata_raw_bytes(100)));
        _m
    };
    let deceptive_file = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, info.row_bytes(), &info),
            &deceptive_total,
        )
        .unwrap();
    assert!(matches!(
        imij::decode(&deceptive_file).map_err(|err| err.decompose().0),
        Err(Error::Corrupt("metadata exceeds header resource hint"))
    ));
    assert!(matches!(
        imij::probe_indexed_nested(&deceptive_file, &hdr),
        Err(Error::Corrupt("metadata exceeds header resource hint"))
    ));
    let mut sess = DecodeSession::new(
        DecodePolicy::default().with_security_profile(SecurityProfile::Unbounded),
    );
    assert!(matches!(
        sess.decode(&deceptive_file)
            .map_err(|err| err.decompose().0),
        Err(Error::Corrupt("metadata exceeds header resource hint"))
    ));

    // Anti-deception: understated max_single_metadata_raw_bytes -> Error::Corrupt!
    let deceptive_single = {
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![7u8; 200]));
        _m.set_resource_hint(Some(
            ResourceHint::new()
                .with_total_metadata_raw_bytes(500)
                .with_max_single_metadata_raw_bytes(100),
        ));
        _m
    };
    let deceptive_single_file = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, info.row_bytes(), &info),
            &deceptive_single,
        )
        .unwrap();
    assert!(matches!(
        imij::decode(&deceptive_single_file).map_err(|err| err.decompose().0),
        Err(Error::Corrupt("metadata exceeds header resource hint"))
    ));

    // Anti-deception: understated max_cbor_depth on sMDT CBOR chunk -> Error::Corrupt!
    // Build a depth-4 nested deterministic CBOR array: [[[[0]]]] = [0x81, 0x81, 0x81, 0x81, 0x00].
    let mut smdt_payload = Vec::new();
    smdt_payload.push(1); // sMDT version 1
    smdt_payload.push(2); // format = Cbor
    smdt_payload.push(4); // schema len = 4
    smdt_payload.extend_from_slice(b"test");
    smdt_payload.push(0); // instance_key_len = 0 (None)
    smdt_payload.push(0); // metadata_pack mode 0 (raw)
    smdt_payload.push(5); // metadata_pack decoded_len = 5
    smdt_payload.extend_from_slice(&[0x81, 0x81, 0x81, 0x81, 0x00]);
    let smdt_meta = {
        let mut _m = Metadata::default();
        _m.set_resource_hint(Some(ResourceHint::new().with_max_cbor_depth(2)));
        _m.set_chunks(vec![imij::Chunk {
            tag: *b"sMDT",
            data: smdt_payload.clone(),
        }]);
        _m
    };
    let bad_cbor_file = ImiEncoderConfig::default()
        .encode_samples(ImageRef::new(&px, info.row_bytes(), &info), &smdt_meta)
        .unwrap();
    assert!(matches!(
        imij::decode(&bad_cbor_file).map_err(|err| err.decompose().0),
        Err(Error::Corrupt("metadata exceeds header resource hint"))
    ));
    assert!(matches!(
        imij::probe_indexed_nested(&bad_cbor_file, &hdr),
        Err(Error::Corrupt("metadata exceeds header resource hint"))
    ));
    // Truthful max_cbor_depth = 4 passes cleanly.
    let ok_cbor_meta = {
        let mut _m = Metadata::default();
        _m.set_resource_hint(Some(ResourceHint::new().with_max_cbor_depth(4)));
        _m.set_chunks(vec![imij::Chunk {
            tag: *b"sMDT",
            data: smdt_payload,
        }]);
        _m
    };
    let ok_cbor_file = ImiEncoderConfig::default()
        .encode_samples(ImageRef::new(&px, info.row_bytes(), &info), &ok_cbor_meta)
        .unwrap();
    assert_eq!(imij::decode(&ok_cbor_file).unwrap().1, px);

    // 4. Negative wire syntax for HEADER_RESOURCE_HINT = 8:
    let plain = ImiEncoderConfig::default()
        .encode_samples(
            ImageRef::new(&px, info.row_bytes(), &info),
            &Metadata::default(),
        )
        .unwrap();
    // flags == 0 -> Corrupt.
    assert!(matches!(
        imij::header(&patch_header_record(&plain, 8, Some(&[0]), None))
            .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
    // flags & !0x0F != 0 -> Unsupported.
    assert!(matches!(
        imij::header(&patch_header_record(&plain, 8, Some(&[0x10]), None))
            .map_err(|err| err.decompose().0),
        Err(Error::Unsupported(_))
    ));
    // profile_tier > 2 -> Unsupported.
    assert!(matches!(
        imij::header(&patch_header_record(&plain, 8, Some(&[0x08, 3]), None))
            .map_err(|err| err.decompose().0),
        Err(Error::Unsupported(_))
    ));
    // Trailing byte -> Corrupt.
    assert!(matches!(
        imij::header(&patch_header_record(&plain, 8, Some(&[0x08, 0, 0]), None))
            .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
    // max_single > total -> Corrupt.
    assert!(matches!(
        imij::header(&patch_header_record(&plain, 8, Some(&[0x03, 10, 20]), None))
            .map_err(|err| err.decompose().0),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn indexed_summary_applies_hint_before_fetching_metadata() {
    let info = ImageInfo::new(4, 3, Channels::Gray, SampleType::U8);
    let hint = ResourceHint::new().with_total_metadata_raw_bytes(4096);
    let mut meta = Metadata::default().with_resource_hint(hint);
    meta.set_icc(Some(vec![1; 128]));
    let file = ImiEncoderConfig::lossless()
        .encode_samples(ImageRef::packed(&[9; 12], &info), &meta)
        .unwrap();
    let outer = imij::header(&file).unwrap();
    let probe = |source: &[u8], max| {
        imij::probe_indexed_nested_summary(
            &mut imij::planes::SliceReader::new(source),
            file.len() as u64,
            &[],
            &outer,
            imij::IndexedMetadataQuery::default(),
            DecodePolicy::default().with_max_metadata_bytes(max),
        )
    };
    let header = file
        .windows(4)
        .position(|w| w == b"iCCP" || w == b"mCMP")
        .unwrap();
    assert!(matches!(probe(&file[..header], 4095), Err(Error::TooLarge)));
    assert_eq!(probe(&file, 4096).unwrap().info, info);
}
