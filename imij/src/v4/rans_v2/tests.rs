use super::*;
use crate::predict::{
    scalar::unpredict_row_u8 as unpredict_row_scalar_u8,
    unpredict_rgb_u8 as unpredict_rgb_dispatch_u8, unpredict_row_u8 as unpredict_row_dispatch_u8,
};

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
        RansV2Config::l1_compact(),
        RansV2Config::balanced_for(Channels::Rgb),
        RansV2Config::max_ratio_for(Channels::Rgb),
        RansV2Config {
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
            let file = encode_lossless_rans_v2(
                ImageRef::packed(&rgb, &info),
                &Metadata::default(),
                cfg,
                2,
                &NoPulse,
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
    let gfile = encode_lossless_rans_v2(
        ImageRef::packed(&gray, &ginfo),
        &Metadata::default(),
        RansV2Config::balanced_for(Channels::Rgb),
        2,
        &NoPulse,
    )
    .unwrap();
    encoded.push((
        w,
        h,
        Channels::Gray,
        RansV2Config::balanced_for(Channels::Rgb),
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
    let afile = encode_lossless_rans_v2(
        ImageRef::packed(&rgba, &ainfo),
        &Metadata::default(),
        RansV2Config::l1_compact(),
        2,
        &NoPulse,
    )
    .unwrap();
    encoded.push((
        w,
        h,
        Channels::Rgba,
        RansV2Config::l1_compact(),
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

#[test]
fn hybrid_rans_ctx_zstd_v4_roundtrip_threaded_and_region() {
    let (w, h) = (128, 128);
    let rgb = synthetic_rgb(w, h);
    let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
    let file = encode_lossless_hybrid_rans_v2_zstd(
        ImageRef::packed(&rgb, &info),
        &Metadata::default(),
        RansV2Config::balanced_for(Channels::Rgb),
        2,
        crate::v4::zstd_filter::ZstdFilterProfile::Full,
        6,
        &NoPulse,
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
    let valid = encode_lossless_rans_v2(
        ImageRef::packed(&rgb, &info),
        &Metadata::default(),
        RansV2Config::l1_compact(),
        1,
        &NoPulse,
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
        assert!(RansV2Header::parse(&mut r, 3).is_err());
    }

    // Invalid config rejected at encode time.
    let bad_cfg = RansV2Config {
        log_m: 10,
        ..RansV2Config::l1_compact()
    };
    assert!(
        encode_lossless_rans_v2(
            ImageRef::packed(&rgb, &info),
            &Metadata::default(),
            bad_cfg,
            1,
            &NoPulse,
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
    let auto_file = encode_lossless_hybrid_rans_v2_zstd(
        img,
        &Metadata::default(),
        RansV2Config::balanced_for(Channels::Rgb),
        2,
        crate::v4::zstd_filter::ZstdFilterProfile::Full,
        6,
        &NoPulse,
    )
    .unwrap();
    let (_, auto_got) = crate::decode(&auto_file).unwrap();
    assert_eq!(auto_got, rgb);

    // 2. Explicit 3-way file containing all 3 stripe tags (0, 1, 2) in one container
    let imi_enc = crate::ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .with_threads(2);
    let lowered = match imi_enc.lower() {
        crate::config::Lowered::Lossless(c) => c,
        _ => unreachable!(),
    };
    let (raw_head, imi_units) =
        crate::v1::encode_v4_parts_for_hybrid(&rgb, w * 3, &info, &lowered, &NoPulse).unwrap();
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
        encode::encode_parts_rects(img, RansV2Config::l1_compact(), &rects, 2, &NoPulse).unwrap();

    let mut units = Vec::with_capacity(rects.len());
    let mut imi_only = Vec::new();
    for (i, &(x0, y0, gw, gh)) in rects.iter().enumerate() {
        match i % 3 {
            0 => {
                imi_only.push(imi_units[i].clone());
                units.push(crate::v4::zstd_filter::prefix_tag(
                    crate::v4::GROUP_TAG_BASELINE,
                    &imi_units[i],
                ));
            }
            1 => {
                units.push(crate::v4::zstd_filter::prefix_tag(
                    crate::v4::GROUP_TAG_RANS_V2,
                    &rans_units[i],
                ));
            }
            _ => {
                let (_, zu) = crate::v4::zstd_filter::select_group_candidate_rect(
                    &rgb[y0 * (w * 3) + x0 * 3..],
                    w * 3,
                    gw,
                    gh,
                    Channels::Rgb,
                    SampleType::U8,
                    crate::v4::zstd_filter::ZstdFilterProfile::Full,
                    6,
                    &NoPulse,
                )
                .unwrap();
                units.push(crate::v4::zstd_filter::prefix_tag(
                    crate::v4::GROUP_TAG_ZSTD,
                    &zu,
                ));
            }
        }
    }
    let present = base_present | crate::v1::H_RANS_V2 | crate::v1::H_ZSTD_GROUPS;
    let mut head = Vec::new();
    put_varint(&mut head, present);
    head.extend_from_slice(head_tail);
    head.extend_from_slice(&rans_hdr);
    let features =
        crate::v1::head_features(&info, &head).union(crate::v1::stripes_features(&imi_only));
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
    let hdr = crate::header(&forced_3way).unwrap();
    assert!(hdr.features.contains(crate::Feature::RansV2));
    assert!(hdr.features.contains(crate::Feature::ZstdGroups));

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

    // Negative test: reserved group tag byte (3..=255) must fail cleanly.
    for reserved in [3u8, 4, 255] {
        let mut bad_units = units.clone();
        bad_units[1][0] = reserved;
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
        assert!(crate::decode(&bad_file).is_err(), "tag {reserved}");
    }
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
                unpredict_row_scalar_u8::<true>(
                    pred,
                    lw,
                    row,
                    &widths,
                    &res,
                    &prev_px,
                    &mut got_scalar,
                );
                unpredict_row_dispatch_u8::<true>(
                    pred,
                    lw,
                    row,
                    &widths,
                    &res,
                    &prev_px,
                    &mut got_simd,
                );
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
                    unpredict_row_scalar_u8::<true>(
                        preds[c], lw, row, &widths, &res3[c], &prev3[c], &mut sc[c],
                    );
                }
                let [s0, s1, s2] = &mut sm;
                unpredict_rgb_dispatch_u8::<true>(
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

#[test]
fn channel_presets_keep_the_intended_decode_table_sizes() {
    for channels in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
        let balanced = RansV2Config::balanced_for(channels);
        let max = RansV2Config::max_ratio_for(channels);
        let bytes = |cfg: RansV2Config| usize::from(cfg.nctx) * (4 << cfg.log_m);
        assert_eq!(bytes(balanced), 16 << 10);
        assert_eq!(balanced.rans_gain_permille, 8);
        assert_eq!(bytes(max), 32 << 10);
        assert_eq!(max.rans_gain_permille, 0);
    }
}

#[test]
fn full_hybrid_cannot_exceed_untagged_baseline() {
    use crate::v4::zstd_filter::ZstdFilterProfile;
    let meta = Metadata::default();
    for (w, h) in [(1, 1), (9, 3), (83, 137)] {
        let (row, stride) = (w * 4, w * 4 + 7);
        let mut padded = vec![0xb7; (h - 1) * stride + row];
        let mut rng = 42u32;
        for y in 0..h {
            for (x, byte) in padded[y * stride..][..row].iter_mut().enumerate() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                *byte = if y >= 64 && x % 4 < 3 {
                    (x / 12) as u8
                } else {
                    rng as u8
                };
            }
        }
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgba, SampleType::U8);
        let img = ImageRef::new(&padded, stride, &info);
        let baseline = crate::ImiEncoderConfig::lossless()
            .tune_lossless(|t| {
                t.allow_rans_v2 = false;
                t.allow_zstd_groups = false;
            })
            .encode_samples(img, &meta)
            .unwrap();
        for config in [
            RansV2Config::balanced_for(Channels::Rgba),
            RansV2Config::max_ratio_for(Channels::Rgba),
        ] {
            let file = encode_lossless_hybrid_rans_v2_zstd(
                img,
                &meta,
                config,
                2,
                ZstdFilterProfile::Full,
                1,
                &NoPulse,
            )
            .unwrap();
            assert!(
                file.len() <= baseline.len(),
                "{w}x{h}: {} > {}",
                file.len(),
                baseline.len()
            );
            let expected: Vec<u8> = padded
                .chunks(stride)
                .flat_map(|bytes| bytes[..row].iter().copied())
                .collect();
            assert_eq!(crate::decode(&file).unwrap().1, expected);
            #[cfg(feature = "std")]
            {
                let mut out = vec![0xb7; padded.len()];
                crate::decode_into_threads(&file, &mut out, stride, 2).unwrap();
                assert_eq!(out, padded);
            }
        }
    }
}

#[test]
fn rgba_zero_run_and_all_decor_modes_match_across_simd_permutations() {
    let meta = Metadata::default();
    let cfg = RansV2Config {
        stripe_rows: 32,
        ..RansV2Config::balanced_for(Channels::Rgba)
    };
    for &(w, h) in &[
        (1usize, 1usize),
        (15, 2),
        (16, 17),
        (17, 19),
        (31, 33),
        (65, 65),
        (257, 70),
    ] {
        // RGBA8 with alternating constant-opaque (alpha_all_zero) bands,
        // constant-transparent bands, and semi-transparent alpha edges.
        let mut rgba = Vec::with_capacity(w * h * 4);
        let mut s = (w as u32 * 997) ^ (h as u32 * 313) ^ 0x045d_9f3b_u32;
        for y in 0..h {
            let band = (y / 8) % 4;
            for x in 0..w {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let g = ((x * 3 + y * 5 + ((s >> 26) as usize & 7)) & 255) as u8;
                let r = g.wrapping_add(((x ^ y) & 15) as u8);
                let b = g.wrapping_sub(((x + y * 2) & 15) as u8);
                let a = match band {
                    0 => 255,
                    1 => 0,
                    2 => {
                        if x < w / 3 || x > (2 * w) / 3 {
                            255
                        } else {
                            ((x * 7 + y * 11 + ((s >> 24) as usize & 31)) & 255) as u8
                        }
                    }
                    _ => ((s >> 24) & 255) as u8,
                };
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgba, SampleType::U8);
        let file =
            encode_lossless_rans_v2(ImageRef::new(&rgba, w * 4, &info), &meta, cfg, 1, &NoPulse)
                .unwrap();

        let gray: Vec<u8> = rgba.as_chunks::<4>().0.iter().map(|p| p[1]).collect();
        let ginfo = ImageInfo::new(w as u32, h as u32, Channels::Gray, SampleType::U8);
        let gfile = encode_lossless_rans_v2(
            ImageRef::new(&gray, w, &ginfo),
            &meta,
            RansV2Config::balanced_for(Channels::Gray),
            1,
            &NoPulse,
        )
        .unwrap();

        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let rinfo = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        let rfile = encode_lossless_rans_v2(
            ImageRef::new(&rgb, w * 3, &rinfo),
            &meta,
            RansV2Config::balanced_for(Channels::Rgb),
            1,
            &NoPulse,
        )
        .unwrap();

        let _report = archmage::testing::for_each_token_permutation(
            archmage::testing::CompileTimePolicy::Warn,
            |perm| {
                let (_, dec_rgba) = crate::decode(&file).unwrap();
                assert_eq!(dec_rgba, rgba, "rgba {w}x{h} perm={perm:?}");
                let (_, dec_rgb) = crate::decode(&rfile).unwrap();
                assert_eq!(dec_rgb, rgb, "rgb {w}x{h} perm={perm:?}");
                let (_, dec_gray) = crate::decode(&gfile).unwrap();
                assert_eq!(dec_gray, gray, "gray {w}x{h} perm={perm:?}");

                let pstride = w * 4 + 17;
                let mut padded = vec![0x55u8; pstride * h];
                crate::decode_into(&file, &mut padded, pstride).unwrap();
                for y in 0..h {
                    assert_eq!(
                        &padded[y * pstride..y * pstride + w * 4],
                        &rgba[y * w * 4..(y + 1) * w * 4],
                        "rgba padded {w}x{h} y={y} perm={perm:?}"
                    );
                }
            },
        );
    }
}

#[test]
fn rans_ctx_v2_rejects_bad_terminal_lane_state() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    // Single-symbol (freq == M, nb == 0, n_words == 0) stripes preserve every bit
    // of each lane's state across decode: flipping one bit of an initial state
    // leaves wp == n_words and run == 0 intact, so rejection proves the strict
    // terminal `states[s].x[l] == RANS_L` check fired.
    let cfg = RansV2Config {
        log_m: 8,
        nctx: 4,
        k_low: 5,
        buckets: 1,
        stripe_rows: 64,
        rans_gain_permille: 0,
    };

    for &(w, h, ch, target_slot, target_lane) in &[
        (7usize, 2usize, Channels::Gray, 0usize, 6usize),
        (16, 2, Channels::Gray, 0, 0),
        (16, 2, Channels::Gray, 0, 15),
        (64, 4, Channels::Rgb, 0, 0),
        (64, 4, Channels::Rgb, 2, 15),
    ] {
        let nch = ch.count();
        let (_, _, active) = lane_widths(w);
        let pixels = vec![0u8; w * h * nch];
        let info = ImageInfo::new(w as u32, h as u32, ch, SampleType::U8);
        let (hdr_bytes, units) = encode::encode_parts_rects(
            ImageRef::packed(&pixels, &info),
            cfg,
            &[(0, 0, w, h)],
            1,
            &NoPulse,
        )
        .unwrap();
        let mut hr = ByteReader::new(&hdr_bytes);
        let hlen = hr.var_usize().unwrap();
        let mut hp = ByteReader::new(hr.bytes(hlen).unwrap());
        let hdr = RansV2Header::parse(&mut hp, nch).unwrap();
        assert_eq!(hp.remaining(), 0);
        assert_eq!(hr.remaining(), 0);
        let valid = &units[0];

        // Locate target_slot's initial lane states inside the stripe payload.
        let mut r = ByteReader::new(valid);
        let _bucket_sel = r.u8().unwrap();
        let decor = r.u8().unwrap();
        assert_ne!(decor, DECOR_ADAPT_PIX);
        let pred_bytes = h.saturating_sub(1).div_ceil(2);
        for _ in 0..nch {
            let _ = r.bytes(pred_bytes).unwrap();
        }
        let mut flip_off = None;
        for s in 0..nch {
            let init_off = r.pos;
            let init_raw = r.bytes(active * 4).unwrap();
            let nw = r.var_usize().unwrap();
            assert_eq!(
                nw, 0,
                "expected 0-word single-symbol stripe for {w}x{h} {ch:?}"
            );
            let _ = r.bytes(nw * 2).unwrap();
            if s == target_slot {
                let off = init_off + target_lane * 4;
                let state =
                    u32::from_le_bytes(init_raw[target_lane * 4..][..4].try_into().unwrap());
                assert_eq!(state, RANS_L);
                flip_off = Some(off);
            }
        }
        let flip_off = flip_off.unwrap();

        let mut bad = valid.clone();
        // RANS_L (0x0001_0000) -> 0x0001_0001: still >= RANS_L, still consumes 0 words
        // and finishes with run == 0, leaving terminal x[target_lane] == RANS_L + 1.
        bad[flip_off] ^= 1;

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let mut scratch = RansV2Scratch::default();
            let mut out = vec![0xaa; pixels.len()];
            decode_stripe(
                &hdr,
                (w, h),
                ch,
                valid,
                &mut out,
                w * nch,
                &mut scratch,
                &mut || Ok(()),
            )
            .unwrap_or_else(|e| panic!("valid {w}x{h} {ch:?} {perm}: {e}"));
            assert_eq!(out, pixels);

            let err = decode_stripe(
                &hdr,
                (w, h),
                ch,
                &bad,
                &mut out,
                w * nch,
                &mut scratch,
                &mut || Ok(()),
            );
            assert!(
                err.is_err(),
                "expected terminal-state rejection for {w}x{h} {ch:?} slot={target_slot} lane={target_lane} {perm}"
            );
        });
        assert!(report.permutations_run >= 1);
    }
}
