use super::*;
use crate::ByteReader;
use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use how_far::NoPulse;

use rowmix::*;

#[test]
fn med_matches_clamped_gradient_for_all_byte_neighbors() {
    for w in 0..=u8::MAX {
        for n in 0..=u8::MAX {
            for nw in 0..=u8::MAX {
                let gradient = i16::from(w) + i16::from(n) - i16::from(nw);
                let expected = gradient.clamp(i16::from(w.min(n)), i16::from(w.max(n)));
                assert_eq!(i16::from(simd::med_u8(w, n, nw)), expected, "{w} {n} {nw}");
            }
        }
    }
}

fn filtered_roundtrip(
    candidate: &Candidate,
    channels: Channels,
    sample: SampleType,
    width: usize,
    height: usize,
    expected: &[u8],
) {
    let packet = candidate.emit(1).unwrap();
    let row_bytes = width * channels.count() * sample.bytes();
    let stride = row_bytes + 13;
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |permutation| {
        let mut dst = vec![0xab; stride * height];
        decode_filter_group(
            (width, height),
            channels,
            sample,
            &packet,
            &mut dst,
            stride,
            &mut ZstdFilterScratch::default(),
            None,
            false,
            &mut || Ok(()),
        )
        .unwrap_or_else(|error| panic!("filter {:?} on {permutation}: {error}", candidate.filter));
        for (actual, want) in dst
            .chunks_exact(stride)
            .zip(expected.chunks_exact(row_bytes))
        {
            assert_eq!(
                &actual[..row_bytes],
                want,
                "filter {:?} on {permutation}",
                candidate.filter
            );
            assert_eq!(&actual[row_bytes..], &[0xab; 13]);
        }
    });
    assert!(report.permutations_run >= 1);
}

#[test]
fn edge_rows_share_two_bit_codes_and_clamp_gradient() {
    // 0xe4 selects None, Sub, Up and MED. Row 4 begins the second byte.
    // At (1,3), W=30, N=50, NW=10. MED predicts 50, Gradient would give 70.
    let gray = [5, 20, 10, 30, 10, 50, 30, 77, 9, 19];
    let rgb: Vec<u8> = gray.into_iter().flat_map(|v| [v; 3]).collect();
    let residuals = [5, 20, 10, 20, 0, 20, 20, 27, 9, 19];
    for filter in 7..=9 {
        let mut body = vec![0xe4, 0];
        match filter {
            7 => {
                body.extend(residuals);
                body.extend([0; 20]);
            }
            8 => body.extend(residuals.into_iter().flat_map(|v| [v; 3])),
            _ => body.extend(residuals.into_iter().flat_map(|v| [0, v, 0])),
        }
        filtered_roundtrip(
            &Candidate { filter, body },
            Channels::Rgb,
            SampleType::U8,
            2,
            5,
            &rgb,
        );
    }
}

#[test]
fn all_active_wire_kinds_match_source_on_every_available_tier() {
    let (w, h) = (67, 35);
    let rgb: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let c = ((i / w / 8) * 3 + (i % w / 8)) as u8;
            [c.wrapping_mul(111), c, c.wrapping_mul(53)]
        })
        .collect();
    let words: Vec<u32> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[r, g, b]| u32::from_le_bytes([r, g, b, 0]))
        .collect();
    let check_all = |channels: Channels, sample: SampleType, px: &[u8]| {
        for spec in registry::FILTERS
            .iter()
            .filter(|s| !s.inter_only && s.admits(channels, sample))
        {
            if spec.id == FILTER_OPAQUE_RGBA_RGB
                && px.as_chunks::<4>().0.iter().any(|p| p[3] != 255)
            {
                continue;
            }
            let mut body = Vec::new();
            spec.forward(
                px,
                w * channels.count() * sample.bytes(),
                w,
                h,
                channels,
                sample,
                &mut body,
                &NoPulse,
            )
            .unwrap();
            let candidate = Candidate {
                filter: spec.id,
                body,
            };
            assert_eq!(
                candidate.emit(1).unwrap()[0],
                crate::v4::group_header(crate::v4::ZSTD, spec.id)
            );
            filtered_roundtrip(&candidate, channels, sample, w, h, px);
        }
    };
    check_all(Channels::Rgb, SampleType::U8, &rgb);
    for sg in [false, true] {
        for candidate in [
            build_packed_rgb_none(&words, w, h, sg),
            build_packed_rgb_up(&words, w, h, sg),
        ] {
            filtered_roundtrip(&candidate, Channels::Rgb, SampleType::U8, w, h, &rgb);
        }
    }
    // Exercise all packed palette widths, including solid and odd row tails.
    for size in [1, 2, 3, 9, 17, 256] {
        let palette: Vec<_> = (0..size)
            .map(|i| [i as u8, 33, 254 - (i as u8).min(254)])
            .collect();
        let indices: Vec<_> = (0..w * h).map(|i| (i % size) as u8).collect();
        let rgb: Vec<_> = indices.iter().flat_map(|&i| palette[i as usize]).collect();
        let mut body = Vec::new();
        write_packed_palette3(&palette, &indices, w, h, &mut body).unwrap();
        let candidate = Candidate {
            filter: FILTER_PALETTE,
            body,
        };
        filtered_roundtrip(&candidate, Channels::Rgb, SampleType::U8, w, h, &rgb);
    }

    let gray: Vec<_> = rgb.as_chunks::<3>().0.iter().map(|p| p[0]).collect();
    check_all(Channels::Gray, SampleType::U8, &gray);
    let rgba: Vec<_> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&gray)
        .flat_map(|(&[r, g, b], &a)| [r, g, b, a])
        .collect();
    let mut opaque = rgba.clone();
    opaque
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .for_each(|pixel| pixel[3] = 255);
    check_all(Channels::Rgba, SampleType::U8, &rgba);
    check_all(Channels::Rgba, SampleType::U8, &opaque);
    let wide: Vec<_> = rgba
        .iter()
        .flat_map(|&v| (u16::from(v) * 257).to_ne_bytes())
        .collect();
    for sg in [false, true] {
        let candidate = build_wide16_split(&wide, w, h, w * 8, 4, sg);
        assert_eq!(candidate.filter, if sg { SG16_PLANES } else { MIX_PLANES });
        filtered_roundtrip(&candidate, Channels::Rgba, SampleType::U16, w, h, &wide);
        filtered_roundtrip(&candidate, Channels::Rgba, SampleType::F16, w, h, &wide);
    }
}

#[test]
fn unassigned_and_removed_wire_kinds_are_rejected_as_corrupt() {
    let mut scratch = ZstdFilterScratch::default();
    let (w, h) = (16usize, 16usize);
    let mut comp = dict::GroupCompressor::new(1);
    let mut frame = Vec::new();
    comp.compress(&mut frame, &[0u8; 64]).unwrap();

    // Wrong channel count and unassigned filter IDs fail before reconstruction.
    for bad_kind in [2u8, 12, 27, 31, 255] {
        let mut direct = vec![crate::v4::ZSTD | (bad_kind << 3)];
        direct.extend_from_slice(&frame);
        let mut out_rgb = vec![0xA5u8; w * h * 3];
        let err = decode_filter_group(
            (w, h),
            Channels::Rgb,
            SampleType::U8,
            &direct,
            &mut out_rgb,
            w * 3,
            &mut scratch,
            None,
            false,
            &mut || Ok(()),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(_)),
            "expected Corrupt for RGB8 kind {bad_kind}, got {err:?}"
        );
        assert!(out_rgb.iter().all(|&b| b == 0xA5));

        let mut wrapped = vec![crate::v4::group_header(
            crate::v4::ZSTD,
            FILTER_OPAQUE_RGBA_RGB,
        )];
        comp.compress(&mut wrapped, &[bad_kind; 64]).unwrap();
        let mut out_rgba = vec![0x5Au8; w * h * 4];
        let err = decode_filter_group(
            (w, h),
            Channels::Rgba,
            SampleType::U8,
            &wrapped,
            &mut out_rgba,
            w * 4,
            &mut scratch,
            None,
            false,
            &mut || Ok(()),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(_)),
            "expected Corrupt for wrapped RGB8 kind {bad_kind}, got {err:?}"
        );
        assert!(out_rgba.iter().all(|&b| b == 0x5A));
    }

    for bad_kind in [
        FILTER_TEMP_SUB,
        FILTER_TEMP_SUB_SG_PLANAR,
        FILTER_TEMP_SPAN8_UP,
        FILTER_TEMP_SPAN8_DELTA,
        15u8,
    ] {
        let mut out_gray = vec![0x33u8; w * h];
        let err = decode_filter_group(
            (w, h),
            Channels::Gray,
            SampleType::U8,
            &[crate::v4::ZSTD | (bad_kind << 3), 0, 0],
            &mut out_gray,
            w,
            &mut scratch,
            None,
            false,
            &mut || Ok(()),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Corrupt(_)));
        assert!(out_gray.iter().all(|&b| b == 0x33));
    }
}

#[test]
fn pure_rust_frames_roundtrip_at_size_field_boundaries_with_and_without_dictionary() {
    let training: Vec<Vec<u8>> = (0..24)
        .map(|offset| {
            (0..512)
                .map(|i| ((i + offset) * 19 % 251) as u8 ^ ((i + offset) / 24) as u8)
                .collect()
        })
        .collect();
    let samples: Vec<_> = training.iter().map(Vec::as_slice).collect();
    let dictionary = dict::train_dictionary(&samples, 2048).expect("train formatted dictionary");
    let field = SharedZstdContext::encode_dict_field(&dictionary).unwrap();
    let mut fr = ByteReader::new(&field);
    let inner_len = fr.var_usize().unwrap();
    let blob = fr.bytes(inner_len).unwrap();
    let shared = SharedZstdContext::parse(blob).unwrap();
    let mut scratch = ZstdFilterScratch::default();
    for shared in [None, Some(&shared)] {
        let mut compressor = if shared.is_some() {
            dict::GroupCompressor::with_dictionary(1, &dictionary).unwrap()
        } else {
            dict::GroupCompressor::new(1)
        };
        for size in [255, 256, 65_791, 65_792] {
            let source: Vec<_> = training[0].iter().copied().cycle().take(size).collect();
            let mut frame = Vec::new();
            compressor.compress(&mut frame, &source).unwrap();
            assert_eq!(frame[4] & 3 != 0, shared.is_some());
            assert_eq!(
                scratch.decompress_exact(&frame, size, shared).unwrap(),
                source
            );
            if shared.is_some() {
                assert!(scratch.decompress_exact(&frame, size, None).is_err());
            }
        }
    }
}

#[test]
fn rgba_f16_512_square_splits_by_bytes_and_keeps_padded_bits() {
    let (w, h) = (512, 512);
    let row_bytes = w * 8;
    let stride = row_bytes + 17;
    let mut padded = vec![0xab; (h - 1) * stride + row_bytes];
    let mut expected = Vec::with_capacity(row_bytes * h);
    for y in 0..h {
        let row = &mut padded[y * stride..][..row_bytes];
        for (x, word) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let raw = (x as u16).wrapping_mul(11) ^ ((y / 4) as u16 * 109);
            *word = raw.to_ne_bytes();
        }
        expected.extend_from_slice(row);
    }

    let info = crate::ImageInfo::new(w as u32, h as u32, Channels::Rgba, SampleType::F16);
    let image = ImageRef::new(&padded, stride, &info);
    let meta = Metadata::default();
    assert_eq!(max_group_rows(w, 8), 510);
    assert!(group_fits(w, 510, 8));
    assert!(!group_fits(w, 511, 8));
    assert!(!group_fits(w, h, 8));
    assert!(group_fits(w, 509, 8));
    for profile in [ZstdFilterProfile::FastSimd, ZstdFilterProfile::Full] {
        let file =
            encode_lossless_zstd_filter(image, &meta, h as u32, 2, profile, 1, &NoPulse).unwrap();
        assert_eq!(crate::v1::decode(&file).unwrap().1, expected);
        let session = crate::decode_resources::DecodeSession::new(
            crate::decode_resources::DecodePolicy::default(),
        );
        let numeric = super::super::NumericFile::open(
            &file,
            super::super::TileLimits {
                max_object_bytes: 4 << 20,
                max_tile_bytes: 8 << 20,
            },
            &session,
        )
        .unwrap();
        let mut groups = Vec::new();
        numeric
            .visit_groups(|group| {
                groups.push(group.rect()?.height());
                Ok(())
            })
            .unwrap();
        assert_eq!(groups, [510, 2]);

        #[cfg(feature = "std")]
        {
            let mut output = vec![0xab; padded.len()];
            crate::v1::decode_into_threads(&file, &mut output, stride, 2).unwrap();
            assert_eq!(output, padded);
        }
    }
    let cfg = crate::ImiEncoderConfig::lossless().tune_lossless(|t| {
        t.allow_rans_v2 = false;
        t.allow_zstd_groups = false;
    });
    let baseline = cfg.encode_samples_raw(image, &meta).unwrap();
    let hybrid = encode_lossless_hybrid_zstd(
        image,
        &meta,
        &cfg,
        2,
        ZstdFilterProfile::Full,
        1,
        1000,
        &NoPulse,
    )
    .unwrap();
    assert!(hybrid.len() <= baseline.len());
    assert_eq!(crate::v1::decode(&hybrid).unwrap().1, expected);
}

#[test]
fn wide_hybrid_keeps_the_untagged_baseline_when_zstd_loses() {
    let (width, rows) = (128, 32);
    let info = crate::ImageInfo::new(width, rows, Channels::Gray, SampleType::U16);
    let mut rng = 1u32;
    let pixels: Vec<_> = (0..width * rows)
        .flat_map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            ((rng as u16 & 63) * 521).to_ne_bytes()
        })
        .collect();
    let image = ImageRef::packed(&pixels, &info);
    let meta = Metadata::default();
    let config = crate::ImiEncoderConfig::lossless()
        .with_checksum(true)
        .tune_lossless(|t| {
            t.allow_rans_v2 = false;
            t.allow_zstd_groups = false;
        });
    let baseline = config.encode_samples_raw(image, &meta).unwrap();
    let (_, zstd) = select_group_candidate_rect(
        &pixels,
        image.stride,
        None,
        width as usize,
        rows as usize,
        Channels::Gray,
        SampleType::U16,
        ZstdFilterProfile::FastSimd,
        1,
        &NoPulse,
    )
    .unwrap();
    let lossless = config.lossless_config();
    let groups = BaselineGroups::new(image, &lossless, &NoPulse).unwrap();
    assert_eq!(groups.units.len(), 1);
    let base_len = groups.units[0].len();
    assert!(zstd.len() * 1000 > base_len && zstd.len() <= base_len * 10);
    let compact = emit_compact(
        &info,
        &meta,
        rows as usize,
        0,
        &[zstd],
        None,
        &[],
        Some(lossless.hash),
        &NoPulse,
    )
    .unwrap();
    assert!(
        compact.len() >= baseline.len(),
        "expected larger complete Zstd file ({} vs {})",
        compact.len(),
        baseline.len()
    );
    for bias in [1, 10_000] {
        let actual = encode_lossless_hybrid_zstd(
            image,
            &meta,
            &config,
            1,
            ZstdFilterProfile::FastSimd,
            1,
            bias,
            &NoPulse,
        )
        .unwrap();
        assert_eq!(actual, baseline, "bias {bias}");
    }
}

#[test]
fn pure_rust_frames_roundtrip_all_levels_and_edge_headers() {
    let training: Vec<Vec<u8>> = (0..32)
        .map(|offset| {
            (0..1024)
                .map(|i| ((i + offset * 7) * 19 % 251) as u8 ^ ((i / 16 + offset) & 31) as u8)
                .collect()
        })
        .collect();
    let samples: Vec<_> = training.iter().map(Vec::as_slice).collect();
    let dictionary = dict::train_dictionary(&samples, 16_384).expect("train formatted dictionary");
    assert!(dictionary.len() > 4096);
    let field = SharedZstdContext::encode_dict_field(&dictionary).unwrap();
    let mut fr = ByteReader::new(&field);
    let inner_len = fr.var_usize().unwrap();
    let blob = fr.bytes(inner_len).unwrap();
    let shared = SharedZstdContext::parse(blob).unwrap();

    // Flag prefix must reject flags == 0, reserved bits (e.g. 0x02 global palette),
    // trailing bytes, and corrupt dictionary bodies eagerly at parse() time.
    for bad_blob in [
        vec![0x00u8],
        vec![0x02u8, 0x00],
        vec![0x03u8, 0x00],
        [blob, &[0x00]].concat(),
    ] {
        assert!(SharedZstdContext::parse(&bad_blob).is_err());
    }
    let mut bad_blob = blob.to_vec();
    for b in &mut bad_blob[4..28] {
        *b ^= 0xff;
    }
    assert!(SharedZstdContext::parse(&bad_blob).is_err());

    let mut scratch = ZstdFilterScratch::default();
    let sizes = [
        1usize, 2, 17, 128, 255, 256, 512, 1024, 4096, 65_791, 65_792, 131_072, 262_144,
    ];
    for level in [1, 3, 6, 12, 19] {
        for use_dict in [false, true] {
            let mut compressor = if use_dict {
                dict::GroupCompressor::with_dictionary(level, &dictionary).unwrap()
            } else {
                dict::GroupCompressor::new(level)
            };
            let ctx = use_dict.then_some(&shared);
            for &size in &sizes {
                let mut source = Vec::with_capacity(size);
                let mut idx = 0usize;
                while source.len() < size {
                    let chunk = &training[idx % training.len()];
                    let take = chunk.len().min(size - source.len());
                    source.extend_from_slice(&chunk[..take]);
                    idx += 1;
                }
                let mut frame = Vec::new();
                compressor.compress(&mut frame, &source).unwrap();
                assert_eq!(
                    scratch.decompress_exact(&frame, size, ctx).unwrap(),
                    source.as_slice(),
                    "L{level} dict={use_dict} size={size}"
                );
            }
        }
    }

    // Verify `rewrite_single_segment` strips `Content_Checksum_flag` + 4-byte
    // trailer cleanly (guards against Cargo `zenzstd/hash` feature unification).
    let mut c = dict::GroupCompressor::new(3);
    let mut canonical = Vec::new();
    c.compress(&mut canonical, &training[0]).unwrap();
    let mut with_checksum = canonical.clone();
    with_checksum[4] |= 0x04;
    with_checksum.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    let (hdr, hlen, blocks) =
        dict::rewrite_single_segment(&with_checksum, training[0].len()).unwrap();
    let mut stripped = Vec::new();
    stripped.extend_from_slice(&hdr[..hlen]);
    stripped.extend_from_slice(blocks);
    assert_eq!(stripped, canonical);
    assert_eq!(
        scratch
            .decompress_exact(&stripped, training[0].len(), None)
            .unwrap(),
        training[0].as_slice()
    );
}

#[test]
fn rgba_packed_rowmix_and_opaque_expand_match_scalar_across_tiers() {
    for width in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 67] {
        let rgb: Vec<u8> = (0..width * 3).map(|i| (i * 37 + 11) as u8).collect();
        let expected: Vec<u8> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect();
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let mut buf = vec![0x5a; width * 4 + 7];
            buf[..width * 3].copy_from_slice(&rgb);
            simd::expand_rgb_to_rgba255_inplace(&mut buf, width);
            assert_eq!(&buf[..width * 4], expected.as_slice(), "w={width} {perm}");
            assert_eq!(&buf[width * 4..], &[0x5a; 7]);
        });
        assert!(report.permutations_run >= 1);
    }

    for width in [1usize, 3, 4, 5, 17, 67] {
        let len = width * 4;
        let src: Vec<u8> = (0..len).map(|i| (i * 29 + 5) as u8).collect();
        let prev_init: Vec<u8> = (0..len).map(|i| (i * 17 + 3) as u8).collect();
        for mode in [simd::ROW_NONE, simd::ROW_SUB, simd::ROW_UP, simd::ROW_GRAD] {
            for sg in [false, true] {
                let mut ref_prev = prev_init.clone();
                let mut ref_dst = vec![0u8; len];
                let mut acc = [0u8; 4];
                for ((s, p), d) in src
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(ref_prev.as_chunks_mut::<4>().0.iter_mut())
                    .zip(ref_dst.as_chunks_mut::<4>().0.iter_mut())
                {
                    let v = match mode {
                        simd::ROW_NONE => *s,
                        simd::ROW_SUB => {
                            for k in 0..4 {
                                acc[k] = acc[k].wrapping_add(s[k]);
                            }
                            acc
                        }
                        simd::ROW_UP => [
                            s[0].wrapping_add(p[0]),
                            s[1].wrapping_add(p[1]),
                            s[2].wrapping_add(p[2]),
                            s[3].wrapping_add(p[3]),
                        ],
                        _ => {
                            for k in 0..4 {
                                acc[k] = acc[k].wrapping_add(s[k]);
                            }
                            [
                                acc[0].wrapping_add(p[0]),
                                acc[1].wrapping_add(p[1]),
                                acc[2].wrapping_add(p[2]),
                                acc[3].wrapping_add(p[3]),
                            ]
                        }
                    };
                    *p = v;
                    *d = if sg {
                        [v[0].wrapping_add(v[1]), v[1], v[2].wrapping_add(v[1]), v[3]]
                    } else {
                        v
                    };
                }
                let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                    let mut got_prev = prev_init.clone();
                    let mut got_dst = vec![0u8; len];
                    simd::packed_rowmix_row(mode, 4, sg, &src, &mut got_prev, &mut got_dst);
                    assert_eq!(
                        got_prev, ref_prev,
                        "prev w={width} mode={mode} sg={sg} {perm}"
                    );
                    assert_eq!(got_dst, ref_dst, "dst w={width} mode={mode} sg={sg} {perm}");
                });
                assert!(report.permutations_run >= 1);
            }
        }
    }
}

#[test]
fn unknown_v4_head_bits_and_missing_tier1_features_are_rejected() {
    let info = crate::ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
    for unknown in [1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13] {
        let mut head = Vec::new();
        put_varint(&mut head, unknown);
        assert!(matches!(
            crate::v1::parse_head_root(
                info.clone(),
                &mut ByteReader::new(&head),
                &crate::parse::limits::Structure,
                crate::supported_features(),
                true,
            ),
            Err(Error::Unsupported("unknown lossless head field")),
        ));
    }
    // Missing outer feature bits must reject Tier-1 V4 heads as Corrupt.
    for (present, lanes, missing) in [
        (
            crate::v1::H_ADAPTIVE_MODELS,
            16u8,
            crate::Feature::AdaptiveModels,
        ),
        (
            crate::v1::H_QUICK | crate::v1::H_ZSTD_GROUPS,
            1,
            crate::Feature::ZstdGroups,
        ),
        (
            crate::v1::H_QUICK | crate::v1::H_ZSTD_GROUPS | crate::v1::H_ZSTD_DICT,
            1,
            crate::Feature::ZstdDict,
        ),
        (
            crate::v1::H_QUICK | crate::v1::H_FAST_LZ,
            1,
            crate::Feature::FastLz,
        ),
    ] {
        let mut head = Vec::new();
        put_varint(&mut head, present);
        head.extend_from_slice(&[lanes, 8, 0]); // lanes, eight rows, full width.
        let declared = crate::supported_features().without(missing);
        assert!(matches!(
            crate::v1::parse_head_root(
                info.clone(),
                &mut ByteReader::new(&head),
                &crate::parse::limits::Structure,
                declared,
                true,
            ),
            Err(Error::Corrupt(_)),
        ));
    }
}

/// Noisy 16-bit samples with near repeats past 512 KiB, round-tripped at
/// fast and high levels. Round-trip coverage only: this generator does not
/// reproduce the encoder bug fixed in zenzstd 0.2.1; the exact witnesses are
/// regression-tested in zenzstd itself.
fn noisy_u16_near_repeats(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let r = next();
        if out.len() > 4096 && r % 5 == 0 {
            // Copy an earlier run with a few low bits disturbed.
            let back = 2 * (1 + (r >> 8) as usize % (out.len() / 2 - 1));
            let run = 8 + (r >> 40) as usize % 120;
            let start = out.len() - back;
            for i in 0..run.min(len - out.len()) {
                let b = out[start + i];
                out.push(if (r >> (i % 32)) & 7 == 0 { b ^ 1 } else { b });
            }
        } else {
            let v = (0x4000 + (r % 0x1800) as u16).to_le_bytes();
            out.extend_from_slice(&v[..2.min(len - out.len())]);
        }
    }
    out
}

#[test]
fn noisy_u16_near_repeats_roundtrip_at_low_and_high_levels() {
    let len = (1 << 20) + 12_345;
    for seed in [1u64, 0x9e37_79b9_7f4a_7c15] {
        let source = noisy_u16_near_repeats(len, seed);
        for level in [-7, -1, 1, 3, 9, 15, 19] {
            let mut compressor = dict::GroupCompressor::new(level);
            let mut frame = Vec::new();
            compressor.compress(&mut frame, &source).unwrap();
            let mut scratch = ZstdFilterScratch::default();
            let got = scratch.decompress_exact(&frame, len, None).unwrap();
            assert!(got == source.as_slice(), "seed {seed:#x} L{level}");
        }
    }
}

#[test]
fn a_group_frame_with_trailing_bytes_or_a_second_frame_is_rejected() {
    let source: Vec<u8> = (0..4096u32).map(|i| (i * 7 % 251) as u8).collect();
    let mut compressor = dict::GroupCompressor::new(3);
    let mut frame = Vec::new();
    compressor.compress(&mut frame, &source).unwrap();
    let mut scratch = ZstdFilterScratch::default();
    assert_eq!(
        scratch
            .decompress_exact(&frame, source.len(), None)
            .unwrap(),
        source.as_slice()
    );
    let mut trailing = frame.clone();
    trailing.push(0);
    assert!(
        scratch
            .decompress_exact(&trailing, source.len(), None)
            .is_err()
    );
    let mut two = frame.clone();
    two.extend_from_slice(&frame);
    assert!(scratch.decompress_exact(&two, source.len(), None).is_err());
}

#[test]
fn high_level_verify_guard_checks_l12_plus_and_skips_low_levels() {
    let source: Vec<u8> = (0..16_384u32)
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xff) as u8)
        .collect();
    // Low level (< 12) must not touch the verify path.
    let mut low = dict::GroupCompressor::new(11);
    let mut low_frame = Vec::new();
    low.compress(&mut low_frame, &source).unwrap();
    let mut scratch = ZstdFilterScratch::default();
    assert_eq!(
        scratch
            .decompress_exact(&low_frame, source.len(), None)
            .unwrap(),
        source.as_slice()
    );

    // High levels (>= 12) verify every emitted frame and increment `checked`.
    #[cfg(feature = "std")]
    let _guard = VERIFY_STATS_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = dict::zstd_verify_stats();
    for level in [12, 15, 16, 18, 19] {
        let mut comp = dict::GroupCompressor::new(level);
        let mut frame = Vec::new();
        comp.compress(&mut frame, &source).unwrap();
        let got = scratch
            .decompress_exact(&frame, source.len(), None)
            .unwrap();
        assert_eq!(got, source.as_slice(), "L{level}");
    }
    let after = dict::zstd_verify_stats();
    assert!(
        after.checked >= before.checked + 5,
        "expected >=5 verified frames, before={before:?}, after={after:?}"
    );
}

#[cfg(feature = "std")]
static VERIFY_STATS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn verified_fallback_and_raw_safety_net_roundtrip_exact() {
    #[cfg(feature = "std")]
    let _guard = VERIFY_STATS_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // 1. Direct fallback ladder (plain & dictionary) at L19 -> L15 and L13 -> L9.
    let len = 40_000usize;
    let source: Vec<u8> = (0..len)
        .map(|i| (((i * 13) ^ (i >> 3)) as u8).wrapping_add((i & 7) as u8))
        .collect();
    let sample_slices: Vec<&[u8]> = source.chunks(512).take(64).collect();
    let dictionary = dict::train_dictionary(&sample_slices, 4096).expect("train test dict");
    let dict_field = SharedZstdContext::encode_dict_field(&dictionary).unwrap();
    let mut dr = ByteReader::new(&dict_field);
    let dlen = dr.var_usize().unwrap();
    let shared = SharedZstdContext::parse(dr.bytes(dlen).unwrap()).unwrap();

    let before = dict::zstd_verify_stats();
    let mut scratch = ZstdFilterScratch::default();
    for (level, use_dict) in [(19, false), (19, true), (13, false), (13, true)] {
        let mut comp = if use_dict {
            dict::GroupCompressor::with_dictionary(level, &dictionary).unwrap()
        } else {
            dict::GroupCompressor::new(level)
        };
        let mut frame = Vec::new();
        comp.emit_verified_fallback(&mut frame, &source).unwrap();
        let got = scratch
            .decompress_exact(&frame, source.len(), use_dict.then_some(&shared))
            .unwrap();
        assert_eq!(got, source.as_slice(), "L{level} dict={use_dict}");
    }
    let after = dict::zstd_verify_stats();
    assert!(
        after.fallbacks >= before.fallbacks + 4,
        "expected >=4 fallbacks recorded, before={before:?}, after={after:?}"
    );

    // 2. Canonical raw-block single-segment safety net across 1-block, exact-128KiB, and multi-block sizes.
    for &n in &[1usize, 255, 256, 65_791, 65_792, 131_072, 294_912] {
        let payload: Vec<u8> = (0..n)
            .map(|i| (i.wrapping_mul(29) ^ (i >> 7)) as u8)
            .collect();
        let mut frame = Vec::new();
        dict::write_raw_single_segment(&mut frame, &payload).unwrap();
        let got = scratch.decompress_exact(&frame, n, None).unwrap();
        assert_eq!(got, payload.as_slice(), "raw fallback len={n}");
    }
}

#[test]
fn compact_max_effort_roundtrips_multigroup_rgb8_exact() {
    let (w, h) = (512u32, 192u32);
    let mut px = vec![0u8; (w * h * 3) as usize];
    let mut s = 0x517c_c1b7_2722_0a95u64;
    for y in 0..h as usize {
        for x in 0..w as usize {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let o = (y * w as usize + x) * 3;
            px[o] = ((x * 255 / w as usize) as u8).wrapping_add((s & 15) as u8);
            px[o + 1] = ((y * 255 / h as usize) as u8).wrapping_add(((s >> 4) & 15) as u8);
            px[o + 2] = (((x ^ y) & 0xff) as u8).wrapping_add(((s >> 8) & 15) as u8);
        }
    }
    let info = crate::ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let cfg = crate::ImiEncoderConfig::lossless()
        .with_decode_speed(crate::DecodeSpeed::Compact)
        .with_effort(10.0);
    let encoded = cfg
        .encode_samples_raw(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    let (dec_info, dec_px) = crate::v1::decode(&encoded).unwrap();
    assert_eq!(dec_info.width, w);
    assert_eq!(dec_info.height, h);
    assert_eq!(dec_px, px);
}

#[test]
fn dict_id_rule_rejects_zero_id_in_shared_context_and_frames() {
    let training: Vec<Vec<u8>> = (0..24)
        .map(|offset| {
            (0..512)
                .map(|i| ((i + offset * 5) * 19 % 251) as u8 ^ ((i + offset) / 16) as u8)
                .collect()
        })
        .collect();
    let samples: Vec<_> = training.iter().map(Vec::as_slice).collect();
    let dict_ok = dict::train_dictionary(&samples, 2048).expect("train dict");
    let field_ok = SharedZstdContext::encode_dict_field(&dict_ok).unwrap();
    let mut fr = ByteReader::new(&field_ok);
    let dlen = fr.var_usize().unwrap();
    let shared = SharedZstdContext::parse(fr.bytes(dlen).unwrap()).unwrap();

    // 1. Dictionary_ID == 0 in SharedZstdContext must be rejected everywhere.
    let mut dict_zero_id = dict_ok.clone();
    dict_zero_id[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        SharedZstdContext::encode_dict_field(&dict_zero_id),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        dict::GroupCompressor::with_dictionary(3, &dict_zero_id),
        Err(Error::Corrupt(_))
    ));
    let mut zero_blob = vec![0x01u8];
    put_varint(&mut zero_blob, dict_zero_id.len() as u64);
    zero_blob.extend_from_slice(&dict_zero_id);
    assert!(matches!(
        SharedZstdContext::parse(&zero_blob),
        Err(Error::Corrupt(_))
    ));

    // 2. Build a valid no-dict frame and mutate it to carry explicit dict_id_flag=1, dict_id=0.
    let mut comp = dict::GroupCompressor::new(1);
    let mut no_dict_frame = Vec::new();
    comp.compress(&mut no_dict_frame, &training[0]).unwrap();
    assert_eq!(no_dict_frame[4] & 3, 0);

    let mut zero_id_frame = Vec::with_capacity(no_dict_frame.len() + 1);
    zero_id_frame.extend_from_slice(&no_dict_frame[..4]);
    zero_id_frame.push((no_dict_frame[4] & !3) | 1); // dict_id_flag = 1 (1-byte dict_id)
    zero_id_frame.push(0u8); // explicit dict_id = 0
    zero_id_frame.extend_from_slice(&no_dict_frame[5..]);

    // Encoder rewriter must refuse explicit zero dict_id.
    assert!(matches!(
        dict::rewrite_single_segment(&zero_id_frame, training[0].len()),
        Err(Error::Corrupt(_))
    ));

    // Decoder must reject explicit dict_id == 0 BOTH with and without SharedZstdContext,
    // while accepting dict_id_flag == 0 both with and without SharedZstdContext.
    let mut scratch = ZstdFilterScratch::default();
    for ctx in [None, Some(&shared)] {
        assert_eq!(
            scratch
                .decompress_exact(&no_dict_frame, training[0].len(), ctx)
                .unwrap(),
            training[0].as_slice()
        );
        assert!(matches!(
            scratch.decompress_exact(&zero_id_frame, training[0].len(), ctx),
            Err(Error::Corrupt(_))
        ));
    }
}

#[test]
fn generic_split_and_geometry_generalized_tag1_roundtrip_all_formats() {
    let all_channels = [
        Channels::Gray,
        Channels::GrayAlpha,
        Channels::Rgb,
        Channels::Rgba,
        Channels::Cmyk,
        Channels::Oklab,
        Channels::OklabAlpha,
        Channels::Scalar,
        Channels::Perceptual,
        Channels::PerceptualAlpha,
    ];
    let mut all_samples = vec![SampleType::U8, SampleType::U16, SampleType::F16];
    #[cfg(feature = "extended")]
    all_samples.extend_from_slice(&[
        SampleType::I8,
        SampleType::I16,
        SampleType::U32,
        SampleType::I32,
        SampleType::F32,
        SampleType::U64,
        SampleType::I64,
        SampleType::F64,
    ]);

    let (w, h) = (13usize, 11usize);
    let mut scratch = ZstdFilterScratch::default();
    for &ch in &all_channels {
        for &sample in &all_samples {
            assert!(supports_filter_format(ch, sample), "{ch:?}/{sample:?}");
            let bpp = ch.count() * sample.bytes();
            let rb = w * bpp;
            let px: Vec<u8> = (0..h * rb)
                .map(|i| ((i * 37 + (i / bpp) * 13 + (i % bpp) * 53) & 0xff) as u8)
                .collect();

            // 1. Direct Zstd full-file encode & decode across every CH_ALL x S_FAST_LZ format.
            let mut info = crate::ImageInfo::new(w as u32, h as u32, ch, sample);
            if matches!(ch, Channels::Perceptual | Channels::PerceptualAlpha) {
                info = info.with_parametric_cicp(crate::ParametricCicp::from_perceptual_space(
                    crate::PerceptualSpace::Oklch,
                ));
            }
            let file = encode_direct(
                ImageRef::packed(&px, &info),
                &Metadata::default(),
                16,
                1,
                ZstdFilterProfile::FastSimd,
                1,
                false,
                None,
                &[],
                None,
                &how_far::NoPulse,
            )
            .unwrap_or_else(|e| panic!("encode_direct {ch:?}/{sample:?}: {e:?}"));
            let (dec_info, dec_px) = crate::v1::decode(&file)
                .unwrap_or_else(|e| panic!("decode {ch:?}/{sample:?}: {e:?}"));
            assert_eq!(dec_info, info);
            assert_eq!(dec_px, px, "direct Zstd mismatch {ch:?}/{sample:?}");

            // 2. Raw, byte planes and mixed planes accepted on EVERY CH_ALL x S_FAST_LZ.
            let plane_id = match (sample.bytes(), ch.count()) {
                (1, 1) => FILTER_RAW,
                (1, _) => FILTER_RAW_PLANES,
                _ => BYTE_PLANES,
            };
            let ids = [FILTER_RAW, plane_id, MIX_PLANES];
            let cands = ids.map(|id| {
                let spec = registry::lookup(id).unwrap();
                assert!(spec.admits(ch, sample));
                let mut body = Vec::new();
                spec.forward(&px, rb, w, h, ch, sample, &mut body, &how_far::NoPulse)
                    .unwrap();
                Candidate {
                    filter: spec.id,
                    body,
                }
            });
            assert_eq!(cands.len(), 3);
            for (flag_idx, cand) in cands.iter().enumerate() {
                assert_eq!(cand.filter, ids[flag_idx]);
                let pkt = cand.emit(1).unwrap();
                let stride = rb + 5;
                let mut out = vec![0x5au8; h * stride];
                let mut polls = 0usize;
                decode_filter_group(
                    (w, h),
                    ch,
                    sample,
                    &pkt,
                    &mut out,
                    stride,
                    &mut scratch,
                    None,
                    false,
                    &mut || {
                        polls += 1;
                        Ok(())
                    },
                )
                .unwrap_or_else(|e| panic!("split index={flag_idx} {ch:?}/{sample:?}: {e:?}"));
                assert_eq!(polls, h);
                for y in 0..h {
                    assert_eq!(&out[y * stride..y * stride + rb], &px[y * rb..(y + 1) * rb]);
                    assert!(
                        out[y * stride + rb..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0x5a)
                    );
                }
            }

            // 3. Unassigned filter IDs rejected as Corrupt.
            let mut bad_pkt = cands[0].emit(1).unwrap();
            bad_pkt[0] = crate::v4::ZSTD | (27 << 3);
            let mut out = vec![0u8; h * rb];
            assert!(matches!(
                decode_filter_group(
                    (w, h),
                    ch,
                    sample,
                    &bad_pkt,
                    &mut out,
                    rb,
                    &mut scratch,
                    None,
                    false,
                    &mut || Ok(()),
                ),
                Err(Error::Corrupt(_))
            ));
        }
    }
}

#[cfg(feature = "lab")]
#[test]
fn zenzstd_023_l12_to_l19_stress_buffers_have_zero_verify_fallbacks() {
    #[cfg(feature = "std")]
    let _guard = VERIFY_STATS_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    dict::reset_zstd_verify_stats();
    let sizes = [16_384usize, 131_072, 262_144, 393_216, 600_000];
    let mut scratch = ZstdFilterScratch::default();
    for (si, &len) in sizes.iter().enumerate() {
        let buf = noisy_u16_near_repeats(len, 0x517c_c1b7_2722_0a95 ^ (si as u64 + 1));
        for level in 12..=19 {
            let mut comp = dict::GroupCompressor::new(level);
            let mut frame = Vec::new();
            comp.compress(&mut frame, &buf)
                .unwrap_or_else(|e| panic!("len={len} L{level} compress: {e:?}"));
            let got = scratch
                .decompress_exact(&frame, len, None)
                .unwrap_or_else(|e| panic!("len={len} L{level} decompress: {e:?}"));
            assert_eq!(got, buf.as_slice(), "len={len} L{level} mismatch");
        }
    }
    let stats = dict::zstd_verify_stats();
    assert!(
        stats.checked >= (sizes.len() * 8) as u64,
        "expected >= 40 verified L12..L19 frames, got {stats:?}"
    );
    assert_eq!(
        stats.fallbacks, 0,
        "zenzstd 0.2.3 triggered verify fallback: {stats:?}"
    );
}

#[test]
fn wide_planes_match_native_words_at_all_vector_tails() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |_| {
        for width in (1..=129usize).chain([255, 256, 257, 1023, 1024, 1025]) {
            for pitch in [width, 3 * width + 2] {
                for (nch, sb, sg) in [(3, 2, false), (3, 2, true), (1, 4, false)] {
                    let n = nch * sb;
                    let src = (0..pitch * n)
                        .map(|i| (i * 37 + i / 7 + i * i / 31) as u8)
                        .collect::<Vec<_>>();
                    let mut expected = Vec::new();
                    for x in 0..width {
                        if nch == 1 {
                            expected.extend_from_slice(
                                &u32::from_be_bytes(core::array::from_fn(|c| src[c * pitch + x]))
                                    .to_ne_bytes(),
                            );
                        } else {
                            let v: [u16; 3] = core::array::from_fn(|c| {
                                u16::from_be_bytes([src[c * pitch + x], src[(c + 3) * pitch + x]])
                            });
                            let [g, r, b] = v;
                            for word in if sg {
                                [g.wrapping_add(r), g, g.wrapping_add(b)]
                            } else {
                                v
                            } {
                                expected.extend_from_slice(&word.to_ne_bytes());
                            }
                        }
                    }
                    let mut dst = vec![0x7a; width * n + 17];
                    assert!(super::simd::merge_words(
                        &src,
                        width,
                        pitch,
                        nch,
                        sb,
                        sg,
                        &mut dst[..width * n]
                    ));
                    assert_eq!(&dst[..width * n], expected);
                    assert_eq!(&dst[width * n..], &[0x7a; 17]);
                }
            }
        }
    });
    assert!(report.permutations_run >= 1);
}
