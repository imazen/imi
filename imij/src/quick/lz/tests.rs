use super::*;

#[allow(clippy::too_many_arguments)]
fn decode_rgb8(
    dims: (usize, usize),
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    zstd: bool,
    scratch: &mut Scratch,
    check_row: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    decode(
        dims,
        Channels::Rgb,
        SampleType::U8,
        bytes,
        output,
        stride,
        zstd,
        scratch,
        #[cfg(any(feature = "lab-zstd", feature = "lab-zenzstd"))]
        None,
        check_row,
    )
}

fn options(mask: u8, distance: LzDistance, ans: bool) -> LzOptions {
    LzOptions {
        distance,
        ans,
        cache: mask & COLOR_CACHE != 0,
        palette: mask & PALETTE != 0,
        prediction: mask & PREDICT != 0,
        subtract_green: mask & GREEN != 0,
        cross_color: mask & CROSS != 0,
        spatial_models: mask & SPATIAL != 0,
    }
}

fn pixels(width: usize, height: usize, indexed: bool) -> Vec<u32> {
    (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let index = (x % 13 + 3 * (y % 5) + ((x > 16) as usize * y % 3)) as u8;
                let code = if indexed {
                    index % 8
                } else {
                    index.wrapping_mul(13).wrapping_add((y * 19) as u8)
                };
                pack([code.wrapping_mul(3), code, code.wrapping_mul(11)])
            })
        })
        .collect()
}

#[test]
fn every_feature_permutation_reconstructs_strided_pixels() {
    let width = 37;
    let height = 33;
    let stride = width * 3 + 5;
    let mut actual = vec![255; stride * height];
    for (indexed, pixels) in [
        (true, pixels(width, height, true)),
        (false, pixels(width, height, false)),
    ] {
        let mut wanted = vec![255; stride * height];
        for (out, &value) in wanted
            .chunks_exact_mut(stride)
            .flat_map(|row| row[..width * 3].as_chunks_mut::<3>().0)
            .zip(&pixels)
        {
            *out = unpack(value);
        }
        for mask in 0..64 {
            for distance in [
                LzDistance::Off,
                LzDistance::Linear,
                LzDistance::TwoDimensional,
            ] {
                for ans in [false, true] {
                    let variant = options(mask, distance, ans);
                    let bytes = encode_group(&pixels, width, variant).unwrap();
                    actual.fill(255);
                    decode_rgb8(
                        (width, height),
                        &bytes,
                        &mut actual,
                        stride,
                        false,
                        &mut Scratch::default(),
                        || Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{variant:?} indexed={indexed}: {e}"));
                    assert_eq!(actual, wanted, "{variant:?}, indexed={indexed}");
                }
            }
        }
    }
}

#[test]
fn truncated_groups_and_trailing_bytes_are_rejected_before_output() {
    for ans in [false, true] {
        let pixels = pixels(11, 5, false);
        let bytes =
            encode_group(&pixels, 11, options(63, LzDistance::TwoDimensional, ans)).unwrap();
        let mut out = [255; 165];
        for prefix in 0..bytes.len() {
            assert!(
                decode_rgb8(
                    (11, 5),
                    &bytes[..prefix],
                    &mut out,
                    33,
                    false,
                    &mut Scratch::default(),
                    || Ok(())
                )
                .is_err()
            );
            assert_eq!(out, [255; 165]);
        }
        let mut extra = bytes;
        extra.push(0);
        assert!(
            decode_rgb8(
                (11, 5),
                &extra,
                &mut out,
                33,
                false,
                &mut Scratch::default(),
                || Ok(())
            )
            .is_err()
        );
        assert_eq!(out, [255; 165]);
    }
}

#[test]
fn narrow_overlapping_matches_preserve_cache_state() {
    let height = 181;
    for width in 1..=7 {
        let pixels: Vec<_> = (0..width * height)
            .map(|i| (i % 3 + (i / 31 % 4)) as u32)
            .collect();
        let wanted: Vec<_> = pixels.iter().flat_map(|&v| unpack(v)).collect();
        for ans in [false, true] {
            let bytes =
                encode_group(&pixels, width, options(63, LzDistance::TwoDimensional, ans)).unwrap();
            let mut actual = vec![0; wanted.len()];
            decode_rgb8(
                (width, height),
                &bytes,
                &mut actual,
                width * 3,
                false,
                &mut Scratch::default(),
                || Ok(()),
            )
            .unwrap();
            assert_eq!(actual, wanted);
        }
    }
}

#[test]
fn ordinary_v4_full_and_selected_group_decoders() {
    let width = 79;
    let height = 143;
    let samples = pixels(width, height, false);
    let rgb: Vec<u8> = samples.iter().flat_map(|&v| unpack(v)).collect();
    let info = crate::ImageInfo::new(width as u32, height as u32, Channels::Rgb, SampleType::U8);
    let coders = [
        Coder::Native { ans: false },
        Coder::Native { ans: true },
        #[cfg(feature = "lab-zstd")]
        Coder::Zstd { level: 15 },
    ];
    for coder in coders {
        let file = encode_file(
            ImageRef::packed(&rgb, &info),
            &Metadata::default(),
            12,
            2,
            options(63, LzDistance::TwoDimensional, false),
            coder,
        )
        .unwrap();
        let (_, full) = crate::decode(&file).unwrap();
        assert_eq!(full, rgb);
        #[cfg(feature = "std")]
        {
            let mut output = vec![0; rgb.len()];
            crate::decode_into_threads(&file, &mut output, width * 3, 4).unwrap();
            assert_eq!(output, rgb);
            let crop = crate::planes::Rect::new(3, 25, 17, 23);
            let mut output = [0; 17 * 23 * 3];
            let mut reader =
                crate::region::RegionReader::open(crate::planes::SliceReader::new(&file)).unwrap();
            reader.decode_region(crop, &mut output, 17 * 3).unwrap();
            for (line, want) in output
                .chunks_exact(51)
                .zip(rgb.chunks_exact(width * 3).skip(25))
            {
                assert_eq!(line, &want[9..60]);
            }
        }
    }
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_group_combinations_and_malformed_extents() {
    let (width, height) = (37, 33);
    let stride = width * 3 + 5;
    let mut scratch = Scratch::default();
    for indexed in [false, true] {
        let pixels = pixels(width, height, indexed);
        let mut expected = vec![255; stride * height];
        for (row, source) in expected.chunks_exact_mut(stride).zip(pixels.chunks(width)) {
            for (out, &color) in row[..width * 3]
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(source)
            {
                *out = unpack(color);
            }
        }
        for distance in [
            LzDistance::Off,
            LzDistance::Linear,
            LzDistance::TwoDimensional,
        ] {
            for mask in 0..64 {
                let options = options(mask, distance, false);
                let bytes =
                    encode_group_with(&pixels, width, options, Coder::Zstd { level: 1 }).unwrap();
                let mut actual = vec![255; expected.len()];
                decode_rgb8(
                    (width, height),
                    &bytes,
                    &mut actual,
                    stride,
                    true,
                    &mut scratch,
                    || Ok(()),
                )
                .unwrap();
                assert_eq!(actual, expected, "{options:?}, indexed={indexed}");
            }
        }
    }
    let pixels = pixels(width, height, false);
    let mut bytes = encode_group_with(
        &pixels,
        width,
        options(63, LzDistance::TwoDimensional, false),
        Coder::Zstd { level: 15 },
    )
    .unwrap();
    let mut out = vec![255; stride * height];
    let mut reject = |bytes: &[u8], advertised| {
        assert!(
            decode_rgb8(
                (width, height),
                bytes,
                &mut out,
                stride,
                advertised,
                &mut scratch,
                || Ok(())
            )
            .is_err()
        );
        assert!(out.iter().all(|&byte| byte == 255));
    };
    reject(&bytes, false);
    for prefix in 0..bytes.len() {
        reject(&bytes[..prefix], true);
    }
    bytes.push(0);
    reject(&bytes, true);
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_accepts_the_maximum_group_geometry() {
    let width = 1024;
    let height = LIMIT / width;
    let mut state = 1u64;
    let colors: Vec<_> = (0..LIMIT)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32 & 0xffffff
        })
        .collect();
    let bytes = encode_group_with(
        &colors,
        width,
        options(0, LzDistance::Linear, false),
        Coder::Zstd { level: 1 },
    )
    .unwrap();
    let mut output = vec![0; LIMIT * 3];
    decode_rgb8(
        (width, height),
        &bytes,
        &mut output,
        width * 3,
        true,
        &mut Scratch::default(),
        || Ok(()),
    )
    .unwrap();
    for (&color, actual) in colors.iter().zip(output.as_chunks::<3>().0) {
        assert_eq!(unpack(color), *actual);
    }
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_filters_roundtrip_all_modes_palettes_widths_and_strides() {
    let filters = [
        ZstdFilter::RawPlanes,
        ZstdFilter::PaletteByte,
        ZstdFilter::PalettePacked,
        ZstdFilter::PaletteRowXor,
        ZstdFilter::PaletteSortedRowMix,
        ZstdFilter::UpPlanes,
        ZstdFilter::UpAllPlanes,
        ZstdFilter::SubtractGreenPlanes,
        ZstdFilter::SubtractGreenUpPlanes,
        ZstdFilter::SubtractGreenSubPlanes,
        ZstdFilter::SubtractGreenGradPlanes,
        ZstdFilter::SubtractGreenRowMixPlanes,
        ZstdFilter::CrossColorRowMixPlanes,
        ZstdFilter::PackedRowMix,
        ZstdFilter::RowInterleavedRowMix,
        ZstdFilter::PaethRowMix,
        ZstdFilter::Block2D,
        ZstdFilter::AutoNoSub,
        ZstdFilter::AutoAll,
        ZstdFilter::AutoV2All,
        ZstdFilter::AutoV2Fast,
        ZstdFilter::AutoV3All,
        ZstdFilter::AutoV3Fast,
    ];
    let mut scratch = Scratch::default();
    for (width, height) in [(1, 1), (7, 9), (15, 11), (16, 8), (17, 13), (37, 33)] {
        let stride = width * 3 + 5;
        for color_cap in [1usize, 2, 3, 4, 5, 16, 17, 256, 500] {
            let mut src = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    let key = if y % 4 == 2 {
                        (y - 1) * 31 + x
                    } else if y % 4 == 3 {
                        0
                    } else {
                        (x * 7 + y * 13 + (x / 5) * 3) % color_cap
                    };
                    let idx = key % color_cap;
                    let r = ((idx * 37 + 11) & 255) as u8;
                    let g = ((idx * 73 + 29) & 255) as u8;
                    let b = ((idx * 131 + 53) & 255) as u8;
                    src.push(pack([r, g, b]));
                }
            }
            let mut expected = vec![0xa5; stride * height];
            for (row, pixels) in expected.chunks_exact_mut(stride).zip(src.chunks(width)) {
                for (dst, &c) in row[..width * 3]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(pixels)
                {
                    *dst = unpack(c);
                }
            }
            for filter in filters {
                let bytes = filter_zstd::encode_group(&src, width, filter, 1).unwrap();
                let mut actual = vec![0xa5; expected.len()];
                decode_rgb8(
                    (width, height),
                    &bytes,
                    &mut actual,
                    stride,
                    true,
                    &mut scratch,
                    || Ok(()),
                )
                .unwrap_or_else(|e| panic!("{filter:?} {width}x{height} cap={color_cap}: {e}"));
                assert_eq!(
                    actual, expected,
                    "{filter:?} {width}x{height} cap={color_cap}"
                );
            }
        }
    }
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_filters_reject_malformed_groups_before_output() {
    let (width, height) = (19, 13);
    let stride = width * 3 + 3;
    let src = pixels(width, height, true);
    let mut scratch = Scratch::default();
    let mut out = vec![0xcc; stride * height];
    for filter in [
        ZstdFilter::RawPlanes,
        ZstdFilter::PaletteByte,
        ZstdFilter::PalettePacked,
        ZstdFilter::PaletteRowXor,
        ZstdFilter::PaletteSortedRowMix,
        ZstdFilter::UpPlanes,
        ZstdFilter::SubtractGreenUpPlanes,
        ZstdFilter::SubtractGreenSubPlanes,
        ZstdFilter::SubtractGreenGradPlanes,
        ZstdFilter::SubtractGreenRowMixPlanes,
        ZstdFilter::CrossColorRowMixPlanes,
        ZstdFilter::PackedRowMix,
        ZstdFilter::RowInterleavedRowMix,
        ZstdFilter::PaethRowMix,
        ZstdFilter::Block2D,
    ] {
        let mut bytes = filter_zstd::encode_group(&src, width, filter, 1).unwrap();
        assert!(
            decode_rgb8(
                (width, height),
                &bytes,
                &mut out,
                stride,
                false,
                &mut scratch,
                || Ok(())
            )
            .is_err()
        );
        assert!(out.iter().all(|&b| b == 0xcc));
        for prefix in 0..bytes.len() {
            assert!(
                decode_rgb8(
                    (width, height),
                    &bytes[..prefix],
                    &mut out,
                    stride,
                    true,
                    &mut scratch,
                    || Ok(())
                )
                .is_err(),
                "{filter:?} prefix={prefix}"
            );
            assert!(out.iter().all(|&b| b == 0xcc));
        }
        bytes.push(0);
        assert!(
            decode_rgb8(
                (width, height),
                &bytes,
                &mut out,
                stride,
                true,
                &mut scratch,
                || Ok(())
            )
            .is_err()
        );
        assert!(out.iter().all(|&b| b == 0xcc));
    }
    assert!(
        decode_rgb8(
            (width, height),
            &[4, 99],
            &mut out,
            stride,
            true,
            &mut scratch,
            || Ok(())
        )
        .is_err()
    );
    assert!(out.iter().all(|&b| b == 0xcc));
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_filters_v4_full_threaded_and_region_decode() {
    let (width, height) = (79, 143);
    let samples = pixels(width, height, false);
    let rgb: Vec<u8> = samples.iter().flat_map(|&v| unpack(v)).collect();
    let info = crate::ImageInfo::new(width as u32, height as u32, Channels::Rgb, SampleType::U8);
    for filter in [
        ZstdFilter::PalettePacked,
        ZstdFilter::PaletteSortedRowMix,
        ZstdFilter::UpPlanes,
        ZstdFilter::SubtractGreenUpPlanes,
        ZstdFilter::SubtractGreenSubPlanes,
        ZstdFilter::SubtractGreenGradPlanes,
        ZstdFilter::SubtractGreenRowMixPlanes,
        ZstdFilter::CrossColorRowMixPlanes,
        ZstdFilter::PackedRowMix,
        ZstdFilter::RowInterleavedRowMix,
        ZstdFilter::PaethRowMix,
        ZstdFilter::Block2D,
        ZstdFilter::AutoV2All,
        ZstdFilter::AutoV2Fast,
        ZstdFilter::AutoV3All,
        ZstdFilter::AutoV3Fast,
    ] {
        let file = encode_lossless_zstd_filter(
            ImageRef::packed(&rgb, &info),
            &Metadata::default(),
            17,
            2,
            filter,
            1,
        )
        .unwrap();
        let (_, full) = crate::decode(&file).unwrap();
        assert_eq!(full, rgb, "{filter:?}");
        #[cfg(feature = "std")]
        {
            let mut out = vec![0; rgb.len()];
            crate::decode_into_threads(&file, &mut out, width * 3, 4).unwrap();
            assert_eq!(out, rgb, "{filter:?}");
            let crop = crate::planes::Rect::new(3, 25, 19, 23);
            let mut region_out = [0; 19 * 23 * 3];
            let mut reader =
                crate::region::RegionReader::open(crate::planes::SliceReader::new(&file)).unwrap();
            reader.decode_region(crop, &mut region_out, 19 * 3).unwrap();
            for (line, want) in region_out
                .chunks_exact(57)
                .zip(rgb.chunks_exact(width * 3).skip(25))
            {
                assert_eq!(line, &want[9..66], "{filter:?}");
            }
        }
    }
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_filters_simd_and_scalar_tiers_match_bit_for_bit() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    let (width, height) = (53, 29);
    let stride = width * 3 + 7;
    let src_indexed = pixels(width, height, true);
    let src_rich = pixels(width, height, false);
    let cases = [
        (ZstdFilter::RawPlanes, &src_rich),
        (ZstdFilter::PaletteByte, &src_indexed),
        (ZstdFilter::PalettePacked, &src_indexed),
        (ZstdFilter::PaletteRowXor, &src_indexed),
        (ZstdFilter::PaletteSortedRowMix, &src_indexed),
        (ZstdFilter::UpPlanes, &src_rich),
        (ZstdFilter::SubtractGreenPlanes, &src_rich),
        (ZstdFilter::SubtractGreenUpPlanes, &src_rich),
        (ZstdFilter::SubtractGreenSubPlanes, &src_rich),
        (ZstdFilter::SubtractGreenGradPlanes, &src_rich),
        (ZstdFilter::SubtractGreenRowMixPlanes, &src_rich),
        (ZstdFilter::CrossColorRowMixPlanes, &src_rich),
        (ZstdFilter::PackedRowMix, &src_rich),
        (ZstdFilter::RowInterleavedRowMix, &src_rich),
        (ZstdFilter::PaethRowMix, &src_rich),
        (ZstdFilter::Block2D, &src_indexed),
    ];
    let encoded: Vec<_> = cases
        .iter()
        .map(|&(filter, src)| {
            let bytes = filter_zstd::encode_group(src, width, filter, 1).unwrap();
            let mut expected = vec![0x5a; stride * height];
            for (row, line) in expected.chunks_exact_mut(stride).zip(src.chunks(width)) {
                for (dst, &c) in row[..width * 3].as_chunks_mut::<3>().0.iter_mut().zip(line) {
                    *dst = unpack(c);
                }
            }
            (filter, bytes, expected)
        })
        .collect();
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        let mut scratch = Scratch::default();
        for (filter, bytes, expected) in &encoded {
            let mut actual = vec![0x5a; stride * height];
            decode_rgb8(
                (width, height),
                bytes,
                &mut actual,
                stride,
                true,
                &mut scratch,
                || Ok(()),
            )
            .unwrap_or_else(|e| panic!("{filter:?} {perm}: {e}"));
            assert_eq!(&actual, expected, "{filter:?} {perm}");
        }
    });
    assert!(report.permutations_run >= 1);
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_filters_extended_pixel_formats_roundtrip_and_simd_parity() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    let (width, height) = (51, 31);
    let mut test_cases: Vec<(Channels, SampleType, Vec<u8>)> = Vec::new();

    // Gray8
    let gray8: Vec<u8> = (0..width * height)
        .map(|i| {
            let (x, y) = (i % width, i / width);
            ((x * 5 + y * 9 + (x ^ y)) & 255) as u8
        })
        .collect();
    test_cases.push((Channels::Gray, SampleType::U8, gray8));

    // RGBA8 opaque (triggers opaque fast path)
    let rgba8_opaque: Vec<u8> = (0..width * height)
        .flat_map(|i| {
            let (x, y) = (i % width, i / width);
            [
                ((x * 3 + y * 5) & 255) as u8,
                ((x * 7 + y * 2) & 255) as u8,
                ((x * 11 + y * 13) & 255) as u8,
                255u8,
            ]
        })
        .collect();
    test_cases.push((Channels::Rgba, SampleType::U8, rgba8_opaque));

    // RGBA8 transparent palette (<=256 colors with varying alpha)
    let rgba8_pal: Vec<u8> = (0..width * height)
        .flat_map(|i| {
            let k = ((i % 7) + (i / width) % 5) as u8;
            [
                k.wrapping_mul(20),
                k.wrapping_mul(30),
                k.wrapping_mul(10),
                if k == 0 { 0 } else { 200 },
            ]
        })
        .collect();
    test_cases.push((Channels::Rgba, SampleType::U8, rgba8_pal));

    // RGBA8 continuous alpha (>256 colors, exercises 4-plane & packed RGBA)
    let rgba8_alpha: Vec<u8> = (0..width * height)
        .flat_map(|i| {
            let (x, y) = (i % width, i / width);
            [
                ((x * 9 + y * 3) & 255) as u8,
                ((x * 5 + y * 7) & 255) as u8,
                ((x * 13 + y * 11) & 255) as u8,
                ((x * 4 + y * 6) & 255) as u8,
            ]
        })
        .collect();
    test_cases.push((Channels::Rgba, SampleType::U8, rgba8_alpha));

    // U16 Gray, RGB, RGBA
    for ch in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
        let nch = ch.count();
        let mut buf = Vec::with_capacity(width * height * nch * 2);
        for y in 0..height {
            for x in 0..width {
                for c in 0..nch {
                    let v = ((x * 257 + y * 521 + c * 4099) & 0xffff) as u16;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        test_cases.push((ch, SampleType::U16, buf));
    }

    // F16 Gray, RGB, RGBA (including subnormals, -0.0, +inf, distinct NaN payloads)
    for ch in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
        let nch = ch.count();
        let mut buf = Vec::with_capacity(width * height * nch * 2);
        for y in 0..height {
            for x in 0..width {
                for c in 0..nch {
                    let bits: u16 = match (x + y + c) % 7 {
                        0 => 0x3c00, // 1.0
                        1 => 0x8000, // -0.0
                        2 => 0x0001, // smallest subnormal
                        3 => 0x7c00, // +inf
                        4 => 0x7e15, // specific NaN payload
                        5 => 0x7e2a, // distinct NaN payload
                        _ => (0x3800 + ((x * 17 + y * 31 + c * 7) & 0x07ff)) as u16,
                    };
                    buf.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        test_cases.push((ch, SampleType::F16, buf));
    }

    let encoded_files: Vec<_> = test_cases
        .iter()
        .map(|(ch, st, raw)| {
            let info = crate::ImageInfo::new(width as u32, height as u32, *ch, *st);
            let file = encode_lossless_zstd_filter(
                ImageRef::packed(raw, &info),
                &Metadata::default(),
                13,
                2,
                ZstdFilter::AutoV2Fast,
                1,
            )
            .unwrap();
            (info, raw.clone(), file)
        })
        .collect();

    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        for (info, expected, file) in &encoded_files {
            let (got_info, got_pixels) = crate::decode(file)
                .unwrap_or_else(|e| panic!("{:?}/{:?} {perm}: {e}", info.channels, info.sample));
            assert_eq!(got_info.channels, info.channels);
            assert_eq!(got_info.sample, info.sample);
            assert_eq!(
                &got_pixels, expected,
                "{:?}/{:?} {perm}",
                info.channels, info.sample
            );
        }
    });
    assert!(report.permutations_run >= 1);
}

#[cfg(feature = "lab-zstd")]
#[test]
fn hybrid_imi_zstd_v4_full_threaded_and_region_decode() {
    let (width, height) = (128, 128);
    // Top half: crisp 4-color UI stripes (Zstd palette wins easily).
    // Bottom half: correlated smooth+textured noise (ordinary IMI wins or competes).
    let mut rgb = Vec::with_capacity(width * height * 3);
    let mut rng = 0x1234_5678_9abc_def0u64;
    for y in 0..height {
        for x in 0..width {
            if y < height / 2 {
                let c = match ((x / 8) + (y / 8)) % 4 {
                    0 => [245, 245, 245],
                    1 => [32, 32, 36],
                    2 => [28, 118, 210],
                    _ => [220, 64, 48],
                };
                rgb.extend_from_slice(&c);
            } else {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let g = (((x * 3 + y * 5) & 255) as u8).wrapping_add((rng & 31) as u8);
                let r = g.wrapping_add(((rng >> 8) & 15) as u8);
                let b = g.wrapping_add(((rng >> 16) & 15) as u8);
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
    }
    let info = crate::ImageInfo::new(width as u32, height as u32, Channels::Rgb, SampleType::U8);
    let imi_cfg = crate::ImiEncoderConfig::lossless().with_effort(5.0);
    let file = encode_lossless_hybrid_zstd(
        ImageRef::packed(&rgb, &info),
        &Metadata::default(),
        &imi_cfg,
        2,
        ZstdFilter::AutoV2Fast,
        3,
        1000,
    )
    .unwrap();

    let (_, full) = crate::decode(&file).unwrap();
    assert_eq!(full, rgb);

    #[cfg(feature = "std")]
    {
        for threads in [1, 2, 4] {
            let mut out = vec![0xee; rgb.len()];
            crate::decode_into_threads(&file, &mut out, width * 3, threads).unwrap();
            assert_eq!(out, rgb, "threads={threads}");
        }
        // Region straddling the top/bottom group boundary.
        let crop = crate::planes::Rect::new(11, 48, 37, 33);
        let mut region_out = vec![0; 37 * 33 * 3];
        let mut reader =
            crate::region::RegionReader::open(crate::planes::SliceReader::new(&file)).unwrap();
        reader.decode_region(crop, &mut region_out, 37 * 3).unwrap();
        for (line, want) in region_out
            .chunks_exact(37 * 3)
            .zip(rgb.chunks_exact(width * 3).skip(48))
        {
            assert_eq!(line, &want[11 * 3..(11 + 37) * 3]);
        }
    }
}

#[cfg(feature = "lab-zstd")]
#[test]
fn zstd_v3_shared_dict_global_palette_and_block2d_roundtrip() {
    // 1. Repeated glyph/UI 2D-block image: exercises OP_SOLID, OP_COPY2D,
    //    OP_COPY2D_RES (slightly tinted glyph), and OP_LITERAL.
    let (gw, gh) = (160, 128);
    let mut glyph_rgb = vec![248u8; gw * gh * 3];
    for row_blk in 0..8 {
        for col_blk in 0..10 {
            let ox = col_blk * 15 + (row_blk % 3); // intentionally non-8-aligned!
            let oy = row_blk * 15 + 2;
            let tint = if (row_blk + col_blk) % 5 == 0 {
                12u8
            } else {
                0u8
            };
            for dy in 0..8 {
                for dx in 0..8 {
                    let is_ink =
                        dx == 1 || dy == 1 || (dx == 5 && dy > 2) || (dy == 5 && dx > 1 && dx < 6);
                    if is_ink && ox + dx < gw && oy + dy < gh {
                        let p = ((oy + dy) * gw + (ox + dx)) * 3;
                        glyph_rgb[p] = 24 + tint;
                        glyph_rgb[p + 1] = 28 + tint;
                        glyph_rgb[p + 2] = 36 + tint;
                    }
                }
            }
        }
    }
    let g_info = crate::ImageInfo::new(gw as u32, gh as u32, Channels::Rgb, SampleType::U8);
    let b2d_file = encode_lossless_zstd_filter(
        ImageRef::packed(&glyph_rgb, &g_info),
        &Metadata::default(),
        gh as u32,
        2,
        ZstdFilter::Block2D,
        6,
    )
    .unwrap();
    let (_, got_glyph) = crate::decode(&b2d_file).unwrap();
    assert_eq!(got_glyph, glyph_rgb, "Block2D exact roundtrip");

    // 2. Multi-group indexed image (<= 256 colors, 16 groups): exercises
    //    GlobalPalette + H_ZSTD_DICT_LAB shared dictionary across full,
    //    multi-threaded, and RegionReader decode.
    let (pw, ph) = (192, 512);
    let mut pal_rgb = Vec::with_capacity(pw * ph * 3);
    for y in 0..ph {
        for x in 0..pw {
            let color = if (y / 32) == 3 {
                // Entire 4th group solid -> exercises KIND_GLOBAL_PALETTE_ROW_MIX sub=0
                [240, 240, 240]
            } else {
                let idx = ((x / 3 + (y % 32) * 5 + (x % 7)) % 180) as u8;
                [
                    idx.wrapping_mul(37).wrapping_add(11),
                    idx.wrapping_mul(73).wrapping_add(29),
                    idx.wrapping_mul(131).wrapping_add(53),
                ]
            };
            pal_rgb.extend_from_slice(&color);
        }
    }
    let p_info = crate::ImageInfo::new(pw as u32, ph as u32, Channels::Rgb, SampleType::U8);
    let v3_file = encode_lossless_zstd_filter(
        ImageRef::packed(&pal_rgb, &p_info),
        &Metadata::default(),
        32,
        2,
        ZstdFilter::AutoV3Fast,
        6,
    )
    .unwrap();
    let (_, got_pal) = crate::decode(&v3_file).unwrap();
    assert_eq!(got_pal, pal_rgb, "AutoV3Fast shared palette/dict full");

    // 3. Hybrid AutoV3Fast on both small (<= FILTER_LIMIT, single-group fallback)
    //    and multi-group mixed UI + noise.
    let imi_cfg = crate::ImiEncoderConfig::lossless().with_effort(5.0);
    let hybrid_small = encode_lossless_hybrid_zstd(
        ImageRef::packed(&glyph_rgb, &g_info),
        &Metadata::default(),
        &imi_cfg,
        2,
        ZstdFilter::AutoV3Fast,
        6,
        1000,
    )
    .unwrap();
    let (_, got_hs) = crate::decode(&hybrid_small).unwrap();
    assert_eq!(got_hs, glyph_rgb, "hybrid AutoV3Fast single-group fallback");

    let hybrid_pal = encode_lossless_hybrid_zstd(
        ImageRef::packed(&pal_rgb, &p_info),
        &Metadata::default(),
        &imi_cfg,
        2,
        ZstdFilter::AutoV3Fast,
        6,
        1000,
    )
    .unwrap();
    let (_, got_hp) = crate::decode(&hybrid_pal).unwrap();
    assert_eq!(got_hp, pal_rgb, "hybrid AutoV3Fast multi-group");

    #[cfg(feature = "std")]
    {
        for (label, file, expected, w) in [
            ("v3_pal", &v3_file, &pal_rgb, pw),
            ("hybrid_pal", &hybrid_pal, &pal_rgb, pw),
        ] {
            for threads in [1, 2, 4] {
                let mut out = vec![0xaa; expected.len()];
                crate::decode_into_threads(file, &mut out, w * 3, threads).unwrap();
                assert_eq!(&out, expected, "{label} threads={threads}");
            }
            let crop = crate::planes::Rect::new(13, 88, 41, 45);
            let mut region_out = vec![0; 41 * 45 * 3];
            let mut reader =
                crate::region::RegionReader::open(crate::planes::SliceReader::new(file)).unwrap();
            reader.decode_region(crop, &mut region_out, 41 * 3).unwrap();
            for (line, want) in region_out
                .chunks_exact(41 * 3)
                .zip(expected.chunks_exact(w * 3).skip(88))
            {
                assert_eq!(line, &want[13 * 3..(13 + 41) * 3], "{label} region");
            }
        }
    }

    // 4. Malformed-before-output checks for KIND_GLOBAL_PALETTE_ROW_MIX without shared context
    //    and KIND_BLOCK2D_ZSTD invalid dimensions/payload.
    let mut scratch = Scratch::default();
    let mut out = vec![0xdd; 16 * 16 * 3];
    for bad in [
        &[4u8, 21, 0, 0][..], // global palette without shared context
        &[4u8, 20, 0][..],    // block2d truncated frame
        &[4u8, 18, 0][..],    // rowmix6 truncated frame
        &[4u8, 19, 2, 0][..], // packed_rowmix6 invalid flags
    ] {
        assert!(
            decode_rgb8((16, 16), bad, &mut out, 16 * 3, true, &mut scratch, || Ok(
                ()
            ))
            .is_err()
        );
        assert!(out.iter().all(|&b| b == 0xdd));
    }
}
