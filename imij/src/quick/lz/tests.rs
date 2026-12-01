use super::*;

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
                    decode(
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
                decode(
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
            decode(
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
            decode(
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
                decode(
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
            decode(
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
    decode(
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
        ZstdFilter::UpPlanes,
        ZstdFilter::UpAllPlanes,
        ZstdFilter::SubtractGreenPlanes,
        ZstdFilter::SubtractGreenUpPlanes,
        ZstdFilter::SubtractGreenSubPlanes,
        ZstdFilter::AutoNoSub,
        ZstdFilter::AutoAll,
    ];
    let mut scratch = Scratch::default();
    for (width, height) in [(1, 1), (7, 9), (15, 11), (16, 8), (17, 13), (37, 33)] {
        let stride = width * 3 + 5;
        for color_cap in [1usize, 2, 3, 4, 5, 16, 17, 256, 500] {
            let mut src = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    // Mix repeated rows, solid spans, and varying colors so both
                    // None and Up/XOR branches exercise on real rows.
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
                decode(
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
        ZstdFilter::UpPlanes,
        ZstdFilter::SubtractGreenUpPlanes,
        ZstdFilter::SubtractGreenSubPlanes,
    ] {
        let mut bytes = filter_zstd::encode_group(&src, width, filter, 1).unwrap();
        // Wrong zstd flag.
        assert!(
            decode(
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
        // Truncated prefixes.
        for prefix in 0..bytes.len() {
            assert!(
                decode(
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
        // Trailing byte.
        bytes.push(0);
        assert!(
            decode(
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
    // Unknown kind byte.
    assert!(
        decode(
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
        ZstdFilter::UpPlanes,
        ZstdFilter::SubtractGreenUpPlanes,
        ZstdFilter::SubtractGreenSubPlanes,
        ZstdFilter::AutoAll,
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
        (ZstdFilter::UpPlanes, &src_rich),
        (ZstdFilter::SubtractGreenPlanes, &src_rich),
        (ZstdFilter::SubtractGreenUpPlanes, &src_rich),
        (ZstdFilter::SubtractGreenSubPlanes, &src_rich),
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
            decode(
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
