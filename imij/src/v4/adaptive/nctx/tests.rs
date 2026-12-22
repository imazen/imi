use super::super::freq::{TBL_MODE_SINGLE, TBL_MODE_UNUSED, TBL_MODE_ZERORUN};
use super::*;
use crate::{ImageInfo, ImageRef, ImiEncoderConfig, Metadata};
use alloc::vec;

fn image(width: usize, rows: usize, bpp: usize) -> Vec<u8> {
    let mut rng = 0x1234_5678_7654_3210u64;
    (0..width * rows * bpp)
        .map(|i| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if i / (width * bpp) < rows / 2 {
                (rng & 31) as u8
            } else {
                rng as u8
            }
        })
        .collect()
}

#[test]
fn public_api_odd_geometry_exact() {
    for channels in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
        for sample in [SampleType::U8, SampleType::U16, SampleType::F16] {
            let bpp = channels.count() * sample.bytes();
            for width in 1..=67usize {
                for rows in 1..=9usize {
                    let pixels = image(width, rows, bpp);
                    let info = ImageInfo::new(width as u32, rows as u32, channels, sample);
                    let file = ImiEncoderConfig::lossless()
                        .tune_lossless(|t| t.rans_nctx = true)
                        .encode_samples_raw(ImageRef::packed(&pixels, &info), &Metadata::default())
                        .unwrap();
                    assert!(
                        crate::v1::header(&file)
                            .unwrap()
                            .features
                            .contains(crate::Feature::AdaptiveModels)
                    );
                    let stride = width * bpp + 3;
                    for threads in [1, 8] {
                        let mut dst = vec![211; stride * rows];
                        crate::v1::decode_into_threads(&file, &mut dst, stride, threads).unwrap();
                        for (want, got) in pixels
                            .chunks_exact(width * bpp)
                            .zip(dst.chunks_exact(stride))
                        {
                            assert_eq!(
                                want,
                                &got[..want.len()],
                                "{width}x{rows}, {channels:?}, {sample:?}, {threads}t"
                            );
                            assert_eq!(got[want.len()..], [211; 3]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn independent_coded_wire_vectors_and_strict_checks() {
    // 1x1 Gray U8 with allow_const_slot=false: decor=0, 0 predictor bytes (row 0 implicit P_W),
    // ctx0=SINGLE(0), ctx1..3=UNUSED, 16x RANS_L, varint(word_count=0).
    let mut coded = vec![
        0,
        TBL_MODE_SINGLE,
        0,
        TBL_MODE_UNUSED,
        TBL_MODE_UNUSED,
        TBL_MODE_UNUSED,
    ];
    for _ in 0..LANES {
        coded.extend_from_slice(&LOWER.to_le_bytes());
    }
    coded.push(0); // word_count = 0

    let mut scratch = Scratch::default();
    let try_decode = |wire: &[u8], dst: &mut [u8], scratch: &mut Scratch| {
        decode_group(
            (1, 1),
            Channels::Gray,
            SampleType::U8,
            wire,
            dst,
            1,
            scratch,
            false,
            false,
            &|| Ok(()),
        )
    };
    let mut dst = [255];
    try_decode(&coded, &mut dst, &mut scratch).unwrap();
    assert_eq!(dst, [0]);

    // With allow_const_slot=true: constant slot [decor=0, slot_mode=0, val=19] produces [19],
    // and reserved slot_mode=2 is Corrupt.
    decode_group(
        (1, 1),
        Channels::Gray,
        SampleType::U8,
        &[0, 0, 19],
        &mut dst,
        1,
        &mut scratch,
        false,
        true,
        &|| Ok(()),
    )
    .unwrap();
    assert_eq!(dst, [19]);
    assert!(matches!(
        decode_group(
            (1, 1),
            Channels::Gray,
            SampleType::U8,
            &[0, 2, 19],
            &mut dst,
            1,
            &mut scratch,
            false,
            true,
            &|| Ok(()),
        ),
        Err(Error::Corrupt(_))
    ));

    // SINGLE(19) produces pixel 19.
    let mut c19 = coded.clone();
    c19[2] = 19;
    try_decode(&c19, &mut dst, &mut scratch).unwrap();
    assert_eq!(dst, [19]);

    // Every truncation fails closed.
    for end in 0..coded.len() {
        assert!(matches!(
            try_decode(&coded[..end], &mut dst, &mut scratch),
            Err(Error::Corrupt(_))
        ));
    }

    // Targeted corruption mutations:
    for (index, value) in [
        (0, 1),               // SubGreen on Gray
        (0, 4),               // AdaptiveColor on Gray
        (0, 5),               // reserved decor
        (1, TBL_MODE_UNUSED), // ctx 0 unused is corrupt
        (1, 4),               // reserved freq mode
        (3, 4),               // reserved freq mode on ctx 1
        (6 + 2, 0),           // initial state < RANS_L
        (6, 1),               // lane 0 terminal state != RANS_L
        (6 + 63, 1),          // lane 15 terminal state != RANS_L
    ] {
        let mut bad = coded.clone();
        bad[index] = value;
        assert!(
            matches!(
                try_decode(&bad, &mut dst, &mut scratch),
                Err(Error::Corrupt(_))
            ),
            "mutation {index} = {value}"
        );
    }

    // Trailing byte rejected.
    let mut extra = coded.clone();
    extra.push(0);
    assert!(matches!(
        try_decode(&extra, &mut dst, &mut scratch),
        Err(Error::Corrupt(_))
    ));

    // Unconsumed rANS word rejected.
    let mut extra_word = coded.clone();
    *extra_word.last_mut().unwrap() = 1;
    extra_word.extend_from_slice(&[0, 0]);
    assert!(matches!(
        try_decode(&extra_word, &mut dst, &mut scratch),
        Err(Error::Corrupt(_))
    ));

    // Short output rejected.
    assert!(matches!(
        try_decode(&coded, &mut [], &mut scratch),
        Err(Error::Corrupt(_))
    ));

    // 1x2 Gray U8: invalid Nctx5 predictor nibbles (4, 5, 6, 8..=15) and nonzero
    // unused high nibble are rejected; valid Nctx5 nibbles {0, 1, 2, 3, 7} succeed.
    let make_1x2 = |pred_byte: u8| {
        let mut b = vec![
            0,
            pred_byte,
            TBL_MODE_SINGLE,
            0,
            TBL_MODE_UNUSED,
            TBL_MODE_UNUSED,
            TBL_MODE_UNUSED,
        ];
        for _ in 0..LANES {
            b.extend_from_slice(&LOWER.to_le_bytes());
        }
        b.push(0);
        b
    };
    let mut out2 = [0u8; 2];
    for good in [0u8, 1, 2, 3, 7] {
        decode_group(
            (1, 2),
            Channels::Gray,
            SampleType::U8,
            &make_1x2(good),
            &mut out2,
            1,
            &mut scratch,
            false,
            false,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(out2, [0, 0]);
    }
    for bad in [4u8, 5, 6, 8, 9, 10, 15, 0x10, 0x70] {
        assert!(
            matches!(
                decode_group(
                    (1, 2),
                    Channels::Gray,
                    SampleType::U8,
                    &make_1x2(bad),
                    &mut out2,
                    1,
                    &mut scratch,
                    false,
                    false,
                    &|| Ok(()),
                ),
                Err(Error::Corrupt(_))
            ),
            "bad pred byte {bad:#x}"
        );
    }
}

#[test]
fn adaptive_color_uses_smaller_body_and_requires_feature() {
    let width = 128;
    let rows = 32;
    let stride = width * 3;
    let green = image(width, rows, 1);
    let pixels = green
        .iter()
        .flat_map(|g| [64 + (g >> 2), *g, 32 + (g >> 1)])
        .collect::<Vec<_>>();
    let make = |adaptive| {
        encode::encode_group(
            &pixels,
            stride,
            (width, rows),
            Channels::Rgb,
            SampleType::U8,
            adaptive,
            &how_far::NoPulse,
        )
        .unwrap()
    };
    let ordinary = make(false);
    let adapted = make(true);
    // Section 2.6: decor byte is byte 0 of the group body (after model_select).
    assert_eq!(ordinary[0], SUB_GREEN);
    assert_eq!(adapted[0], crate::adapt_color::DECOR_ADAPT_PIX);
    assert!(adapted.len() < ordinary.len());
    let mut scratch = Scratch::default();
    let mut out = vec![0; pixels.len()];
    let mut decode = |enabled| {
        decode_group(
            (width, rows),
            Channels::Rgb,
            SampleType::U8,
            &adapted,
            &mut out,
            stride,
            &mut scratch,
            enabled,
            true,
            &|| Ok(()),
        )
    };
    assert!(matches!(decode(false), Err(Error::Corrupt(_))));
    decode(true).unwrap();
    assert_eq!(out, pixels);
}

#[test]
fn cancellation_propagates_before_next_output_row() {
    let width = 33;
    let height = 8;
    let stride = width * 3;
    let pixels = image(width, height, 3);
    let body = encode::encode_group(
        &pixels,
        stride,
        (width, height),
        Channels::Rgb,
        SampleType::U8,
        false,
        &how_far::NoPulse,
    )
    .unwrap();
    let mut out = vec![255; pixels.len()];
    let rows = core::cell::Cell::new(0usize);
    let result = decode_group(
        (width, height),
        Channels::Rgb,
        SampleType::U8,
        &body,
        &mut out,
        stride,
        &mut Scratch::default(),
        false,
        true,
        &|| {
            rows.set(rows.get() + 1);
            if rows.get() == 3 {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(rows.get(), 3);
    assert_eq!(out[..2 * stride], pixels[..2 * stride]);
    assert!(out[2 * stride..].iter().all(|&b| b == 255));
}

#[test]
fn missing_north_context_is_corrupt() {
    // 1x2 Gray U8: decor=0, pred_byte=0 (P_W for row 1),
    // ctx0 = ZERORUN with sym 1 freq 512 (so row 0 emits residual 1 -> activity > 0 -> row 1 uses ctx 1),
    // ctx1..3 = UNUSED (MISSING_ENTRY). Must fail closed with Corrupt.
    let mut body = vec![
        0,
        0,
        TBL_MODE_ZERORUN,
        0,
        1,
        128,
        4,
        0,
        254,
        TBL_MODE_UNUSED,
        TBL_MODE_UNUSED,
        TBL_MODE_UNUSED,
    ];
    for _ in 0..LANES {
        body.extend_from_slice(&LOWER.to_le_bytes());
    }
    body.push(0);
    let mut output = [0; 2];
    let result = decode_group(
        (1, 2),
        Channels::Gray,
        SampleType::U8,
        &body,
        &mut output,
        1,
        &mut Scratch::default(),
        false,
        false,
        &|| Ok(()),
    );
    assert!(matches!(result, Err(Error::Corrupt(_))));
}

#[test]
fn strided_input_region_and_row_routes() {
    use crate::planes::{Rect, SliceReader};
    use crate::region::RegionReader;
    let (width, rows) = (137usize, 69usize);
    let row_bytes = width * 6;
    let stride = row_bytes + 31;
    let pixels = image(width, rows, 6);
    let mut strided = vec![0xff; stride * (rows - 1) + row_bytes];
    for (src, dst) in pixels
        .chunks_exact(row_bytes)
        .zip(strided.chunks_mut(stride))
    {
        dst[..row_bytes].copy_from_slice(src);
    }
    let info = ImageInfo::new(width as u32, rows as u32, Channels::Rgb, SampleType::U16);
    let wire = ImiEncoderConfig::lossless()
        .with_checksum(true)
        .with_column_groups(37)
        .tune_lossless(|t| {
            t.rans_nctx = true;
            t.stripe_rows = Some(17);
        })
        .encode_samples_raw(ImageRef::new(&strided, stride, &info), &Metadata::default())
        .unwrap();
    assert_eq!(crate::v1::decode(&wire).unwrap().1, pixels);
    let mut stream = crate::StreamDecoder::new(&wire).unwrap();
    let mut row = vec![0; row_bytes];
    for expected in pixels.chunks_exact(row_bytes) {
        assert!(stream.next_row(&mut row).unwrap());
        assert_eq!(row, expected);
    }
    assert!(!stream.next_row(&mut row).unwrap());
    let mut reader = RegionReader::open(SliceReader::new(&wire)).unwrap();
    let rect = Rect::new(29, 12, 97, 56);
    let rb = rect.width() as usize * 6;
    let mut crop = vec![0x55; (rb + 7) * rect.height() as usize];
    reader.decode_region(rect, &mut crop, rb + 7).unwrap();
    for (dy, got) in crop.chunks_exact(rb + 7).enumerate() {
        let start = (rect.y() as usize + dy) * row_bytes + rect.x() as usize * 6;
        assert_eq!(&got[..rb], &pixels[start..start + rb]);
        assert_eq!(&got[rb..], &[0x55; 7]);
    }
}

#[test]
fn numeric_file_decodes_fast_lz_and_north_context_groups_together() {
    use crate::v4::GROUP_TAG_BASELINE;
    use how_far::NoPulse;

    let (width, rows) = (53, 7);
    let stride = width * 3;
    let mut pixels = image(width, 2 * rows, 3);
    pixels[rows * stride..].fill(99);
    let info = ImageInfo::new(
        width as u32,
        (2 * rows) as u32,
        Channels::Rgb,
        SampleType::U8,
    );
    let small = ImageInfo::new(width as u32, rows as u32, Channels::Rgb, SampleType::U8);
    let fast_file = ImiEncoderConfig::lossless()
        .tune_lossless(|t| t.fast_lz = Some(crate::v4::FastLzPreset::UltraFast))
        .encode_samples_raw(
            ImageRef::packed(&pixels[rows * stride..], &small),
            &Metadata::default(),
        )
        .unwrap();
    let [fast_body] = group_bodies(&fast_file).try_into().unwrap();

    let mut north = vec![GROUP_TAG_BASELINE];
    north.extend(
        encode::encode_group(
            &pixels[..rows * stride],
            stride,
            (width, rows),
            Channels::Rgb,
            SampleType::U8,
            false,
            &NoPulse,
        )
        .unwrap(),
    );
    let fast = fast_body.to_vec();
    let head = build_nctx_head(&info, rows, 0, crate::v1::H_FAST_LZ);
    let features = crate::v1::head_features(&info, &head);
    assert!(
        features.contains(crate::Feature::FastLz)
            && features.contains(crate::Feature::AdaptiveModels)
    );
    let write = |north: Vec<u8>, fast: Vec<u8>| {
        crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &head,
            &[north, fast],
            features,
            &[],
            None,
            &NoPulse,
        )
        .unwrap()
    };
    let mixed = write(north.clone(), fast.clone());
    for threads in [1, 8] {
        let mut output = vec![0; pixels.len()];
        crate::v1::decode_into_threads(&mixed, &mut output, stride, threads).unwrap();
        assert_eq!(output, pixels);
    }
    // Retired/reserved group tags (3, 4, 5) must fail closed as Corrupt.
    for bad_tag in [3u8, 4, 5] {
        let mut bad = north.clone();
        bad[0] = bad_tag;
        let bad_file = write(bad, fast.clone());
        assert!(
            matches!(crate::v1::decode(&bad_file), Err(Error::Corrupt(_))),
            "tag {bad_tag} should be Corrupt"
        );
    }
}

fn group_bodies(file: &[u8]) -> Vec<&[u8]> {
    use crate::checksum::Verify;
    use crate::decode_resources::{DecodePolicy, DecodeSession};
    use crate::v4::{NumericEvent, NumericGroupDecoder, TileLimits};

    let session = DecodeSession::new(DecodePolicy::default());
    let parsed = crate::container::parse_v4_checked(
        file,
        &|h, f, d| crate::v4::file::open_data_len(h, f, d, &session),
        &crate::parse::limits::Unrestricted,
        Verify::Off,
        u64::MAX,
    )
    .unwrap();
    let limits = TileLimits {
        max_object_bytes: u64::MAX,
        max_tile_bytes: u64::MAX,
    };
    let (mut decoder, mut at) = NumericGroupDecoder::new(
        parsed.header.info,
        parsed.declared,
        parsed.data,
        limits,
        &session,
    )
    .unwrap();
    let mut out = Vec::new();
    while at < parsed.data.len() {
        let event = decoder.read(&parsed.data[at..]).unwrap();
        at += event.entry().entry.record_len as usize;
        if let NumericEvent::Group(group) = event {
            let (_, id, span) = group.store(parsed.data).unwrap();
            out.push((id, &parsed.data[span]));
        }
    }
    decoder.finish_structure().unwrap();
    out.sort_by_key(|&(id, _)| id);
    out.into_iter().map(|(_, body)| body).collect()
}

#[test]
fn mixed_writer_keeps_the_smaller_body_in_each_group() {
    use crate::v4::{FastLzPreset, GROUP_TAG_BASELINE, MINLZ};

    let (width, rows) = (128, 128);
    let stride = width * 3;
    let mut pixels = image(width, 2 * rows, 3);
    let tile = image(19, 8, 3);
    for (y, row) in pixels[..rows * stride].chunks_exact_mut(stride).enumerate() {
        for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let offset = (y % 8 * 19 + x % 19) * 3;
            pixel.copy_from_slice(&tile[offset..offset + 3]);
        }
    }
    for (i, value) in pixels[rows * stride..].iter_mut().enumerate() {
        let (x, y) = ((i / 3) % width, i / stride);
        *value = ((x + 2 * y) as u8).wrapping_add(*value & 3);
    }
    let info = ImageInfo::new(
        width as u32,
        (2 * rows) as u32,
        Channels::Rgb,
        SampleType::U8,
    );
    let img = ImageRef::packed(&pixels, &info);
    let cfg = |north: bool, fast: bool| {
        ImiEncoderConfig::lossless()
            .with_threads(4)
            .with_decoder_memory_limit(crate::DecoderMemoryLimit::new(2 << 20).with_threads(1))
            .tune_lossless(|t| {
                t.rans_nctx = north;
                t.fast_lz = fast.then_some(FastLzPreset::UltraFast);
                t.stripe_rows = Some(rows as u32);
            })
    };
    let encode_file = |north, fast| {
        cfg(north, fast)
            .encode_samples_raw(img, &Metadata::default())
            .unwrap()
    };
    let pure_fast = encode_file(false, true);
    let pure_rans = encode_file(true, false);
    let mixed = encode_file(true, true);
    let fast = group_bodies(&pure_fast);
    let north = group_bodies(&pure_rans);
    let actual = group_bodies(&mixed);
    assert_eq!((fast.len(), north.len(), actual.len()), (2, 2, 2));
    let mut tags = Vec::new();
    for ((fast, north), got) in fast.into_iter().zip(north).zip(actual) {
        if north.len() + 1 < fast.len() {
            assert_eq!((got[0], &got[1..]), (GROUP_TAG_BASELINE, north));
        } else {
            assert_eq!(got, fast);
        }
        tags.push(got[0] & 7);
    }
    assert_eq!(tags, [MINLZ, GROUP_TAG_BASELINE]);
    let header = crate::v1::header(&mixed).unwrap();
    assert!(header.features.contains(crate::Feature::AdaptiveModels));
    assert!(header.features.contains(crate::Feature::FastLz));
    let mut output = vec![0; pixels.len()];
    crate::v1::decode_into_threads(&mixed, &mut output, stride, 8).unwrap();
    assert_eq!(output, pixels);
}

#[test]
fn f16_negative_and_const_alpha_use_ordered_domain() {
    use crate::mapping::f16_order;
    let width = 19usize;
    let rows = 8usize;
    let neg_blue: u16 = 0xbe00; // -1.5
    let neg_alpha: u16 = 0xbc00; // -1.0
    let mut pixels = Vec::with_capacity(width * rows * 8);
    for y in 0..rows {
        for x in 0..width {
            let r: u16 = match (x, y) {
                (0, 0) => 0x8000, // -0.0
                (1, 0) => 0xffff, // -NaN payload
                (2, 0) => 0xfc00, // -Inf
                (3, 0) => 0x8001, // -subnormal
                _ => 0x3800 + (((x * 7 + y * 5) & 0xff) as u16),
            };
            let g: u16 = 0x3400 + (((x * 3 + y * 11) & 0xff) as u16);
            pixels.extend_from_slice(&r.to_ne_bytes());
            pixels.extend_from_slice(&g.to_ne_bytes());
            pixels.extend_from_slice(&neg_blue.to_ne_bytes());
            pixels.extend_from_slice(&neg_alpha.to_ne_bytes());
        }
    }
    let stride = width * 8;
    // 1. Standalone P_NCTX_U16 group with negative F16 values and ordered const_alpha.
    let ordered_alpha = f16_order(neg_alpha);
    assert_ne!(ordered_alpha, neg_alpha);
    let body = encode_group_with_const_slot(
        &pixels,
        stride,
        (width, rows),
        Channels::Rgba,
        SampleType::F16,
        false,
        true,
        Some(ordered_alpha),
        &how_far::NoPulse,
    )
    .unwrap();
    let mut out = vec![0u8; pixels.len()];
    let mut scratch = Scratch::default();
    let mut r = crate::ByteReader::new(&body);
    decode_group_after_select(
        (width, rows),
        Channels::Rgba,
        SampleType::F16,
        Some(ordered_alpha),
        &mut r,
        &mut out,
        stride,
        &mut scratch,
        false,
        true,
        &|| Ok(()),
    )
    .unwrap();
    assert_eq!(out, pixels);

    // 2. Verify inline constant slot on Gray F16 stores the ordered value (f16_order(-1.5) = 0xc1ff).
    let gray_px: Vec<u8> = core::iter::repeat_n(neg_blue.to_ne_bytes(), width * rows)
        .flatten()
        .collect();
    let gbody = encode_group(
        &gray_px,
        width * 2,
        (width, rows),
        Channels::Gray,
        SampleType::F16,
        false,
        &how_far::NoPulse,
    )
    .unwrap();
    // [decor=0, slot_mode=0 (const), lo, hi of f16_order(0xbe00) = 0xc1ff]
    assert_eq!(gbody, [0u8, 0u8, 0xff, 0xc1]);
}
