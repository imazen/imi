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
                        .encode_samples(ImageRef::packed(&pixels, &info), &Metadata::default())
                        .unwrap();
                    assert!(
                        crate::header(&file)
                            .unwrap()
                            .features
                            .contains(crate::Feature::RansNctx)
                    );
                    let stride = width * bpp + 3;
                    for threads in [1, 8] {
                        let mut dst = vec![211; stride * rows];
                        crate::decode_into_threads(&file, &mut dst, stride, threads).unwrap();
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
fn independent_constant_and_coded_wire_vectors() {
    let mut coded = vec![0, 0, 2, 1, 128, 4, 0, 255];
    for _ in 0..LANES {
        coded.extend_from_slice(&LOWER.to_le_bytes());
    }
    coded.extend_from_slice(&[0; 4]);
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
            &mut || Ok(()),
        )
    };
    let mut dst = [255];
    try_decode(&[0, 0, 1, 19], &mut dst, &mut scratch).unwrap();
    assert_eq!(dst, [19]);
    try_decode(&coded, &mut dst, &mut scratch).unwrap();
    assert_eq!(dst, [0]);

    for end in 0..coded.len() {
        assert!(matches!(
            try_decode(&coded[..end], &mut dst, &mut scratch),
            Err(Error::Corrupt(_))
        ));
    }
    for (index, value) in [
        (0, 5),
        (0, 8),
        (1, 1),
        (2, 0),
        (3, 0),
        (3, 0x11),
        (4, 129),
        (5, 0),
        (5, 3),
        (7, 0),
        (8 + 2, 0),
        (8, 1),
        (8 + 63, 1),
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
    let mut extra = coded.clone();
    extra.push(0);
    assert!(matches!(
        try_decode(&extra, &mut dst, &mut scratch),
        Err(Error::Corrupt(_))
    ));
    let mut extra = coded;
    extra[8 + 4 * LANES] = 1;
    extra.extend_from_slice(&[0, 0]);
    assert!(matches!(
        try_decode(&extra, &mut dst, &mut scratch),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        try_decode(&[0, 0, 1, 0], &mut [], &mut scratch),
        Err(Error::Corrupt(_))
    ));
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
    let decor_at = (3usize * rows * 3).div_ceil(8);
    assert_eq!(ordinary[decor_at], SUB_GREEN);
    assert_eq!(adapted[decor_at], crate::adapt_color::DECOR_ADAPT_PIX);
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
            &mut || Ok(()),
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
    let mut rows = 0;
    let result = decode_group(
        (width, height),
        Channels::Rgb,
        SampleType::U8,
        &body,
        &mut out,
        stride,
        &mut Scratch::default(),
        false,
        &mut || {
            rows += 1;
            if rows == 3 {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(rows, 3);
    assert_eq!(out[..2 * stride], pixels[..2 * stride]);
    assert!(out[2 * stride..].iter().all(|&b| b == 255));
}

#[test]
fn missing_north_context_is_corrupt() {
    let mut body = vec![0, 0, 2, 1, 0, 1, 128, 4, 0, 254];
    for _ in 0..LANES {
        body.extend_from_slice(&LOWER.to_le_bytes());
    }
    body.extend_from_slice(&[0; 4]);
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
        &mut || Ok(()),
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
        .encode_samples(ImageRef::new(&strided, stride, &info), &Metadata::default())
        .unwrap();
    assert_eq!(crate::decode(&wire).unwrap().1, pixels);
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
