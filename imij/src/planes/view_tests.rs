use super::*;
use crate::{ImageInfo, ImageRef, ImiEncoderConfig, Metadata};
use alloc::{vec, vec::Vec};

fn pixels(info: &ImageInfo, stride: usize) -> Vec<u8> {
    (0..info.checked_stride_len(stride).unwrap())
        .map(|i| (i * 73 + i / 11) as u8)
        .collect()
}
fn check_crop<R: ReadAt>(
    reader: &mut PlaneSetReader<R>,
    id: u64,
    info: &ImageInfo,
    pixels: &[u8],
    source_stride: usize,
) {
    assert_eq!(reader.view_info(id).unwrap(), *info);
    let rect = Rect::new(1, 2, info.width - 2, info.height - 3);
    let row = rect.width as usize * info.bytes_per_pixel();
    let stride = row + 13;
    let mut out = vec![0xa7; stride * rect.height as usize];
    reader
        .decode_view_region(id, rect, &mut out, stride)
        .unwrap();
    for y in 0..rect.height as usize {
        let at = (rect.y as usize + y) * source_stride + rect.x as usize * info.bytes_per_pixel();
        assert_eq!(&out[y * stride..][..row], &pixels[at..at + row]);
        assert!(
            out[y * stride + row..(y + 1) * stride]
                .iter()
                .all(|&b| b == 0xa7)
        );
    }
}

#[test]
fn native_image_views_reuse_primary_and_packed_levels_with_explicit_registration() {
    for checksummed in [false, true] {
        let thumb = ImageInfo::new(6, 5, Channels::Rgba, SampleType::U8);
        let tp = pixels(&thumb, thumb.row_bytes());
        let metadata = Metadata {
            orientation: 6,
            xmp: Some(b"native views".to_vec()),
            ..Default::default()
        };
        let primary = ImiEncoderConfig::lossless()
            .with_checksum(checksummed)
            .encode_samples_raw(ImageRef::packed(&tp, &thumb), &metadata)
            .unwrap();
        let mut builder = PlaneSetBuilder::new(&primary).unwrap();
        let ids: Vec<_> = ["red", "green", "blue", "alpha"]
            .into_iter()
            .map(|n| {
                builder
                    .add_plane(PlaneDescriptor::new(n, SampleType::U8))
                    .unwrap()
            })
            .collect();
        let original = ImageInfo::new(37, 29, Channels::Rgba, SampleType::U8);
        let stride = original.row_bytes() + 17;
        let op = pixels(&original, stride);
        let levels = builder
            .add_color_level(
                &ids,
                LevelDescriptor::new(37, 29, 11, 13),
                &op,
                stride,
                Channels::Rgba,
                ImiEncoderConfig::lossless(),
            )
            .unwrap();
        let reduced = ImageInfo::new(19, 11, Channels::Rgba, SampleType::U8);
        let rp = pixels(&reduced, reduced.row_bytes());
        let reduced_levels = builder
            .add_color_level(
                &ids,
                LevelDescriptor::new(19, 11, 7, 5),
                &rp,
                reduced.row_bytes(),
                Channels::Rgba,
                ImiEncoderConfig::lossless(),
            )
            .unwrap();
        let before = builder.dir.records.len();
        let images = ImageDirectory::new(
            u64::MAX,
            vec![
                ImageView::new(
                    u64::MAX,
                    "original",
                    ImageViewRole::Original,
                    ViewBacking::Level {
                        plane: ids[2],
                        level: levels[2],
                    },
                ),
                ImageView::new(0, "thumbnail", ImageViewRole::Preview, ViewBacking::Primary)
                    .with_registration(ViewRegistration::resized(37, 29, 6, 5).unwrap()),
                ImageView::new(
                    17,
                    "reduced",
                    ImageViewRole::Reduced,
                    ViewBacking::Level {
                        plane: ids[0],
                        level: reduced_levels[0],
                    },
                )
                .with_registration(ViewRegistration::resized(37, 29, 19, 11).unwrap()),
            ],
        )
        .unwrap();
        builder.set_image_directory(images.clone()).unwrap();
        assert_eq!(builder.dir.records.len(), before); // No duplicate original/tiles.
        let file = builder.finish().unwrap();
        let mut reader =
            PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
        assert_eq!(reader.image_directory(), Some(&images));
        assert_eq!(reader.primary_header().unwrap().orientation, 6);
        check_crop(&mut reader, 0, &thumb, &tp, thumb.row_bytes());
        check_crop(&mut reader, u64::MAX, &original, &op, stride);
        check_crop(&mut reader, 17, &reduced, &rp, reduced.row_bytes());
    }
}

#[test]
fn primary_original_needs_no_plane_records_and_all_native_scalar_bits_survive_views() {
    let info = ImageInfo::new(7, 8, Channels::Gray, SampleType::U8);
    let source = pixels(&info, info.row_bytes());
    let primary = ImiEncoderConfig::lossless()
        .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
        .unwrap();
    let mut builder = PlaneSetBuilder::new(&primary).unwrap();
    builder
        .set_image_directory(
            ImageDirectory::new(
                0,
                vec![ImageView::new(
                    0,
                    "original",
                    ImageViewRole::Original,
                    ViewBacking::Primary,
                )],
            )
            .unwrap(),
        )
        .unwrap();
    assert!(builder.dir.records.is_empty());
    let file = builder.finish().unwrap();
    let mut reader =
        PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
    check_crop(&mut reader, 0, &info, &source, info.row_bytes());
    for sample in [
        SampleType::U8,
        SampleType::U16,
        SampleType::U32,
        SampleType::U64,
        SampleType::I8,
        SampleType::I16,
        SampleType::I32,
        SampleType::I64,
        SampleType::F16,
        SampleType::F32,
        SampleType::F64,
    ] {
        let info = ImageInfo::new(17, 13, Channels::Gray, sample);
        let stride = info.row_bytes() + 3;
        let source = pixels(&info, stride);
        let mut builder = PlaneSetBuilder::new(&primary).unwrap();
        let p = builder
            .add_plane(PlaneDescriptor::new("native", sample))
            .unwrap();
        let level = builder
            .add_level(
                p,
                LevelDescriptor::new(17, 13, 7, 5),
                &source,
                stride,
                ImiEncoderConfig::lossless(),
            )
            .unwrap();
        builder
            .set_image_directory(
                ImageDirectory::new(
                    1,
                    vec![ImageView::new(
                        1,
                        "original",
                        ImageViewRole::Original,
                        ViewBacking::Level { plane: p, level },
                    )],
                )
                .unwrap(),
            )
            .unwrap();
        let file = builder.finish().unwrap();
        let mut reader =
            PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
        check_crop(&mut reader, 1, &info, &source, stride);
    }
}

#[test]
fn native_views_bound_counts_resolve_ids_and_preserve_legacy_admission() {
    let one = ImageView::new(0, "original", ImageViewRole::Original, ViewBacking::Primary);
    assert!(ImageDirectory::new(1, vec![one.clone()]).is_err());
    assert!(ImageDirectory::new(0, vec![one.clone(), one.clone()]).is_err());
    let images = ImageDirectory::new(0, vec![one]).unwrap();
    let encoded = images.encode(PlaneSetLimits::default()).unwrap();
    assert_eq!(
        ImageDirectory::read(&encoded, PlaneSetLimits::default()).unwrap(),
        images
    );
    assert!(ImageDirectory::read(&encoded, PlaneSetLimits::default().with_views(0)).is_err());
    for end in 0..encoded.len() {
        assert!(ImageDirectory::read(&encoded[..end], PlaneSetLimits::default()).is_err())
    }
    let mut extra = encoded.clone();
    extra.push(0);
    assert!(ImageDirectory::read(&extra, PlaneSetLimits::default()).is_err());
    let info = ImageInfo::new(7, 8, Channels::Gray, SampleType::U8);
    let source = pixels(&info, info.row_bytes());
    let current = ImiEncoderConfig::lossless()
        .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
        .unwrap();
    let mut builder = PlaneSetBuilder::new(&current).unwrap();
    assert!(
        builder
            .set_image_directory(
                ImageDirectory::new(
                    0,
                    vec![ImageView::new(
                        0,
                        "bad",
                        ImageViewRole::Original,
                        ViewBacking::Level {
                            plane: PlaneId(999),
                            level: 0
                        }
                    )]
                )
                .unwrap()
            )
            .is_err()
    );
    builder.set_image_directory(images).unwrap();
    assert!(builder.dir.images.is_some());
    let raw = builder.encode_directory().unwrap();
    let mut ids = Vec::new();
    crate::parse::records::head_records(&raw, |id, _| {
        ids.push(id);
        Ok(())
    })
    .unwrap();
    assert!(ids.contains(&101), "native view record missing: {ids:?}");
    assert!(matches!(
        wire::decode(&raw, PlaneSetLimits::default(), builder.dir.primary_len, 3),
        Err(Error::Unsupported("unknown plane directory record"))
    ));
}

#[test]
fn registration_is_exact_reduced_and_handles_full_signed_ranges() {
    assert_eq!(
        AxisRegistration::new(74, 38, -6, 9).unwrap().scale(),
        (37, 19)
    );
    assert_eq!(
        AxisRegistration::new(74, 38, -6, 9).unwrap().offset(),
        (-2, 3)
    );
    assert_eq!(
        AxisRegistration::new(1, 1, i64::MIN, 1 << 63)
            .unwrap()
            .offset(),
        (-1, 1)
    );
    assert_eq!(
        AxisRegistration::new(u64::MAX, 1, 0, u64::MAX)
            .unwrap()
            .offset(),
        (0, 1)
    );
    for (n, d, o) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
        assert!(AxisRegistration::new(n, d, 0, o).is_err())
    }
    let registration = ViewRegistration::resized(37, 29, 19, 11).unwrap();
    assert_eq!(registration.x.scale(), (37, 19));
    assert_eq!(registration.y.scale(), (29, 11));
}

#[test]
fn decode_view_region_rgba_matches_rgb_expansion_across_colors_and_rects() {
    use crate::{DecodeSpeed, LossyColor};
    let (w, h) = (133u32, 99u32);
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let mut src = vec![0u8; (w * h * 3) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = (y * w as usize + x) * 3;
            src[i] = ((x * 7 + y * 3) & 255) as u8;
            src[i + 1] = (((x * 5) ^ (y * 11)) & 255) as u8;
            src[i + 2] = ((x * 13 + y * 17) & 255) as u8;
        }
    }
    let primary = ImiEncoderConfig::lossy(82.0)
        .with_decode_speed(DecodeSpeed::Fastest)
        .encode_samples_raw(ImageRef::packed(&src, &info), &Metadata::default())
        .unwrap();

    let configs = [
        ImiEncoderConfig::lossy(80.0).with_decode_speed(DecodeSpeed::Compact),
        ImiEncoderConfig::lossy(80.0)
            .with_decode_speed(DecodeSpeed::Compact)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr)),
        ImiEncoderConfig::lossy(80.0)
            .with_decode_speed(DecodeSpeed::Fastest)
            .tune_lossy(|t| t.set_color(LossyColor::QYbr)),
        ImiEncoderConfig::lossy(80.0)
            .with_decode_speed(DecodeSpeed::Fast)
            .tune_lossy(|t| t.set_color(LossyColor::Xyb)),
    ];

    for (ci, cfg) in configs.into_iter().enumerate() {
        let mut builder = PlaneSetBuilder::new(&primary).unwrap();
        let ids = [
            builder
                .add_plane(PlaneDescriptor::new("R", SampleType::U8))
                .unwrap(),
            builder
                .add_plane(PlaneDescriptor::new("G", SampleType::U8))
                .unwrap(),
            builder
                .add_plane(PlaneDescriptor::new("B", SampleType::U8))
                .unwrap(),
        ];
        let level = builder
            .add_color_level(
                &ids,
                LevelDescriptor::new(w, h, 64, 64),
                &src,
                w as usize * 3,
                Channels::Rgb,
                cfg,
            )
            .unwrap()[0];
        let gray_p = builder
            .add_plane(PlaneDescriptor::new("Gray", SampleType::U8))
            .unwrap();
        let gray_l = builder
            .add_level(
                gray_p,
                LevelDescriptor::new(16, 16, 16, 16),
                &vec![42u8; 256],
                16,
                ImiEncoderConfig::lossless(),
            )
            .unwrap();
        builder
            .set_image_directory(
                ImageDirectory::new(
                    1,
                    vec![
                        ImageView::new(0, "primary", ImageViewRole::Preview, ViewBacking::Primary),
                        ImageView::new(
                            1,
                            "tiled",
                            ImageViewRole::Original,
                            ViewBacking::Level {
                                plane: ids[0],
                                level,
                            },
                        ),
                        ImageView::new(
                            2,
                            "gray",
                            ImageViewRole::Reduced,
                            ViewBacking::Level {
                                plane: gray_p,
                                level: gray_l,
                            },
                        ),
                    ],
                )
                .unwrap(),
            )
            .unwrap();
        let file = builder.finish().unwrap();

        for verify in [false, true] {
            let limits = PlaneSetLimits::default()
                .with_checksum_verification(verify)
                .with_scoped_pixel_verification(verify);
            let mut reader = PlaneSetReader::open(SliceReader::new(&file), limits).unwrap();
            // Reject non-RGB/RGBA view.
            assert!(
                reader
                    .decode_view_region_rgba(
                        2,
                        Rect::new(0, 0, 16, 16),
                        &mut vec![0u8; 16 * 16 * 4],
                        64
                    )
                    .is_err()
            );
            for (view_id, rects) in [
                (
                    1u64,
                    vec![
                        Rect::new(0, 0, 64, 64),   // exact full tile
                        Rect::new(64, 0, 64, 64),  // second full tile (exercises scratch reuse)
                        Rect::new(128, 64, 5, 35), // odd-width edge tile
                        Rect::new(0, 0, w, h),     // multi-tile full image
                        Rect::new(17, 19, 73, 55), // cropped across 4 tiles
                    ],
                ),
                (0u64, vec![Rect::new(0, 0, w, h), Rect::new(11, 7, 45, 33)]),
            ] {
                for rect in rects {
                    let rw = rect.width() as usize;
                    let rh = rect.height() as usize;
                    let rgb_stride = rw * 3 + 5;
                    let rgba_stride = rw * 4 + 7;
                    let mut rgb = vec![0xA5u8; rgb_stride * rh];
                    let mut rgba = vec![0x5Au8; rgba_stride * rh];
                    reader
                        .decode_view_region(view_id, rect, &mut rgb, rgb_stride)
                        .unwrap();
                    reader
                        .decode_view_region_rgba(view_id, rect, &mut rgba, rgba_stride)
                        .unwrap();
                    for y in 0..rh {
                        for x in 0..rw {
                            let s = y * rgb_stride + x * 3;
                            let d = y * rgba_stride + x * 4;
                            assert_eq!(
                                &rgba[d..d + 4],
                                &[rgb[s], rgb[s + 1], rgb[s + 2], 255],
                                "cfg={ci} verify={verify} view={view_id} rect={rect:?} px=({x},{y})"
                            );
                        }
                        // Padding bytes after each row remain untouched.
                        assert!(
                            rgba[y * rgba_stride + rw * 4..(y + 1) * rgba_stride]
                                .iter()
                                .all(|&b| b == 0x5A)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn decode_view_region_rgba_respects_psum_bitmap_checksum_policy() {
    use crate::DecodeSpeed;
    use std::io::Cursor;

    let (w, h) = (64u32, 64u32);
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let mut src = vec![0u8; (w * h * 3) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = (y * w as usize + x) * 3;
            src[i] = ((x * 3 + y * 5) & 255) as u8;
            src[i + 1] = ((x * 7 + y * 2) & 255) as u8;
            src[i + 2] = ((x * 11 + y * 13) & 255) as u8;
        }
    }
    let cfg = ImiEncoderConfig::lossy(80.0).with_decode_speed(DecodeSpeed::Compact);
    let primary = cfg
        .encode_samples_raw(ImageRef::packed(&src, &info), &Metadata::default())
        .unwrap();
    let tile_psum = crate::pixelsum::add_pixel_checksum(primary.clone()).unwrap();
    assert!(tile_psum.windows(4).any(|win| win == b"pSUM"));

    let pack_tile = |tile_bytes: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        let scratch = Cursor::new(Vec::new());
        let mut writer = super::PlaneSetWriter::new(
            &primary,
            &mut out,
            scratch,
            PlaneSetLimits::default(),
            64,
            1 << 20,
        )
        .unwrap();
        let ids = [
            writer
                .add_plane(PlaneDescriptor::new("R", SampleType::U8))
                .unwrap(),
            writer
                .add_plane(PlaneDescriptor::new("G", SampleType::U8))
                .unwrap(),
            writer
                .add_plane(PlaneDescriptor::new("B", SampleType::U8))
                .unwrap(),
        ];
        let level = writer
            .declare_color_level(
                &ids,
                LevelDescriptor::new(w, h, w, h),
                Channels::Rgb,
                Coding::Lossy,
            )
            .unwrap()[0];
        writer
            .set_image_directory(
                ImageDirectory::new(
                    0,
                    vec![
                        ImageView::new(0, "primary", ImageViewRole::Original, ViewBacking::Primary),
                        ImageView::new(
                            1,
                            "tile",
                            ImageViewRole::Preview,
                            ViewBacking::Level {
                                plane: ids[0],
                                level,
                            },
                        ),
                    ],
                )
                .unwrap(),
            )
            .unwrap();
        let rec = writer.record_range(ids[0], level).unwrap().start;
        writer.write_tile(rec, tile_bytes).unwrap();
        writer.finish().unwrap();
        out
    };

    let valid_file = pack_tile(&tile_psum);
    let mut rgb_ref = vec![0u8; (w * h * 3) as usize];
    {
        let mut r =
            PlaneSetReader::open(SliceReader::new(&valid_file), PlaneSetLimits::default()).unwrap();
        r.decode_view_region(1, Rect::new(0, 0, w, h), &mut rgb_ref, w as usize * 3)
            .unwrap();
    }
    for verify_bitmap in [true, false] {
        let limits = PlaneSetLimits::default()
            .with_checksum_verification(false)
            .with_scoped_pixel_verification(false)
            .with_bitmap_checksum_verification(verify_bitmap);
        let mut r = PlaneSetReader::open(SliceReader::new(&valid_file), limits).unwrap();
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        r.decode_view_region_rgba(1, Rect::new(0, 0, w, h), &mut rgba, w as usize * 4)
            .unwrap();
        for (px, s) in rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgb_ref.as_chunks::<3>().0)
        {
            assert_eq!(*px, [s[0], s[1], s[2], 255]);
        }
    }

    // Tamper the pSUM digest inside the tile: strict bitmap check must reject,
    // while explicitly disabled bitmap check decodes cleanly via direct RGBA8.
    let mut bad_tile = tile_psum;
    let psum_pos = bad_tile.windows(4).position(|win| win == b"pSUM").unwrap();
    let data_pos = bad_tile[psum_pos..]
        .windows(4)
        .position(|win| win == b"DATA")
        .unwrap()
        + psum_pos;
    bad_tile[data_pos - 1] ^= 0xff;
    let bad_file = pack_tile(&bad_tile);

    let strict_limits = PlaneSetLimits::default()
        .with_checksum_verification(false)
        .with_scoped_pixel_verification(false);
    let mut r_strict = PlaneSetReader::open(SliceReader::new(&bad_file), strict_limits).unwrap();
    assert!(
        r_strict
            .decode_view_region_rgba(
                1,
                Rect::new(0, 0, w, h),
                &mut vec![0u8; (w * h * 4) as usize],
                w as usize * 4
            )
            .is_err()
    );

    let unverified_limits = strict_limits.with_bitmap_checksum_verification(false);
    let mut r_fast = PlaneSetReader::open(SliceReader::new(&bad_file), unverified_limits).unwrap();
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    r_fast
        .decode_view_region_rgba(1, Rect::new(0, 0, w, h), &mut rgba, w as usize * 4)
        .unwrap();
    for (px, s) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgb_ref.as_chunks::<3>().0)
    {
        assert_eq!(*px, [s[0], s[1], s[2], 255]);
    }
}

/// Primary and level RGB->RGBA validation, zero/OOB extents (no panic),
/// exact and 1-byte-short decoded & compressed work budgets (with cSUM rounding),
/// padded stride, and exact unpadded final row.
#[test]
fn primary_and_level_rgba_bounds_budgets_and_unpadded_final_row() {
    use crate::DecodeSpeed;

    let (w, h) = (32u32, 24u32);
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let src = pixels(&info, info.row_bytes());

    for checksummed in [false, true] {
        let primary = ImiEncoderConfig::lossy(82.0)
            .with_decode_speed(DecodeSpeed::Fastest)
            .with_checksum(checksummed)
            .encode_samples_raw(ImageRef::packed(&src, &info), &Metadata::default())
            .unwrap();
        let mut builder = PlaneSetBuilder::new(&primary).unwrap();
        let ids = [
            builder
                .add_plane(PlaneDescriptor::new("R", SampleType::U8))
                .unwrap(),
            builder
                .add_plane(PlaneDescriptor::new("G", SampleType::U8))
                .unwrap(),
            builder
                .add_plane(PlaneDescriptor::new("B", SampleType::U8))
                .unwrap(),
        ];
        let level = builder
            .add_color_level(
                &ids,
                LevelDescriptor::new(w, h, 16, 16),
                &src,
                w as usize * 3,
                Channels::Rgb,
                ImiEncoderConfig::lossy(82.0).with_decode_speed(DecodeSpeed::Fastest),
            )
            .unwrap()[0];
        builder
            .set_image_directory(
                ImageDirectory::new(
                    0,
                    vec![
                        ImageView::new(0, "primary", ImageViewRole::Original, ViewBacking::Primary),
                        ImageView::new(
                            1,
                            "tiled",
                            ImageViewRole::Preview,
                            ViewBacking::Level {
                                plane: ids[0],
                                level,
                            },
                        ),
                    ],
                )
                .unwrap(),
            )
            .unwrap();
        let file = builder.finish().unwrap();

        // 1) Zero-height / zero-width / OOB / overflowing rects return Err without panicking.
        let mut reader =
            PlaneSetReader::open(SliceReader::new(&file), PlaneSetLimits::default()).unwrap();
        let mut buf = vec![0x77u8; (w * h * 4) as usize];
        for view_id in [0u64, 1u64] {
            for bad_rect in [
                Rect::new(0, 0, 1, 0),
                Rect::new(0, 0, 0, 1),
                Rect::new(0, 0, 0, 0),
                Rect::new(w, 0, 1, 1),
                Rect::new(0, h, 1, 1),
                Rect::new(0, 0, w + 1, h),
                Rect::new(u32::MAX, 0, 2, 1),
            ] {
                assert!(
                    reader
                        .decode_view_region_rgba(view_id, bad_rect, &mut buf, w as usize * 4)
                        .is_err(),
                    "checksummed={checksummed} view={view_id} bad_rect={bad_rect:?}"
                );
            }
        }

        // 2) Exact unpadded final row (`(h - 1) * stride + w * 4`) AND padded stride.
        for view_id in [0u64, 1u64] {
            let rect = Rect::new(3, 5, 19, 13);
            let rw = rect.width() as usize;
            let rh = rect.height() as usize;
            let stride = rw * 4 + 11;
            let exact_len = (rh - 1) * stride + rw * 4;
            let mut out_unpadded = vec![0x3cu8; exact_len];
            reader
                .decode_view_region_rgba(view_id, rect, &mut out_unpadded, stride)
                .unwrap();
            let mut rgb = vec![0u8; rw * rh * 3];
            reader
                .decode_view_region(view_id, rect, &mut rgb, rw * 3)
                .unwrap();
            for y in 0..rh {
                for x in 0..rw {
                    let s = (y * rw + x) * 3;
                    let d = y * stride + x * 4;
                    assert_eq!(
                        &out_unpadded[d..d + 4],
                        &[rgb[s], rgb[s + 1], rgb[s + 2], 255]
                    );
                }
                if y + 1 < rh {
                    assert!(
                        out_unpadded[y * stride + rw * 4..(y + 1) * stride]
                            .iter()
                            .all(|&b| b == 0x3c)
                    );
                }
            }
            // One byte short of unpadded final row must fail.
            let mut short_out = vec![0u8; exact_len - 1];
            assert!(
                reader
                    .decode_view_region_rgba(view_id, rect, &mut short_out, stride)
                    .is_err()
            );
        }

        // 3) Exact and 1-byte-short max_decoded_work on primary and level views:
        //    both full output (where output RGBA bytes 3072 > group bytes 2304) and
        //    tiny 4x4 ROI (where intersecting group/tile bytes 2304 / 768 > output 64).
        let full_rgba_bytes = u64::from(w) * u64::from(h) * 4;
        for view_id in [0u64, 1u64] {
            let mut r_ok = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default().with_work_bytes(1 << 30, full_rgba_bytes),
            )
            .unwrap();
            r_ok.decode_view_region_rgba(
                view_id,
                Rect::new(0, 0, w, h),
                &mut vec![0u8; full_rgba_bytes as usize],
                w as usize * 4,
            )
            .unwrap();
            let mut r_short = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default().with_work_bytes(1 << 30, full_rgba_bytes - 1),
            )
            .unwrap();
            assert!(matches!(
                r_short.decode_view_region_rgba(
                    view_id,
                    Rect::new(0, 0, w, h),
                    &mut vec![0u8; full_rgba_bytes as usize],
                    w as usize * 4,
                ),
                Err(Error::TooLarge)
            ));
        }

        let tiny_rect = Rect::new(2, 2, 4, 4);
        let tiny_rgba_bytes = 4 * 4 * 4usize;
        // Primary is one 32x24 RGB8 group (2304 B); level has 16x16 RGB8 tiles (768 B).
        // Both strictly exceed the 64 B output buffer so intersecting group/tile bytes govern.
        for (view_id, group_bytes) in [(0u64, u64::from(w) * u64::from(h) * 3), (1u64, 16 * 16 * 3)]
        {
            assert!(group_bytes > tiny_rgba_bytes as u64);
            let mut r_ok = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default().with_work_bytes(1 << 30, group_bytes),
            )
            .unwrap();
            r_ok.decode_view_region_rgba(
                view_id,
                tiny_rect,
                &mut vec![0u8; tiny_rgba_bytes],
                4 * 4,
            )
            .unwrap();
            let mut r_short = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default().with_work_bytes(1 << 30, group_bytes - 1),
            )
            .unwrap();
            assert!(
                matches!(
                    r_short.decode_view_region_rgba(
                        view_id,
                        tiny_rect,
                        &mut vec![0u8; tiny_rgba_bytes],
                        4 * 4,
                    ),
                    Err(Error::TooLarge)
                ),
                "tiny ROI group-bytes cap failed for checksummed={checksummed} view={view_id}"
            );
        }

        // 4) Independent source-read accounting for max_compressed_work on primary view
        //    (including header reads and rounded cSUM reads).
        struct CountingReader<'a> {
            inner: SliceReader<'a>,
            bytes: std::rc::Rc<std::cell::Cell<u64>>,
        }
        impl ReadAt for CountingReader<'_> {
            fn len(&mut self) -> Result<u64, Error> {
                self.inner.len()
            }
            fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
                self.bytes.set(self.bytes.get() + dst.len() as u64);
                self.inner.read_exact_at(offset, dst)
            }
        }

        let counter = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let mut r_count = PlaneSetReader::open(
            CountingReader {
                inner: SliceReader::new(&file),
                bytes: counter.clone(),
            },
            PlaneSetLimits::default(),
        )
        .unwrap();
        counter.set(0);
        r_count
            .decode_view_region_rgba(
                0,
                Rect::new(0, 0, w, h),
                &mut vec![0u8; full_rgba_bytes as usize],
                w as usize * 4,
            )
            .unwrap();
        let exact_compressed = counter.get();
        assert!(
            exact_compressed >= primary.len() as u64,
            "checksummed={checksummed}: counted {exact_compressed} < primary {}",
            primary.len()
        );
        if !checksummed {
            let mut r_exact = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default().with_work_bytes(exact_compressed, 1 << 30),
            )
            .unwrap();
            r_exact
                .decode_view_region_rgba(
                    0,
                    Rect::new(0, 0, w, h),
                    &mut vec![0u8; full_rgba_bytes as usize],
                    w as usize * 4,
                )
                .unwrap();
            let mut r_short = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default().with_work_bytes(exact_compressed - 1, 1 << 30),
            )
            .unwrap();
            assert!(
                matches!(
                    r_short.decode_view_region_rgba(
                        0,
                        Rect::new(0, 0, w, h),
                        &mut vec![0u8; full_rgba_bytes as usize],
                        w as usize * 4,
                    ),
                    Err(Error::TooLarge)
                ),
                "unchecksummed: exact-1 ({}) should return TooLarge",
                exact_compressed - 1
            );
        } else {
            // With cSUM enabled, opening verifies the single piece covering the
            // file minus the cSUM chunk; verify full-file budget succeeds,
            // undersized budget fails TooLarge, and per-request primary decode
            // with cSUM off enforces `exact_compressed` to the exact byte.
            let mut r_csum_ok = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default()
                    .with_work_bytes(exact_compressed.max(file.len() as u64), 1 << 30),
            )
            .unwrap();
            r_csum_ok
                .decode_view_region_rgba(
                    0,
                    Rect::new(0, 0, w, h),
                    &mut vec![0u8; full_rgba_bytes as usize],
                    w as usize * 4,
                )
                .unwrap();
            let csum_too_small = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default().with_work_bytes(exact_compressed - 1, 1 << 30),
            )
            .and_then(|mut r| {
                r.decode_view_region_rgba(
                    0,
                    Rect::new(0, 0, w, h),
                    &mut vec![0u8; full_rgba_bytes as usize],
                    w as usize * 4,
                )
            });
            assert!(
                matches!(csum_too_small, Err(Error::TooLarge)),
                "checksummed: exact-1 ({}) should return TooLarge",
                exact_compressed - 1
            );
            let mut r_req = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default()
                    .with_checksum_verification(false)
                    .with_work_bytes(exact_compressed, 1 << 30),
            )
            .unwrap();
            r_req
                .decode_view_region_rgba(
                    0,
                    Rect::new(0, 0, w, h),
                    &mut vec![0u8; full_rgba_bytes as usize],
                    w as usize * 4,
                )
                .unwrap();
            let mut r_req_short = PlaneSetReader::open(
                SliceReader::new(&file),
                PlaneSetLimits::default()
                    .with_checksum_verification(false)
                    .with_work_bytes(exact_compressed - 1, 1 << 30),
            )
            .unwrap();
            assert!(matches!(
                r_req_short.decode_view_region_rgba(
                    0,
                    Rect::new(0, 0, w, h),
                    &mut vec![0u8; full_rgba_bytes as usize],
                    w as usize * 4,
                ),
                Err(Error::TooLarge)
            ));
        }
    }
}

/// Sentinel destination integrity, primary bitmap checksum flag, unknown-transfer
/// QYbr plane admission, and V4 scratch retention:
/// - Sentinel destination stays untouched when a verified tile fails pSUM
///   on BOTH aligned ordinary RGB and RGBA paths (including 2-tile layout with
///   damaged second tile, cropped and aligned, and independent (cSUM, scoped, bitmap) flags).
/// - Primary view honors `with_bitmap_checksum_verification(false)`.
/// - Unknown-transfer U8 QYbr tiles decode cleanly in PlaneSetReader.
/// - `DecodeScratch::retained_bytes` accounts for lossless + SplitHuf scratch.
#[test]
fn psum_sentinel_integrity_primary_bitmap_flag_qybr_and_scratch_retention() {
    use crate::{DecodeSpeed, LossyColor};
    use std::io::Cursor;

    let (tw, th) = (32u32, 32u32);
    let tile_info = ImageInfo::new(tw, th, Channels::Rgb, SampleType::U8);
    let tile_src = pixels(&tile_info, tile_info.row_bytes());
    let cfg = ImiEncoderConfig::lossy(80.0).with_decode_speed(DecodeSpeed::Compact);
    let good_tile = crate::pixelsum::add_pixel_checksum(
        cfg.encode_samples_raw(
            ImageRef::packed(&tile_src, &tile_info),
            &Metadata::default(),
        )
        .unwrap(),
    )
    .unwrap();
    let mut bad_tile = good_tile.clone();
    let psum_pos = bad_tile.windows(4).position(|win| win == b"pSUM").unwrap();
    let data_pos = bad_tile[psum_pos..]
        .windows(4)
        .position(|win| win == b"DATA")
        .unwrap()
        + psum_pos;
    bad_tile[data_pos - 1] ^= 0xff;

    // 2x1 tiled level: tile 0 valid, tile 1 tampered pSUM; primary also has tampered pSUM.
    let mut out = Vec::new();
    let mut writer = super::PlaneSetWriter::new(
        &bad_tile,
        &mut out,
        Cursor::new(Vec::new()),
        PlaneSetLimits::default(),
        64,
        1 << 20,
    )
    .unwrap();
    let ids = [
        writer
            .add_plane(PlaneDescriptor::new("R", SampleType::U8))
            .unwrap(),
        writer
            .add_plane(PlaneDescriptor::new("G", SampleType::U8))
            .unwrap(),
        writer
            .add_plane(PlaneDescriptor::new("B", SampleType::U8))
            .unwrap(),
    ];
    let level = writer
        .declare_color_level(
            &ids,
            LevelDescriptor::new(tw * 2, th, tw, th),
            Channels::Rgb,
            Coding::Lossy,
        )
        .unwrap()[0];
    writer
        .set_image_directory(
            ImageDirectory::new(
                0,
                vec![
                    ImageView::new(0, "primary", ImageViewRole::Original, ViewBacking::Primary),
                    ImageView::new(
                        1,
                        "tiles",
                        ImageViewRole::Preview,
                        ViewBacking::Level {
                            plane: ids[0],
                            level,
                        },
                    ),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    let start = writer.record_range(ids[0], level).unwrap().start;
    writer.write_tile(start, &good_tile).unwrap();
    writer.write_tile(start + 1, &bad_tile).unwrap();
    writer.finish().unwrap();

    // Independent (checksum, scoped, bitmap) combinations on damaged tile 1 (aligned & cropped).
    for csum in [false, true] {
        for scoped in [false, true] {
            for bitmap in [false, true] {
                let limits = PlaneSetLimits::default()
                    .with_checksum_verification(csum)
                    .with_scoped_pixel_verification(scoped)
                    .with_bitmap_checksum_verification(bitmap);
                let mut r = PlaneSetReader::open(SliceReader::new(&out), limits).unwrap();
                for rect in [Rect::new(tw, 0, tw, th), Rect::new(tw + 3, 5, 17, 13)] {
                    let mut rgb = vec![0x99u8; (rect.width * rect.height * 3) as usize];
                    let mut rgba = vec![0x66u8; (rect.width * rect.height * 4) as usize];
                    let res_rgb = r.decode_view_region(1, rect, &mut rgb, rect.width as usize * 3);
                    let res_rgba =
                        r.decode_view_region_rgba(1, rect, &mut rgba, rect.width as usize * 4);
                    if bitmap {
                        assert!(
                            res_rgb.is_err(),
                            "RGB must fail pSUM csum={csum} scoped={scoped}"
                        );
                        assert!(
                            res_rgba.is_err(),
                            "RGBA must fail pSUM csum={csum} scoped={scoped}"
                        );
                        // Sentinel destination for the failing tile MUST stay untouched!
                        assert!(
                            rgb.iter().all(|&b| b == 0x99),
                            "failing tile corrupted RGB sentinel (csum={csum} scoped={scoped} rect={rect:?})"
                        );
                        assert!(
                            rgba.iter().all(|&b| b == 0x66),
                            "failing tile corrupted RGBA sentinel (csum={csum} scoped={scoped} rect={rect:?})"
                        );
                    } else {
                        res_rgb.unwrap();
                        res_rgba.unwrap();
                    }
                }
                // Primary view with tampered pSUM honors `with_bitmap_checksum_verification`.
                let mut p_rgba = vec![0x44u8; (tw * th * 4) as usize];
                let p_res = r.decode_view_region_rgba(
                    0,
                    Rect::new(0, 0, tw, th),
                    &mut p_rgba,
                    tw as usize * 4,
                );
                if bitmap {
                    assert!(
                        p_res.is_err(),
                        "primary must fail tampered pSUM when bitmap=true"
                    );
                } else {
                    p_res.unwrap();
                }
            }
        }
    }

    // Unknown-transfer U8 QYbr tile + numeric/SplitHuf scratch retention.
    let qy_info =
        ImageInfo::new(tw, th, Channels::Rgb, SampleType::U8).with_cicp(crate::Cicp::UNSPECIFIED);
    let qy_cfg = ImiEncoderConfig::lossy(82.0)
        .with_decode_speed(DecodeSpeed::Fast)
        .tune_lossy(|t| {
            t.set_color(LossyColor::QYbr);
        });
    let qy_primary = qy_cfg
        .encode_samples_raw(ImageRef::packed(&tile_src, &qy_info), &Metadata::default())
        .unwrap();
    let mut b2 = PlaneSetBuilder::new(&qy_primary).unwrap();
    let p_qy = [
        b2.add_plane(PlaneDescriptor::new("R", SampleType::U8).with_cicp(crate::Cicp::UNSPECIFIED))
            .unwrap(),
        b2.add_plane(PlaneDescriptor::new("G", SampleType::U8).with_cicp(crate::Cicp::UNSPECIFIED))
            .unwrap(),
        b2.add_plane(PlaneDescriptor::new("B", SampleType::U8).with_cicp(crate::Cicp::UNSPECIFIED))
            .unwrap(),
    ];
    let l_qy = b2
        .add_color_level(
            &p_qy,
            LevelDescriptor::new(tw, th, tw, th),
            &tile_src,
            tw as usize * 3,
            Channels::Rgb,
            qy_cfg,
        )
        .unwrap()[0];
    let p_ll = b2
        .add_plane(PlaneDescriptor::new("LL", SampleType::U8))
        .unwrap();
    // Smooth noisy 128x128 gradient: near-lossless guarantees baseline/adaptive
    // NumericCore scratch (never Quick/Zstd), while lossless(e7) exercises high-effort
    // lossless (Zstd opaque scratch -> evicted, or bounded <= 16 MiB).
    let ll_src: Vec<u8> = (0..128 * 128)
        .map(|i| {
            let x = i % 128;
            let y = i / 128;
            ((x * 3 + y * 5 + ((x ^ y) & 15)) & 255) as u8
        })
        .collect();
    let l_ll = b2
        .add_level(
            p_ll,
            LevelDescriptor::new(128, 128, 128, 128),
            &ll_src,
            128,
            ImiEncoderConfig::lossless()
                .with_lossless_tuning(crate::LosslessTuning::default().with_max_error(1)),
        )
        .unwrap();
    let p_ll_zstd = b2
        .add_plane(PlaneDescriptor::new("LL_ZSTD", SampleType::U8))
        .unwrap();
    let l_ll_zstd = b2
        .add_level(
            p_ll_zstd,
            LevelDescriptor::new(128, 128, 128, 128),
            &ll_src,
            128,
            ImiEncoderConfig::lossless().with_effort(7.0),
        )
        .unwrap();
    b2.set_image_directory(
        ImageDirectory::new(
            0,
            vec![
                ImageView::new(
                    0,
                    "qybr",
                    ImageViewRole::Original,
                    ViewBacking::Level {
                        plane: p_qy[0],
                        level: l_qy,
                    },
                ),
                ImageView::new(
                    1,
                    "lossless",
                    ImageViewRole::Reduced,
                    ViewBacking::Level {
                        plane: p_ll,
                        level: l_ll,
                    },
                ),
                ImageView::new(
                    2,
                    "lossless_zstd",
                    ImageViewRole::Preview,
                    ViewBacking::Level {
                        plane: p_ll_zstd,
                        level: l_ll_zstd,
                    },
                ),
            ],
        )
        .unwrap(),
    )
    .unwrap();
    let file2 = b2.finish().unwrap();
    let mut r2 = PlaneSetReader::open(SliceReader::new(&file2), PlaneSetLimits::default()).unwrap();
    // Alternate bounded numeric tile, SplitHuf QYbr tile, small ROI, and high-effort lossless:
    // verify bounded scratch stays retained (<= 16 MiB) and opaque/oversized scratch is evicted.
    let mut ll_out = vec![0u8; 128 * 128];
    r2.decode_view_region(1, Rect::new(0, 0, 128, 128), &mut ll_out, 128)
        .unwrap();
    assert!(
        r2.retained_v4_scratch_bytes() > 0 && r2.retained_v4_scratch_bytes() <= (16 << 20),
        "bounded numeric scratch must report bounded non-zero retained_bytes (got {})",
        r2.retained_v4_scratch_bytes()
    );
    let mut qy_out = vec![0u8; (tw * th * 4) as usize];
    r2.decode_view_region_rgba(0, Rect::new(0, 0, tw, th), &mut qy_out, tw as usize * 4)
        .unwrap();
    assert!(
        r2.retained_v4_scratch_bytes() > 0 && r2.retained_v4_scratch_bytes() <= (16 << 20),
        "SplitHuf QYbr scratch must report bounded non-zero retained_bytes"
    );
    let mut roi = vec![0u8; 4 * 4 * 4];
    r2.decode_view_region_rgba(0, Rect::new(2, 3, 4, 4), &mut roi, 16)
        .unwrap();
    // High-effort lossless (may allocate opaque zstd decompressor -> evicted, or bounded <= 16 MiB).
    r2.decode_view_region(2, Rect::new(0, 0, 128, 128), &mut ll_out, 128)
        .unwrap();
    assert!(
        r2.retained_v4_scratch_bytes() <= (16 << 20),
        "retained scratch must never exceed 16 MiB cap"
    );
    // Error path must also leave retained scratch bounded (never leak unbounded allocations).
    assert!(
        r2.decode_view_region(1, Rect::new(0, 0, 200, 128), &mut ll_out, 128)
            .is_err()
    );
    assert!(r2.retained_v4_scratch_bytes() <= (16 << 20));
}
