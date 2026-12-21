//! V4 lossy model, setup, reconstruction, streaming, and region verification.

use super::super::*;
use super::*;
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::{ImageRef, ImiEncoderConfig, Metadata};
use alloc::{sync::Arc, vec, vec::Vec};

fn number(out: &mut Vec<u8>, value: u64) {
    crate::put_varint(out, value);
}
fn blob(out: &mut Vec<u8>, bytes: &[u8]) {
    number(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn setup_and_roots(file: &[u8], session: &DecodeSession) -> (Arc<LossySetup>, Vec<(u8, Vec<u8>)>) {
    let parsed = crate::v4::file::parse_file(file, session).unwrap();
    let color = parsed.header.lossy_color.unwrap();
    let mut r = ByteReader::new(parsed.data);
    let setup_len = r.var_usize().unwrap();
    let setup_bytes = r.bytes(setup_len).unwrap();
    let checked = Arc::new(
        LossySetup::read(
            parsed.header.info.clone(),
            color,
            parsed.declared,
            setup_bytes,
            session,
        )
        .unwrap(),
    );
    let opened = LossyFile::open(file, tile_limits(), session).unwrap();
    let digest = if opened.inspection_setup().integrity() == crate::v4::ObjectIntegrity::None {
        0
    } else {
        16
    };
    let mut definitions = Vec::new();
    let mut obj = ByteReader::new(opened.inspection_objects());
    while obj.remaining() != 0 {
        let kind = obj.varint().unwrap();
        let length = obj.var_usize().unwrap();
        let body = obj.bytes(length).unwrap();
        let payload = &body[..length - digest];
        if kind == crate::registry::MODEL_DEFINITION {
            let def = Definition::read(opened.inspection_setup(), payload).unwrap();
            definitions.push((def.role, payload.to_vec()));
        }
    }
    (checked, definitions)
}

fn pixels(info: &ImageInfo) -> Vec<u8> {
    let mut out = Vec::new();
    for y in 0..info.height {
        for x in 0..info.width {
            for c in 0..info.channels.count() {
                let n = (x * 19 + y * 37 + c as u32 * 71 + x * y) % 251;
                match info.sample {
                    SampleType::U8 => out.push(n as u8),
                    SampleType::U16 => out.extend_from_slice(&((n * 257) as u16).to_ne_bytes()),
                    SampleType::U32 => out.extend_from_slice(&(n * 16_843_009).to_ne_bytes()),
                    SampleType::F16 => out
                        .extend_from_slice(&color::f32_to_f16_rne(n as f32 / 250.0).to_ne_bytes()),
                    SampleType::F32 => out.extend_from_slice(&(n as f32 / 250.0).to_ne_bytes()),
                    _ => unreachable!(),
                }
            }
        }
    }
    out
}

fn altered_definition(root: &[u8], id: u64, target: Option<u64>, bank: u64) -> Vec<u8> {
    let mut r = ByteReader::new(root);
    let role = r.varint().unwrap();
    assert_eq!(r.varint().unwrap(), 0);
    assert_eq!(r.varint().unwrap(), 0);
    r.varint().unwrap();
    let length = r.var_usize().unwrap();
    let body = r.bytes(length).unwrap();
    let mut out = Vec::new();
    for value in [role, id, u64::from(target.is_some())] {
        number(&mut out, value);
    }
    if let Some(target) = target {
        number(&mut out, target);
    }
    number(&mut out, bank);
    blob(&mut out, body);
    out
}

fn selected_unit(id: u64, model: u64) -> Vec<u8> {
    let mut out = Vec::new();
    for value in [id, 0, model, 0] {
        number(&mut out, value);
    }
    out
}

fn check_v4_routes(file: &[u8], info: &ImageInfo) -> Vec<u8> {
    let (got_info, expected) = crate::v1::decode(file).unwrap();
    assert_eq!(&got_info, info);
    #[cfg(feature = "std")]
    crate::v4::region_tests::check(file, &expected, info);
    #[cfg(feature = "std")]
    crate::frames::v4::check_single(file, &expected, info);
    let mut row = vec![0; info.row_bytes()];
    let mut delivered = 0;
    DecodeSession::new(DecodePolicy::default())
        .decode_rows(file, &mut row, |got, y, pixels| {
            assert_eq!(got, info);
            assert_eq!(y, delivered);
            assert_eq!(
                pixels,
                &expected[y as usize * info.row_bytes()..][..info.row_bytes()]
            );
            delivered += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(delivered, info.height);
    expected
}

fn tile_limits() -> crate::v4::TileLimits {
    crate::v4::TileLimits {
        max_object_bytes: 8 << 20,
        max_tile_bytes: 64 << 20,
    }
}

#[test]
fn typed_models_enforce_roots_gaps_expiry_and_immediate_main_targets() {
    let info = ImageInfo::new(41, 29, Channels::Rgb, SampleType::U8);
    let source = pixels(&info);
    let config = ImiEncoderConfig::lossy(73.0)
        .with_column_groups(Some(16))
        .tune_lossy(|t| {
            t.color = LossyColor::QYbr;
            t.exact_blocks = Some(0.0);
            t.aq_gamma = 0.0;
            t.stripe_block_rows = 2;
            t.lab.seed_bank = 0;
        });
    let encoded = config
        .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
        .unwrap();
    let session = DecodeSession::new(DecodePolicy::default().with_max_working_bytes(8 << 20));
    let (setup, roots) = setup_and_roots(&encoded, &session);
    let dc_root = &roots.iter().find(|(role, _)| *role == 0).unwrap().1;
    let ac_root = &roots.iter().find(|(role, _)| *role == 1).unwrap().1;
    let mut models = LossyModels::new(Arc::clone(&setup), &session);
    assert!(
        models
            .define(&altered_definition(ac_root, 17, None, 0))
            .is_err()
    );
    assert!(
        models
            .define(&altered_definition(ac_root, 0, Some(0), 0))
            .is_err()
    );
    models.define(dc_root).unwrap();
    assert!(models.unit(0, &[0, 0]).is_err()); // AC root still absent.
    models.define(ac_root).unwrap();
    assert!(models.define(ac_root).is_err());
    assert!(
        models
            .define(&altered_definition(ac_root, 1, None, 1))
            .is_err()
    );
    models
        .define(&altered_definition(ac_root, 17, Some(1), 0))
        .unwrap();
    assert!(models.finish().is_err());
    assert!(
        models
            .define(&altered_definition(ac_root, 18, Some(1), 0))
            .is_err()
    );
    assert!(models.unit(0, &[0, 0]).is_err());
    assert!(models.unit(1, &selected_unit(0, 17)).is_err());
    assert!(models.unit(1, &selected_unit(1, 0)).is_err());
    let body = selected_unit(1, 17);
    let captured = models.unit(1, &body).unwrap();
    assert_eq!((captured.role(), captured.id()), (1, 1));
    assert!(models.unit(1, &selected_unit(2, 17)).is_err()); // expired, not inherited.
    models
        .define(&altered_definition(ac_root, u64::MAX, None, 0))
        .unwrap();
    let max_body = selected_unit(2, u64::MAX);
    assert_eq!(models.unit(1, &max_body).unwrap().id(), 2);
    assert!(
        models
            .define(&altered_definition(ac_root, u64::MAX - 1, None, 0))
            .is_err()
    );
    assert_eq!(models.unit(1, &selected_unit(3, 0)).unwrap().id(), 3);
    models.finish().unwrap();
    drop(models);
    assert_eq!(captured.setup().info(), &info); // ownership survives registry expiry/drop.
}

#[test]
fn transient_capacity_follows_the_final_job_owner_and_can_be_reused() {
    let info = ImageInfo::new(41, 29, Channels::Rgb, SampleType::U8);
    let source = pixels(&info);
    let config = ImiEncoderConfig::lossy(73.0)
        .with_column_groups(Some(16))
        .tune_lossy(|t| {
            t.color = LossyColor::QYbr;
            t.exact_blocks = Some(0.0);
            t.aq_gamma = 0.0;
            t.stripe_block_rows = 2;
            t.lab.seed_bank = 0;
        });
    let encoded = config
        .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
        .unwrap();
    let bound = u64::try_from(3 * decoder_table_bytes() + (1 << 20)).unwrap();
    let session = DecodeSession::new(DecodePolicy::default().with_max_working_bytes(bound));
    let (setup, roots) = setup_and_roots(&encoded, &session);
    let ac_root = &roots.iter().find(|(role, _)| *role == 1).unwrap().1;
    let mut models = LossyModels::new(setup, &session);
    for (_, root) in &roots {
        models.define(root).unwrap();
    }
    for id in 1..=128 {
        models
            .define(&altered_definition(ac_root, id, Some(0), 0))
            .unwrap();
        let captured = models.take(1, 0, id).unwrap();
        // A worker can own and release the immutable model without borrowing
        // the single-threaded loader/session or carrying another unit's state.
        #[cfg(feature = "std")]
        std::thread::spawn(move || drop(captured)).join().unwrap();
        #[cfg(not(feature = "std"))]
        drop(captured);
    }
    let mut held = Vec::new();
    let mut denied = None;
    for id in 129..=256 {
        match models.define(&altered_definition(ac_root, id, Some(0), 0)) {
            Ok(()) => held.push(models.take(1, 0, id).unwrap()),
            Err(Error::TooLarge) => {
                denied = Some(id);
                break;
            }
            Err(error) => panic!("unexpected refusal: {error:?}"),
        }
    }
    let retry = denied.expect("outstanding job tables must exhaust the working allowance");
    drop(held);
    models
        .define(&altered_definition(ac_root, retry, Some(0), 0))
        .unwrap();
    drop(models.take(1, 0, retry).unwrap());
    models.finish().unwrap();
    assert!(session.usage().peak_planned_working_bytes <= bound);
}

#[test]
fn v4_srgb_power_transfer_agrees_across_decode_routes() {
    for sample in [SampleType::U8, SampleType::U16] {
        let info = ImageInfo::new(97, 81, Channels::Rgba, sample);
        let mut source = pixels(&info);
        if sample == SampleType::U8 {
            for (i, px) in source.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                px[0] = (i % 256) as u8;
                px[1] = ((i / 3) % 256) as u8;
            }
        } else {
            for (i, px) in source.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let r = ((i * 257) % 65536) as u16;
                let g = (((i / 3) * 257) % 65536) as u16;
                px[0..2].copy_from_slice(&r.to_ne_bytes());
                px[2..4].copy_from_slice(&g.to_ne_bytes());
            }
        }
        let image = ImageRef::packed(&source, &info);
        let metadata = Metadata::default();
        for coder in [LossyEntropy::RunLevel, LossyEntropy::SplitHuf] {
            let config = ImiEncoderConfig::lossy(91.0)
                .with_column_groups(Some(32))
                .tune_lossy(|t| {
                    t.color = LossyColor::Xyb;
                    t.entropy = coder;
                    t.stripe_block_rows = 2;
                });
            let encoded = config.encode_samples_raw(image, &metadata).unwrap();
            let session = DecodeSession::new(DecodePolicy::default());
            let codec = LossyFile::open(&encoded, tile_limits(), &session).unwrap();
            assert!(crate::lossy::xyb_power::supports(&info, LossyColor::Xyb));
            assert!(codec.inspection_setup().parameters.xfer16.is_none());
            let expected = crate::v1::decode(&encoded).unwrap().1;
            #[cfg(feature = "std")]
            for workers in [1, 2, 4, 8] {
                let mut full = vec![0; expected.len()];
                crate::v1::decode_into_threads(&encoded, &mut full, info.row_bytes(), workers)
                    .unwrap();
                assert_eq!(full, expected);
            }
            #[cfg(feature = "std")]
            crate::v4::feed_tests::check_stream(&encoded, &expected, &info);
            let rect = crate::planes::Rect::new(27, 14, 45, 39);
            let bpp = info.bytes_per_pixel();
            let row = rect.width() as usize * bpp;
            let stride = row + 11;
            let mut cropped = vec![0xa7; stride * rect.height() as usize];
            crate::region::decode_region(&encoded, rect, &mut cropped, stride).unwrap();
            for (y, out) in cropped.chunks_exact(stride).enumerate() {
                let offset = (rect.y() as usize + y) * info.row_bytes() + rect.x() as usize * bpp;
                assert_eq!(&out[..row], &expected[offset..offset + row]);
                assert!(out[row..].iter().all(|&byte| byte == 0xa7));
            }
        }
    }
}

#[test]
fn v4_lossy_groups_agree_across_samples_alpha_coders_and_restarts() {
    for (sample, channels, color) in [
        (SampleType::U8, Channels::Rgb, LossyColor::QYbr),
        (SampleType::U8, Channels::GrayAlpha, LossyColor::Xyb),
        (SampleType::U16, Channels::Rgba, LossyColor::QYbr),
        (SampleType::U16, Channels::Rgba, LossyColor::Xyb),
        (SampleType::F16, Channels::Rgba, LossyColor::Xyb),
        (SampleType::F32, Channels::Rgb, LossyColor::Xyb),
        (SampleType::U32, Channels::Rgba, LossyColor::QYbr),
    ] {
        let info = ImageInfo::new(41, 29, channels, sample);
        let source = pixels(&info);
        for coder in [LossyEntropy::RunLevel, LossyEntropy::SplitHuf] {
            for compact in if coder == LossyEntropy::RunLevel {
                &[false, true][..]
            } else {
                &[false][..]
            } {
                for aq in [false, true] {
                    let config = ImiEncoderConfig::lossy(73.0)
                        .with_column_groups(Some(16))
                        .tune_lossy(|t| {
                            t.color = color;
                            t.entropy = coder;
                            t.compact_streams = *compact;
                            t.stripe_block_rows = 2;
                            t.aq_gamma = if aq { 1.0 } else { 0.0 };
                            t.exact_blocks = Some(0.0);
                            t.small_transforms = false;
                            t.adaptive_partitions = false;
                            t.freq_zero_bias = false;
                            t.lab.seed_bank = 0;
                        });
                    let v4 = config
                        .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
                        .unwrap();
                    let expected = check_v4_routes(&v4, &info);
                    #[cfg(feature = "std")]
                    crate::v4::feed_tests::check_stream(&v4, &expected, &info);
                    let file_session = DecodeSession::new(DecodePolicy::default());
                    let file = LossyFile::open(&v4, tile_limits(), &file_session).unwrap();
                    let row = info.width as usize * info.bytes_per_pixel();
                    let stride = row + 17;
                    let mut output = vec![0x9B; stride * info.height as usize];
                    file.decode_into(&mut output, stride).unwrap();
                    for y in 0..info.height as usize {
                        assert_eq!(&output[y * stride..][..row], &expected[y * row..][..row]);
                        assert!(
                            output[y * stride + row..(y + 1) * stride]
                                .iter()
                                .all(|&b| b == 0x9B)
                        );
                    }
                    // Retain every job past full traversal, tile close and registry drop,
                    // and verify concurrent multi-worker decode agrees bit-for-bit.
                    let file_session = DecodeSession::new(DecodePolicy::default());
                    let file = LossyFile::open(&v4, tile_limits(), &file_session).unwrap();
                    let mut jobs = Vec::new();
                    file.visit_groups(|work| {
                        jobs.push(work);
                        Ok(())
                    })
                    .unwrap();
                    for work in jobs {
                        let rect = work.rect().unwrap();
                        let row = rect.width() as usize * info.bytes_per_pixel();
                        let stride = row + 13;
                        let mut result = vec![0xA7; stride * rect.height() as usize];
                        work.decode_into(
                            &mut result,
                            stride,
                            &DecodeSession::new(DecodePolicy::default()),
                        )
                        .unwrap();
                        #[cfg(feature = "std")]
                        std::thread::scope(|scope| {
                            let mut joins = Vec::new();
                            for _ in 0..4 {
                                let work = &work;
                                joins.push(scope.spawn(move || {
                                    let mut px = vec![0xA7; stride * rect.height() as usize];
                                    let worker = DecodeSession::new(
                                        DecodePolicy::default().with_max_working_bytes(8 << 20),
                                    );
                                    work.decode_into(&mut px, stride, &worker).unwrap();
                                    px
                                }));
                            }
                            for join in joins {
                                assert_eq!(join.join().unwrap(), result);
                            }
                        });
                        for y in 0..rect.height() as usize {
                            let at = ((rect.y() as usize + y) * info.width as usize
                                + rect.x() as usize)
                                * info.bytes_per_pixel();
                            assert_eq!(
                                &result[y * stride..][..row],
                                &expected[at..][..row],
                                "{sample:?} {channels:?} {coder:?} aq{aq} compact{compact} row{y}"
                            );
                            assert!(
                                result[y * stride + row..(y + 1) * stride]
                                    .iter()
                                    .all(|&v| v == 0xA7)
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn complete_lossy_files_reject_late_damage_after_provisional_groups() {
    let info = ImageInfo::new(41, 29, Channels::Rgba, SampleType::U8);
    let source = pixels(&info);
    let config = ImiEncoderConfig::lossy(73.0)
        .with_column_groups(Some(16))
        .tune_lossy(|t| {
            t.color = LossyColor::QYbr;
            t.exact_blocks = Some(0.0);
            t.stripe_block_rows = 2;
            t.lab.seed_bank = 0;
        });
    let file = config
        .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
        .unwrap();
    check_v4_routes(&file, &info);
    let session = DecodeSession::new(DecodePolicy::default());
    let parsed = crate::v4::file::parse_file(&file, &session).unwrap();
    let color = parsed.header.lossy_color.unwrap();
    let opened = LossyFile::open(&file, tile_limits(), &session).unwrap();
    let (groups_x, groups_y) = opened.layout().group_grid();
    let total_groups = usize::try_from(u64::from(groups_x) * u64::from(groups_y)).unwrap();
    drop(opened);
    let (_, prefix, _) = LossyGroupDecoder::with_directory(
        info.clone(),
        color,
        parsed.declared,
        parsed.data,
        tile_limits(),
        &session,
    )
    .unwrap();
    let object_start = parsed.data.as_ptr() as usize - file.as_ptr() as usize + prefix;
    let mut reader = LossyGroupDecoder::new(
        info.clone(),
        color,
        parsed.declared,
        parsed.data,
        tile_limits(),
        &session,
    )
    .unwrap()
    .0;
    let mut at = object_start;
    let end = loop {
        let event = reader.read(&file[at..]).unwrap();
        let entry = event.entry();
        if matches!(event, LossyEvent::End { .. }) {
            break at;
        }
        at += entry.entry.record_len as usize;
    };
    let mut damaged = file.clone();
    // End body starts after the one-byte tag and one-byte length in this fixture.
    assert_eq!(damaged[end], 67);
    assert!(damaged[end + 1] < 128);
    damaged[end + 2] ^= 1;
    let check = DecodeSession::new(DecodePolicy::default());
    let opened = LossyFile::open(&damaged, tile_limits(), &check).unwrap();
    let mut delivered = 0;
    assert!(
        opened
            .visit_groups(|_| {
                delivered += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(delivered, total_groups);
    for cut in [0, 1, object_start, end, file.len() - 1] {
        let check = DecodeSession::new(DecodePolicy::default());
        let mut out = vec![0; info.checked_buffer_len().unwrap()];
        assert!(
            LossyFile::open(&file[..cut], tile_limits(), &check)
                .and_then(|f| f.decode_into(&mut out, info.row_bytes()))
                .is_err()
        );
    }
    let cancelled = DecodeSession::with_cancel(DecodePolicy::default(), || true);
    assert!(matches!(
        LossyFile::open(&file, tile_limits(), &cancelled),
        Err(Error::Cancelled)
    ));
    let denied = DecodeSession::new(DecodePolicy::default().with_max_working_bytes(1));
    assert!(matches!(
        LossyFile::open(&file, tile_limits(), &denied),
        Err(Error::TooLarge)
    ));
}

#[test]
fn complete_lossy_files_retain_channel_plans_and_mixed_partitions() {
    use crate::{
        ChannelSampling as Sampling, LossyChannelLayout as Layout, LossyTransform as Transform,
    };
    let info = ImageInfo::new(41, 29, Channels::Rgba, SampleType::U8);
    let source = pixels(&info);
    let mut cases = Vec::new();
    for transform in [
        Transform::Dct8,
        Transform::Dct4,
        Transform::Dct2,
        Transform::Adaptive4,
    ] {
        for sampling in [
            Sampling::Full,
            Sampling::HalfHorizontal,
            Sampling::HalfVertical,
            Sampling::HalfBoth,
        ] {
            cases.push((Some([Layout::new(transform, sampling); 3]), false));
        }
    }
    cases.extend([(None, false), (None, true)]);
    for coder in [LossyEntropy::RunLevel, LossyEntropy::SplitHuf] {
        for (layouts, defaults) in &cases {
            let config = ImiEncoderConfig::lossy(58.0)
                .with_column_groups(Some(16))
                .tune_lossy(|t| {
                    t.coding_defaults = *defaults;
                    t.color = LossyColor::QYbr;
                    t.entropy = coder;
                    t.stripe_block_rows = 2;
                    t.exact_blocks = Some(0.0);
                    t.lab.seed_bank = 0;
                    t.aq_gamma = 1.0;
                    t.freq_zero_bias = true;
                    if let Some(layouts) = layouts {
                        t.channel_layouts = *layouts;
                    } else {
                        t.adaptive_partitions = true;
                    }
                });
            let v4 = config
                .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
                .unwrap();
            let expected = check_v4_routes(&v4, &info);
            #[cfg(feature = "std")]
            crate::v4::feed_tests::check_stream(&v4, &expected, &info);
            let session = DecodeSession::new(DecodePolicy::default());
            let mut actual = vec![0; expected.len()];
            LossyFile::open(&v4, tile_limits(), &session)
                .unwrap()
                .decode_into(&mut actual, info.row_bytes())
                .unwrap();
            assert_eq!(
                actual, expected,
                "{coder:?} layouts={layouts:?} defaults={defaults}"
            );
        }
    }
}

#[test]
fn exact_packing_shares_stripes_between_groups_without_delaying_unrelated_jobs() {
    let info = ImageInfo::new(41, 77, Channels::Rgba, SampleType::U8);
    let source = pixels(&info);
    for coder in [LossyEntropy::RunLevel, LossyEntropy::SplitHuf] {
        let config = ImiEncoderConfig::lossy(93.0)
            .with_column_groups(Some(16))
            .tune_lossy(|t| {
                t.color = LossyColor::QYbr;
                t.entropy = coder;
                t.stripe_block_rows = 2;
                t.exact_blocks = Some(1000.0);
                t.aq_gamma = 0.0;
                t.lab.seed_bank = 0;
            });
        let v4 = config
            .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
            .unwrap();
        let expected = check_v4_routes(&v4, &info);
        #[cfg(feature = "std")]
        crate::v4::feed_tests::check_stream(&v4, &expected, &info);
        let check = DecodeSession::new(DecodePolicy::default());
        let opened = LossyFile::open(&v4, tile_limits(), &check).unwrap();
        assert!(
            opened.inspection_setup().exact.is_some(),
            "fixture must select exact blocks"
        );
        let (groups_x, groups_y) = opened.layout().group_grid();
        let total_groups = usize::try_from(u64::from(groups_x) * u64::from(groups_y)).unwrap();
        let mut out = vec![0; expected.len()];
        opened.decode_into(&mut out, info.row_bytes()).unwrap();
        assert_eq!(out, expected);
        let check = DecodeSession::new(DecodePolicy::default());
        let mut jobs = Vec::new();
        LossyFile::open(&v4, tile_limits(), &check)
            .unwrap()
            .visit_groups(|work| {
                jobs.push(work);
                Ok(())
            })
            .unwrap();
        assert_eq!(jobs.len(), total_groups);
        for work in jobs.into_iter().rev() {
            let rect = work.rect().unwrap();
            let row = rect.width() as usize * info.bytes_per_pixel();
            let mut output = vec![0; row * rect.height() as usize];
            work.decode_into(
                &mut output,
                row,
                &DecodeSession::new(DecodePolicy::default()),
            )
            .unwrap();
            for y in 0..rect.height() as usize {
                let at = ((rect.y() as usize + y) * info.width as usize + rect.x() as usize)
                    * info.bytes_per_pixel();
                assert_eq!(&output[y * row..][..row], &expected[at..][..row]);
            }
        }
    }
}

#[test]
fn nonuniform_dc_and_keep_controls_roundtrip_with_reference() {
    let info = ImageInfo::new(41, 77, Channels::Rgb, SampleType::U8);
    let reference = pixels(&info);
    let mut current = reference.clone();
    for y in 24..40 {
        for x in 8..29 {
            current[(y * info.width as usize + x) * 3] ^= 0x5A;
        }
    }
    for coder in [LossyEntropy::RunLevel, LossyEntropy::SplitHuf] {
        for aq in [false, true] {
            for keep in [false, true] {
                let config = ImiEncoderConfig::lossy(67.0)
                    .with_column_groups(Some(16))
                    .tune_lossy(|t| {
                        t.coding_defaults = true;
                        t.dc_coverage = Some(vec![vec![1, 3, 1], vec![2, 1, 2], vec![3, 2]]);
                        t.color = LossyColor::QYbr;
                        t.entropy = coder;
                        t.stripe_block_rows = 2;
                        t.exact_blocks = Some(0.0);
                        t.aq_gamma = if aq { 1.0 } else { 0.0 };
                        t.lab.seed_bank = 0;
                    });
                let cfg = config.lossy_config();
                let v4 = encode_lossy_v4_frame(
                    &current,
                    info.row_bytes(),
                    &info,
                    &Metadata::default(),
                    &cfg,
                    keep.then_some((reference.as_slice(), info.row_bytes())),
                )
                .unwrap();
                let check = DecodeSession::new(DecodePolicy::default());
                let opened = LossyFile::open(&v4, tile_limits(), &check).unwrap();
                assert_eq!(matches!(opened.inspection_setup().control, 3 | 4), keep);
                let mut out = vec![0; info.checked_buffer_len().unwrap()];
                opened
                    .decode_with_reference(
                        &mut out,
                        info.row_bytes(),
                        keep.then(|| ImageRef::packed(&reference, &info)),
                    )
                    .unwrap();
                let mut via_inter = reference.clone();
                crate::v1::decode_into_inter(
                    &v4,
                    &mut via_inter,
                    info.row_bytes(),
                    keep,
                    None,
                    true,
                )
                .unwrap();
                assert_eq!(out, via_inter, "{coder:?} aq{aq} keep{keep}");
                if keep {
                    let check = DecodeSession::new(DecodePolicy::default());
                    assert!(
                        LossyFile::open(&v4, tile_limits(), &check)
                            .unwrap()
                            .decode_into(&mut out, info.row_bytes())
                            .is_err()
                    );
                }
            }
        }
    }
}

#[test]
fn file_seed_policy_preserves_trellis_coefficients_and_pixels() {
    let info = ImageInfo::new(65, 49, Channels::Rgb, SampleType::U8);
    let mut random = 19u32;
    let source = (0..info.row_bytes() * info.height as usize)
        .map(|_| {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (random >> 24) as u8
        })
        .collect::<Vec<_>>();
    let image = ImageRef::packed(&source, &info);
    let meta = Metadata::default();
    for (quality, effort) in [(5.0, 9.0), (50.0, 10.0)] {
        for (coder, tier) in [
            (LossyEntropy::RunLevel, None),
            (LossyEntropy::SplitHuf, None),
            (LossyEntropy::RunLevel, Some(crate::DecodeSpeed::Compact)),
        ] {
            let config = ImiEncoderConfig::lossy(quality)
                .with_effort(effort)
                .with_decode_speed(tier)
                .with_threads(1)
                .with_column_groups(Some(u32::MAX))
                .tune_lossy(|t| {
                    t.color = LossyColor::Xyb;
                    t.entropy = coder;
                    t.stripe_block_rows = 8;
                    t.exact_blocks = Some(0.0);
                });
            let seeded = config.encode_samples_raw(image, &meta).unwrap();
            let explicit = config
                .tune_lossy(|t| t.lab.seed_bank = 0)
                .encode_samples_raw(image, &meta)
                .unwrap();
            let ctx = (quality, effort, coder, tier);
            assert_eq!(crate::parse::header::header_version(&seeded).unwrap(), 4);
            assert_eq!(inspect_models(&explicit).unwrap().1.bank, 0);
            let (_, _, seeded_q, _, _) = inspect_quantized(&seeded).unwrap();
            let (_, _, explicit_q, _, _) = inspect_quantized(&explicit).unwrap();
            assert!(seeded_q == explicit_q, "coefficient disagreement: {ctx:?}");
            assert!(
                crate::v1::decode(&seeded).unwrap().1 == crate::v1::decode(&explicit).unwrap().1,
                "pixel disagreement: {ctx:?}",
            );
        }
    }
}

#[test]
fn seed_local_and_shared_model_files_keep_pixels_and_metadata() {
    let info = ImageInfo::new(137, 129, Channels::Rgba, SampleType::U8);
    let source = pixels(&info);
    for coder in [LossyEntropy::RunLevel, LossyEntropy::SplitHuf] {
        for bank in [0, 1] {
            for mode in 0..3 {
                if mode == 1 && coder == LossyEntropy::SplitHuf {
                    continue;
                }
                let config = ImiEncoderConfig::lossy(83.0)
                    .with_column_groups(Some(64))
                    .tune_lossy(|t| {
                        t.coding_defaults = true;
                        t.local_ans_contexts = mode == 1;
                        t.model_references = mode == 2;
                        t.color = LossyColor::QYbr;
                        t.entropy = coder;
                        t.stripe_block_rows = 2;
                        t.exact_blocks = Some(0.0);
                        t.lab.seed_bank = bank;
                        t.lab.seed_exact = true;
                        t.aq_gamma = 0.5;
                    });
                let mut file = config
                    .encode_samples_raw(ImageRef::packed(&source, &info), &Metadata::default())
                    .unwrap();
                crate::container::put_chunk(&mut file, b"xTRA", b"retained ancillary bytes");
                let expected = check_v4_routes(&file, &info);
                #[cfg(feature = "std")]
                crate::v4::feed_tests::check_stream(&file, &expected, &info);
                let check = DecodeSession::new(DecodePolicy::default());
                let opened = LossyFile::open(&file, tile_limits(), &check).unwrap();
                assert_eq!(
                    opened.metadata().unwrap().chunks.last().unwrap().data,
                    b"retained ancillary bytes"
                );
                let mut out = vec![0; expected.len()];
                opened.decode_into(&mut out, info.row_bytes()).unwrap();
                assert_eq!(out, expected, "{coder:?} bank{bank} mode{mode}");
            }
        }
    }
}
