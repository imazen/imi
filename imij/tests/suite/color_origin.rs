//! Historical carriers survive independently of active rendering metadata.
use crate::common;
use imij::{Channels, Chunk, Error, ImageInfo, Metadata, SampleType};
use std::borrow::Cow;
use std::sync::Arc;
use zencodec::animation::FrameDuration as CodecFrameDuration;
use zencodec::color::ColorAuthority;
use zencodec::decode::{AnimationFrameDecoder, Decode, DecodeJob, DecoderConfig};
use zencodec::encode::{AnimationFrameEncoder, EncodeJob, Encoder, EncoderConfig};
use zenpixels::{Cicp, ColorOrigin, OriginKind, PixelFormat, PixelView};

fn origins() -> Vec<ColorOrigin> {
    vec![
        ColorOrigin::assumed(),
        ColorOrigin::gama_chrm(),
        ColorOrigin::from_icc(Arc::from(&b"historical profile"[..])),
        ColorOrigin::from_icc(Arc::from(&b""[..])),
        ColorOrigin::from_cicp(Cicp::BT2100_PQ_RGB),
        ColorOrigin::from_icc_and_cicp(Arc::from(&b"superseded profile"[..]), Cicp::DISPLAY_P3),
    ]
}

#[test]
fn historical_carriers_do_not_change_pixels_or_active_color() {
    let info = ImageInfo::new(7, 3, Channels::Rgb, SampleType::U8);
    let pixels: Vec<u8> = (0..63).map(|i| (i * 71) as u8).collect();
    let config = imij::ImiEncoderConfig::default().with_checksum(true);
    let plain = config
        .encode_samples(
            imij::ImageRef::new(&pixels, 21, &info),
            &Metadata::default(),
        )
        .unwrap();
    for origin in origins() {
        let mut metadata = {
            let mut _m = Metadata::default();
            _m.set_orientation(1);
            _m
        };
        metadata.set_color_origin(Some(&origin)).unwrap();
        assert_eq!(metadata.color_origin().unwrap().as_ref(), Some(&origin));
        let file = config
            .encode_samples(imij::ImageRef::new(&pixels, 21, &info), &metadata)
            .unwrap();
        let (actual, parsed) = imij::probe(&file).unwrap();
        assert_eq!(actual, info);
        assert_eq!(parsed, metadata);
        assert_eq!(imij::decode(&file).unwrap().1, pixels);
        let data = |file: &[u8]| {
            common::parts(file)
                .1
                .into_iter()
                .find(|c| c.0 == *b"DATA")
                .unwrap()
                .1
        };
        assert_eq!(data(&file), data(&plain));
        assert_eq!(
            imij::probe(&imij::compress_metadata(&file, 1 << 20).unwrap())
                .unwrap()
                .1,
            metadata
        );
        #[cfg(feature = "std")]
        {
            let mut rows = Vec::new();
            let (_, read) =
                imij::decode_reader(file.as_slice(), &imij::Limits::default(), |_, _, row| {
                    rows.extend_from_slice(row);
                    Ok(())
                })
                .unwrap();
            assert_eq!(rows, pixels);
            assert_eq!(read, metadata);
        }
        let out = imij::codec::DecodeConfig::default()
            .job()
            .decoder(Cow::Borrowed(&file), &[])
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(
            out.info().source_color.color_authority,
            ColorAuthority::Cicp
        );
        assert!(out.info().source_color.icc_profile.is_none());
        assert_eq!(out.info().source_color.cicp, Some(Cicp::SRGB));
        assert_eq!(out.pixels().format(), &PixelFormat::RGB8_SRGB);
        assert_eq!(
            out.extras::<imij::codec::DecodedMetadata>()
                .unwrap()
                .metadata
                .color_origin()
                .unwrap(),
            Some(origin)
        );
        let strict = imij::codec::DecodeConfig::default()
            .job()
            .try_with_policy(zencodec::decode::DecodePolicy::untrusted_minimal())
            .unwrap()
            .decoder(Cow::Borrowed(&file), &[])
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(
            strict
                .extras::<imij::codec::DecodedMetadata>()
                .unwrap()
                .metadata
                .color_origin()
                .unwrap(),
            None
        );
    }
}

#[test]
fn typed_reader_validates_record_and_setter_replaces_only_origin() {
    for bytes in [
        vec![],
        vec![1],
        vec![1, 0, 0],
        vec![1, 0, 0, 2],
        vec![1, 0, 0, 2, 1, 13, 0, 2],
        vec![1, 0, 0, 0, 7],
    ] {
        let meta = {
            let mut _m = Metadata::default();
            _m.set_chunks(vec![Chunk {
                tag: *b"cORg",
                data: bytes,
            }]);
            _m
        };
        assert!(matches!(meta.color_origin(), Err(Error::Corrupt(_))));
    }
    for bytes in [
        vec![2],
        vec![1, 5, 0, 0],
        vec![1, 0, 2, 0],
        vec![1, 0, 0, 4],
    ] {
        let meta = {
            let mut _m = Metadata::default();
            _m.set_chunks(vec![Chunk {
                tag: *b"cORg",
                data: bytes,
            }]);
            _m
        };
        assert!(matches!(meta.color_origin(), Err(Error::Unsupported(_))));
    }
    let mut meta = {
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![9]));
        _m.set_chunks(vec![Chunk {
            tag: *b"tEXt",
            data: vec![42],
        }]);
        _m
    };
    meta.set_color_origin(Some(&ColorOrigin::assumed()))
        .unwrap();
    meta.push_chunk(meta.chunks()[1].clone());
    assert_eq!(
        meta.color_origin(),
        Err(Error::Corrupt("repeated color origin"))
    );
    meta.set_color_origin(Some(&ColorOrigin::gama_chrm()))
        .unwrap();
    assert_eq!(meta.chunks().len(), 2);
    assert_eq!(
        meta.color_origin().unwrap().unwrap().kind(),
        OriginKind::GamaChrm
    );
    meta.set_color_origin(None).unwrap();
    assert_eq!(
        meta.chunks(),
        [Chunk {
            tag: *b"tEXt",
            data: vec![42]
        }]
    );
    assert_eq!(meta.icc(), Some(&[9][..]));
}

#[test]
fn shared_whole_and_group_jobs_carry_origin() {
    let pixels = [7u8; 7 * 3 * 3];
    let origin = ColorOrigin::from_icc_and_cicp(Arc::from(&b"old ICC"[..]), Cicp::DISPLAY_P3);
    for config in [
        imij::ImiEncoderConfig::default(),
        imij::ImiEncoderConfig::default().with_row_groups(Some(imij::RowGroups::new(
            2,
            1,
            16 << 20,
        ))),
    ] {
        let out = config
            .clone()
            .job()
            .with_color_origin(origin.clone())
            .encoder()
            .unwrap()
            .encode(PixelView::new(&pixels, 7, 3, 21, PixelFormat::RGB8_SRGB).unwrap())
            .unwrap();
        let (info, meta) = imij::probe(out.data()).unwrap();
        assert_eq!(info.cicp(), imij::Cicp::SRGB);
        assert!(meta.icc().is_none());
        assert_eq!(meta.color_origin().unwrap(), Some(origin.clone()));
        assert_eq!(imij::decode(out.data()).unwrap().1, pixels);
    }
}

#[test]
fn sequence_items_keep_their_own_origin_and_shared_animation_filters_it() {
    let info = ImageInfo::new(7, 3, Channels::Rgb, SampleType::U8);
    let pixels = [7u8; 63];
    let origins = origins();
    for kind in [imij::SequenceKind::Pages, imij::SequenceKind::Animation] {
        let mut encoder = imij::SequenceEncoder::new(
            kind,
            imij::FrameConfig::new(imij::ImiEncoderConfig::default()),
        );
        for origin in &origins {
            let mut metadata = Metadata::default();
            metadata.set_color_origin(Some(origin)).unwrap();
            encoder
                .push(imij::SequenceItem::new(&pixels, 21, &info).with_metadata(&metadata))
                .unwrap();
        }
        let file = encoder.finish().unwrap();
        let mut native = imij::FrameDecoder::new(&file).unwrap();
        for origin in &origins {
            native.next_frame().unwrap().unwrap();
            assert_eq!(
                native
                    .frame_metadata()
                    .unwrap()
                    .color_origin()
                    .unwrap()
                    .as_ref(),
                Some(origin)
            );
        }
        if kind == imij::SequenceKind::Animation {
            for retain in [true, false] {
                let job = imij::codec::DecodeConfig::default().job();
                let job = if retain {
                    job
                } else {
                    job.try_with_policy(zencodec::decode::DecodePolicy::untrusted_minimal())
                        .unwrap()
                };
                let mut decoder = job
                    .animation_frame_decoder(Cow::Borrowed(&file), &[])
                    .unwrap();
                for origin in &origins {
                    let frame = decoder.render_next_frame_owned(None).unwrap().unwrap();
                    let meta = &frame
                        .extras::<imij::codec::DecodedFrameMetadata>()
                        .unwrap()
                        .metadata;
                    assert_eq!(
                        meta.color_origin().unwrap().as_ref(),
                        retain.then_some(origin)
                    );
                }
            }
        }
    }
}

#[test]
fn shared_animation_job_retains_historical_color_without_active_icc() {
    let origin = ColorOrigin::from_icc(Arc::from(&b"historical only"[..]));
    let raw = [19u8; 63];
    let mut encoder = imij::ImiEncoderConfig::default()
        .job()
        .with_color_origin(origin.clone())
        .animation_frame_encoder()
        .unwrap();
    for _ in 0..2 {
        encoder
            .push_frame(
                PixelView::new(&raw, 7, 3, 21, PixelFormat::RGB8_SRGB).unwrap(),
                CodecFrameDuration::from_millis(20),
                None,
            )
            .unwrap();
    }
    let file = encoder.finish(None).unwrap();
    let (_, metadata) = imij::probe(file.data()).unwrap();
    assert_eq!(metadata.color_origin().unwrap(), Some(origin));
    assert!(metadata.icc().is_none());
    let mut native = imij::FrameDecoder::new(file.data()).unwrap();
    let mut canvas = vec![0; 63];
    for _ in 0..2 {
        native.next_frame().unwrap().unwrap();
        native.decode_into(&mut canvas, 21, 1).unwrap();
        assert_eq!(canvas, raw);
    }
}

#[test]
fn historical_cicp_does_not_override_current_icc() {
    let mut info = ImageInfo::new(1, 1, Channels::Rgb, SampleType::U8);
    info.set_cicp(imij::Cicp::UNSPECIFIED);
    let mut metadata = {
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![7; 128]));
        _m
    };
    metadata
        .set_color_origin(Some(&ColorOrigin::from_cicp(Cicp::BT2100_PQ_RGB)))
        .unwrap();
    let file = imij::ImiEncoderConfig::default()
        .encode_samples(imij::ImageRef::new(&[1, 2, 3], 3, &info), &metadata)
        .unwrap();
    let out = imij::codec::DecodeConfig::default()
        .job()
        .decoder(Cow::Borrowed(&file), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(out.info().source_color.color_authority, ColorAuthority::Icc);
    assert_eq!(
        out.info().source_color.icc_profile.as_deref(),
        Some(&[7; 128][..])
    );
    assert_eq!(out.info().source_color.cicp, Some(Cicp::new(2, 2, 0, true)));
    assert!(matches!(
        imij::codec::DecodeConfig::default()
            .job()
            .try_with_policy(zencodec::decode::DecodePolicy::untrusted_minimal())
            .unwrap()
            .probe_full(&file)
            .map_err(|err| err.decompose().0),
        Err(imij::codec::DecodeError::Codec(Error::Unsupported(_)))
    ));
}
