use imij::ImiEncoderConfig;
use imij::codec::{DecodeConfig, DecodeError, DecodedMetadata};
use imij::{Channels, Error, ImageInfo, Metadata, SampleType};
use std::borrow::Cow;
use zencodec::ResourceLimits;
use zencodec::color::ColorAuthority;
use zencodec::decode::{
    Decode, DecodeJob, DecodeRowSink, DecoderConfig, RowStrip, StreamingDecode,
};
use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};
use zenpixels::{ColorSpace, PixelFormat, PixelView, PixelViewMut, Primaries, Transfer};

fn file(info: &ImageInfo, meta: &Metadata) -> (Vec<u8>, Vec<u8>) {
    let raw: Vec<u8> = (0..info.checked_buffer_len().unwrap())
        .map(|i| (i * 71 + i / 17) as u8)
        .collect();
    let enc = {
        let mut cfg = imij::ImiEncoderConfig::default();
        cfg = cfg.with_effort(0.0);
        cfg
    }
    .encode_samples(imij::ImageRef::new(&raw, info.row_bytes(), info), meta)
    .unwrap();
    (enc, raw)
}
struct Sink {
    bytes: Vec<u8>,
    stride: usize,
    width: u32,
    rows: u32,
    count: u32,
    descriptor: PixelFormat,
    finished: bool,
    bad: bool,
    fail: bool,
    fail_begin: bool,
    fail_finish: bool,
}
impl Default for Sink {
    fn default() -> Self {
        Self {
            bytes: vec![],
            stride: 0,
            width: 0,
            rows: 0,
            count: 0,
            descriptor: PixelFormat::RGB8_SRGB,
            finished: false,
            bad: false,
            fail: false,
            fail_begin: false,
            fail_finish: false,
        }
    }
}
impl DecodeRowSink for Sink {
    fn begin(
        &mut self,
        width: u32,
        height: u32,
        descriptor: PixelFormat,
    ) -> Result<(), zencodec::decode::SinkError> {
        if self.fail_begin {
            return Err(Box::new(std::io::Error::other("begin witness")));
        }
        self.stride = (width as usize + 2) * descriptor.bytes_per_pixel();
        self.bytes = vec![0xee; self.stride * height as usize];
        self.width = width;
        self.rows = height;
        self.descriptor = descriptor;
        Ok(())
    }
    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        descriptor: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, zencodec::decode::SinkError> {
        let (y, height, width) = (strip.y, strip.height, strip.width);
        assert_eq!(y, self.count);
        assert_eq!(height, 1);
        assert_eq!(width, self.width);
        assert_eq!(descriptor, &self.descriptor);
        if self.fail {
            return Err(Box::new(std::io::Error::other("sink witness")));
        }
        self.count += 1;
        let width = if self.bad { width - 1 } else { width };
        Ok(PixelViewMut::new(
            &mut self.bytes[y as usize * self.stride..(y + 1) as usize * self.stride],
            width,
            1,
            self.stride,
            descriptor.clone(),
        )
        .unwrap())
    }
    fn finish(&mut self) -> Result<(), zencodec::decode::SinkError> {
        if self.fail_finish {
            return Err(Box::new(std::io::Error::other("finish witness")));
        }
        self.finished = true;
        Ok(())
    }
}
#[test]
fn all_native_baseline_descriptors_owned_borrowed_and_padded_sink() {
    for desc in ImiEncoderConfig::supported_pixel_formats() {
        let stride = 13 * desc.bytes_per_pixel();
        let raw: Vec<u8> = (0..stride * 7).map(|i| (i * 37 + i / 7) as u8).collect();
        let enc = imij::ImiEncoderConfig::default()
            .with_generic_effort(0)
            .job()
            .encoder()
            .unwrap()
            .encode(PixelView::new(&raw, 13, 7, stride, desc.clone()).unwrap())
            .unwrap();
        for data in [Cow::Borrowed(enc.data()), Cow::Owned(enc.data().to_vec())] {
            let mut pull = DecodeConfig::default()
                .job()
                .with_limits(ResourceLimits::none().with_max_memory(16 << 20))
                .buffered_pull_decoder(data.clone(), &[])
                .unwrap();
            assert_eq!(pull.info().width, 13);
            assert_eq!(
                pull.output()
                    .extras::<DecodedMetadata>()
                    .unwrap()
                    .image
                    .width(),
                13
            );
            let (y, batch) = pull.next_batch().unwrap().unwrap();
            assert_eq!((y, batch.width(), batch.height()), (0, 13, 7));
            assert_eq!(batch.format(), desc);
            for row in 0..7 {
                assert_eq!(
                    batch.row(row),
                    &raw[row as usize * stride..(row as usize + 1) * stride]
                );
            }
            assert!(pull.next_batch().unwrap().is_none());
            assert!(pull.next_batch().unwrap().is_none());
            let out = DecodeConfig::default()
                .job()
                .with_limits(ResourceLimits::none().with_max_memory(16 << 20))
                .decoder(data, &[])
                .unwrap()
                .decode()
                .unwrap();
            assert_eq!(out.pixels().format(), desc);
            for y in 0..7 {
                assert_eq!(
                    out.pixels().row(y),
                    &raw[y as usize * stride..(y as usize + 1) * stride]
                );
            }
            assert_eq!(out.extras::<DecodedMetadata>().unwrap().image.width(), 13);
        }
        let mut sink = Sink::default();
        DecodeConfig::default()
            .job()
            .push_decoder(Cow::Borrowed(enc.data()), &mut sink, &[])
            .unwrap();
        assert!(sink.finished);
        assert_eq!(sink.count, 7);
        for y in 0..7 {
            assert_eq!(
                &sink.bytes[y * sink.stride..y * sink.stride + stride],
                &raw[y * stride..(y + 1) * stride]
            );
            assert!(
                sink.bytes[y * sink.stride + stride..(y + 1) * sink.stride]
                    .iter()
                    .all(|&b| b == 0xee)
            );
        }
    }
}
#[test]
fn lossy_and_native_metadata_are_not_reinterpreted() {
    let mut info = ImageInfo::new(19, 11, Channels::Rgba, SampleType::U16)
        .with_significant_bits(&[10; 4])
        .unwrap();
    info.set_alpha_mode(imij::AlphaMode::Premultiplied);
    let mut cll = [0; 8];
    cll[..4].copy_from_slice(&1_234_567u32.to_be_bytes());
    cll[4..].copy_from_slice(&u32::MAX.to_be_bytes());
    let meta = {
        let mut _m = Metadata::default();
        _m.set_orientation(6);
        _m.set_content_light_level(Some(cll));
        _m.set_exif(Some(b"Exif\0\0".to_vec()));
        _m.set_xmp(Some(b"<x>value</x>".to_vec()));
        _m
    };
    let (enc, raw) = file(&info, &meta);
    let out = DecodeConfig::default()
        .job()
        .decoder(Cow::Borrowed(&enc), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(out.extras::<DecodedMetadata>().unwrap().image, info);
    assert_eq!(out.extras::<DecodedMetadata>().unwrap().metadata, meta);
    assert_eq!(out.info().orientation as u8, 6);
    assert_eq!(out.info().source_color.content_light_level, None);
    assert!(!out.info().warnings.is_empty());
    assert_eq!(
        out.pixels().format().alpha(),
        zenpixels::AlphaMode::Premultiplied
    );
    for y in 0..11 {
        assert_eq!(
            out.pixels().row(y),
            &raw[y as usize * info.row_bytes()..(y as usize + 1) * info.row_bytes()]
        );
    }
    let rgb = ImageInfo::new(33, 17, Channels::Rgb, SampleType::U8);
    let (_, raw) = file(&rgb, &Metadata::default());
    let enc = imij::ImiEncoderConfig::lossy(60.0)
        .with_effort(0.0)
        .encode_samples(
            imij::ImageRef::new(&raw, rgb.row_bytes(), &rgb),
            &Metadata::default(),
        )
        .unwrap();
    let expected = imij::decode(&enc).unwrap().1;
    let mut sink = Sink::default();
    DecodeConfig::default()
        .job()
        .push_decoder(Cow::Borrowed(&enc), &mut sink, &[])
        .unwrap();
    for y in 0..17 {
        assert_eq!(
            &sink.bytes[y * sink.stride..y * sink.stride + 99],
            &expected[y * 99..(y + 1) * 99]
        );
    }
}
#[test]
fn metadata_policy_and_compressed_expansion_admission() {
    let info = ImageInfo::new(3, 2, Channels::Rgb, SampleType::U8);
    let meta = {
        let mut _m = Metadata::default();
        _m.set_exif(Some(vec![42; 10000]));
        _m.set_xmp(Some(vec![43; 9000]));
        _m
    };
    let (enc, _) = file(&info, &meta);
    let enc = imij::compress_metadata(&enc, 1 << 20).unwrap();
    assert!(enc.len() < 19000);
    let job = DecodeConfig::default()
        .with_admission(
            imij::decode_resources::DecodePolicy::default().with_max_metadata_bytes(100),
        )
        .job();
    assert!(matches!(
        job.probe_full(&enc).map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::TooLarge))
    ));
    let out = DecodeConfig::default()
        .job()
        .try_with_policy(zencodec::decode::DecodePolicy::untrusted_minimal())
        .unwrap()
        .decoder(Cow::Borrowed(&enc), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert!(out.info().embedded_metadata.is_empty());
    let native = out.extras::<DecodedMetadata>().unwrap();
    assert!(native.metadata.exif().is_none() && native.metadata.xmp().is_none());
    // Specified header CICP (default sRGB) is authoritative over ancillary iCCP.
    let (ancillary_icc, _) = file(&info, &{
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![0; 128]));
        _m
    });
    let out = DecodeConfig::default()
        .job()
        .decoder(Cow::Borrowed(&ancillary_icc), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(
        out.info().source_color.color_authority,
        ColorAuthority::Cicp
    );
    assert!(matches!(
        out.pixels().format().color(),
        ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Srgb,
            ..
        }
    ));
    assert_eq!(out.info().source_color.cicp, Some(zenpixels::Cicp::SRGB));
    assert_eq!(
        out.info().source_color.icc_profile.as_deref(),
        Some(&[0u8; 128][..])
    );
    // Strict policy strips ancillary iCCP cleanly when CICP is authoritative.
    let strict_out = DecodeConfig::default()
        .job()
        .try_with_policy(zencodec::decode::DecodePolicy::untrusted_minimal())
        .unwrap()
        .decoder(Cow::Borrowed(&ancillary_icc), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert!(strict_out.info().source_color.icc_profile.is_none());
    assert_eq!(
        strict_out.info().source_color.color_authority,
        ColorAuthority::Cicp
    );

    // Explicit Cicp::UNSPECIFIED + iCCP makes ICC authoritative.
    let mut unspec = info.clone();
    unspec.set_cicp(imij::Cicp::UNSPECIFIED);
    let (icc, _) = file(&unspec, &{
        let mut _m = Metadata::default();
        _m.set_icc(Some(vec![0; 128]));
        _m
    });
    let out = DecodeConfig::default()
        .job()
        .decoder(Cow::Borrowed(&icc), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(out.info().source_color.color_authority, ColorAuthority::Icc);
    assert!(matches!(
        out.pixels().format().color(),
        ColorSpace::Rgb {
            transfer: Transfer::Unknown,
            ..
        }
    ));
    assert_eq!(
        out.info().source_color.cicp,
        Some(zenpixels::Cicp::new(2, 2, 0, true))
    );
    assert!(matches!(
        DecodeConfig::default()
            .job()
            .try_with_policy(zencodec::decode::DecodePolicy::untrusted_minimal())
            .unwrap()
            .probe_full(&icc)
            .map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::Unsupported(_)))
    ));
}
#[test]
fn limits_cancellation_and_sink_errors() {
    let info = ImageInfo::new(33, 17, Channels::Rgb, SampleType::U8);
    let (enc, _) = file(&info, &Metadata::default());
    for limits in [
        ResourceLimits::none().with_max_pixels(560),
        ResourceLimits::none().with_max_width(32),
        ResourceLimits::none().with_max_input_bytes(enc.len() as u64 - 1),
        ResourceLimits::none().with_max_total_pixels(560),
        ResourceLimits::none().with_max_frames(0),
        ResourceLimits::none().with_max_memory(1),
    ] {
        let mut sink = Sink::default();
        assert!(matches!(
            DecodeConfig::default()
                .job()
                .with_limits(limits)
                .push_decoder(Cow::Borrowed(&enc), &mut sink, &[])
                .map_err(|err| err.decompose().0),
            Err(DecodeError::Codec(Error::TooLarge))
        ));
        assert_eq!(sink.count, 0);
        assert!(!sink.finished);
    }
    let mut bad = Sink {
        bad: true,
        ..Default::default()
    };
    assert!(matches!(
        DecodeConfig::default()
            .job()
            .push_decoder(Cow::Borrowed(&enc), &mut bad, &[])
            .map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::InvalidInput(_)))
    ));
    assert!(!bad.finished);
    assert!(bad.bytes.iter().all(|&b| b == 0xee));
    let mut fail = Sink {
        fail: true,
        ..Default::default()
    };
    let e = DecodeConfig::default()
        .job()
        .push_decoder(Cow::Borrowed(&enc), &mut fail, &[])
        .unwrap_err();
    match e.decompose().0 {
        DecodeError::Sink(e) => assert_eq!(
            e.downcast_ref::<std::io::Error>().unwrap().to_string(),
            "sink witness"
        ),
        e => panic!("{e}"),
    }
    assert!(!fail.finished);
    #[derive(Clone)]
    struct Cancel;
    impl how_far::Stop for Cancel {
        fn check(&self) -> Result<(), how_far::StopReason> {
            Err(how_far::StopReason::Cancelled)
        }
    }
    let mut sink = Sink::default();
    assert!(matches!(
        DecodeConfig::default()
            .job()
            .with_pulse(how_far::SharedPulse::new(how_far::StopOnly::new(Cancel)))
            .push_decoder(Cow::Borrowed(&enc), &mut sink, &[])
            .map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::Cancelled))
    ));
    assert!(sink.bytes.is_empty());
}
#[test]
fn primary_page_decode_reports_full_sequence_without_returning_later_pixels() {
    let info = ImageInfo::new(7, 5, Channels::Rgb, SampleType::U8);
    let (_, raw) = file(&info, &Metadata::default());
    let mut pages = imij::FrameEncoder::pages(
        info.clone(),
        Metadata::default(),
        imij::FrameConfig::new(imij::ImiEncoderConfig::default()),
    );
    pages.push_page(&raw, info.row_bytes(), &info).unwrap();
    pages
        .push_page(&vec![0; raw.len()], info.row_bytes(), &info)
        .unwrap();
    let enc = pages.finish().unwrap();
    assert!(matches!(
        DecodeConfig::default()
            .job()
            .with_limits(ResourceLimits::none().with_max_frames(1))
            .probe_full(&enc)
            .map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::TooLarge))
    ));
    let job = DecodeConfig::default().job();
    assert!(job.probe(&enc).unwrap().source_color.cicp.is_none());
    assert!(matches!(
        job.probe_full(&enc).unwrap().sequence,
        zencodec::ImageSequence::Multi {
            image_count: Some(2),
            ..
        }
    ));
    let out = job.decoder(Cow::Owned(enc), &[]).unwrap().decode().unwrap();
    for y in 0..5 {
        assert_eq!(
            out.pixels().row(y),
            &raw[y as usize * 21..(y as usize + 1) * 21]
        );
    }
}

#[test]
fn cancellation_during_rows_does_not_finish_or_write_the_cancelled_row() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    #[derive(Clone)]
    struct Flag(Arc<AtomicBool>);
    impl how_far::Stop for Flag {
        fn check(&self) -> Result<(), how_far::StopReason> {
            if self.0.load(Ordering::SeqCst) {
                Err(how_far::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    struct CancelSink {
        flag: Flag,
        sink: Sink,
    }
    impl DecodeRowSink for CancelSink {
        fn begin(
            &mut self,
            w: u32,
            h: u32,
            d: PixelFormat,
        ) -> Result<(), zencodec::decode::SinkError> {
            self.sink.begin(w, h, d)
        }
        fn provide_next_buffer(
            &mut self,
            strip: RowStrip,
            d: &PixelFormat,
        ) -> Result<PixelViewMut<'_>, zencodec::decode::SinkError> {
            if strip.y == 1 {
                self.flag.0.store(true, Ordering::SeqCst);
            }
            self.sink.provide_next_buffer(strip, d)
        }
        fn finish(&mut self) -> Result<(), zencodec::decode::SinkError> {
            self.sink.finish()
        }
    }
    let info = ImageInfo::new(33, 17, Channels::Rgb, SampleType::U8);
    let (enc, raw) = file(&info, &Metadata::default());
    let flag = Flag(Arc::new(AtomicBool::new(false)));
    let mut sink = CancelSink {
        flag: flag.clone(),
        sink: Sink::default(),
    };
    assert!(matches!(
        DecodeConfig::default()
            .job()
            .with_pulse(how_far::SharedPulse::new(how_far::StopOnly::new(flag)))
            .push_decoder(Cow::Borrowed(&enc), &mut sink, &[])
            .map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::Cancelled))
    ));
    assert_eq!(sink.sink.count, 2);
    assert!(!sink.sink.finished);
    assert_eq!(&sink.sink.bytes[..99], &raw[..99]);
    assert!(
        sink.sink.bytes[sink.sink.stride..]
            .iter()
            .all(|&b| b == 0xee)
    );
}

#[test]
fn float_payloads_and_exact_limit_boundaries() {
    for (sample, patterns) in [
        (
            SampleType::F16,
            [0u32, 0x8000, 1, 0x3c00, 0x7c00, 0xfc00, 0x7c01, 0x7eab],
        ),
        (
            SampleType::F32,
            [
                0, 0x80000000, 1, 0x3f800000, 0x7f800000, 0xff800000, 0x7f800001, 0x7fc12abc,
            ],
        ),
    ] {
        let info = ImageInfo::new(8, 2, Channels::Rgba, sample);
        let mut raw = Vec::new();
        for i in 0..64 {
            if sample == SampleType::F16 {
                raw.extend_from_slice(&(patterns[i % 8] as u16).to_ne_bytes());
            } else {
                raw.extend_from_slice(&patterns[i % 8].to_ne_bytes());
            }
        }
        let enc = imij::ImiEncoderConfig::default()
            .encode_samples(
                imij::ImageRef::new(&raw, info.row_bytes(), &info),
                &Metadata::default(),
            )
            .unwrap();
        let limits = ResourceLimits::none()
            .with_max_pixels(16)
            .with_max_width(8)
            .with_max_height(2)
            .with_max_total_pixels(16)
            .with_max_frames(1)
            .with_max_input_bytes(enc.len() as u64)
            .with_max_memory(16 << 20);
        let out = DecodeConfig::default()
            .job()
            .with_limits(limits)
            .decoder(Cow::Borrowed(&enc), &[])
            .unwrap()
            .decode()
            .unwrap();
        for y in 0..2 {
            assert_eq!(
                out.pixels().row(y),
                &raw[y as usize * info.row_bytes()..(y as usize + 1) * info.row_bytes()]
            );
        }
        assert!(matches!(
            DecodeConfig::default()
                .job()
                .with_limits(ResourceLimits::none().with_max_height(1))
                .probe(&enc)
                .map_err(|err| err.decompose().0),
            Err(DecodeError::Codec(Error::TooLarge))
        ));
    }
}

#[test]
fn sink_lifecycle_errors_and_reconstruction_cap_precede_begin() {
    let info = ImageInfo::new(33, 17, Channels::Rgb, SampleType::U8);
    let (enc, _) = file(&info, &Metadata::default());
    for (begin, finish, message) in [
        (true, false, "begin witness"),
        (false, true, "finish witness"),
    ] {
        let mut sink = Sink {
            fail_begin: begin,
            fail_finish: finish,
            ..Default::default()
        };
        let err = DecodeConfig::default()
            .job()
            .push_decoder(Cow::Borrowed(&enc), &mut sink, &[])
            .unwrap_err();
        match err.decompose().0 {
            DecodeError::Sink(e) => assert_eq!(
                e.downcast_ref::<std::io::Error>().unwrap().to_string(),
                message
            ),
            e => panic!("{e}"),
        }
        assert!(!sink.finished);
        assert_eq!(sink.count, if begin { 0 } else { 17 });
    }
    // The full container fits; model/working buffers do not. No sink begin.
    let limits = ResourceLimits::none().with_max_memory(64 << 10);
    assert!(
        DecodeConfig::default()
            .job()
            .with_limits(limits)
            .probe_full(&enc)
            .is_ok()
    );
    let mut sink = Sink::default();
    assert!(matches!(
        DecodeConfig::default()
            .job()
            .with_limits(limits)
            .push_decoder(Cow::Borrowed(&enc), &mut sink, &[])
            .map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::TooLarge))
    ));
    assert!(sink.bytes.is_empty());
    assert_eq!(sink.count, 0);
    assert!(!sink.finished);
}

#[test]
fn buffered_pull_limits_and_cancellation_precede_batch_delivery() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    #[derive(Clone)]
    struct Flag(Arc<AtomicBool>);
    impl how_far::Stop for Flag {
        fn check(&self) -> Result<(), how_far::StopReason> {
            if self.0.load(Ordering::SeqCst) {
                Err(how_far::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    let info = ImageInfo::new(19, 13, Channels::Rgba, SampleType::U16);
    let (encoded, _) = file(&info, &Metadata::default());
    for limits in [
        ResourceLimits::none().with_max_memory(1),
        ResourceLimits::none().with_max_input_bytes(1),
    ] {
        assert!(matches!(
            DecodeConfig::default()
                .job()
                .with_limits(limits)
                .buffered_pull_decoder(Cow::Borrowed(&encoded), &[])
                .map_err(|err| err.decompose().0),
            Err(DecodeError::Codec(Error::TooLarge))
        ));
    }
    let flag = Flag(Arc::new(AtomicBool::new(false)));
    let mut pull = DecodeConfig::default()
        .job()
        .with_pulse(how_far::SharedPulse::new(how_far::StopOnly::new(
            flag.clone(),
        )))
        .buffered_pull_decoder(Cow::Owned(encoded), &[])
        .unwrap();
    flag.0.store(true, Ordering::SeqCst);
    assert!(matches!(
        pull.next_batch().map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::Cancelled))
    ));
    assert!(matches!(
        pull.next_batch().map_err(|err| err.decompose().0),
        Err(DecodeError::Codec(Error::Cancelled))
    ));
    assert_eq!(pull.info().width, 19);
    assert!(DecodeConfig::capabilities().streaming());
    fn assert_send_static<T: Send + 'static>(_: &T) {}
    assert_send_static(&pull);
}

#[test]
fn diffuse_white_native_absence_and_shared_hdr_convention_are_distinct() {
    for transfer in [1, 13, 16, 18, 2] {
        for icc in [None, Some(vec![0; 128])] {
            for explicit in [
                None,
                Some(zenpixels::hdr::DiffuseWhite::new(187.25).unwrap()),
            ] {
                let mut info = ImageInfo::new(3, 2, Channels::Rgb, SampleType::U8);
                let mut cicp = info.cicp();
                cicp.transfer_characteristics = transfer;
                info.set_cicp(cicp);
                let meta = {
                    let mut _m = Metadata::default();
                    _m.set_diffuse_white(explicit);
                    _m.set_icc(icc.clone());
                    _m
                };
                // Specified header CICP (CP=1) is authoritative over ancillary iCCP,
                // so PQ/HLG without explicit dWHI still report BT.2408 203 cd/m².
                let expected = explicit.or_else(|| {
                    matches!(transfer, 16 | 18).then_some(zenpixels::hdr::DiffuseWhite::BT2408)
                });
                let (enc, raw) = file(&info, &meta);
                let job = DecodeConfig::default().job();
                assert_eq!(
                    job.probe_full(&enc).unwrap().source_color.diffuse_white,
                    expected
                );
                let out = job
                    .decoder(Cow::Borrowed(&enc), &[])
                    .unwrap()
                    .decode()
                    .unwrap();
                assert_eq!(out.info().source_color.diffuse_white, expected);
                assert_eq!(
                    out.extras::<DecodedMetadata>()
                        .unwrap()
                        .metadata
                        .diffuse_white(),
                    explicit
                );
                assert_eq!(out.pixels().format().diffuse_white(), expected);
                for y in 0..2 {
                    assert_eq!(
                        out.pixels().row(y),
                        &raw[y as usize * 9..(y as usize + 1) * 9]
                    );
                }
            }
        }
    }
}

#[test]
fn extended_samples_keep_their_native_type_across_the_codec_boundary() {
    use zenpixels::{ChannelOrder, SampleLayout, SampleType as Storage};

    for (native, storage) in [
        (SampleType::I8, Storage::I8),
        (SampleType::I16, Storage::I16),
        (SampleType::I32, Storage::I32),
        (SampleType::I64, Storage::I64),
        (SampleType::U32, Storage::U32),
        (SampleType::U64, Storage::U64),
        (SampleType::F64, Storage::F64),
    ] {
        for order in [
            ChannelOrder::Gray,
            ChannelOrder::GrayAlpha,
            ChannelOrder::Rgb,
            ChannelOrder::Rgba,
        ] {
            let layout = SampleLayout::new(storage, order);
            assert!(
                ImiEncoderConfig::supported_pixel_formats()
                    .iter()
                    .any(|f| f.layout() == layout)
            );
            assert_eq!(
                DecodeConfig::supported_pixel_formats()
                    .iter()
                    .any(|f| f.layout() == layout),
                cfg!(feature = "extended")
            );
        }
        if !cfg!(feature = "extended") {
            continue;
        }
        let info = ImageInfo::new(13, 7, Channels::Rgba, native);
        let (enc, raw) = file(&info, &Metadata::default());
        let out = DecodeConfig::default()
            .job()
            .decoder(Cow::Borrowed(&enc), &[])
            .unwrap()
            .decode()
            .unwrap();
        let view = out.pixels();
        assert_eq!(view.format().layout().sample(), storage);
        assert_eq!(ImageInfo::from_pixels(&view).unwrap(), info);
        for (y, row) in raw.chunks_exact(info.row_bytes()).enumerate() {
            assert_eq!(view.row(y as u32), row);
        }
    }
}
