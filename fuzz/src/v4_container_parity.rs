use std::io::Cursor;

use imij::codec::{DecodeConfig, FeedStatus};
use imij::planes::{Rect, SliceReader};
use imij::region::RegionReader;
use imij::stream_encode::IndexedGroupEncoder;
use imij::v4::{CheckDescriptor, CheckLimits, Checks};
use imij::validation::ValidationLimits;
use imij::{Channels, HashAlgorithm, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};
use zencodec::decode::{DecoderConfig, StreamingDecode};

use crate::{FILE_CAP, PIXEL_CAP, control, limits, policy, samples};

pub fn check(input: &[u8]) {
    let flags = control(input, 0);
    let width = 3 + u32::from(control(input, 1) % 19);
    let height = 3 + u32::from(control(input, 2) % 19);
    let channels = if flags & 1 == 0 {
        Channels::Gray
    } else {
        Channels::Rgb
    };
    let info = ImageInfo::new(width, height, channels, SampleType::U8);
    let pixels = samples(input, info.checked_buffer_len().unwrap(), flags);
    let mut meta = Metadata::default();
    if flags & 2 != 0 {
        meta.set_xmp(Some(
            b"<x:note xmlns:x='urn:imi:fuzz'>parity</x:note>".to_vec(),
        ));
    }
    let config = ImiEncoderConfig::lossless().with_row_groups(Some(imij::RowGroups::new(
        width.div_ceil(2),
        height.div_ceil(2),
        32 << 20,
    )));
    let stride = info.row_bytes();
    let placement = match flags >> 2 & 3 {
        0 => imij::v4::DirectoryPlacement::None,
        2 => imij::v4::DirectoryPlacement::Front,
        _ => imij::v4::DirectoryPlacement::Tail,
    };
    let mut file = if placement == imij::v4::DirectoryPlacement::Front {
        let (out, _, _) = imij::v4::encode_lossy_bounded_seekable(
            &mut Cursor::new(&pixels),
            Cursor::new(Vec::new()),
            Cursor::new(Vec::new()),
            None,
            info.clone(),
            &meta,
            &ImiEncoderConfig::lossy(85.0),
            imij::v4::BoundedLossyConfig::new(stride as u64, FILE_CAP as u64)
                .with_front_directory(4096),
            &how_far::NoPulse,
        )
        .unwrap();
        out.into_inner()
    } else if placement == imij::v4::DirectoryPlacement::None {
        config
            .encode_samples(ImageRef::packed(&pixels, &info), &meta)
            .unwrap()
    } else {
        let mut encoder = IndexedGroupEncoder::new(
            Vec::new(),
            Cursor::new(Vec::new()),
            info.clone(),
            &meta,
            &config,
            FILE_CAP as u64,
        )
        .unwrap();
        while let Some(group) = encoder.next_group() {
            let start = group.y as usize * stride + group.x as usize * info.bytes_per_pixel();
            encoder.write_group(&pixels[start..], stride).unwrap();
        }
        encoder.finish().unwrap().0
    };

    {
        let groups = [CheckDescriptor::xxh3(HashAlgorithm::Xxh3_64).unwrap()];
        let wide = [CheckDescriptor::xxh3(HashAlgorithm::Xxh3_128).unwrap()];
        let scopes = control(input, 3);
        let mut declarations = Vec::new();
        Checks::append(
            &mut declarations,
            [
                if scopes & 1 == 0 { &[] } else { &groups },
                if scopes & 2 == 0 { &[] } else { &wide },
                if scopes & 4 == 0 { &[] } else { &wide },
                if scopes & 8 == 0 { &[] } else { &wide },
            ],
            CheckLimits::default(),
        )
        .unwrap();
        let (checks, _) = Checks::read(&declarations, CheckLimits::default()).unwrap();
        file = imij::v4::add_scoped_checks(
            &file,
            checks,
            &imij::decode_resources::DecodeSession::new(policy()),
            FILE_CAP,
        )
        .unwrap();
    }
    assert!(file.len() <= FILE_CAP);
    let header = imij::header(&file).unwrap();
    assert_eq!(header.version, 4);
    assert_eq!((header.info.width(), header.info.height()), (width, height));

    let decoded = imij::decode_with_limits(&file, &limits()).unwrap().1;
    if placement != imij::v4::DirectoryPlacement::Front {
        assert_eq!(decoded, pixels);
    }
    let mut read = Vec::new();
    imij::decode_reader(file.as_slice(), &limits(), |_, _, row| {
        read.extend_from_slice(row);
        Ok(())
    })
    .unwrap();
    assert_eq!(read, decoded);

    let job = DecodeConfig::default().with_admission(policy());
    let mut owned = job
        .clone()
        .job()
        .owned_row_decoder(file.clone(), &[])
        .unwrap();
    for (y, expected) in decoded.chunks_exact(stride).enumerate() {
        let (actual_y, row) = owned.next_batch().unwrap().unwrap();
        assert_eq!(actual_y as usize, y);
        assert_eq!(row.row(0), expected);
    }
    assert!(owned.next_batch().unwrap().is_none());

    let step = 1 + usize::from(control(input, 4)) % 63;
    let mut feed = job.job().feed_decoder(step).unwrap();
    let mut at = 0;
    let mut rows = 0;
    let mut eof = false;
    loop {
        match feed.advance().unwrap() {
            FeedStatus::NeedInput if at == file.len() => {
                assert!(!eof, "requested input again after EOF");
                feed.finish_input().unwrap();
                eof = true;
            }
            FeedStatus::NeedInput => {
                let used = feed.push(&file[at..file.len().min(at + step)]).unwrap();
                assert!(used > 0);
                at += used;
            }
            FeedStatus::Row { y } => {
                assert_eq!(y, rows);
                assert!(rows < height);
                let start = y as usize * stride;
                assert_eq!(
                    feed.row().unwrap().unwrap().row(0),
                    &decoded[start..start + stride]
                );
                rows += 1;
            }
            FeedStatus::Complete => break,
            _ => panic!("unexpected feed status"),
        }
    }
    assert_eq!((rows, at), (height, file.len()));

    let rect = Rect::new(1, 1, width - 1, height - 1);
    let crop_stride = rect.width() as usize * info.bytes_per_pixel();
    let mut crop = vec![0; crop_stride * rect.height() as usize];
    RegionReader::open_with_limits(SliceReader::new(&file), &limits())
        .unwrap()
        .decode_region(rect, &mut crop, crop_stride)
        .unwrap();
    for (actual, source) in crop
        .chunks_exact(crop_stride)
        .zip(decoded.chunks_exact(stride).skip(1))
    {
        assert_eq!(actual, &source[info.bytes_per_pixel()..]);
    }

    let mut strict = ValidationLimits::default();
    strict.max_file_bytes = FILE_CAP as u64;
    strict.max_decoded_pixels = PIXEL_CAP;
    strict.max_scratch_bytes = FILE_CAP as u64;
    strict.decode = policy();
    let report = imij::validation::validate(
        &mut SliceReader::new(&file),
        &mut Cursor::new(Vec::new()),
        &strict,
    )
    .unwrap();
    assert_eq!(report.images, 1);
    assert_eq!(report.decoded_pixels, u64::from(width) * u64::from(height));
}
