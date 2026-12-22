#![forbid(unsafe_code)]

use crate as imij;
use how_far::{SharedPulse, Stop, StopOnly, StopReason};
use imij::codec::{DecodeConfig, DecodeError, FeedDecoder, FeedStatus, Scratch};
use imij::{
    Channels, DecodeSpeed, Error, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, RowGroups,
    SampleType,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use zencodec::ResourceLimits;
use zencodec::decode::{DecodeJob, DecoderConfig};
use zencodec::encode::{EncodeDeclaration, EncodeJob, Encoder, EncoderConfig, RowEncoder};
use zenpixels::PixelView;

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const CHUNK: usize = 37;

#[derive(Clone, Default)]
struct Cancel(Arc<AtomicBool>);

impl Stop for Cancel {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("imij-{name}-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    dir
}

fn scratch(dir: &Path) -> (usize, u64) {
    std::fs::read_dir(dir)
        .unwrap()
        .fold((0, 0), |(files, bytes), entry| {
            // Windows directory entries can cache the size of an open file.
            let file = std::fs::File::open(entry.unwrap().path()).unwrap();
            (files + 1, bytes + file.metadata().unwrap().len())
        })
}

fn step(decoder: &mut FeedDecoder, file: &[u8], offset: &mut usize) -> FeedStatus {
    loop {
        match decoder.advance().unwrap() {
            FeedStatus::NeedInput if *offset < file.len() => {
                let count = decoder.push(&file[*offset..]).unwrap();
                assert!((1..=CHUNK).contains(&count));
                *offset += count;
            }
            status => return status,
        }
    }
}

#[test]
fn codec_bounded_feed_before_eof_and_cancel_cleanup() {
    let info = ImageInfo::new(WIDTH, HEIGHT, Channels::Rgb, SampleType::U8);
    let pixels: Vec<_> = (0..info.row_bytes() * HEIGHT as usize)
        .map(|i| (i * 37 + (i / info.row_bytes()) * 23 + i / 7) as u8)
        .collect();
    let source = ImiEncoderConfig::lossless()
        .with_row_groups(RowGroups::new(WIDTH, 8, 2 << 20))
        .encode_samples(ImageRef::packed(&pixels, &info), &Metadata::default())
        .unwrap();

    assert_eq!(imij::header(&source).unwrap().version, 1);

    for cancel_after_first in [false, true] {
        let dir = scratch_dir(if cancel_after_first {
            "feed-cancel"
        } else {
            "feed-complete"
        });
        let cancel = Cancel::default();
        let pulse = SharedPulse::new(StopOnly::new(cancel.clone()));
        let mut decoder = DecodeConfig::default()
            .job()
            .with_limits(ResourceLimits::none().with_max_memory(1 << 20))
            .with_pulse(pulse.clone())
            .feed_decoder(CHUNK)
            .unwrap();
        let mut offset = 0;
        assert_eq!(
            step(&mut decoder, &source, &mut offset),
            FeedStatus::Row { y: 0 }
        );
        assert!(offset < source.len());
        assert!(decoder.info().is_none());
        let row = decoder.row().unwrap().unwrap();
        let format = row.format().clone();
        assert_eq!(row.row(0), &pixels[..info.row_bytes()]);
        let declaration = EncodeDeclaration::new(WIDTH, HEIGHT, format.clone());
        let lossy = ImiEncoderConfig::lossy(70.0).with_decode_speed(DecodeSpeed::Fast);
        let mut encoder = lossy
            .clone()
            .job()
            .with_limits(ResourceLimits::none().with_max_memory(64 << 20))
            .with_canvas_size(WIDTH, HEIGHT)
            .with_scratch(Scratch::Dir(dir.clone()))
            .with_pulse(pulse)
            .row_encoder(&declaration)
            .unwrap();
        encoder.push_rows(row).unwrap();
        assert_eq!(scratch(&dir), (1, info.row_bytes() as u64));
        assert!(encoder.pending_output().is_empty());
        println!(
            "first row: {offset}/{} compressed bytes, {} scratch bytes, {} peak planned decode bytes",
            source.len(),
            info.row_bytes(),
            decoder.usage().peak_planned_working_bytes
        );
        if cancel_after_first {
            assert_eq!(
                step(&mut decoder, &source, &mut offset),
                FeedStatus::Row { y: 1 }
            );
            let row = decoder.row().unwrap().unwrap();
            cancel.0.store(true, Ordering::Relaxed);
            assert!(matches!(
                encoder.push_rows(row).unwrap_err().error(),
                Error::Cancelled
            ));
            assert!(matches!(
                decoder.advance().unwrap_err().error(),
                DecodeError::Codec(Error::Cancelled)
            ));
            assert_eq!(
                scratch(&dir),
                (0, 0),
                "cancelled encoder still owns scratch"
            );
            assert!(matches!(
                encoder.finish().unwrap_err().error(),
                Error::Cancelled
            ));
        } else {
            for y in 1..HEIGHT {
                assert_eq!(
                    step(&mut decoder, &source, &mut offset),
                    FeedStatus::Row { y }
                );
                let row = decoder.row().unwrap().unwrap();
                let at = y as usize * info.row_bytes();
                assert_eq!(row.row(0), &pixels[at..at + info.row_bytes()]);
                encoder.push_rows(row).unwrap();
            }
            assert_eq!(
                step(&mut decoder, &source, &mut offset),
                FeedStatus::NeedInput
            );
            assert_eq!(offset, source.len());
            assert!(encoder.pending_output().is_empty());
            decoder.finish_input().unwrap();
            assert_eq!(decoder.advance().unwrap(), FeedStatus::Complete);
            assert_eq!(scratch(&dir), (1, pixels.len() as u64));
            let output = encoder.finish().unwrap();
            assert_eq!(scratch(&dir), (0, 0));
            let expected = lossy
                .job()
                .with_scratch(Scratch::Memory)
                .encoder()
                .unwrap()
                .encode(PixelView::new(&pixels, WIDTH, HEIGHT, info.row_bytes(), format).unwrap())
                .unwrap();
            let actual_pixels = imij::decode(output.data()).unwrap();
            assert_eq!(actual_pixels, imij::decode(expected.data()).unwrap());
            assert_eq!(output.data(), expected.data());
            println!(
                "completed: {} source spool bytes, {} compressed output bytes, {} peak planned decode bytes",
                pixels.len(),
                output.data().len(),
                decoder.usage().peak_planned_working_bytes
            );
        }
        std::fs::remove_dir(dir).unwrap();
    }
}
