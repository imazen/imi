#![cfg(feature = "native")]
use imij::planes::ReadAt;
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Limits, SampleType};
use imij_dataset::{BatchReader, Dataset, DiskCache, NativeSource, Sample};
use imij_set::{Summary, Writer};
use std::{cell::Cell, fs, num::NonZeroUsize, path::PathBuf};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("imij-dataset-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn archive(dir: &Scratch) -> (NativeSource, u64, u64) {
    let path = dir.0.join("images.imijset");
    let info = ImageInfo::new(16, 8, Channels::Rgb, SampleType::U8);
    let config = ImiEncoderConfig::lossless();
    let mut writer = Writer::new(fs::File::create(&path).unwrap());
    let mut sizes = [0; 2];
    for (key, pixel) in [11, 29].into_iter().enumerate() {
        let data = config
            .encode_samples(
                ImageRef::packed(&[pixel; 16 * 8 * 3], &info),
                &Default::default(),
            )
            .unwrap();
        sizes[key] = data.len() as u64;
        writer
            .insert(
                key as u64,
                sizes[key],
                0,
                Summary::default(),
                &mut data.as_slice(),
            )
            .unwrap();
    }
    writer.finish().unwrap();
    (NativeSource::file(path).unwrap(), sizes[0], sizes[1])
}

#[test]
fn batch_order_and_exact_pixels_survive_cache_eviction() {
    let dir = Scratch::new("evict");
    let (source, first, second) = archive(&dir);
    let cache = DiskCache::open(&dir.0, first.max(second), 1).unwrap();
    let mut loader = Dataset::open(source.clone(), 1 << 20, Limits::default())
        .unwrap()
        .with_disk_cache(cache.clone());
    assert_eq!(loader.prefetch_entries(&[0], &how_far::NoPulse).unwrap(), 1);
    assert_eq!(cache.used_bytes(), first);
    assert_eq!(loader.prefetch_entries(&[1], &how_far::NoPulse).unwrap(), 1);
    assert_eq!(cache.used_bytes(), second);
    let mut batch = BatchReader::open(
        source,
        NonZeroUsize::new(2).unwrap(),
        1 << 20,
        Limits::default(),
        Some(cache.clone()),
    )
    .unwrap();
    let mut pixels = vec![0; 3 * 384];
    batch
        .read_rgb8_into(
            &[Sample::Still(1), Sample::Still(0), Sample::Still(1)],
            16,
            8,
            &mut pixels,
        )
        .unwrap();
    assert_eq!(&pixels[..384], &[29; 384]);
    assert_eq!(&pixels[384..768], &[11; 384]);
    assert_eq!(&pixels[768..], &[29; 384]);
    assert!(cache.used_bytes() <= first.max(second));
    assert!(
        batch
            .read_rgb8_into(&[Sample::Still(0)], 8, 16, &mut pixels[..384])
            .is_err()
    );
    let capacity = first.max(second);
    let published = cache.used_bytes();
    let second_opener = DiskCache::open(&dir.0, capacity, 1).unwrap();
    assert_eq!(second_opener.used_bytes(), published);
    assert!(DiskCache::open(&dir.0, capacity + 1, 1).is_err());
    drop((loader, batch, cache, second_opener));
    let partial = dir.0.join("imij-cache-v2/stage.part");
    fs::write(&partial, [0; 8]).unwrap();
    let cache = DiskCache::open(&dir.0, capacity, 1).unwrap();
    assert_eq!(cache.used_bytes(), published);
    assert!(!partial.exists());
}

#[test]
fn failed_archive_digest_leaves_no_cache_payload() {
    let dir = Scratch::new("integrity");
    archive(&dir);
    let path = dir.0.join("images.imijset");
    let mut bytes = fs::read(&path).unwrap();
    bytes[0] ^= 1;
    fs::write(&path, bytes).unwrap();
    let cache = DiskCache::open(&dir.0, 1 << 20, 1).unwrap();
    for bound in [1, 1 << 20] {
        let mut reader =
            Dataset::open(NativeSource::file(&path).unwrap(), bound, Limits::default())
                .unwrap()
                .with_disk_cache(cache.clone());
        assert!(reader.prefetch_entries(&[0], &how_far::NoPulse).is_err());
    }
    assert_eq!(cache.used_bytes(), 0);
    assert_eq!(
        fs::read_dir(dir.0.join("imij-cache-v2")).unwrap().count(),
        3
    );
}

#[test]
fn cache_publishes_verified_streams_and_recovers_partial_packs() {
    use std::io::{Read, Seek, SeekFrom, Write};

    let dir = Scratch::new("packs");
    let (source, first, second) = archive(&dir);
    let byte_limit = first + second;
    let cache = DiskCache::open(&dir.0, byte_limit, 2).unwrap();
    let mut prefetch = Dataset::open(source.clone(), 1, Limits::default())
        .unwrap()
        .with_disk_cache(cache.clone());
    assert_eq!(
        prefetch
            .prefetch_entries(&[0, 1], &how_far::NoPulse)
            .unwrap(),
        2
    );
    assert_eq!(cache.used_bytes(), first + second);
    let root = dir.0.join("imij-cache-v2");
    assert_eq!(
        &fs::read(root.join("CACHEDIR.TAG")).unwrap()[..43],
        b"Signature: 8a477f597d28d172789f06886806bc55"
    );
    assert!(fs::read_dir(&root).unwrap().count() <= 12);
    assert!(!root.join("stage.part").exists());

    // Damage a cached payload and leave an incomplete suffix. Verified reads
    // still get the original pixels, and the next append repairs the tail.
    let pack = root.join("0.pack");
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&pack)
        .unwrap();
    let mut last = [0];
    file.seek(SeekFrom::End(-1)).unwrap();
    file.read_exact(&mut last).unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    file.write_all(&[last[0] ^ 1]).unwrap();
    file.write_all(&[1; 11]).unwrap();
    drop(file);
    let reopened = DiskCache::open(&dir.0, byte_limit, 2).unwrap();
    let mut reader = Dataset::open(source, 1 << 20, Limits::default())
        .unwrap()
        .with_disk_cache(reopened);
    let (_, bytes) = reader.decode(Sample::Still(0)).unwrap();
    assert_eq!(bytes, [11; 384]);
    assert!(cache.used_bytes() <= byte_limit);
}

#[test]
fn streaming_reservation_is_shared_without_blocking_other_readers() {
    use std::sync::mpsc;
    use std::time::Duration;

    struct PausedSource {
        source: NativeSource,
        stage: PathBuf,
        paused: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
    }

    impl ReadAt for PausedSource {
        fn len(&mut self) -> Result<u64, imij::Error> {
            self.source.len()
        }

        fn read_exact_at(&mut self, at: u64, out: &mut [u8]) -> Result<(), imij::Error> {
            if self.stage.exists()
                && let Some((ready, resume)) = self.paused.take()
            {
                ready.send(()).unwrap();
                resume.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            self.source.read_exact_at(at, out)
        }
    }

    let dir = Scratch::new("streaming");
    let (source, first, second) = archive(&dir);
    let limit = first.max(second);
    let cache = DiskCache::open(&dir.0, limit, 1).unwrap();
    let (ready, waiting) = mpsc::channel();
    let (resume, paused) = mpsc::channel();
    let path = dir.0.join("imij-cache-v2/stage.part");
    let mut producer = Dataset::open(
        PausedSource {
            source: source.clone(),
            stage: path.clone(),
            paused: Some((ready, paused)),
        },
        1,
        Limits::default(),
    )
    .unwrap()
    .with_disk_cache(cache);
    let running = std::thread::spawn(move || {
        assert_eq!(
            producer.prefetch_entries(&[0], &how_far::NoPulse).unwrap(),
            1
        );
    });
    waiting.recv_timeout(Duration::from_secs(5)).unwrap();
    let other = DiskCache::open(&dir.0, limit, 1).unwrap();
    assert_eq!(other.used_bytes(), first);
    let mut consumer = Dataset::open(source, 1 << 20, Limits::default())
        .unwrap()
        .with_disk_cache(other.clone());
    assert_eq!(consumer.decode(Sample::Still(1)).unwrap().1, [29; 384]);
    assert_eq!(other.used_bytes(), first);
    resume.send(()).unwrap();
    running.join().unwrap();
    assert!(!path.exists());
    assert_eq!(other.used_bytes(), first);
}

#[test]
fn a_held_control_lock_times_out_and_scoring_reads_the_archive() {
    use how_far::{Stop, StopOnly, StopReason};
    use std::io::ErrorKind;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    struct StopAfterRetry(AtomicUsize);
    impl Stop for StopAfterRetry {
        fn check(&self) -> std::result::Result<(), StopReason> {
            if self.0.fetch_add(1, Ordering::Relaxed) == 2 {
                return Err(StopReason::Cancelled);
            }
            Ok(())
        }
    }

    let dir = Scratch::new("lock-wait");
    let (source, _, _) = archive(&dir);
    let cache = DiskCache::open(&dir.0, 1 << 20, 2).unwrap();
    let control = dir.0.join("imij-cache-v2/control");
    let (ready, locked) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(control)
            .unwrap();
        file.lock().unwrap();
        ready.send(()).unwrap();
        wait.recv_timeout(Duration::from_secs(15)).unwrap();
    });
    locked.recv_timeout(Duration::from_secs(5)).unwrap();

    let mut reader = Dataset::open(source, 1 << 20, Limits::default())
        .unwrap()
        .with_disk_cache(cache);
    assert_eq!(reader.decode(Sample::Still(0)).unwrap().1, [11; 384]);
    let stopped = StopOnly::new(StopAfterRetry(AtomicUsize::new(0)));
    let mut sink = Vec::new();
    let error = reader.copy_entry(0, &mut sink, &stopped).unwrap_err();
    assert_eq!(error.error().kind(), ErrorKind::Interrupted);
    assert!(sink.is_empty());
    let error = reader
        .prefetch_entries(&[0], &how_far::NoPulse)
        .unwrap_err();
    assert_eq!(error.error().kind(), ErrorKind::TimedOut);
    release.send(()).unwrap();
    holder.join().unwrap();
    assert_eq!(reader.prefetch_entries(&[0], &how_far::NoPulse).unwrap(), 1);
}

#[test]
fn repeated_samples_add_no_source_reads() {
    struct Counted<'a>(NativeSource, &'a Cell<usize>);

    impl ReadAt for Counted<'_> {
        fn len(&mut self) -> Result<u64, imij::Error> {
            self.0.len()
        }

        fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), imij::Error> {
            self.1.set(self.1.get() + 1);
            self.0.read_exact_at(offset, out)
        }
    }

    let dir = Scratch::new("repeats");
    let (source, _, _) = archive(&dir);
    let run = |keys: &[Sample], output: &mut [u8]| {
        let calls = Cell::new(0);
        let mut dataset =
            Dataset::open(Counted(source.clone(), &calls), 1 << 20, Limits::default()).unwrap();
        dataset.read_rgb8_into(keys, 16, 8, output).unwrap();
        calls.get()
    };
    let first = Sample::Still(0);
    let second = Sample::Still(1);
    let mut distinct = [0; 768];
    let expected_calls = run(&[first, second], &mut distinct);
    let mut repeated = [0; 1536];
    assert_eq!(
        run(&[first, second, second, first], &mut repeated),
        expected_calls
    );
    assert_eq!(&repeated[..768], &distinct);
    assert_eq!(&repeated[768..1152], &distinct[384..]);
    assert_eq!(&repeated[1152..], &distinct[..384]);
}

#[test]
fn packed_hdr_batches_preserve_native_codes_and_require_the_declared_color() {
    use imij::{Cicp, FrameConfig, Metadata, SequenceEncoder, SequenceItem, SequenceKind};
    use imij_set::EntryMetadata;

    let linear = Cicp {
        transfer_characteristics: 8,
        ..Cicp::BT2100_PQ
    };
    let dir = Scratch::new("hdr");
    for (sample, cicp, codes) in [
        (
            SampleType::U16,
            Cicp::BT2100_PQ,
            [0, 64, 1023].map(u16::to_ne_bytes).concat(),
        ),
        (
            SampleType::F16,
            linear,
            [0x8000, 0xb800, 0x4900].map(u16::to_ne_bytes).concat(),
        ),
        (
            SampleType::F32,
            linear,
            [-0.0, -0.5, 10.0].map(f32::to_ne_bytes).concat(),
        ),
    ] {
        let mut info = ImageInfo::new(16, 8, Channels::Rgb, sample).with_cicp(cicp);
        if sample == SampleType::U16 {
            info = info.with_significant_bits(&[10; 3]).unwrap();
        }
        let first = codes.repeat(16 * 8);
        let mut second = first.clone();
        second.rotate_left(sample.bytes());
        let path = dir.0.join(format!("{sample:?}.imijset"));
        let mut writer = Writer::new(fs::File::create(&path).unwrap());
        let mut encoder = SequenceEncoder::new(
            SequenceKind::Pages,
            FrameConfig::new(ImiEncoderConfig::lossless()),
        );
        for pixels in [&first, &second] {
            encoder
                .push(SequenceItem::new(pixels, info.row_bytes(), &info))
                .unwrap();
        }
        let sequence = encoder.finish().unwrap();
        let index = writer
            .insert_sequence_index(0, &sequence, &Limits::default())
            .unwrap();
        let mut meta = EntryMetadata::default();
        index.write_metadata(&mut meta).unwrap();
        writer
            .insert_with_metadata(
                1,
                sequence.len() as u64,
                0,
                Summary::default(),
                &meta,
                &mut sequence.as_slice(),
            )
            .unwrap();
        let still = ImiEncoderConfig::lossless()
            .encode_samples(ImageRef::packed(&first, &info), &Metadata::default())
            .unwrap();
        writer
            .insert(
                2,
                still.len() as u64,
                0,
                Summary::default(),
                &mut still.as_slice(),
            )
            .unwrap();
        writer.finish().unwrap();

        let mut reader = BatchReader::open(
            NativeSource::file(path).unwrap(),
            NonZeroUsize::new(2).unwrap(),
            1 << 20,
            Limits::default(),
            None,
        )
        .unwrap();
        let samples = [Sample::Item { key: 1, ordinal: 1 }, Sample::Still(2)];
        let mut output = vec![0; first.len() * samples.len()];
        reader
            .read_packed_into(&samples, &info, &mut output)
            .unwrap();
        assert_eq!(&output[..first.len()], second);
        assert_eq!(&output[first.len()..], first);
        assert!(
            reader
                .read_packed_into(&samples, &info.with_cicp(Cicp::SRGB), &mut output)
                .is_err()
        );
    }
}
