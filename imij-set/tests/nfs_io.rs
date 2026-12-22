//! Tests for NFS-safe atomic file staging, single-FD concurrent `FileSource`,
//! shared `Reader::clone_shared` index caching, and coalesced multi-blob reads.

use imij::planes::{ReadAt, SliceReader};
use imij_set::{
    EntryMetadata, FileSource, IndexPlacement, Limits, Reader, SetError, StagedFile, Summary,
    Writer,
};
use std::cell::Cell;
use std::fs;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "nfs-io-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct CountingSource<'a> {
    bytes: &'a [u8],
    single_reads: Rc<Cell<usize>>,
    many_calls: Rc<Cell<usize>>,
    many_ranges: Rc<Cell<usize>>,
}

impl ReadAt for CountingSource<'_> {
    fn len(&mut self) -> Result<u64, imij::Error> {
        Ok(self.bytes.len() as u64)
    }

    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), imij::Error> {
        self.single_reads.set(self.single_reads.get() + 1);
        SliceReader::new(self.bytes).read_exact_at(offset, out)
    }

    fn read_many_at(&mut self, reqs: &mut [(u64, &mut [u8])]) -> Result<(), imij::Error> {
        self.many_calls.set(self.many_calls.get() + 1);
        self.many_ranges.set(self.many_ranges.get() + reqs.len());
        for (off, out) in reqs.iter_mut() {
            SliceReader::new(self.bytes).read_exact_at(*off, out)?;
        }
        Ok(())
    }
}

struct StopAfter(AtomicUsize, usize);

impl how_far::Stop for StopAfter {
    fn check(&self) -> Result<(), how_far::StopReason> {
        if self.0.fetch_add(1, Ordering::Relaxed) >= self.1 {
            Err(how_far::StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn staged_file_publishes_atomically_refuses_clobber_and_cleans_aborted_parts() {
    let dir = Scratch::new("staged");
    let target = dir.0.join("dataset.imijset");
    let stage_dir = dir.0.join("local-stage");
    fs::create_dir_all(&stage_dir).unwrap();

    // Unpublished drop removes its temporary file cleanly.
    {
        let staged = StagedFile::create_new(&target).unwrap();
        let mut writer = Writer::new(staged)
            .with_index_placement(IndexPlacement::AtCommit)
            .unwrap()
            .with_packed_index(true)
            .unwrap();
        writer
            .insert(1, 5, 0, Summary::default(), &mut &b"hello"[..])
            .unwrap();
    }
    assert!(!target.exists());
    assert_eq!(
        fs::read_dir(&dir.0)
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_type().unwrap().is_file())
            .count(),
        0,
        "dropped unpublished StagedFile must remove .part file"
    );

    // Local staging dir streams to destination and publishes cleanly.
    let staged = StagedFile::create_new_staged(&target, &stage_dir).unwrap();
    let mut writer = Writer::new(staged)
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap()
        .with_packed_index(true)
        .unwrap();
    for k in 0..64u64 {
        let payload = vec![k as u8; 4096];
        writer
            .insert(
                k,
                payload.len() as u64,
                0,
                Summary::default(),
                &mut payload.as_slice(),
            )
            .unwrap();
    }
    let (staged, _) = writer.finish().unwrap();
    staged.publish().unwrap();
    assert!(target.exists());
    assert_eq!(
        fs::read_dir(&stage_dir).unwrap().count(),
        0,
        "local staging dir must be empty after publish"
    );

    // create_new refuses to clobber existing target.
    assert!(StagedFile::create_new(&target).is_err());

    // replace atomically overwrites with new content.
    let staged = StagedFile::replace_staged(&target, &stage_dir).unwrap();
    let mut writer = Writer::new(staged)
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap()
        .with_packed_index(true)
        .unwrap();
    writer
        .insert(99, 7, 0, Summary::default(), &mut &b"updated"[..])
        .unwrap();
    let (staged, _) = writer.finish().unwrap();
    staged.publish().unwrap();

    let mut reader = Reader::open_file(&target).unwrap();
    let entry = reader.get(99).unwrap().unwrap();
    assert_eq!(reader.read_entry_bounded(&entry, 64).unwrap(), b"updated");
    assert!(reader.get(0).unwrap().is_none());

    // Cancelled publish_with_stop leaves existing target intact and removes staging files.
    let staged = StagedFile::replace_staged(&target, &stage_dir).unwrap();
    let mut writer = Writer::new(staged);
    let big = vec![0x5Au8; 2 * 1024 * 1024];
    writer
        .insert(
            1,
            big.len() as u64,
            0,
            Summary::default(),
            &mut big.as_slice(),
        )
        .unwrap();
    let (staged, _) = writer.finish().unwrap();
    let err = staged
        .publish_with_stop(&StopAfter(AtomicUsize::new(0), 2))
        .unwrap_err();
    assert!(matches!(err.error(), SetError::Cancelled));
    assert_eq!(fs::read_dir(&stage_dir).unwrap().count(), 0);
    let mut reader = Reader::open_file(&target).unwrap();
    let entry = reader.get(99).unwrap().unwrap();
    assert_eq!(reader.read_entry_bounded(&entry, 64).unwrap(), b"updated");
}

#[test]
fn read_entries_bounded_coalesces_deduplicates_verifies_and_cancels() {
    let mut writer = Writer::new(Vec::new())
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap()
        .with_packed_index(true)
        .unwrap();
    for k in 0..32u64 {
        let payload = vec![(k.wrapping_mul(17)) as u8; 8192];
        writer
            .insert(
                k,
                payload.len() as u64,
                0,
                Summary::default(),
                &mut payload.as_slice(),
            )
            .unwrap();
    }
    let (mut archive, _) = writer.finish().unwrap();

    let single_reads = Rc::new(Cell::new(0));
    let many_calls = Rc::new(Cell::new(0));
    let many_ranges = Rc::new(Cell::new(0));
    let source = CountingSource {
        bytes: &archive,
        single_reads: Rc::clone(&single_reads),
        many_calls: Rc::clone(&many_calls),
        many_ranges: Rc::clone(&many_ranges),
    };
    let mut reader = Reader::open_with_tail(source, 1024 * 1024).unwrap();
    let keys = [15u64, 0, 15, 2, 1, 31, 3, 2];
    let entries: Vec<_> = reader
        .get_many(&keys)
        .unwrap()
        .into_iter()
        .map(Option::unwrap)
        .collect();
    let refs: Vec<&_> = entries.iter().collect();

    many_calls.set(0);
    many_ranges.set(0);
    let blobs = reader
        .read_entries_bounded(&refs, keys.len() * 8192)
        .unwrap();
    assert_eq!(blobs.len(), keys.len());
    for (&k, blob) in keys.iter().zip(&blobs) {
        assert_eq!(blob, &vec![(k.wrapping_mul(17)) as u8; 8192]);
    }
    assert_eq!(
        many_calls.get(),
        1,
        "all blobs should issue in one read_many_at call"
    );
    assert_eq!(
        many_ranges.get(),
        3,
        "blobs 0..=3 coalesce into 1 span, while 15 (88 KiB gap) and 31 (120 KiB gap) stay separate spans"
    );

    // Keys separated by <= blob_gap (64 KiB) merge across the gap into one span.
    let gapped_keys = [0u64, 5, 7];
    let gapped_entries: Vec<_> = reader
        .get_many(&gapped_keys)
        .unwrap()
        .into_iter()
        .map(Option::unwrap)
        .collect();
    let gapped_refs: Vec<&_> = gapped_entries.iter().collect();
    many_calls.set(0);
    many_ranges.set(0);
    let gapped = reader
        .read_entries_bounded(&gapped_refs, gapped_keys.len() * 8192)
        .unwrap();
    assert_eq!(gapped.len(), 3);
    assert_eq!(many_calls.get(), 1);
    assert_eq!(
        many_ranges.get(),
        1,
        "blobs 0, 5, 7 (gaps 32 KiB and 8 KiB <= 64 KiB) must coalesce into 1 range"
    );

    // Budget exceeded fails before IO.
    let before_calls = many_calls.get();
    assert!(reader.read_entries_bounded(&refs, 1024).is_err());
    assert_eq!(many_calls.get(), before_calls);

    // Cooperative cancellation stops cleanly.
    let err = reader
        .read_entries_bounded_with_stop(
            &refs,
            keys.len() * 8192,
            &StopAfter(AtomicUsize::new(0), 1),
        )
        .unwrap_err();
    assert!(matches!(err.error(), SetError::Cancelled));

    // Corruption inside a coalesced span fails closed before returning bytes.
    archive[100] ^= 0xFF;
    let mut corrupt = Reader::open_with_tail(SliceReader::new(&archive), 1024 * 1024).unwrap();
    let c_entries: Vec<_> = corrupt
        .get_many(&[0, 1, 2])
        .unwrap()
        .into_iter()
        .map(Option::unwrap)
        .collect();
    let c_refs: Vec<&_> = c_entries.iter().collect();
    assert!(
        corrupt
            .read_entries_bounded(&c_refs, 3 * 8192)
            .unwrap_err()
            .to_string()
            .contains("checksum mismatch")
    );
}

#[test]
fn clone_shared_shares_index_cache_and_reads_concurrently_over_single_file_source() {
    let dir = Scratch::new("shared");
    let path = dir.0.join("shared.imijset");
    let staged = StagedFile::create_new(&path).unwrap();
    let mut writer = Writer::new(staged)
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap()
        .with_packed_index(true)
        .unwrap();
    for k in 0..1024u64 {
        let mut meta = EntryMetadata::default();
        meta.set_filename(Some(format!("images/img_{k:04}.imi")));
        let payload = vec![(k & 0xFF) as u8; 4096];
        writer
            .insert_with_metadata(
                k,
                payload.len() as u64,
                0,
                Summary::default(),
                &meta,
                &mut payload.as_slice(),
            )
            .unwrap();
    }
    let (staged, _) = writer.finish().unwrap();
    staged.publish().unwrap();

    let source = FileSource::open(&path)
        .unwrap()
        .with_concurrency(NonZeroUsize::new(4).unwrap());
    let mut limits = Limits::default();
    limits.blob_gap = 64 * 1024;
    let primary = Reader::open_with_tail(source, 1024 * 1024)
        .unwrap()
        .with_limits(limits);

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..4u64 {
            let mut r = primary.clone_shared();
            handles.push(scope.spawn(move || {
                let keys: Vec<u64> = (t * 256..(t + 1) * 256).step_by(3).collect();
                let entries: Vec<_> = r
                    .get_many(&keys)
                    .unwrap()
                    .into_iter()
                    .map(Option::unwrap)
                    .collect();
                let refs: Vec<&_> = entries.iter().collect();
                let blobs = r.read_entries_bounded(&refs, keys.len() * 4096).unwrap();
                for (&k, blob) in keys.iter().zip(blobs) {
                    assert_eq!(blob, vec![(k & 0xFF) as u8; 4096]);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}
