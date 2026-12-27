//! `IndexPlacement::AtCommit`: the same archive content as the interleaved
//! writer, every index page after the last blob, and a view's lookup in one
//! tail read plus one range.
use imij::planes::{ReadAt, SliceReader};
use imij_set::{EntryMetadata, IndexPlacement, Reader, Summary, Writer};
use std::cell::RefCell;
use std::rc::Rc;

/// Each read call's ranges, (offset, length).
type Log = Rc<RefCell<Vec<Vec<(u64, usize)>>>>;
/// An entry without its offset, which differs between placements.
type Content = (
    u64,
    u64,
    imij_set::Digest,
    imij_set::Summary,
    imij_set::EntryMetadata,
);

/// Reads through a slice, logging each read call's ranges.
struct Logged<'a> {
    bytes: &'a [u8],
    log: Log,
}
impl ReadAt for Logged<'_> {
    fn len(&mut self) -> Result<u64, imij::Error> {
        Ok(self.bytes.len() as u64)
    }
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), imij::Error> {
        self.log.borrow_mut().push(vec![(offset, out.len())]);
        SliceReader::new(self.bytes).read_exact_at(offset, out)
    }
    fn read_many_at(&mut self, reqs: &mut [(u64, &mut [u8])]) -> Result<(), imij::Error> {
        self.log
            .borrow_mut()
            .push(reqs.iter().map(|(o, b)| (*o, b.len())).collect());
        for (offset, out) in reqs.iter_mut() {
            SliceReader::new(self.bytes).read_exact_at(*offset, out)?;
        }
        Ok(())
    }
}

fn content(e: &imij_set::Entry) -> Content {
    (
        e.key(),
        e.len(),
        e.checksum().as_standard().unwrap(),
        e.summary(),
        e.metadata().clone(),
    )
}

fn contents(v: &[Option<imij_set::Entry>]) -> Vec<Option<Content>> {
    v.iter().map(|e| e.as_ref().map(content)).collect()
}

/// 100,000 entries with 200-byte blobs; every 97th carries a filename.
fn archive(placement: IndexPlacement) -> Vec<u8> {
    let mut w = Writer::new(Vec::new())
        .with_index_placement(placement)
        .unwrap();
    for k in 0..100_000u64 {
        let data = [k as u8; 200];
        let mut summary = Summary::default();
        summary.width = 512;
        summary.height = 256;
        let mut meta = EntryMetadata::default();
        if k % 97 == 0 {
            meta.set_filename(Some(format!("cell-{k}.imi")));
        }
        w.insert_with_metadata(k * 3, 200, 0, summary, &meta, &mut data.as_slice())
            .unwrap();
    }
    w.finish().unwrap().0
}

#[test]
fn at_commit_archives_read_the_same_as_interleaved_ones() {
    let a = archive(IndexPlacement::Interleaved);
    let b = archive(IndexPlacement::AtCommit);
    let mut ra = Reader::open(SliceReader::new(&a)).unwrap();
    let mut rb = Reader::open(SliceReader::new(&b)).unwrap();
    let la: Vec<_> = {
        let mut l = ra.listing().unwrap();
        std::iter::from_fn(|| l.next(&mut ra).unwrap()).collect()
    };
    let lb: Vec<_> = {
        let mut l = rb.listing().unwrap();
        std::iter::from_fn(|| l.next(&mut rb).unwrap()).collect()
    };
    assert_eq!(la.len(), 100_000);
    assert_eq!(
        la.iter().map(content).collect::<Vec<_>>(),
        lb.iter().map(content).collect::<Vec<_>>()
    );
    // Each placement's own offsets lead to its blob bytes.
    for e in lb.iter().step_by(997) {
        let bytes = rb.read_entry_bounded(e, 1 << 10).unwrap();
        assert_eq!(bytes, vec![(e.key() / 3) as u8; 200]);
    }
    let keys: Vec<u64> = (0..300_100u64).step_by(7).collect();
    // This exhaustive study explicitly admits more than a normal view-sized batch.
    let mut limits = imij_set::Limits::default();
    limits.max_batch_keys = keys.len();
    ra = ra.with_limits(limits);
    rb = rb.with_limits(limits);
    assert_eq!(
        contents(&ra.get_many(&keys).unwrap()),
        contents(&rb.get_many(&keys).unwrap())
    );
    for name in ["cell-0.imi", "cell-97.imi", "cell-96999.imi", "absent.imi"] {
        let fa: Vec<_> = {
            let mut l = ra.filename_listing(name).unwrap();
            std::iter::from_fn(|| l.next(&mut ra).unwrap()).collect()
        };
        let fb: Vec<_> = {
            let mut l = rb.filename_listing(name).unwrap();
            std::iter::from_fn(|| l.next(&mut rb).unwrap()).collect()
        };
        assert_eq!(
            fa.iter().map(content).collect::<Vec<_>>(),
            fb.iter().map(content).collect::<Vec<_>>(),
            "{name}"
        );
    }
    // Every index page follows the last blob: the blobs are contiguous from
    // byte zero, where the interleaved writer put leaves between them.
    let blobs: u64 = lb.iter().map(|e| e.len()).sum();
    let end = |l: &[imij_set::Entry]| l.iter().map(|e| e.offset() + e.len()).max().unwrap();
    assert_eq!(end(&lb), blobs);
    assert!(end(&la) > blobs);
}

#[test]
fn at_commit_view_lookup_is_one_tail_read_and_one_range() {
    let bytes = archive(IndexPlacement::AtCommit);
    let log = Rc::new(RefCell::new(Vec::new()));
    let source = Logged {
        bytes: &bytes,
        log: log.clone(),
    };
    let mut reader = Reader::open(source).unwrap();
    assert_eq!(log.borrow().len(), 1, "open: one tail read");
    // A view: four rows of five neighbouring cells, rows 1,000 keys apart.
    let keys: Vec<u64> = (0..4u64)
        .flat_map(|r| (0..5u64).map(move |c| 3 * (30_000 + r * 1_000 + c)))
        .collect();
    log.borrow_mut().clear();
    let found = reader.get_many(&keys).unwrap();
    assert!(found.iter().all(Option::is_some));
    let calls = log.borrow().clone();
    // The branch levels came with the tail; the leaves are one range.
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].len(), 1, "{calls:?}");
    // The interleaved layout needs a range per leaf (its leaves sit between
    // 51 KB of blobs each).
    let bytes = archive(IndexPlacement::Interleaved);
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut reader = Reader::open(Logged {
        bytes: &bytes,
        log: log.clone(),
    })
    .unwrap();
    log.borrow_mut().clear();
    assert_eq!(contents(&reader.get_many(&keys).unwrap()), contents(&found));
    let ranges: usize = log.borrow().iter().map(Vec::len).sum();
    assert!(ranges >= 4, "{:?}", log.borrow());
}

#[test]
fn placement_is_chosen_before_the_first_entry() {
    let mut w = Writer::new(Vec::new());
    w.insert(1, 1, 0, Summary::default(), &mut &b"x"[..])
        .unwrap();
    assert!(w.with_index_placement(IndexPlacement::AtCommit).is_err());
}

#[test]
fn an_at_commit_append_segment_reads_with_an_interleaved_base() {
    let base = archive(IndexPlacement::Interleaved);
    let mut bytes = base.clone();
    let snapshot = Reader::open(SliceReader::new(&base))
        .unwrap()
        .snapshot()
        .clone();
    let start = bytes.len() as u64;
    let mut w = Writer::append(&mut bytes, &snapshot, start)
        .unwrap()
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap();
    for k in [3u64, 150_000, 999_999] {
        w.insert(k, 3, 0, Summary::default(), &mut &b"new"[..])
            .unwrap();
    }
    w.finish().unwrap();
    let mut r = Reader::open(SliceReader::new(&bytes)).unwrap();
    let got = r.get_many(&[3, 6, 150_000, 999_999, 4]).unwrap();
    assert_eq!(got[0].as_ref().unwrap().len(), 3);
    assert_eq!(got[1].as_ref().unwrap().len(), 200);
    assert_eq!(got[2].as_ref().unwrap().len(), 3);
    assert_eq!(got[3].as_ref().unwrap().len(), 3);
    assert!(got[4].is_none());
}

#[test]
fn batched_lookup_admits_work_before_reads_and_caps_merged_ranges() {
    let bytes = archive(IndexPlacement::Interleaved);
    let keys = [0, 60_000, 150_000, 240_000, 0, 999_999];
    let mut reference = Reader::open(SliceReader::new(&bytes)).unwrap();
    let expected: Vec<_> = keys.iter().map(|&k| reference.get(k).unwrap()).collect();
    let log = Log::default();
    let mut reader = Reader::open(Logged {
        bytes: &bytes,
        log: log.clone(),
    })
    .unwrap();
    log.borrow_mut().clear();
    let mut limits = imij_set::Limits::default();
    limits.max_batch_keys = keys.len() - 1;
    reader = reader.with_limits(limits);
    assert!(
        reader
            .get_many(&keys)
            .unwrap_err()
            .to_string()
            .contains("key limit")
    );
    assert!(log.borrow().is_empty());
    limits.max_batch_keys = keys.len();
    limits.max_batch_pages = 0;
    reader = reader.with_limits(limits);
    assert!(
        reader
            .get_many(&keys)
            .unwrap_err()
            .to_string()
            .contains("page limit")
    );
    assert!(log.borrow().is_empty());
    limits.max_batch_pages = 1;
    reader = reader.with_limits(limits);
    assert!(
        reader
            .get_many(&keys)
            .unwrap_err()
            .to_string()
            .contains("page limit")
    );
    assert!(
        log.borrow().is_empty(),
        "root in tail consumes the one-page budget"
    );
    limits.max_batch_pages = 1024;
    limits.max_batch_read_bytes = 0;
    limits.page_gap = u64::MAX;
    limits.max_merged_range_bytes = u64::MAX;
    reader = reader.with_limits(limits);
    assert!(
        reader
            .get_many(&keys)
            .unwrap_err()
            .to_string()
            .contains("read limit")
    );
    assert!(
        log.borrow().is_empty(),
        "deny the entire range batch before reading"
    );
    limits.max_batch_read_bytes = 32 * 1024 * 1024;
    limits.max_merged_range_bytes = 64 * 1024;
    reader = reader.with_limits(limits);
    assert_eq!(reader.get_many(&keys).unwrap(), expected);
    assert!(!log.borrow().is_empty());
    assert!(log.borrow().iter().flatten().all(|(_, n)| *n <= 64 * 1024));
    assert!(
        log.borrow().iter().map(|batch| batch.len()).sum::<usize>() > 1,
        "unlimited gap must not merge the whole source"
    );
    limits.max_segments = 0;
    reader = reader.with_limits(limits);
    assert!(reader.get_many(&[]).unwrap().is_empty());
}

#[test]
fn batch_budgets_continue_across_append_segments_and_charge_footers() {
    let mut w = Writer::new(Vec::new());
    w.insert(1, 1, 0, Summary::default(), &mut &b"a"[..])
        .unwrap();
    let (mut bytes, _) = w.finish().unwrap();
    let snapshot = Reader::open(SliceReader::new(&bytes))
        .unwrap()
        .snapshot()
        .clone();
    let start = bytes.len() as u64;
    let mut w = Writer::append(&mut bytes, &snapshot, start).unwrap();
    // Place segment 1's footer outside the default 64 KiB tail buffer so
    // following the generation chain exercises an explicit source footer read.
    let spacer = vec![b'b'; 70 * 1024];
    w.insert(
        2,
        spacer.len() as u64,
        0,
        Summary::default(),
        &mut spacer.as_slice(),
    )
    .unwrap();
    w.finish().unwrap();
    let log = Log::default();
    let mut reader = Reader::open(Logged {
        bytes: &bytes,
        log: log.clone(),
    })
    .unwrap();
    log.borrow_mut().clear();
    let mut limits = imij_set::Limits::default();
    limits.max_batch_read_bytes = 0;
    reader = reader.with_limits(limits);
    assert!(
        reader
            .get_many(&[1])
            .unwrap_err()
            .to_string()
            .contains("read limit")
    );
    assert!(log.borrow().is_empty());
    limits.max_batch_read_bytes = 1024;
    limits.max_batch_pages = 1;
    reader = reader.with_limits(limits);
    assert!(
        reader
            .get_many(&[1])
            .unwrap_err()
            .to_string()
            .contains("page limit")
    );
    let footer_bytes: u64 = log.borrow().iter().flatten().map(|(_, n)| *n as u64).sum();
    assert!(footer_bytes > 0);
    log.borrow_mut().clear();
    limits.max_batch_pages = 2;
    limits.max_batch_read_bytes = footer_bytes - 1;
    reader = reader.with_limits(limits);
    assert!(
        reader
            .get_many(&[1])
            .unwrap_err()
            .to_string()
            .contains("read limit")
    );
    assert!(log.borrow().is_empty());
    // Measure exact total bytes (footer + segment 1's root leaf outside the tail),
    // then verify `total - 1` fails on a fresh reader and `total` succeeds exactly.
    limits.max_batch_read_bytes = footer_bytes + 4096;
    reader = reader.with_limits(limits);
    let keys = [1, 2, 1, 3, 2, 3];
    let found = reader.get_many(&keys).unwrap();
    assert_eq!(
        found
            .iter()
            .map(|e| e.as_ref().map(|e| e.key()))
            .collect::<Vec<_>>(),
        [Some(1), Some(2), Some(1), None, Some(2), None]
    );
    let total_bytes: u64 = log.borrow().iter().flatten().map(|(_, n)| *n as u64).sum();
    assert!(total_bytes > footer_bytes);

    let mut fresh = Reader::open(Logged {
        bytes: &bytes,
        log: log.clone(),
    })
    .unwrap();
    log.borrow_mut().clear();
    limits.max_batch_read_bytes = total_bytes - 1;
    fresh = fresh.with_limits(limits);
    assert!(
        fresh
            .get_many(&keys)
            .unwrap_err()
            .to_string()
            .contains("read limit")
    );
    log.borrow_mut().clear();
    limits.max_batch_read_bytes = total_bytes;
    fresh = fresh.with_limits(limits);
    let found = fresh.get_many(&keys).unwrap();
    assert_eq!(
        found
            .iter()
            .map(|e| e.as_ref().map(|e| e.key()))
            .collect::<Vec<_>>(),
        [Some(1), Some(2), Some(1), None, Some(2), None]
    );
    assert_eq!(
        log.borrow()
            .iter()
            .flatten()
            .map(|(_, n)| *n as u64)
            .sum::<u64>(),
        total_bytes
    );
}

#[test]
fn unaddressable_tail_is_rejected_without_reading() {
    struct Huge;
    impl ReadAt for Huge {
        fn len(&mut self) -> Result<u64, imij::Error> {
            Ok(u64::MAX)
        }
        fn read_exact_at(&mut self, _: u64, _: &mut [u8]) -> Result<(), imij::Error> {
            panic!("tail allocation must be admitted before a read")
        }
    }
    assert!(Reader::open_with_tail(Huge, u64::MAX).is_err());
}

#[test]
fn packed_pages_keep_listing_lookup_and_filename_pruning() {
    for placement in [IndexPlacement::Interleaved, IndexPlacement::AtCommit] {
        let build = |packed| {
            let mut writer = Writer::new(Vec::new())
                .with_index_placement(placement)
                .unwrap()
                .with_packed_index(packed)
                .unwrap();
            for key in 0..1024 {
                let mut metadata = EntryMetadata::default();
                let name = if key < 512 { "early.imi" } else { "late.imi" };
                metadata.set_filename(Some(name.into()));
                writer
                    .insert_with_metadata(
                        key,
                        128,
                        0,
                        Summary::default(),
                        &metadata,
                        &mut [key as u8; 128].as_slice(),
                    )
                    .unwrap();
            }
            writer.finish().unwrap().0
        };
        let raw = build(false);
        let packed = build(true);
        assert!(packed.len() < raw.len());
        let footer_len = u32::from_le_bytes(
            packed[packed.len() - 8..packed.len() - 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let footer = &packed[packed.len() - footer_len..];
        let root = u64::from_le_bytes(footer[16..24].try_into().unwrap()) as usize;
        assert_eq!(&packed[root..root + 2], &[8, 3]);
        let log = Rc::new(RefCell::new(Vec::new()));
        let open = || {
            Reader::open(Logged {
                bytes: &packed,
                log: log.clone(),
            })
            .unwrap()
        };
        let mut packed_reader = open();
        let mut raw_reader = Reader::open(SliceReader::new(&raw)).unwrap();
        let mut scan = packed_reader.listing().unwrap();
        for key in 0..1024 {
            let entry = scan.next(&mut packed_reader).unwrap().unwrap();
            let raw = raw_reader.get(key).unwrap().unwrap();
            assert_eq!(content(&entry), content(&raw));
        }
        assert!(scan.next(&mut packed_reader).unwrap().is_none());
        let keys = [0, 255, 511, 1023, 1024];
        assert_eq!(
            contents(&packed_reader.get_many(&keys).unwrap()),
            contents(&raw_reader.get_many(&keys).unwrap())
        );

        packed_reader = open();
        log.borrow_mut().clear();
        let mut filtered = packed_reader.filename_listing("late.imi").unwrap();
        let found: Vec<_> = std::iter::from_fn(|| filtered.next(&mut packed_reader).unwrap())
            .map(|e| e.key())
            .collect();
        let fetched_bytes = || {
            log.borrow()
                .iter()
                .flatten()
                .map(|(_, len)| len)
                .sum::<usize>()
        };
        let filtered_bytes = fetched_bytes();
        packed_reader = open();
        log.borrow_mut().clear();
        let mut all = packed_reader.listing().unwrap();
        while all.next(&mut packed_reader).unwrap().is_some() {}
        assert_eq!(found, (512..1024).collect::<Vec<_>>());
        match placement {
            IndexPlacement::Interleaved => assert!(filtered_bytes < fetched_bytes()),
            IndexPlacement::AtCommit => {
                assert_eq!(filtered_bytes, 0);
                assert_eq!(fetched_bytes(), 0);
            }
            _ => unreachable!(),
        }

        let mut damaged = packed;
        damaged[root + 2] ^= 1;
        assert!(Reader::open(SliceReader::new(&damaged)).is_err());
    }
}

#[test]
fn cancellation_checks_inside_a_packed_leaf_level() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CancelAfter(AtomicUsize);
    impl imij_set::Stop for CancelAfter {
        fn check(&self) -> Result<(), how_far::StopReason> {
            if self.0.fetch_add(1, Ordering::Relaxed) >= 4 {
                Err(how_far::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    let mut writer = Writer::new(Vec::new()).with_packed_index(true).unwrap();
    for key in 0..1024u64 {
        writer
            .insert(
                key,
                16,
                0,
                Summary::default(),
                &mut [key as u8; 16].as_slice(),
            )
            .unwrap();
    }
    let (bytes, snap) = writer.finish().unwrap();
    let footer = &bytes[bytes.len() - snap.footer_len() as usize..];
    let root = u64::from_le_bytes(footer[16..24].try_into().unwrap()) as usize;
    assert_eq!(bytes[root], 8, "fixture must use packed index pages");

    let mut reader = Reader::open(SliceReader::new(&bytes)).unwrap();
    let keys = [0, 256, 512, 768];
    let found = reader
        .get_many_with_stop(&keys, &imij_set::Unstoppable)
        .unwrap();
    assert!(found.iter().all(Option::is_some), "positive control");

    let stopped = reader
        .get_many_with_stop(&keys, &CancelAfter(AtomicUsize::new(0)))
        .unwrap_err();
    assert!(
        matches!(stopped.error(), imij_set::SetError::Cancelled),
        "cancellation must arrive inside the four-page leaf batch: {stopped}"
    );
}
