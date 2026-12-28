//! Comprehensive tests for `IMIJSET\x03`: hash-chained generations, retired v2
//! fail-closed rejection and isolated `rewrite_v2_to_v3`, explicit tombstones,
//! `OpenOptions` + time-travel open, optional `commit_meta` + hardened hybrid
//! detached DI signatures (Ed25519 + 50 KiB PQ `SLH-DSA`, strip/dup rejection,
//! `verify_commit_and_chain`), `Writer::append` / `compact` algorithm safety,
//! and bounded zero-decode 4-facet diffing.

use imij::planes::{ReadAt, SliceReader};
use imij::v4::CheckDescriptor;
use imij::{
    Channels, Chunk, Cicp, Digest, HashAlgorithm, HashProvider, HashStream, ImageInfo,
    ImiEncoderConfig, Limits as ImageLimits, Metadata, SampleType, add_pixel_checksum_with,
    image_digests,
};
use imij_set::{
    BlobMetadata, CommitMetadata, CommitSignature, CommitSigner, CommitVerifier, EntryMetadata,
    IndexPlacement, KeyChange, Limits, OpenOptions, Reader, SetError, Summary, Value, Writer,
    compact, rewrite_v2_to_v3, rewrite_v2_to_v3_with_stop, upgrade_container,
};
use std::collections::BTreeSet;
use std::io;
use std::ops::Range;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Deterministic test HashProvider supporting SHA-256/384/512.
// ---------------------------------------------------------------------------

struct XofTestStream {
    tag: Vec<u8>,
    width: usize,
    buf: Vec<u8>,
}

impl HashStream for XofTestStream {
    fn update(&mut self, data: &[u8]) -> Result<(), imij::Error> {
        self.buf.extend_from_slice(data);
        Ok(())
    }
    fn reset(&mut self) -> Result<(), imij::Error> {
        self.buf.clear();
        Ok(())
    }
    fn finish_into(&self, out: &mut [u8]) -> Result<usize, imij::Error> {
        if out.len() < self.width {
            return Err(imij::Error::InvalidInput("short digest buffer"));
        }
        // Derive deterministic width bytes from BLAKE3-256 blocks tagged by domain + block index.
        let mut written = 0usize;
        let mut ctr = 0u32;
        while written < self.width {
            let mut h = imij::Hasher::blake3_256();
            h.update(&self.tag)?;
            h.update(&ctr.to_le_bytes())?;
            h.update(&self.buf)?;
            let block = h.finish()?;
            let take = (self.width - written).min(32);
            out[written..written + take].copy_from_slice(&block.as_bytes()[..take]);
            written += take;
            ctr += 1;
        }
        Ok(self.width)
    }
}

struct TestProvider;

impl HashProvider for TestProvider {
    fn start(&self, desc: CheckDescriptor<'_>) -> Result<Option<Box<dyn HashStream>>, imij::Error> {
        match desc.suite_id {
            3 => Ok(Some(Box::new(XofTestStream {
                tag: b"test-sha256\0".to_vec(),
                width: 32,
                buf: Vec::new(),
            }))),
            4 => Ok(Some(Box::new(XofTestStream {
                tag: b"test-sha384\0".to_vec(),
                width: 48,
                buf: Vec::new(),
            }))),
            5 => Ok(Some(Box::new(XofTestStream {
                tag: b"test-sha512\0".to_vec(),
                width: 64,
                buf: Vec::new(),
            }))),
            _ => Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Tamper-evident hash chain across mixed algorithms & history-rewrite trap
// ---------------------------------------------------------------------------

#[test]
fn hash_chain_verifies_mixed_algorithms_and_rejects_history_rewrite() {
    let provider: Arc<dyn HashProvider> = Arc::new(TestProvider);

    // Gen 1: XXH3-128, payload "AAAA"
    let mut w1 = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    w1.insert(1, 4, 0, Summary::default(), &mut b"AAAA".as_slice())
        .unwrap();
    let (mut archive, s1) = w1.finish().unwrap();
    assert_eq!(s1.format_version(), 3);
    assert!(s1.prev_footer_digest().is_none());

    // Gen 2: BLAKE3-256
    let start = archive.len() as u64;
    let mut w2 = Writer::append(&mut archive, &s1, start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    w2.insert(2, 4, 0, Summary::default(), &mut b"BBBB".as_slice())
        .unwrap();
    let (_, s2) = w2.finish().unwrap();
    assert_eq!(s2.prev_footer_digest().unwrap().as_bytes().len(), 32);

    // Gen 3: SHA-384 (48 B full width)
    let start = archive.len() as u64;
    let mut w3 = Writer::append(&mut archive, &s2, start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Sha384)
        .unwrap()
        .with_hash_provider(Arc::clone(&provider))
        .unwrap();
    w3.insert(3, 4, 0, Summary::default(), &mut b"CCCC".as_slice())
        .unwrap();
    let (_, s3) = w3.finish().unwrap();
    assert_eq!(s3.prev_footer_digest().unwrap().as_bytes().len(), 48);
    assert_eq!(s3.footer_digest().as_bytes().len(), 48);

    // Gen 4: SHA-512 (64 B full width)
    let start = archive.len() as u64;
    let mut w4 = Writer::append(&mut archive, &s3, start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Sha512)
        .unwrap()
        .with_hash_provider(Arc::clone(&provider))
        .unwrap();
    w4.insert(4, 4, 0, Summary::default(), &mut b"DDDD".as_slice())
        .unwrap();
    let (_, s4) = w4.finish().unwrap();
    assert_eq!(s4.prev_footer_digest().unwrap().as_bytes().len(), 64);
    assert_eq!(s4.footer_digest().as_bytes().len(), 64);

    let mut reader = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .open(SliceReader::new(&archive))
        .unwrap();
    let chain = reader.verify_generation_chain().unwrap();
    assert_eq!(chain.len(), 4);
    assert_eq!(
        chain.iter().map(|s| s.generation()).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );

    // History-rewriting attack: build a DIFFERENT valid gen 1 of exact same byte length
    // ("ZZZZ" instead of "AAAA"), splice it over [0..s1.end()] while leaving gen 2..4 intact.
    let mut forged_w1 = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    forged_w1
        .insert(1, 4, 0, Summary::default(), &mut b"ZZZZ".as_slice())
        .unwrap();
    let (forged_gen1, forged_s1) = forged_w1.finish().unwrap();
    assert_eq!(forged_s1.end(), s1.end());
    assert_ne!(forged_s1.footer_digest(), s1.footer_digest());

    let mut tampered = archive.clone();
    tampered[..forged_gen1.len()].copy_from_slice(&forged_gen1);

    // Gen 4 opens (latest footer itself is intact), but ANY traversal back through gen 1 MUST FAIL.
    let mut bad = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .open(SliceReader::new(&tampered))
        .unwrap();
    let err = bad.verify_generation_chain().unwrap_err();
    assert!(
        err.to_string().contains("hash chain mismatch"),
        "unexpected error: {err}"
    );
    assert!(bad.get(1).is_err());
    assert!(bad.listing().is_err());
    assert!(
        OpenOptions::new()
            .hash_provider(Arc::clone(&provider))
            .at_generation(1)
            .open(SliceReader::new(&tampered))
            .is_err()
    );
}

// ---------------------------------------------------------------------------
// 2. Retired IMIJSET\x02 fails closed on Reader and rewrites cleanly to v3
// ---------------------------------------------------------------------------

fn replace_v3_footer_with_v2(
    bytes: &mut Vec<u8>,
    snap: &imij_set::Snapshot,
    previous_v2: u64,
    algorithm: HashAlgorithm,
    provider: Option<&dyn HashProvider>,
) -> u64 {
    let at = bytes.len() - snap.footer_len() as usize;
    let v3_footer = bytes.split_off(at);
    let root_off = u64::from_le_bytes(v3_footer[16..24].try_into().unwrap());
    let root_len = u64::from_le_bytes(v3_footer[24..32].try_into().unwrap());
    let entries = u64::from_le_bytes(v3_footer[32..40].try_into().unwrap());
    let generation = u64::from_le_bytes(v3_footer[40..48].try_into().unwrap());
    let level = v3_footer[48];
    let root_digest = algorithm
        .try_digest(
            &bytes[root_off as usize..(root_off + root_len) as usize],
            provider,
        )
        .unwrap();
    let mut v2 = b"IMIJSET\x02".to_vec();
    let end = (at + 136) as u64;
    for n in [end, previous_v2, root_off, root_len] {
        v2.extend_from_slice(&n.to_le_bytes());
    }
    let mut root_slot = [0u8; 32];
    let rw = algorithm.width().min(32);
    root_slot[..rw].copy_from_slice(&root_digest.as_bytes()[..rw]);
    v2.extend_from_slice(&root_slot);
    for n in [entries, u64::from(level), generation] {
        v2.extend_from_slice(&n.to_le_bytes());
    }
    v2.push(algorithm.wire());
    v2.extend_from_slice(&[0u8; 7]);
    let fdigest = algorithm.try_digest(&v2, provider).unwrap();
    let mut fslot = [0u8; 32];
    fslot[..rw].copy_from_slice(&fdigest.as_bytes()[..rw]);
    v2.extend_from_slice(&fslot);
    assert_eq!(v2.len(), 136);
    bytes.extend_from_slice(&v2);
    end
}

#[test]
fn retired_v2_archives_fail_closed_on_reader_and_rewrite_cleanly_to_v3() {
    let provider: Arc<dyn HashProvider> = Arc::new(TestProvider);

    // Build a 3-generation v2 archive:
    // - Gen 1: XXH3-128, >256 entries (forces kind-6 branch + kind-8 packed pages + metadata/CICP/filename)
    // - Gen 2: BLAKE3-256, updates key 10 + adds attachment binding
    // - Gen 3: SHA-512 (wide 64 B digest truncated to 32 B in v2 footer slots!), updates key 11
    let mut w1 = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap()
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap()
        .with_packed_index(true)
        .unwrap();
    for key in 0..300u64 {
        let mut summary = Summary::default();
        summary.width = 16 + (key as u32 % 4);
        summary.height = 32;
        summary.cicp = (key % 2 == 0).then_some(Cicp::SRGB);
        let mut meta = EntryMetadata::default();
        meta.set_filename(Some(format!("frame_{key:04}.imi")));
        let payload = format!("v2-gen1-payload-{key}");
        w1.insert_with_metadata(
            key,
            payload.len() as u64,
            0,
            summary,
            &meta,
            &mut payload.as_bytes(),
        )
        .unwrap();
    }
    let (mut v2_bytes, s1) = w1.finish().unwrap();
    let v2_end1 =
        replace_v3_footer_with_v2(&mut v2_bytes, &s1, u64::MAX, HashAlgorithm::Xxh3_128, None);

    // Single-gen v2 MUST fail closed on Reader::open (Unsupported) and Reader::recover!
    let err = Reader::open(SliceReader::new(&v2_bytes)).err().unwrap();
    assert_eq!(err.error().kind(), io::ErrorKind::Unsupported);
    assert!(
        err.to_string().contains("rewrite_v2_to_v3"),
        "expected migration guidance, got: {err}"
    );
    assert!(Reader::recover(SliceReader::new(&v2_bytes), 4096).is_err());

    // Append gen 2 (BLAKE3-256 with attachment) and convert its footer to v2.
    let gen2_start = v2_end1.max(s1.end());
    v2_bytes.resize(gen2_start as usize, 0);
    let mut w2 = Writer::append(&mut v2_bytes, &s1, gen2_start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    let attached = w2
        .insert_blob(10, &BlobMetadata::default(), b"v2-gen2-k10")
        .unwrap();
    let meta_ref = BlobMetadata::default()
        .with_attachment("target", attached)
        .unwrap();
    w2.insert_blob(500, &meta_ref, b"v2-gen2-k500").unwrap();
    let (_, s2) = w2.finish().unwrap();
    let v2_end2 =
        replace_v3_footer_with_v2(&mut v2_bytes, &s2, v2_end1, HashAlgorithm::Blake3_256, None);

    // Append gen 3 (SHA-512 wide digest) and convert its footer to v2.
    let gen3_start = v2_end2.max(s2.end());
    v2_bytes.resize(gen3_start as usize, 0);
    let mut w3 = Writer::append(&mut v2_bytes, &s2, gen3_start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Sha512)
        .unwrap()
        .with_hash_provider(Arc::clone(&provider))
        .unwrap();
    w3.insert(
        11,
        11,
        0,
        Summary::default(),
        &mut b"v2-gen3-k11".as_slice(),
    )
    .unwrap();
    let (_, s3) = w3.finish().unwrap();
    let _v2_end3 = replace_v3_footer_with_v2(
        &mut v2_bytes,
        &s3,
        v2_end2,
        HashAlgorithm::Sha512,
        Some(&*provider),
    );

    // Multi-gen wide-digest v2 MUST fail closed on Reader::open & Reader::recover!
    let err = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .open(SliceReader::new(&v2_bytes))
        .err()
        .unwrap();
    assert_eq!(err.error().kind(), io::ErrorKind::Unsupported);
    assert!(
        OpenOptions::new()
            .hash_provider(Arc::clone(&provider))
            .recover(4096)
            .open(SliceReader::new(&v2_bytes))
            .is_err()
    );

    // Rewrite v2 -> v3 with provider!
    let (v3_bytes, v3_snap) = rewrite_v2_to_v3_with_stop(
        SliceReader::new(&v2_bytes),
        Vec::new(),
        Some(Arc::clone(&provider)),
        &how_far::Unstoppable,
    )
    .unwrap();
    assert_eq!(v3_snap.format_version(), 3);
    assert_eq!(v3_snap.generation(), 3);
    assert_eq!(v3_snap.algorithm(), HashAlgorithm::Sha512);
    // Upgraded SHA-512 footer now carries FULL 64-byte root & prev_footer digests!
    assert_eq!(v3_snap.root_digest().as_bytes().len(), 64);
    assert_eq!(v3_snap.prev_footer_digest().unwrap().as_bytes().len(), 64);

    // Rewritten v3 opens, verifies the full hash chain, preserves attachments & time-travel!
    let mut r3 = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .open(SliceReader::new(&v3_bytes))
        .unwrap();
    let chain = r3.verify_generation_chain().unwrap();
    assert_eq!(chain.len(), 3);
    assert!(chain.iter().all(|s| s.format_version() == 3));
    assert_eq!(chain[0].algorithm(), HashAlgorithm::Xxh3_128);
    assert_eq!(chain[1].algorithm(), HashAlgorithm::Blake3_256);
    assert_eq!(chain[2].algorithm(), HashAlgorithm::Sha512);

    // Latest view checks
    let e10 = r3.get(10).unwrap().unwrap();
    assert_eq!(r3.read_entry_bounded(&e10, 64).unwrap(), b"v2-gen2-k10");
    let e11 = r3.get(11).unwrap().unwrap();
    assert_eq!(r3.read_entry_bounded(&e11, 64).unwrap(), b"v2-gen3-k11");
    let e500 = r3.get(500).unwrap().unwrap();
    let linked = r3.attachment(&e500, "target").unwrap().unwrap();
    assert_eq!(linked.key(), 10);
    let e299 = r3.get(299).unwrap().unwrap();
    assert_eq!(e299.metadata().filename(), Some("frame_0299.imi"));
    assert_eq!(
        r3.read_entry_bounded(&e299, 64).unwrap(),
        b"v2-gen1-payload-299"
    );

    // Time-travel to gen 1 recovers pre-replacement key 10!
    let mut r1 = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .at_generation(1)
        .open(SliceReader::new(&v3_bytes))
        .unwrap();
    let old10 = r1.get(10).unwrap().unwrap();
    assert_eq!(
        r1.read_entry_bounded(&old10, 64).unwrap(),
        b"v2-gen1-payload-10"
    );

    // Passing an already-v3 archive to rewrite_v2_to_v3 fails with InvalidInput.
    let err = rewrite_v2_to_v3(SliceReader::new(&v3_bytes), Vec::new()).unwrap_err();
    assert_eq!(err.error().kind(), io::ErrorKind::InvalidInput);

    // Tampered v2 blob fails closed during rewrite!
    let mut bad_blob = v2_bytes.clone();
    bad_blob[0] ^= 0xFF;
    assert!(
        rewrite_v2_to_v3_with_stop(
            SliceReader::new(&bad_blob),
            Vec::new(),
            Some(Arc::clone(&provider)),
            &how_far::Unstoppable,
        )
        .is_err()
    );

    // Tampered v2 footer fails closed during rewrite!
    let mut bad_footer = v2_bytes.clone();
    let last = bad_footer.len() - 1;
    bad_footer[last] ^= 0x01;
    assert!(
        rewrite_v2_to_v3_with_stop(
            SliceReader::new(&bad_footer),
            Vec::new(),
            Some(Arc::clone(&provider)),
            &how_far::Unstoppable,
        )
        .is_err()
    );

    // Empty v2 archive rewrites cleanly via convenience `rewrite_v2_to_v3`.
    let (mut empty_v2, empty_s) = Writer::new(Vec::new()).finish().unwrap();
    replace_v3_footer_with_v2(
        &mut empty_v2,
        &empty_s,
        u64::MAX,
        HashAlgorithm::Xxh3_128,
        None,
    );
    let (empty_v3, empty_v3_snap) =
        rewrite_v2_to_v3(SliceReader::new(&empty_v2), Vec::new()).unwrap();
    assert_eq!(empty_v3_snap.segment_entries(), 0);
    let mut re = Reader::open(SliceReader::new(&empty_v3)).unwrap();
    assert!(re.listing().unwrap().next(&mut re).unwrap().is_none());

    // Cooperative cancellation returns SetError::Cancelled.
    struct AlwaysStop;
    impl how_far::Stop for AlwaysStop {
        fn check(&self) -> Result<(), how_far::StopReason> {
            Err(how_far::StopReason::Cancelled)
        }
    }
    let err =
        rewrite_v2_to_v3_with_stop(SliceReader::new(&empty_v2), Vec::new(), None, &AlwaysStop)
            .unwrap_err();
    assert!(matches!(err.error(), SetError::Cancelled));
}

// ---------------------------------------------------------------------------
// 3. Tombstones + Time-Travel Open (all placements & packed pages)
// ---------------------------------------------------------------------------

#[test]
fn tombstones_hide_keys_preserve_time_travel_and_gc_on_compaction() {
    for (placement, packed) in [
        (IndexPlacement::Interleaved, false),
        (IndexPlacement::AtCommit, true),
    ] {
        // Gen 1: keys 1..=4 with metadata/dimensions/CICP.
        let mut w1 = Writer::new(Vec::new())
            .with_index_placement(placement)
            .unwrap()
            .with_packed_index(packed)
            .unwrap();
        for key in 1..=4u64 {
            let mut summary = Summary::default();
            summary.width = (key * 10) as u32;
            summary.height = 20;
            summary.cicp = Some(Cicp::SRGB);
            let mut meta = EntryMetadata::default();
            meta.set_filename(Some(format!("img_{key}.imi")));
            let payload = format!("gen1-key{key}");
            w1.insert_with_metadata(
                key,
                payload.len() as u64,
                0,
                summary,
                &meta,
                &mut payload.as_bytes(),
            )
            .unwrap();
        }
        let (mut archive, s1) = w1.finish().unwrap();

        // Gen 2: delete key 2, update key 3, insert key 5.
        let start = archive.len() as u64;
        let mut w2 = Writer::append(&mut archive, &s1, start)
            .unwrap()
            .with_index_placement(placement)
            .unwrap()
            .with_packed_index(packed)
            .unwrap();
        w2.delete(2).unwrap();
        w2.insert(3, 9, 0, Summary::default(), &mut b"gen2-key3".as_slice())
            .unwrap();
        w2.insert(5, 9, 0, Summary::default(), &mut b"gen2-key5".as_slice())
            .unwrap();
        let (_, s2) = w2.finish().unwrap();

        // Gen 3: tombstone-only generation deleting key 4.
        let start = archive.len() as u64;
        let mut w3 = Writer::append(&mut archive, &s2, start)
            .unwrap()
            .with_index_placement(placement)
            .unwrap()
            .with_packed_index(packed)
            .unwrap();
        w3.delete(4).unwrap();
        let (_, s3) = w3.finish().unwrap();

        // Latest (gen 3): keys 2 and 4 must be hidden across EVERY query method.
        let mut r3 = Reader::open(SliceReader::new(&archive)).unwrap();
        assert!(r3.get(2).unwrap().is_none());
        assert!(r3.get(4).unwrap().is_none());
        let e3 = r3.get(3).unwrap().unwrap();
        assert_eq!(r3.read_entry_bounded(&e3, 32).unwrap(), b"gen2-key3");
        let batch = r3.get_many(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(
            batch
                .iter()
                .map(|e| e.as_ref().map(|x| x.key()))
                .collect::<Vec<_>>(),
            vec![Some(1), None, Some(3), None, Some(5)]
        );
        let mut listed = Vec::new();
        let mut l = r3.listing().unwrap();
        while let Some(e) = l.next(&mut r3).unwrap() {
            listed.push(e.key());
        }
        assert_eq!(listed, vec![1, 3, 5]);

        let mut from2 = Vec::new();
        let mut l2 = r3.listing_from(2).unwrap();
        while let Some(e) = l2.next(&mut r3).unwrap() {
            from2.push(e.key());
        }
        assert_eq!(from2, vec![3, 5]);

        // Filtered listings MUST NOT return deleted keys 2 or 4!
        let mut fl = r3.filename_listing("img_2.imi").unwrap();
        assert!(fl.next(&mut r3).unwrap().is_none());
        let mut dl = r3.dimension_listing(10..=40, 20..=20).unwrap();
        let mut dims = Vec::new();
        while let Some(e) = dl.next(&mut r3).unwrap() {
            dims.push(e.key());
        }
        assert_eq!(dims, vec![1]);
        let mut cl = r3.cicp_listing(Some(Cicp::SRGB)).unwrap();
        let mut cicps = Vec::new();
        while let Some(e) = cl.next(&mut r3).unwrap() {
            cicps.push(e.key());
        }
        assert_eq!(cicps, vec![1]);

        // Time-travel to gen 1: all keys 1..=4 exist with original values!
        let mut r1 = OpenOptions::new()
            .at_generation(1)
            .open(SliceReader::new(&archive))
            .unwrap();
        assert_eq!(r1.snapshot().generation(), 1);
        let e2 = r1.get(2).unwrap().unwrap();
        assert_eq!(r1.read_entry_bounded(&e2, 32).unwrap(), b"gen1-key2");
        let e3 = r1.get(3).unwrap().unwrap();
        assert_eq!(r1.read_entry_bounded(&e3, 32).unwrap(), b"gen1-key3");
        assert!(r1.get(5).unwrap().is_none());

        // Time-travel by commit digest to gen 2: key 2 deleted, key 4 still alive!
        let mut r2 = OpenOptions::new()
            .at_commit(s2.footer_digest())
            .open(SliceReader::new(&archive))
            .unwrap();
        assert_eq!(r2.snapshot().generation(), 2);
        assert!(r2.get(2).unwrap().is_none());
        assert!(r2.get(4).unwrap().is_some());
        assert!(r2.get(5).unwrap().is_some());

        // into_generation pins an open reader to an earlier generation and rejects newer entries.
        let gen3_entry5 = r3.get(5).unwrap().unwrap();
        let mut pinned1 = r3.into_generation(1).unwrap();
        assert_eq!(pinned1.snapshot().generation(), 1);
        assert!(pinned1.read_entry_bounded(&gen3_entry5, 32).is_err());

        // Invalid generation / unknown commit fail closed.
        assert!(
            OpenOptions::new()
                .at_generation(0)
                .open(SliceReader::new(&archive))
                .is_err()
        );
        assert!(
            OpenOptions::new()
                .at_generation(4)
                .open(SliceReader::new(&archive))
                .is_err()
        );
        let bogus = Digest::xxh3_128(b"nonexistent");
        assert!(
            OpenOptions::new()
                .at_commit(bogus)
                .open(SliceReader::new(&archive))
                .is_err()
        );

        // Compaction garbage-collects tombstones completely.
        let mut r3_fresh = Reader::open(SliceReader::new(&archive)).unwrap();
        let (compacted, c_snap) = compact(&mut r3_fresh, Vec::new()).unwrap();
        assert_eq!(c_snap.generation(), 1);
        assert_eq!(c_snap.segment_entries(), 3);
        let mut rc = Reader::open(SliceReader::new(&compacted)).unwrap();
        assert!(rc.get(2).unwrap().is_none());
        assert!(rc.get(4).unwrap().is_none());
        assert!(rc.get(5).unwrap().is_some());

        // upgrade_container preserves all 3 generations including tombstones!
        let (upgraded, u_snap) = upgrade_container(&mut r3_fresh, Vec::new()).unwrap();
        assert_eq!(u_snap.generation(), 3);
        let mut ru1 = OpenOptions::new()
            .at_generation(1)
            .open(SliceReader::new(&upgraded))
            .unwrap();
        assert!(ru1.get(2).unwrap().is_some());
        let mut ru3 = Reader::open(SliceReader::new(&upgraded)).unwrap();
        assert!(ru3.get(2).unwrap().is_none());
        assert!(ru3.get(4).unwrap().is_none());

        // Gen 4 resurrects previously tombstoned key 2!
        let start = archive.len() as u64;
        let mut w4 = Writer::append(&mut archive, &s3, start).unwrap();
        w4.insert(2, 11, 0, Summary::default(), &mut b"resurrected".as_slice())
            .unwrap();
        w4.finish().unwrap();
        let mut r4 = Reader::open(SliceReader::new(&archive)).unwrap();
        let e2_new = r4.get(2).unwrap().unwrap();
        assert_eq!(r4.read_entry_bounded(&e2_new, 32).unwrap(), b"resurrected");
    }
}

// ---------------------------------------------------------------------------
// 4. Optional commit_meta CBOR + Detached DI Signatures (Ed25519 + 50 KiB PQ)
// ---------------------------------------------------------------------------

struct MockSigner {
    scheme: String,
    key_id: String,
    sig_len: usize,
    secret: Vec<u8>,
}

impl MockSigner {
    fn compute_sig(&self, payload: &[u8]) -> Vec<u8> {
        // Deterministic keyed BLAKE3-256 stream expanded to `sig_len` bytes (up to 64 KiB).
        let mut out = vec![0u8; self.sig_len];
        let mut pos = 0usize;
        let mut ctr = 0u32;
        while pos < self.sig_len {
            let mut h = imij::Hasher::blake3_256();
            h.update(b"mock-sig\0").unwrap();
            h.update(self.scheme.as_bytes()).unwrap();
            h.update(self.key_id.as_bytes()).unwrap();
            h.update(&self.secret).unwrap();
            h.update(&ctr.to_le_bytes()).unwrap();
            h.update(payload).unwrap();
            let block = h.finish().unwrap();
            let take = (self.sig_len - pos).min(32);
            out[pos..pos + take].copy_from_slice(&block.as_bytes()[..take]);
            pos += take;
            ctr += 1;
        }
        out
    }
}

impl CommitSigner for MockSigner {
    fn scheme(&self) -> &str {
        &self.scheme
    }
    fn key_id(&self) -> &str {
        &self.key_id
    }
    fn sign(&self, payload: &[u8]) -> io::Result<Vec<u8>> {
        Ok(self.compute_sig(payload))
    }
}

/// Hybrid-policy verifier: verifies every present signature AND requires
/// every `(scheme, key_id)` in `required` to be present and valid, defeating
/// hybrid PQ signature-stripping downgrade attacks!
struct MockVerifier {
    signers: Vec<Arc<MockSigner>>,
    required_schemes: Vec<String>,
}

impl CommitVerifier for MockVerifier {
    fn verify(&self, payload: &[u8], signatures: &[CommitSignature]) -> io::Result<()> {
        let mut verified_schemes = BTreeSet::new();
        for signature in signatures {
            let Some(signer) = self
                .signers
                .iter()
                .find(|s| s.scheme == signature.scheme() && s.key_id == signature.key_id())
            else {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "unknown commit signing key",
                ));
            };
            if signer.compute_sig(payload) != signature.signature() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "detached commit signature mismatch",
                ));
            }
            verified_schemes.insert(signature.scheme().to_owned());
        }
        for req in &self.required_schemes {
            if !verified_schemes.contains(req) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("missing required hybrid signature scheme {req}"),
                ));
            }
        }
        Ok(())
    }
}

#[test]
fn commit_metadata_and_hybrid_pq_signatures_authenticate_and_detect_forgery() {
    let ed25519 = Arc::new(MockSigner {
        scheme: "ed25519".into(),
        key_id: "key:ed25519:primary".into(),
        sig_len: 64,
        secret: b"ed-secret-material".to_vec(),
    });
    // 50 KiB post-quantum SLH-DSA envelope!
    let slh_dsa = Arc::new(MockSigner {
        scheme: "slh-dsa-sha2-256f".into(),
        key_id: "key:slh-dsa:pq-root".into(),
        sig_len: 49_856,
        secret: b"pq-secret-material".to_vec(),
    });
    let hybrid_verifier = MockVerifier {
        signers: vec![Arc::clone(&ed25519), Arc::clone(&slh_dsa)],
        required_schemes: vec!["ed25519".into(), "slh-dsa-sha2-256f".into()],
    };
    let ed_signer: Arc<dyn CommitSigner> = ed25519;
    let pq_signer: Arc<dyn CommitSigner> = slh_dsa;

    // Duplicate (scheme, key_id) signers MUST be rejected eagerly!
    assert!(
        Writer::new(Vec::new())
            .with_commit_signer(Arc::clone(&ed_signer))
            .unwrap()
            .with_commit_signer(Arc::clone(&ed_signer))
            .is_err()
    );

    // Completely empty CommitMetadata without signers emits no commit_meta blob.
    let (_, empty_cm_snap) = Writer::new(Vec::new())
        .with_commit_metadata(CommitMetadata::new())
        .unwrap()
        .finish()
        .unwrap();
    assert!(!empty_cm_snap.has_commit_metadata());

    let meta = CommitMetadata::new()
        .with_timestamp_unix_ms(1_735_300_000_123)
        .with_author("Lilith River <lilith@imazen.io>")
        .unwrap()
        .with_message("Initial calibrated dataset import")
        .unwrap()
        .with_attribute("pipeline", Value::Text("v3-ingest".into()))
        .unwrap()
        .with_attribute("batch", Value::Unsigned(42))
        .unwrap()
        .with_attribute("offset", Value::Integer(-7))
        .unwrap()
        .with_attribute("verified", Value::Bool(true))
        .unwrap()
        .with_attribute("snr_db", Value::Float(48.25))
        .unwrap()
        .with_attribute("nonce", Value::Bytes(vec![1, 2, 3, 4]))
        .unwrap();

    let mut w = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap()
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap()
        .with_commit_metadata(meta.clone())
        .unwrap()
        .with_commit_signer(Arc::clone(&ed_signer))
        .unwrap()
        .with_commit_signer(Arc::clone(&pq_signer))
        .unwrap();
    w.insert(1, 5, 0, Summary::default(), &mut b"frame".as_slice())
        .unwrap();
    let (archive, snap) = w.finish().unwrap();
    assert!(snap.has_commit_metadata());
    assert!(snap.commit_metadata_len().unwrap() > 49_856);
    assert!(snap.commit_metadata_digest().is_some());

    let mut reader = Reader::open(SliceReader::new(&archive)).unwrap();
    let (verified, chain) = reader
        .verify_commit_and_chain(&hybrid_verifier, true)
        .unwrap();
    assert_eq!(chain.len(), 1);
    assert_eq!(verified.timestamp_unix_ms(), Some(1_735_300_000_123));
    assert_eq!(verified.author(), Some("Lilith River <lilith@imazen.io>"));
    assert_eq!(
        verified.message(),
        Some("Initial calibrated dataset import")
    );
    assert_eq!(verified.attribute("offset"), Some(&Value::Integer(-7)));
    assert_eq!(verified.attribute("snr_db"), Some(&Value::Float(48.25)));
    assert_eq!(verified.signatures().len(), 2);
    assert_eq!(verified.signatures()[0].scheme(), "ed25519");
    assert_eq!(verified.signatures()[1].scheme(), "slh-dsa-sha2-256f");
    assert_eq!(verified.signatures()[1].signature().len(), 49_856);

    // Hybrid PQ-strip downgrade check: archive signed ONLY with ed25519 is rejected by hybrid_verifier!
    let mut ed_only_w = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap()
        .with_commit_signer(Arc::clone(&ed_signer))
        .unwrap();
    ed_only_w
        .insert(1, 5, 0, Summary::default(), &mut b"frame".as_slice())
        .unwrap();
    let (ed_only_archive, _) = ed_only_w.finish().unwrap();
    let mut ed_r = Reader::open(SliceReader::new(&ed_only_archive)).unwrap();
    let err = ed_r.verify_commit_signatures(&hybrid_verifier).unwrap_err();
    assert_eq!(err.error().kind(), io::ErrorKind::PermissionDenied);

    // Mixed XXH3-128 gen 1 -> signed BLAKE3-256 gen 2:
    // verify_commit_and_chain(require_cryptographic_chain = true) MUST fail closed!
    let mut w_weak = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    w_weak
        .insert(1, 3, 0, Summary::default(), &mut b"old".as_slice())
        .unwrap();
    let (mut mixed_chain, s_weak) = w_weak.finish().unwrap();
    let start = mixed_chain.len() as u64;
    let mut w_strong = Writer::append(&mut mixed_chain, &s_weak, start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap()
        .with_commit_signer(Arc::clone(&ed_signer))
        .unwrap()
        .with_commit_signer(Arc::clone(&pq_signer))
        .unwrap();
    w_strong
        .insert(2, 3, 0, Summary::default(), &mut b"new".as_slice())
        .unwrap();
    w_strong.finish().unwrap();
    let mut r_mixed = Reader::open(SliceReader::new(&mixed_chain)).unwrap();
    assert!(
        r_mixed
            .verify_commit_and_chain(&hybrid_verifier, false)
            .is_ok()
    );
    let err = r_mixed
        .verify_commit_and_chain(&hybrid_verifier, true)
        .unwrap_err();
    assert_eq!(err.error().kind(), io::ErrorKind::PermissionDenied);

    // Tampering a single byte inside the commit_meta blob fails BOTH commit_metadata() AND verify_generation_chain()!
    let mut tampered_cm = archive.clone();
    let cm_byte = archive.len() - snap.footer_len() as usize - 10;
    tampered_cm[cm_byte] ^= 1;
    let mut bad_r = Reader::open(SliceReader::new(&tampered_cm)).unwrap();
    assert!(bad_r.commit_metadata().is_err());
    assert!(bad_r.verify_generation_chain().is_err());
    assert!(bad_r.verify_commit_signatures(&hybrid_verifier).is_err());

    // Wrong verifier rejects valid signatures.
    let wrong_verifier = MockVerifier {
        signers: vec![],
        required_schemes: vec![],
    };
    assert!(reader.verify_commit_signatures(&wrong_verifier).is_err());

    // Torn append after a signed commit recovers cleanly AND signatures still verify!
    let mut torn = archive.clone();
    torn.extend_from_slice(&[0xFF; 512]);
    let mut rec = Reader::recover(SliceReader::new(&torn), 4096).unwrap();
    assert_eq!(
        rec.verify_commit_signatures(&hybrid_verifier).unwrap(),
        verified
    );

    // upgrade_container retains unsigned commit metadata and drops stale signatures.
    let (upgraded, _) = upgrade_container(&mut reader, Vec::new()).unwrap();
    let mut up_r = Reader::open(SliceReader::new(&upgraded)).unwrap();
    let up_meta = up_r.commit_metadata().unwrap().unwrap();
    assert_eq!(up_meta.author(), verified.author());
    assert_eq!(up_meta.message(), verified.message());
    assert_eq!(up_meta.timestamp_unix_ms(), verified.timestamp_unix_ms());
    assert!(up_meta.signatures().is_empty());
    assert!(up_r.verify_commit_signatures(&hybrid_verifier).is_err());
}

// ---------------------------------------------------------------------------
// 5. Algorithm inheritance on append, non-downgrading compact, >64 segments
// ---------------------------------------------------------------------------

#[test]
fn append_inherits_algorithm_compact_keeps_newest_and_open_options_handles_70_generations() {
    // Gen 1: BLAKE3-256
    let mut w1 = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    w1.insert(1, 3, 0, Summary::default(), &mut b"one".as_slice())
        .unwrap();
    let (mut archive, s1) = w1.finish().unwrap();

    // Gen 2: Writer::append WITHOUT with_hash_algorithm MUST inherit BLAKE3-256 (not XXH3-128)!
    let start = archive.len() as u64;
    let mut w2 = Writer::append(&mut archive, &s1, start).unwrap();
    assert_eq!(w2.hash_algorithm(), HashAlgorithm::Blake3_256);
    w2.insert(2, 3, 0, Summary::default(), &mut b"two".as_slice())
        .unwrap();
    let (_, s2) = w2.finish().unwrap();
    assert_eq!(s2.algorithm(), HashAlgorithm::Blake3_256);

    // Mixed archive (gen 1 XXH3-128 -> gen 2 BLAKE3-256): compact() MUST preserve BLAKE3-256!
    let mut wm1 = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    wm1.insert(1, 4, 0, Summary::default(), &mut b"same".as_slice())
        .unwrap();
    let (mut mixed, sm1) = wm1.finish().unwrap();
    let start = mixed.len() as u64;
    let mut wm2 = Writer::append(&mut mixed, &sm1, start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    // Re-insert byte-identical payload under BLAKE3-256 to also test diff_generations cross-algo raw_changed!
    wm2.insert(1, 4, 0, Summary::default(), &mut b"same".as_slice())
        .unwrap();
    wm2.insert(2, 3, 0, Summary::default(), &mut b"two".as_slice())
        .unwrap();
    wm2.finish().unwrap();
    let mut rm = Reader::open(SliceReader::new(&mixed)).unwrap();
    let diff = rm.diff_generations(1, 2).unwrap();
    match &diff[0] {
        KeyChange::Modified { facets, .. } => {
            // Same length, different archive algorithm -> raw_changed MUST be None (not false positive true)!
            assert_eq!(facets.raw_changed, None);
            assert!(!facets.is_recompression_only());
        }
        other => panic!("expected Modified for key 1, got {other:?}"),
    }
    let (_, comp_snap) = compact(&mut rm, Vec::new()).unwrap();
    assert_eq!(comp_snap.algorithm(), HashAlgorithm::Blake3_256);

    // 70-generation archive (> default max_segments = 64):
    // OpenOptions with raised Limits reaches gen 1 by generation AND by commit digest,
    // and diff_generations(69, 70) works without hitting the default 64-segment wall!
    let mut w = Writer::new(Vec::new());
    w.insert(
        0,
        4,
        0,
        Summary::default(),
        &mut 0u32.to_le_bytes().as_slice(),
    )
    .unwrap();
    let (mut deep, mut snap) = w.finish().unwrap();
    let gen1_digest = snap.footer_digest();
    for g in 1..69u32 {
        let start = deep.len() as u64;
        let mut wa = Writer::append(&mut deep, &snap, start).unwrap();
        wa.insert(
            u64::from(g),
            4,
            0,
            Summary::default(),
            &mut g.to_le_bytes().as_slice(),
        )
        .unwrap();
        snap = wa.finish().unwrap().1;
    }
    // Gen 70 modifies key 68 (present in gen 69).
    let start = deep.len() as u64;
    let mut wa = Writer::append(&mut deep, &snap, start).unwrap();
    wa.insert(
        68,
        4,
        0,
        Summary::default(),
        &mut 999u32.to_le_bytes().as_slice(),
    )
    .unwrap();
    snap = wa.finish().unwrap().1;
    // Gen 71 inserts brand-new key 70 (requires walking back to gen 1 to confirm absence).
    let start = deep.len() as u64;
    let mut wa = Writer::append(&mut deep, &snap, start).unwrap();
    wa.insert(
        70,
        4,
        0,
        Summary::default(),
        &mut 70u32.to_le_bytes().as_slice(),
    )
    .unwrap();
    wa.finish().unwrap();

    let mut big_limits = Limits::default();
    big_limits.max_segments = 128;
    let mut r_commit = OpenOptions::new()
        .limits(big_limits)
        .at_commit(gen1_digest)
        .open(SliceReader::new(&deep))
        .unwrap();
    assert_eq!(r_commit.snapshot().generation(), 1);
    assert!(r_commit.get(0).unwrap().is_some());
    assert!(r_commit.get(1).unwrap().is_none());

    // Even with DEFAULT limits (max_segments = 64), diff_generations(69, 70)
    // walks only 71 -> 70 -> 69 and finds key 68 in gen 69 without touching gens 1..68!
    let mut r_default = Reader::open(SliceReader::new(&deep)).unwrap();
    let mod_diff = r_default.diff_generations(69, 70).unwrap();
    assert_eq!(mod_diff.len(), 1);
    assert_eq!(mod_diff[0].key(), 68);
    assert!(matches!(mod_diff[0], KeyChange::Modified { .. }));

    // Proving brand-new key 70 didn't exist in gens 1..=70 still honors max_segments = 64...
    assert!(r_default.diff_generations(70, 71).is_err());
    // ...and succeeds cleanly with explicit raised limits via OpenOptions.
    let mut r_big = OpenOptions::new()
        .limits(big_limits)
        .open(SliceReader::new(&deep))
        .unwrap();
    let add_diff = r_big.diff_generations(70, 71).unwrap();
    assert_eq!(add_diff.len(), 1);
    assert_eq!(add_diff[0].key(), 70);
    assert!(matches!(add_diff[0], KeyChange::Added { .. }));
}

// ---------------------------------------------------------------------------
// 6. Four-Facet Leaf Indexing + Zero-Decode O(delta) Generation Diffing
// ---------------------------------------------------------------------------

struct NoBlobReadSource<'a> {
    bytes: &'a [u8],
    forbidden_blob_ranges: Vec<Range<u64>>,
}

impl ReadAt for NoBlobReadSource<'_> {
    fn len(&mut self) -> Result<u64, imij::Error> {
        Ok(self.bytes.len() as u64)
    }
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), imij::Error> {
        let end = offset + out.len() as u64;
        for forb in &self.forbidden_blob_ranges {
            // Note: opening tail buffer may overlap the last few bytes only if archive < 64 KiB;
            // we assert zero overlap by checking reads AFTER open (using a separate flag/ranges).
            if offset < forb.end && end > forb.start {
                panic!(
                    "diff_generations must never read blob bytes: read {offset}..{end} hit blob {forb:?}"
                );
            }
        }
        SliceReader::new(self.bytes).read_exact_at(offset, out)
    }
}

fn encode_test_imij(pixels: &[u8], info: &ImageInfo, meta: &Metadata, effort: f32) -> Vec<u8> {
    let cfg = ImiEncoderConfig::lossless().with_effort(effort);
    let raw = cfg
        .encode_samples(imij::ImageRef::new(pixels, info.row_bytes(), info), meta)
        .unwrap();
    add_pixel_checksum_with(raw, HashAlgorithm::Blake3_256).unwrap()
}

fn indexed_image_meta(bytes: &[u8]) -> BlobMetadata {
    let digs = image_digests(
        bytes,
        HashAlgorithm::Blake3_256,
        &ImageLimits::DEFAULT,
        None,
    )
    .unwrap();
    BlobMetadata::default()
        .with_dimensions(8, 8)
        .unwrap()
        .with_image_digests(&digs)
        .unwrap()
}

#[test]
fn four_facet_leaf_indexing_and_zero_decode_diff_generations() {
    let info_srgb = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
    let mut info_p3 = info_srgb.clone();
    info_p3.set_cicp(Cicp {
        color_primaries: 12,
        ..Cicp::SRGB
    });

    let mut pixels_a = vec![0u8; 8 * 8 * 3];
    for (i, b) in pixels_a.iter_mut().enumerate() {
        *b = (i.wrapping_mul(37) ^ (i >> 2)) as u8;
    }
    let mut pixels_b = pixels_a.clone();
    pixels_b[10] ^= 0x55;

    let mut meta_v1 = Metadata::default();
    meta_v1.set_exif(Some(b"Exif\0\0v1-camera".to_vec()));
    let mut meta_v2 = Metadata::default();
    meta_v2.set_exif(Some(b"Exif\0\0v2-edited-copyright".to_vec()));

    // Scientific calibration metadata on key 4 -> change interpretation without changing pixels!
    let mut meta_sci1 = Metadata::default();
    meta_sci1.push_chunk(Chunk {
        tag: *b"cALB",
        data: b"slope=1.0".to_vec(),
    });
    let mut meta_sci2 = Metadata::default();
    meta_sci2.push_chunk(Chunk {
        tag: *b"cALB",
        data: b"slope=2.5".to_vec(),
    });

    let img_base_fast = encode_test_imij(&pixels_a, &info_srgb, &meta_v1, 1.0);
    let img_base_recomp = encode_test_imij(&pixels_a, &info_srgb, &meta_v1, 10.0);
    // Ensure recompression actually produced different raw bytes (if identical on tiny 8x8, compress metadata via mCMP).
    let (img_k2_v1, img_recomp) = if img_base_recomp != img_base_fast {
        (img_base_fast.clone(), img_base_recomp)
    } else {
        let mut with_big_exif = Metadata::default();
        with_big_exif.set_exif(Some(vec![b'E'; 256]));
        let a = encode_test_imij(&pixels_a, &info_srgb, &with_big_exif, 1.0);
        let b = imij::compress_metadata(&a, 16).unwrap();
        assert_ne!(a, b);
        (a, b)
    };
    let img_meta_v2 = encode_test_imij(&pixels_a, &info_srgb, &meta_v2, 1.0);
    let img_sci_v1 = encode_test_imij(&pixels_a, &info_srgb, &meta_sci1, 1.0);
    let img_sci_v2 = encode_test_imij(&pixels_a, &info_p3, &meta_sci2, 1.0);
    let img_pixels_v2 = encode_test_imij(&pixels_b, &info_srgb, &meta_v1, 1.0);

    // Gen 1: keys 1..=6 plus a 100 KiB padding blob at key 0 so gen 1 blobs sit OUTSIDE
    // the 64 KiB opening tail buffer (letting us enforce zero blob reads!).
    let mut w1 = Writer::new(Vec::new())
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap();
    let pad = vec![0x5Au8; 100 * 1024];
    w1.insert(
        0,
        pad.len() as u64,
        0,
        Summary::default(),
        &mut pad.as_slice(),
    )
    .unwrap();
    w1.insert_blob(1, &indexed_image_meta(&img_base_fast), &img_base_fast)
        .unwrap();
    w1.insert_blob(2, &indexed_image_meta(&img_k2_v1), &img_k2_v1)
        .unwrap();
    w1.insert_blob(3, &indexed_image_meta(&img_base_fast), &img_base_fast)
        .unwrap();
    w1.insert_blob(4, &indexed_image_meta(&img_sci_v1), &img_sci_v1)
        .unwrap();
    w1.insert_blob(5, &indexed_image_meta(&img_base_fast), &img_base_fast)
        .unwrap();
    w1.insert_blob(6, &indexed_image_meta(&img_base_fast), &img_base_fast)
        .unwrap();
    let (mut archive, s1) = w1.finish().unwrap();

    // Gen 2:
    // - key 1 untouched
    // - key 2 recompressed only (raw changed, samples/interp/meta unchanged)
    // - key 3 metadata edited only (samples/interp unchanged, meta changed)
    // - key 4 interpretation edited only (samples unchanged, interp changed)
    // - key 5 pixel edited (samples changed)
    // - key 6 tombstoned (Deleted)
    // - key 7 added (Added)
    // - key 8 added transiently (will be deleted in gen 3)
    let start = archive.len() as u64;
    let mut w2 = Writer::append(&mut archive, &s1, start)
        .unwrap()
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap();
    w2.insert_blob(2, &indexed_image_meta(&img_recomp), &img_recomp)
        .unwrap();
    w2.insert_blob(3, &indexed_image_meta(&img_meta_v2), &img_meta_v2)
        .unwrap();
    w2.insert_blob(4, &indexed_image_meta(&img_sci_v2), &img_sci_v2)
        .unwrap();
    w2.insert_blob(5, &indexed_image_meta(&img_pixels_v2), &img_pixels_v2)
        .unwrap();
    w2.delete(6).unwrap();
    w2.insert_blob(7, &indexed_image_meta(&img_base_fast), &img_base_fast)
        .unwrap();
    w2.insert_blob(8, &indexed_image_meta(&img_base_fast), &img_base_fast)
        .unwrap();
    // Large padding blob at key 9 so gen 2 blobs also sit well outside the tail if needed.
    let (_, s2) = w2.finish().unwrap();

    // Gen 3: delete transient key 8 + 100 KiB blob at key 999 so gen 1..2 blobs are strictly outside tail!
    let start = archive.len() as u64;
    let mut w3 = Writer::append(&mut archive, &s2, start)
        .unwrap()
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap();
    w3.delete(8).unwrap();
    w3.insert(
        999,
        pad.len() as u64,
        0,
        Summary::default(),
        &mut pad.as_slice(),
    )
    .unwrap();
    w3.finish().unwrap();

    // Collect every blob byte range in gen 1 and gen 2 using a normal reader first.
    let mut inspector = Reader::open(SliceReader::new(&archive)).unwrap();
    let mut forbidden = Vec::new();
    for g in [1u64, 2u64] {
        let mut rg = OpenOptions::new()
            .at_generation(g)
            .open(SliceReader::new(&archive))
            .unwrap();
        let mut l = rg.listing().unwrap();
        while let Some(e) = l.next(&mut rg).unwrap() {
            if !e.is_empty() && e.offset() + e.len() <= s2.end() {
                forbidden.push(e.offset()..e.offset() + e.len());
            }
        }
    }
    // Sanity check Entry::image_digests() and IndexedImageDigests::content_digest() work cleanly!
    let e1_digs = inspector
        .get(1)
        .unwrap()
        .unwrap()
        .image_digests()
        .unwrap()
        .unwrap();
    assert!(e1_digs.samples().is_some());
    assert!(e1_digs.content_digest(None).unwrap().is_some());

    // Now open with NoBlobReadSource and run diff_generations(1, 2) and diff_generations(1, 3):
    // ANY read hitting a gen 1 or gen 2 blob byte PANICS!
    let source = NoBlobReadSource {
        bytes: &archive,
        forbidden_blob_ranges: forbidden,
    };
    let mut guarded = Reader::open(source).unwrap();
    let diff12 = guarded.diff_generations(1, 2).unwrap();
    assert_eq!(
        diff12.iter().map(|c| c.key()).collect::<Vec<_>>(),
        vec![2, 3, 4, 5, 6, 7, 8]
    );

    match &diff12[0] {
        KeyChange::Modified { facets, .. } => {
            assert!(facets.is_recompression_only(), "key 2: {facets:?}");
            assert!(!facets.is_metadata_only());
            assert!(!facets.is_samples_changed());
        }
        other => panic!("expected Modified for key 2, got {other:?}"),
    }
    match &diff12[1] {
        KeyChange::Modified { facets, .. } => {
            assert!(facets.is_metadata_only(), "key 3: {facets:?}");
            assert!(!facets.is_interpretation_only());
            assert!(!facets.is_samples_changed());
        }
        other => panic!("expected Modified for key 3, got {other:?}"),
    }
    match &diff12[2] {
        KeyChange::Modified { facets, .. } => {
            assert!(facets.is_interpretation_only(), "key 4: {facets:?}");
            assert!(!facets.is_samples_changed());
        }
        other => panic!("expected Modified for key 4, got {other:?}"),
    }
    match &diff12[3] {
        KeyChange::Modified { facets, .. } => {
            assert!(facets.is_samples_changed(), "key 5: {facets:?}");
        }
        other => panic!("expected Modified for key 5, got {other:?}"),
    }
    assert!(matches!(diff12[4], KeyChange::Deleted { .. }));
    // Historical `before` entry returned by diff_generations is unbound and rejected by latest reader!
    if let KeyChange::Deleted { before } = &diff12[4] {
        assert!(guarded.read_entry_bounded(before, 4096).is_err());
    }
    assert!(matches!(diff12[5], KeyChange::Added { .. }));
    assert!(matches!(diff12[6], KeyChange::Added { .. }));

    // Bounded max_changes cap fails closed when exceeded.
    assert!(
        guarded
            .diff_generations_with_stop(1, 2, 3, &how_far::Unstoppable)
            .is_err()
    );

    // In diff_generations(1, 3), transient key 8 (added in gen 2, deleted in gen 3) cancels out!
    let diff13 = guarded.diff_generations(1, 3).unwrap();
    assert_eq!(
        diff13.iter().map(|c| c.key()).collect::<Vec<_>>(),
        vec![2, 3, 4, 5, 6, 7, 999]
    );

    // Same generation diff is empty; invalid ranges fail closed.
    assert!(guarded.diff_generations(2, 2).unwrap().is_empty());
    assert!(guarded.diff_generations(0, 1).is_err());
    assert!(guarded.diff_generations(3, 2).is_err());
    assert!(guarded.diff_generations(1, 4).is_err());
}

#[test]
fn review_regressions_leaf_budget_recover_empty_attrs_and_compact_preserve() {
    // 1. BLAKE3-256 leaf budget must handle max-width varints + metadata + tombstone without
    //    exceeding MAX_PAGE (65,536 B).
    let mut w = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    let mut meta = EntryMetadata::default();
    meta.set_filename(Some("a".repeat(150)));
    let mut summary = Summary::default();
    summary.width = u32::MAX;
    summary.height = u32::MAX;
    summary.channels = 4;
    summary.sample = 1;
    summary.cicp = Some(Cicp::SRGB);
    summary.image_count = Some(u64::MAX);
    for i in 0..300u64 {
        let key = (u64::MAX - 500) + i;
        let payload = [i as u8; 4];
        w.insert_with_metadata(key, 4, 0, summary, &meta, &mut &payload[..])
            .unwrap();
    }
    w.delete(u64::MAX - 10).unwrap();
    let (archive_bytes, snap) = w.finish().unwrap();
    assert_eq!(snap.segment_entries(), 301);
    let mut r = Reader::open(SliceReader::new(&archive_bytes)).unwrap();
    assert!(r.get(u64::MAX - 500).unwrap().is_some());
    assert!(r.get(u64::MAX - 10).unwrap().is_none());

    // 2. Compacting an all-tombstoned BLAKE3-256 archive must preserve BLAKE3-256 (never
    //    silently downgrade to XXH3-128).
    let mut w2 = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    w2.insert(1, 3, 0, Summary::default(), &mut &b"abc"[..])
        .unwrap();
    let (bytes, s1) = w2.finish().unwrap();
    let mut w2 = Writer::append(bytes, &s1, s1.end()).unwrap();
    w2.delete(1).unwrap();
    let (bytes_gen2, _) = w2.finish().unwrap();
    let mut r2 = Reader::open(SliceReader::new(&bytes_gen2)).unwrap();
    let (_, compacted) = compact(&mut r2, Vec::new()).unwrap();
    assert_eq!(compacted.algorithm(), HashAlgorithm::Blake3_256);

    // 3. Reader::recover on mixed XXH3-128 -> SHA-256 without HashProvider must return
    //    Unsupported instead of silently rolling back to gen 1!
    let provider = Arc::new(TestProvider);
    let mut w3 = Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    w3.insert(1, 2, 0, Summary::default(), &mut &b"g1"[..])
        .unwrap();
    let (bytes, s1) = w3.finish().unwrap();
    let mut w3 = Writer::append(bytes, &s1, s1.end())
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Sha256)
        .unwrap()
        .with_hash_provider(provider.clone())
        .unwrap();
    w3.insert(2, 2, 0, Summary::default(), &mut &b"g2"[..])
        .unwrap();
    let (mut bytes, _) = w3.finish().unwrap();
    bytes.extend_from_slice(b"torn-tail-garbage");
    let err = OpenOptions::new()
        .recover(1024)
        .open(SliceReader::new(&bytes))
        .err()
        .unwrap();
    assert_eq!(err.error().kind(), io::ErrorKind::Unsupported);
    // With provider, recovery succeeds at generation 2!
    let r3 = OpenOptions::new()
        .recover(1024)
        .hash_provider(provider)
        .open(SliceReader::new(&bytes))
        .unwrap();
    assert_eq!(r3.snapshot().generation(), 2);

    // 4. Entry PartialEq ignores private reader ownership so historical entries from
    //    diff_generations compare equal to the entry read from that generation's reader.
    let mut r2_gen1 = OpenOptions::new()
        .at_generation(1)
        .open(SliceReader::new(&bytes_gen2))
        .unwrap();
    let e_gen1 = r2_gen1.get(1).unwrap().unwrap();
    let mut r2_latest = Reader::open(SliceReader::new(&bytes_gen2)).unwrap();
    let diff = r2_latest.diff_generations(1, 2).unwrap();
    match &diff[0] {
        KeyChange::Deleted { before } => assert_eq!(before.as_ref(), &e_gen1),
        other => panic!("expected Deleted, got {other:?}"),
    }
}
