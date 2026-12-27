use imij::planes::SliceReader;
use imij::v4::CheckDescriptor;
use imij::{Digest, Error, HashStream};
use imij_set::{HashAlgorithm, HashProvider, IndexPlacement, Reader, Summary, Writer};
use std::sync::Arc;

const FOOTER: usize = 136;

/// Deterministic pure safe-Rust DI test provider for SHA-256/384/512 widths
/// (32/48/64 B) so archive wide-slot, suffix, and DI-enforcement behavior is
/// exercised without external hash crate dependencies.
struct SyntheticShaProvider;

struct SyntheticStream {
    buf: Vec<u8>,
    suite_id: u64,
    width: usize,
}

impl HashStream for SyntheticStream {
    fn update(&mut self, data: &[u8]) -> Result<(), Error> {
        self.buf.extend_from_slice(data);
        Ok(())
    }

    fn finish_into(&self, out: &mut [u8]) -> Result<usize, Error> {
        if out.len() != self.width {
            return Err(Error::InvalidInput("width"));
        }
        let mut seed = Digest::blake3_256(&self.buf);
        let mut off = 0usize;
        let mut ctr = 0u8;
        while off < self.width {
            let mut inp = [0u8; 41];
            inp[..32].copy_from_slice(seed.as_bytes());
            inp[32..40].copy_from_slice(&self.suite_id.to_le_bytes());
            inp[40] = ctr;
            seed = Digest::blake3_256(&inp);
            let take = (self.width - off).min(32);
            out[off..off + take].copy_from_slice(&seed.as_bytes()[..take]);
            off += take;
            ctr = ctr.wrapping_add(1);
        }
        Ok(self.width)
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.buf.clear();
        Ok(())
    }
}

impl HashProvider for SyntheticShaProvider {
    fn start(&self, desc: CheckDescriptor<'_>) -> Result<Option<Box<dyn HashStream>>, Error> {
        match desc.suite_id {
            3..=5 => Ok(Some(Box::new(SyntheticStream {
                buf: Vec::new(),
                suite_id: desc.suite_id,
                width: desc.result_bytes,
            }))),
            _ => Ok(None),
        }
    }
}

fn word(bytes: &[u8], at: usize) -> usize {
    usize::try_from(u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())).unwrap()
}

fn archive(
    algorithm: HashAlgorithm,
    count: u64,
    provider: Option<Arc<dyn HashProvider>>,
) -> Vec<u8> {
    let mut writer = Writer::new(Vec::new())
        .with_hash_algorithm(algorithm)
        .unwrap()
        .with_index_placement(IndexPlacement::AtCommit)
        .unwrap();
    if let Some(p) = provider {
        writer = writer.with_hash_provider(p).unwrap();
    }
    for key in 0..count {
        writer
            .insert(
                key,
                8,
                0,
                Summary::default(),
                &mut key.to_le_bytes().as_slice(),
            )
            .unwrap();
    }
    let (file, snapshot) = writer.finish().unwrap();
    assert_eq!(snapshot.algorithm(), algorithm);
    file
}

fn check_footer(file: &[u8], algorithm: HashAlgorithm, provider: Option<&dyn HashProvider>) {
    let footer = &file[file.len() - FOOTER..];
    let offset = word(footer, 24);
    let length = word(footer, 32);
    let width = algorithm.width().min(32);
    let root = algorithm
        .try_digest(&file[offset..offset + length], provider)
        .unwrap();
    let digest = algorithm.try_digest(&footer[..104], provider).unwrap();
    assert_eq!(&footer[40..40 + width], &root.as_bytes()[..width]);
    assert_eq!(&footer[104..104 + width], &digest.as_bytes()[..width]);
    assert!(footer[40 + width..72].iter().all(|&n| n == 0));
    assert!(footer[104 + width..].iter().all(|&n| n == 0));
}

#[test]
fn short_slots_keep_zero_padding_and_require_it() {
    let algorithm = HashAlgorithm::Xxh3_128;
    let mut file = archive(algorithm, 1, None);
    check_footer(&file, algorithm, None);
    let last = file.len() - 1;
    file[last] = 1;
    assert!(Reader::open(SliceReader::new(&file)).is_err());
}

fn check_wide(algorithm: HashAlgorithm, provider: Arc<dyn HashProvider>) {
    const COUNT: u64 = 300; // More than one leaf.
    let file = archive(algorithm, COUNT, Some(Arc::clone(&provider)));
    check_footer(&file, algorithm, Some(&*provider));

    // Without a HashProvider, DI-only archives fail closed with Unsupported.
    if !algorithm.is_builtin() {
        let err = Reader::open(SliceReader::new(&file))
            .err()
            .expect("DI-only archive must fail without provider");
        assert_eq!(err.error().kind(), std::io::ErrorKind::Unsupported);
    }

    let mut reader =
        Reader::open_with_provider(SliceReader::new(&file), 64 * 1024, Arc::clone(&provider))
            .unwrap();
    let entries = reader.get_many(&[0, 299, 4]).unwrap();
    for (key, entry) in [0u64, 299, 4].into_iter().zip(entries) {
        let entry = entry.unwrap();
        assert_eq!(
            entry.checksum(),
            algorithm
                .try_digest(&key.to_le_bytes(), Some(&*provider))
                .unwrap()
        );
        assert_eq!(entry.checksum().as_bytes().len(), algorithm.width());
        assert_eq!(
            reader.read_entry_bounded(&entry, 8).unwrap(),
            key.to_le_bytes()
        );
    }
    let (upgraded, _) = imij_set::upgrade_container(&mut reader, Vec::new()).unwrap();
    let (compacted, _) = imij_set::compact(&mut reader, Vec::new()).unwrap();
    for bytes in [&upgraded, &compacted] {
        let mut rewritten =
            Reader::open_with_provider(SliceReader::new(bytes), 64 * 1024, Arc::clone(&provider))
                .unwrap();
        assert_eq!(rewritten.snapshot().algorithm(), algorithm);
        let entry = rewritten.get(299).unwrap().unwrap();
        assert_eq!(
            entry.checksum(),
            algorithm
                .try_digest(&299u64.to_le_bytes(), Some(&*provider))
                .unwrap()
        );
    }

    let mut append = Writer::append(file.clone(), reader.snapshot(), file.len() as u64).unwrap();
    append
        .insert(COUNT, 3, 0, Summary::default(), &mut b"new".as_slice())
        .unwrap();
    let (mixed, _) = append.finish().unwrap();
    let mut mixed =
        Reader::open_with_provider(SliceReader::new(&mixed), 64 * 1024, Arc::clone(&provider))
            .unwrap();
    let entries = mixed.get_many(&[COUNT - 1, COUNT]).unwrap();
    assert_eq!(
        entries[0].as_ref().unwrap().checksum().algorithm(),
        algorithm
    );
    assert_eq!(
        entries[1].as_ref().unwrap().checksum().algorithm(),
        HashAlgorithm::DEFAULT
    );

    let mut corrupt = file.clone();
    let footer = corrupt.len() - FOOTER;
    corrupt[footer + 104 + 31] ^= 1;
    assert!(
        Reader::open_with_provider(SliceReader::new(&corrupt), 64 * 1024, Arc::clone(&provider))
            .is_err()
    );
    let recovered = Reader::recover_with_provider(
        SliceReader::new(&file),
        file.len() as u64,
        Arc::clone(&provider),
    )
    .unwrap();
    assert_eq!(recovered.snapshot().algorithm(), algorithm);

    // For wide digests (>32 B), modify only the suffix of a child hash,
    // recompute the root prefix and footer, and show child validation requires
    // the full suffix.
    if algorithm.width() > 32 {
        let mut corrupt = file.clone();
        let root = word(&file[footer..], 24);
        let len = word(&file[footer..], 32);
        assert_eq!(file[root], 6); // Filename-bounded branch, 4-byte page header.
        corrupt[root + 4 + 24 + 32] ^= 1;
        let root_hash = algorithm
            .try_digest(&corrupt[root..root + len], Some(&*provider))
            .unwrap();
        corrupt[footer + 40..footer + 72].copy_from_slice(&root_hash.as_bytes()[..32]);
        let footer_hash = algorithm
            .try_digest(&corrupt[footer..footer + 104], Some(&*provider))
            .unwrap();
        corrupt[footer + 104..].copy_from_slice(&footer_hash.as_bytes()[..32]);
        let mut reader = Reader::open_with_provider(
            SliceReader::new(&corrupt),
            64 * 1024,
            Arc::clone(&provider),
        )
        .unwrap();
        assert!(reader.get(0).is_err());
        assert_eq!(reader.get(299).unwrap().unwrap().key(), 299);
    }

    let mut corrupt = file;
    corrupt[0] ^= 1;
    let mut reader =
        Reader::open_with_provider(SliceReader::new(&corrupt), 64 * 1024, Arc::clone(&provider))
            .unwrap();
    let entry = reader.get(0).unwrap().unwrap();
    assert!(reader.read_entry_bounded(&entry, 8).is_err());
}

#[test]
fn builtin_blake3_256_slots_preserve_complete_index_digests() {
    let provider: Arc<dyn HashProvider> = Arc::new(SyntheticShaProvider);
    check_footer(
        &archive(HashAlgorithm::Blake3_256, 1, None),
        HashAlgorithm::Blake3_256,
        None,
    );
    check_wide(HashAlgorithm::Blake3_256, provider);
}

#[test]
fn di_sha2_slots_preserve_complete_index_digests() {
    let provider: Arc<dyn HashProvider> = Arc::new(SyntheticShaProvider);
    check_footer(
        &archive(HashAlgorithm::Sha256, 1, Some(Arc::clone(&provider))),
        HashAlgorithm::Sha256,
        Some(&*provider),
    );
    check_wide(HashAlgorithm::Sha384, Arc::clone(&provider));
    check_wide(HashAlgorithm::Sha512, provider);
}
