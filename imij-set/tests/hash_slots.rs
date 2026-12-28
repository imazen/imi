use imij::planes::SliceReader;
use imij::v4::CheckDescriptor;
use imij::{Digest, Error, HashStream};
use imij_set::{HashAlgorithm, HashProvider, IndexPlacement, OpenOptions, Reader, Summary, Writer};
use std::sync::Arc;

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
    let trailer = &file[file.len() - 16..];
    assert_eq!(&trailer[..8], b"IMIJSET\x03");
    let footer_len = u32::from_le_bytes(trailer[8..12].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(trailer[12..16].try_into().unwrap());
    assert_eq!(flags, 0);
    let footer = &file[file.len() - footer_len..];
    let offset = word(footer, 16);
    let length = word(footer, 24);
    let width = algorithm.width();
    assert_eq!(footer[49], algorithm.wire());
    // Generation 1 v3 footer: 50 B header + full-width root digest + full-width footer digest + 16 B trailer.
    assert_eq!(footer_len, 50 + width + width + 16);
    let root = algorithm
        .try_digest(&file[offset..offset + length], provider)
        .unwrap();
    assert_eq!(&footer[50..50 + width], root.as_bytes());
    let mut h = imij::Hasher::try_new(algorithm, provider).unwrap();
    h.update(&footer[..50 + width]).unwrap();
    h.update(trailer).unwrap();
    let digest = h.finish().unwrap();
    assert_eq!(&footer[50 + width..50 + 2 * width], digest.as_bytes());
}

#[test]
fn short_slots_keep_zero_padding_and_require_it() {
    let algorithm = HashAlgorithm::Xxh3_128;
    let mut file = archive(algorithm, 1, None);
    check_footer(&file, algorithm, None);
    // Nonzero reserved flag bit in the v3 trailer must fail closed.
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

    let mut reader = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .open(SliceReader::new(&file))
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
        let mut rewritten = OpenOptions::new()
            .hash_provider(Arc::clone(&provider))
            .open(SliceReader::new(bytes))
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

    // Writer::append inherits previous.algorithm() by default; explicit override switches algorithm.
    let mut append = Writer::append(file.clone(), reader.snapshot(), file.len() as u64)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::DEFAULT)
        .unwrap();
    append
        .insert(COUNT, 3, 0, Summary::default(), &mut b"new".as_slice())
        .unwrap();
    let (mixed, _) = append.finish().unwrap();
    let mut mixed = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .open(SliceReader::new(&mixed))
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
    let footer_len = u32::from_le_bytes(
        corrupt[corrupt.len() - 8..corrupt.len() - 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let footer = corrupt.len() - footer_len;
    let width = algorithm.width();
    // Flip the VERY LAST byte of the full-width footer digest (byte 47 for SHA-384, byte 63 for SHA-512).
    corrupt[footer + 50 + width + width - 1] ^= 1;
    assert!(
        OpenOptions::new()
            .hash_provider(Arc::clone(&provider))
            .open(SliceReader::new(&corrupt))
            .is_err()
    );
    // Flip the VERY LAST byte of the full-width root digest and recompute footer_digest -> open must fail!
    let mut corrupt_root_tail = file.clone();
    corrupt_root_tail[footer + 50 + width - 1] ^= 1;
    let mut fh = imij::Hasher::try_new(algorithm, Some(&*provider)).unwrap();
    fh.update(&corrupt_root_tail[footer..footer + 50 + width])
        .unwrap();
    fh.update(&corrupt_root_tail[corrupt_root_tail.len() - 16..])
        .unwrap();
    let new_fh = fh.finish().unwrap();
    corrupt_root_tail[footer + 50 + width..footer + 50 + 2 * width]
        .copy_from_slice(new_fh.as_bytes());
    assert!(
        OpenOptions::new()
            .hash_provider(Arc::clone(&provider))
            .open(SliceReader::new(&corrupt_root_tail))
            .is_err(),
        "v3 root digest must check full width including bytes past 32"
    );
    let recovered = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .recover(file.len() as u64)
        .open(SliceReader::new(&file))
        .unwrap();
    assert_eq!(recovered.snapshot().algorithm(), algorithm);

    // For wide digests (>32 B), modify only the suffix of a child hash,
    // recompute the full-width root and footer digests, and show child validation
    // requires the full suffix.
    if width > 32 {
        let mut corrupt = file.clone();
        let root = word(&file[footer..], 16);
        let len = word(&file[footer..], 24);
        assert_eq!(file[root], 6); // Filename-bounded branch, 4-byte page header.
        corrupt[root + 4 + 24 + 32] ^= 1;
        let root_hash = algorithm
            .try_digest(&corrupt[root..root + len], Some(&*provider))
            .unwrap();
        corrupt[footer + 50..footer + 50 + width].copy_from_slice(root_hash.as_bytes());
        let mut fh = imij::Hasher::try_new(algorithm, Some(&*provider)).unwrap();
        fh.update(&corrupt[footer..footer + 50 + width]).unwrap();
        fh.update(&corrupt[corrupt.len() - 16..]).unwrap();
        let footer_hash = fh.finish().unwrap();
        corrupt[footer + 50 + width..footer + 50 + 2 * width]
            .copy_from_slice(footer_hash.as_bytes());
        let mut reader = OpenOptions::new()
            .hash_provider(Arc::clone(&provider))
            .open(SliceReader::new(&corrupt))
            .unwrap();
        assert!(reader.get(0).is_err());
        assert_eq!(reader.get(299).unwrap().unwrap().key(), 299);
    }

    let mut corrupt = file;
    corrupt[0] ^= 1;
    let mut reader = OpenOptions::new()
        .hash_provider(Arc::clone(&provider))
        .open(SliceReader::new(&corrupt))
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
