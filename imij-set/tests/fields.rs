use imij::planes::SliceReader;
use imij_set::{
    BlobMetadata, EntryMetadata, HashAlgorithm, Reader, Summary, Value, Writer, compact,
};

const MAP: &[u8] = &[0xa1, 0x61, b'x', 0x18, 42];

fn fixture(algo: HashAlgorithm) -> (Vec<u8>, imij_set::Snapshot) {
    let mut w = Writer::new(Vec::new()).with_hash_algorithm(algo).unwrap();
    let reference = w
        .insert_blob(1, &BlobMetadata::default(), b"original")
        .unwrap();
    let measurements = w
        .insert_blob_stream(2, 0, &BlobMetadata::default(), |out| {
            out.write_all(b"table")
        })
        .unwrap();
    let fields = BlobMetadata::default()
        .with_dimensions(640, 480)
        .unwrap()
        .with_filename("photo".into())
        .unwrap()
        .with_attribute("exposure", Value::Integer(-1))
        .unwrap()
        .with_cbor("example.v1", MAP.to_vec())
        .unwrap()
        .with_score("ssim2", -1.25, "model/v1", reference)
        .unwrap()
        .with_attachment("measurements", measurements)
        .unwrap();
    w.insert_blob(3, &fields, b"subject").unwrap();
    w.finish().unwrap()
}

fn verify(bytes: &[u8]) {
    let mut r = Reader::open(SliceReader::new(bytes)).unwrap();
    let entry = r.get(3).unwrap().unwrap();
    let fields = entry.fields();
    assert_eq!(fields.filename(), Some("photo"));
    assert_eq!(fields.dimensions(), Some((640, 480)));
    assert_eq!(fields.attribute("exposure"), Some(&Value::Integer(-1)));
    assert_eq!(fields.cbor("example.v1").unwrap(), Some(MAP));
    assert_eq!(fields.cbor("absent").unwrap(), None);
    let score = r.score(&entry, "ssim2").unwrap().unwrap();
    assert_eq!((score.value(), score.version()), (-1.25, "model/v1"));
    assert_eq!(score.reference().key(), 1);
    assert_eq!(
        r.read_entry_bounded(score.reference(), 8).unwrap(),
        b"original"
    );
    let attachment = r.attachment(&entry, "measurements").unwrap().unwrap();
    assert_eq!(attachment.key(), 2);
    assert!(r.read_entry_bounded(&attachment, 4).is_err());
    assert_eq!(r.read_entry_bounded(&attachment, 5).unwrap(), b"table");
    assert!(r.score(&entry, "absent").unwrap().is_none());
    assert!(r.attachment(&entry, "absent").unwrap().is_none());
}

#[test]
fn linked_fields_survive_mixed_compaction() {
    let (mut bytes, prior) = fixture(HashAlgorithm::Blake3_256);
    verify(&bytes);
    let start = bytes.len() as u64;
    let mut w = Writer::append(&mut bytes, &prior, start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    w.insert_blob(10, &BlobMetadata::default(), b"extra")
        .unwrap();
    w.finish().unwrap();
    let mut r = Reader::open(SliceReader::new(&bytes)).unwrap();
    let (flat, _) = compact(&mut r, Vec::new()).unwrap();
    verify(&flat);
}

#[test]
fn replacement_cannot_retarget_equal_length_references() {
    let (mut bytes, prior) = fixture(HashAlgorithm::DEFAULT);
    let start = bytes.len() as u64;
    let mut w = Writer::append(&mut bytes, &prior, start).unwrap();
    w.insert_blob(1, &BlobMetadata::default(), b"modified")
        .unwrap();
    w.insert_blob(2, &BlobMetadata::default(), b"other")
        .unwrap();
    w.finish().unwrap();
    let mut r = Reader::open(SliceReader::new(&bytes)).unwrap();
    let entry = r.get(3).unwrap().unwrap();
    assert!(r.attachment(&entry, "measurements").is_err());
    assert!(r.score(&entry, "ssim2").is_err());
}

#[test]
fn common_fields_keep_the_same_bytes_and_pruning() {
    let mut a = Writer::new(Vec::new());
    let mut b = Writer::new(Vec::new());
    for key in 0..600 {
        let width = if key < 512 { 32 } else { 128 };
        let fields = BlobMetadata::default()
            .with_dimensions(width, 16)
            .unwrap()
            .with_attribute("tag", Value::Text("abc".into()))
            .unwrap();
        a.insert_blob(key, &fields, b"abc").unwrap();
        let mut summary = Summary::default();
        summary.width = width;
        summary.height = 16;
        let mut attrs = EntryMetadata::default();
        attrs.insert("tag".into(), Value::Text("abc".into()));
        b.insert_with_metadata(key, 3, 0, summary, &attrs, &mut &b"abc"[..])
            .unwrap();
    }
    let (data, _) = a.finish().unwrap();
    assert_eq!(data, b.finish().unwrap().0);
    let mut r = Reader::open(SliceReader::new(&data)).unwrap();
    let mut listing = r.dimension_listing(128..=128, 16..=16).unwrap();
    assert_eq!(listing.next(&mut r).unwrap().unwrap().key(), 512);
}

#[test]
fn malformed_and_ambiguous_fields_fail() {
    let m = BlobMetadata::default;
    assert!(m().with_dimensions(1, 0).is_err());
    for name in ["width", "height", "imij.link.x", "", "a\0b"] {
        assert!(m().with_attribute(name, Value::Unsigned(1)).is_err());
    }
    assert!(m().with_attribute("x", Value::Float(f64::NAN)).is_err());
    assert!(
        m().with_attribute("x", Value::Bool(true))
            .unwrap()
            .with_attribute("x", Value::Bool(false))
            .is_err()
    );
    for invalid in [
        vec![],
        vec![0x18],
        vec![0, 0],
        vec![0x81; 100],
        vec![0; 16385],
    ] {
        assert!(m().with_cbor("x", invalid).is_err());
    }
    let mut w = Writer::new(Vec::new());
    let target = w.insert_blob(1, &m(), b"x").unwrap();
    assert!(m().with_score("x", 1.0, "", target.clone()).is_err());
    assert!(m().with_score("x", f64::INFINITY, "v", target).is_err());
    let mut attrs = EntryMetadata::default();
    attrs.insert("imij.cbor.x".into(), Value::Bytes(vec![0, 0]));
    attrs.insert("imij.reference.x".into(), Value::Bytes(vec![1]));
    attrs.insert("imij.link.x".into(), Value::Bytes(vec![0; 17]));
    w.insert_with_metadata(2, 1, 0, Summary::default(), &attrs, &mut &b"y"[..])
        .unwrap();
    let (bytes, _) = w.finish().unwrap();
    let mut r = Reader::open(SliceReader::new(&bytes)).unwrap();
    let entry = r.get(2).unwrap().unwrap();
    assert!(entry.fields().cbor("x").is_err());
    assert!(r.attachment(&entry, "x").is_err());
    assert!(r.score(&entry, "x").is_err());
}

#[test]
fn forward_attachment_requires_public_target_and_owner() {
    let mut w = Writer::new(Vec::new());
    let target = imij_set::BlobRef::for_bytes(2, w.hash_algorithm(), b"held").unwrap();
    let fields = BlobMetadata::default()
        .with_attachment("data", target)
        .unwrap();
    w.insert_blob(1, &fields, b"outer").unwrap();
    w.insert_governed_scope(2, "private", |out| out.write_all(b"held"))
        .unwrap();
    let (bytes, _) = w.finish().unwrap();
    let mut r = Reader::open(SliceReader::new(&bytes)).unwrap();
    let subject = r.get(1).unwrap().unwrap();
    let err = r.attachment(&subject, "data").unwrap_err();
    assert_eq!(err.error().kind(), std::io::ErrorKind::PermissionDenied);
    let mut w = Writer::new(Vec::new());
    w.insert_blob(1, &BlobMetadata::default(), b"other")
        .unwrap();
    w.insert_blob(2, &BlobMetadata::default(), b"held").unwrap();
    let (other, _) = w.finish().unwrap();
    let mut r = Reader::open(SliceReader::new(&other)).unwrap();
    assert!(r.attachment(&subject, "data").is_err());
}

#[test]
fn incompatible_bindings_refuse_before_compaction_output() {
    let (mut bytes, prior) = fixture(HashAlgorithm::Blake3_256);
    let start = bytes.len() as u64;
    let mut w = Writer::append(&mut bytes, &prior, start)
        .unwrap()
        .with_hash_algorithm(HashAlgorithm::Xxh3_128)
        .unwrap();
    let target = w
        .insert_blob(5, &BlobMetadata::default(), b"extra")
        .unwrap();
    w.insert_blob(
        6,
        &BlobMetadata::default()
            .with_attachment("data", target)
            .unwrap(),
        b"more",
    )
    .unwrap();
    w.finish().unwrap();
    let mut r = Reader::open(SliceReader::new(&bytes)).unwrap();
    let mut sink = Vec::new();
    assert!(compact(&mut r, &mut sink).is_err());
    assert!(sink.is_empty());
}

#[test]
fn cbor_errors_report_exact_io_kinds() {
    let err = BlobMetadata::default()
        .with_cbor("bad", vec![0x61])
        .unwrap_err();
    assert_eq!(err.error().kind(), std::io::ErrorKind::InvalidData);

    let err = BlobMetadata::default()
        .with_cbor("indef", vec![0xff])
        .unwrap_err();
    assert_eq!(err.error().kind(), std::io::ErrorKind::Unsupported);
}
