#![forbid(unsafe_code)]
use imij::planes::{SeekReader, SliceReader};
use imij_set::{HashAlgorithm, Reader, SequenceIndexRef};
use legacy_imij::{Channels, ImageInfo, ImiEncoderConfig, SampleType};
use legacy_set::{EntryMetadata, Summary, Writer};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("imij-migrate-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn migrate(&self, data: &[u8]) -> std::process::Output {
        let source = self.0.join("original");
        fs::write(&source, data).unwrap();
        Command::new(env!("CARGO_BIN_EXE_imij-migrate"))
            .arg(source)
            .arg(self.0.join("candidate"))
            .output()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn v1_footer(mut archive: Vec<u8>) -> Vec<u8> {
    let offset = archive.len() - 136;
    let footer = archive.split_off(offset);
    let mut old = b"IMIJSET\x01".to_vec();
    old.extend_from_slice(&((offset + 80) as u64).to_le_bytes());
    old.extend_from_slice(&footer[16..48]);
    old.extend_from_slice(&footer[72..96]);
    old.extend_from_slice(legacy_imij::HashAlgorithm::Xxh3_64.digest(&old).as_bytes());
    archive.extend_from_slice(&old);
    archive
}

#[test]
fn migrates_v1_with_a_v2_still_and_opaque_metadata() {
    let scratch = Scratch::new("v1");
    // Synthetic one-stripe Quick image with the V2 stripe ID, orientation 6, and XMP.
    let image = include_bytes!("fixtures/quick-v2.imi").as_slice();
    let pixels: Vec<u8> = (0..19 * 5 * 3).map(|i| (i * 51) as u8).collect();
    assert_eq!(legacy_imij::header(image).unwrap().version, 2);
    assert_eq!(legacy_imij::decode(image).unwrap().1, pixels);

    let mut writer = Writer::new(Vec::new())
        .with_hash_algorithm(legacy_imij::HashAlgorithm::Xxh3_64)
        .unwrap();
    writer
        .insert(
            5,
            image.len() as u64,
            0,
            Summary::default(),
            &mut &image[..],
        )
        .unwrap();
    let mut blob_meta = EntryMetadata::default();
    blob_meta.filename = Some("opaque.bin".into());
    blob_meta
        .attributes
        .insert("units".into(), legacy_set::Value::Text("test".into()));
    writer
        .insert_with_metadata(
            7,
            4,
            0,
            Summary::default(),
            &blob_meta,
            &mut b"data".as_slice(),
        )
        .unwrap();
    let archive = v1_footer(writer.finish().unwrap().0);
    assert!(Reader::open(SliceReader::new(&archive)).is_err());
    let result = scratch.migrate(&archive);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let output = scratch.0.join("candidate");
    let published = fs::read(&output).unwrap();
    let mut reader = Reader::open(SliceReader::new(&published)).unwrap();
    assert_eq!(reader.snapshot().format_version(), 3);
    assert_eq!(reader.snapshot().algorithm(), HashAlgorithm::Xxh3_128);
    let image = reader.get(5).unwrap().unwrap();
    let image = reader.read_entry_bounded(&image, 1 << 20).unwrap();
    assert_eq!(imij::header(&image).unwrap().version, 1);
    assert_eq!(imij::decode(&image).unwrap().1, pixels);
    let (_, actual) = imij::probe(&image).unwrap();
    assert_eq!(actual.orientation(), 6);
    assert_eq!(actual.xmp(), Some(b"fixture xmp".as_slice()));
    let opaque = reader.get(7).unwrap().unwrap();
    assert_eq!(
        opaque.metadata().to_bytes().unwrap(),
        blob_meta.to_bytes().unwrap()
    );
    assert_eq!(reader.read_entry_bounded(&opaque, 4).unwrap(), b"data");
    assert!(!scratch.migrate(&archive).status.success());
    assert_eq!(fs::read(output).unwrap(), published);
}

#[test]
fn migrates_le_xxh3_128_sequence_with_forward_sidecar_key() {
    use legacy_imij::{
        FrameConfig, FrameDecoder, ImageReference, SequenceEncoder, SequenceItem, SequenceKind,
    };

    let scratch = Scratch::new("sequence");
    let layout = ImageInfo::new(64, 64, Channels::Gray, SampleType::U8)
        .with_significant_bits(&[7])
        .unwrap();
    let mut rng = 16_207u32;
    let base: Vec<_> = (0..64 * 64)
        .map(|_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 25) as u8
        })
        .collect();
    let mut changed = base.clone();
    changed[357] ^= 1;
    let mut enc = SequenceEncoder::new(
        SequenceKind::Pages,
        FrameConfig::new(ImiEncoderConfig::lossless()),
    );
    enc.push(SequenceItem::new(&base, 64, &layout)).unwrap();
    enc.push(
        SequenceItem::new(&changed, 64, &layout).with_reference(ImageReference {
            index: 0,
            pixels: &base,
            stride: 64,
        }),
    )
    .unwrap();
    let image = enc.finish_legacy().unwrap();
    assert_eq!(legacy_imij::header(&image).unwrap().version, 3);
    assert_eq!(
        FrameDecoder::new(&image)
            .unwrap()
            .frame_seek_info(1)
            .unwrap()
            .reference_index,
        Some(0)
    );
    let limits = legacy_imij::Limits::default();
    let mut metadata = EntryMetadata::default();
    Writer::new(std::io::sink())
        .insert_sequence_index(20, &image, &limits)
        .unwrap()
        .write_metadata(&mut metadata)
        .unwrap();
    let mut writer = Writer::new(Vec::new());
    writer
        .insert_with_metadata(
            9,
            image.len() as u64,
            0,
            Summary::default(),
            &metadata,
            &mut image.as_slice(),
        )
        .unwrap();
    writer.insert_sequence_index(20, &image, &limits).unwrap();
    let archive = writer.finish().unwrap().0;
    assert!(Reader::open(SliceReader::new(&archive)).is_err());
    let result = scratch.migrate(&archive);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut reader = Reader::open(SeekReader::new(
        fs::File::open(scratch.0.join("candidate")).unwrap(),
    ))
    .unwrap();
    let entry = reader.get(9).unwrap().unwrap();
    let binding = SequenceIndexRef::from_metadata(entry.metadata())
        .unwrap()
        .unwrap();
    assert_eq!(binding.key(), 20);
    assert_eq!(binding.checksum().algorithm(), HashAlgorithm::Xxh3_128);
    assert_eq!(binding.open(&mut reader, &entry).unwrap().image_count(), 2);
    let (info, actual) = reader
        .decode_indexed_item_verified(&entry, 1, 3, 1 << 20, &imij::Limits::default(), 1)
        .unwrap();
    assert_eq!(info.significant_bits(), [7, 0, 0, 0]);
    assert_eq!(actual, changed);
}

#[test]
fn integrity_failure_does_not_publish_output() {
    let scratch = Scratch::new("integrity");
    let mut writer = Writer::new(Vec::new());
    writer
        .insert(1, 4, 0, Summary::default(), &mut b"data".as_slice())
        .unwrap();
    let mut archive = writer.finish().unwrap().0;
    assert_eq!(&archive[..4], b"data");
    archive[0] ^= 1;
    let result = scratch.migrate(&archive);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("checksum"));
    assert!(!scratch.0.join("candidate").exists());
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
}
