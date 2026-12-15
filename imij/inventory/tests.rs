use imij::{
    Channels, Chunk, Cicp, CustomPrimaries, Error, GainMap, GainMapChannels, GainMapColorSpace,
    GainMapComponent, GainMapMetadata, ImageInfo, ImageRef, ImiEncoderConfig, Metadata,
    ParametricCicp, SampleType,
    planes::{ReadAt, SliceReader},
    validation::{
        ValidationLimits,
        inventory::{MAX_FILE, inspect},
        validate,
    },
};
use std::{
    io::{Cursor, Write},
    process::{Command, Stdio},
};
use zencodec::inventory::{Disposition as D, MetadataKind as M, PartKind as K};

const PRIVATE: &[u8] = b"hidden-value\tSECRET\n";
fn encode(sample: SampleType, config: ImiEncoderConfig, meta: &Metadata) -> Vec<u8> {
    let mut info = ImageInfo::new(35, 19, Channels::Rgb, sample);
    if sample == SampleType::U16 {
        info.set_cicp(Cicp::BT2100_PQ);
    }
    let pixels: Vec<_> = (0..info.checked_buffer_len().unwrap())
        .map(|i| (i * 31) as u8)
        .collect();
    config
        .encode_samples(ImageRef::packed(&pixels, &info), meta)
        .unwrap()
}

fn gain(image: Vec<u8>) -> GainMap {
    let params = GainMapMetadata::new(
        GainMapChannels::Shared(
            GainMapComponent::new(
                zenpixels::SignedFraction::ZERO,
                zenpixels::SignedFraction::try_new(2, 1).unwrap(),
                zenpixels::UnsignedFraction::ONE,
                zenpixels::SignedFraction::ONE_64TH,
                zenpixels::SignedFraction::ONE_64TH,
            )
            .unwrap(),
        ),
        zenpixels::UnsignedFraction::ZERO,
        zenpixels::UnsignedFraction::try_new(2, 1).unwrap(),
        GainMapColorSpace::Base,
    )
    .unwrap();
    let alt_param = ParametricCicp::from_custom_primaries(CustomPrimaries::ACES_AP0);
    GainMap {
        params,
        alt_cicp: Some(Cicp {
            color_primaries: 2,
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        }),
        alt_parametric_cicp: Some(alt_param),
        alt_icc: Some(PRIVATE.to_vec()),
        image,
    }
}

fn cli(bytes: &[u8]) -> (bool, String) {
    let mut proc = Command::new(env!("CARGO_BIN_EXE_imi-inventory"))
        .args(["inventory", "--tsv", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    proc.stdin.take().unwrap().write_all(bytes).unwrap();
    let result = proc.wait_with_output().unwrap();
    assert!(result.stderr.is_empty());
    let tsv = String::from_utf8(result.stdout).unwrap();
    assert!(!tsv.contains("SECRET") && !tsv.contains("hidden-value"));
    assert!(tsv.lines().all(|line| line.split('\t').count() == 9));
    (result.status.success(), tsv)
}

#[test]
fn generated_stills_have_exact_coverage() {
    let cfg = ImiEncoderConfig::lossless;
    let plain = encode(SampleType::U8, cfg(), &Metadata::default());
    let gain_file = encode(
        SampleType::U8,
        cfg(),
        &Metadata::default().with_gain_map(gain(plain.clone())),
    );
    let mut meta = Metadata::default()
        .with_orientation(6)
        .with_icc(PRIVATE.to_vec())
        .with_xmp(PRIVATE.repeat(80))
        .with_exif(PRIVATE.to_vec());
    let mut fields = imij::item_metadata::ItemMetadata::default();
    fields.set_filename(Some("SECRET".into()));
    fields.write_metadata(&mut meta).unwrap();
    meta.set_content_light_level(Some([0, 0, 1, 0, 0, 0, 0, 128]));
    let hdr = encode(SampleType::U16, cfg().with_checksum(true), &meta);
    let packed = imij::compress_metadata(&hdr, 1 << 16).unwrap();
    assert!(packed.windows(4).any(|tag| tag == b"mCMP"));
    let lossy = encode(
        SampleType::U8,
        ImiEncoderConfig::lossy(80.0),
        &Metadata::default(),
    );
    for (name, bytes) in [
        ("rgb", &plain),
        ("hdr", &hdr),
        ("packed", &packed),
        ("gain", &gain_file),
        ("lossy", &lossy),
    ] {
        let inv = inspect(&mut SliceReader::new(bytes)).unwrap();
        inv.validate().unwrap();
        assert_eq!(inv.input_len(), bytes.len() as u64);
        assert_eq!(inv.unconsumed().count(), 0);
        assert!(inv.parts().iter().any(|p| p.kind() == K::CodedUnit));
        let report = validate(
            &mut SliceReader::new(bytes),
            &mut Cursor::new(Vec::new()),
            &ValidationLimits::default(),
        )
        .unwrap();
        assert_eq!(report.images, if name == "gain" { 2 } else { 1 });
        let (ok, tsv) = cli(bytes);
        assert!(ok, "{tsv}");
        assert_eq!(tsv.lines().count(), inv.parts().len() + 1);
        let export = std::env::var_os("IMI_FIXTURES");
        let path = match &export {
            Some(dir) => std::path::Path::new(dir).join(format!("{name}.imi")),
            None => std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
                .join(format!("SECRET-{}-{name}.imi", std::process::id())),
        };
        std::fs::File::create_new(&path)
            .unwrap()
            .write_all(bytes)
            .unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_imi-inventory"))
            .args(["inventory", "--tsv"])
            .arg(&path)
            .output()
            .unwrap();
        if export.is_none() {
            std::fs::remove_file(&path).unwrap();
        }
        assert!(output.status.success());
        assert_eq!(output.stdout, tsv.as_bytes());
    }
    let nested = inspect(&mut SliceReader::new(&gain_file)).unwrap();
    for kind in [M::GainMap, M::Cicp, M::Icc] {
        assert!(
            nested
                .parts()
                .iter()
                .any(|p| p.disposition() == D::Metadata(kind))
        );
    }
    let packed_inv = inspect(&mut SliceReader::new(&packed)).unwrap();
    assert!(
        packed_inv
            .parts()
            .iter()
            .any(|p| p.disposition() == D::Metadata(M::Xmp) && p.tag().to_string() == "mCMP")
    );
    let span = nested
        .parts()
        .iter()
        .find(|p| p.kind() == K::EmbeddedImage)
        .unwrap()
        .range();
    assert_eq!(&gain_file[span.start as usize..span.end as usize], plain);
    let inv = inspect(&mut SliceReader::new(&hdr)).unwrap();
    for kind in [
        M::Icc,
        M::Xmp,
        M::Exif,
        M::Supplement,
        M::HdrStatic,
        M::Orientation,
        M::Cicp,
    ] {
        assert!(
            inv.parts()
                .iter()
                .any(|p| p.disposition() == D::Metadata(kind)),
            "missing {kind:?}"
        );
    }
}

#[test]
fn unknown_chunks_and_trailers_are_visible() {
    let meta = Metadata::default().with_chunks(vec![Chunk {
        tag: *b"zzZz",
        data: PRIVATE.to_vec(),
    }]);
    let mut bytes = encode(SampleType::U8, ImiEncoderConfig::lossless(), &meta);
    let (ok, tsv) = cli(&bytes);
    assert!(ok && tsv.contains("\tunknown\t") && !tsv.contains("zzZz"));
    let n = bytes.len();
    let mut short = bytes.clone();
    short.push(0);
    assert!(!cli(&short).0);
    assert!(
        validate(
            &mut SliceReader::new(&short),
            &mut Cursor::new(Vec::new()),
            &ValidationLimits::default(),
        )
        .is_err()
    );
    bytes.extend_from_slice(&[0xff, 1, 0, 0, 7]);
    let (ok, tsv) = cli(&bytes);
    assert!(!ok && tsv.contains("\ttrailing\t"));
    let inv = inspect(&mut SliceReader::new(&bytes)).unwrap();
    assert_eq!(inv.parts().last().unwrap().range(), n as u64..n as u64 + 5);
}

#[test]
fn malformed_and_over_budget_files_fail() {
    let file = encode(
        SampleType::U8,
        ImiEncoderConfig::lossless().with_checksum(true),
        &Metadata::default(),
    );
    for prefix in [0, 8, 12, file.len() / 2, file.len() - 1] {
        let (ok, tsv) = cli(&file[..prefix]);
        assert!(!ok && tsv.contains("\tfile\t"));
    }
    struct Oversize;
    impl ReadAt for Oversize {
        fn len(&mut self) -> Result<u64, Error> {
            Ok(MAX_FILE + 1)
        }
        fn read_exact_at(&mut self, _: u64, _: &mut [u8]) -> Result<(), Error> {
            panic!("read before size check")
        }
    }
    assert!(matches!(
        inspect(&mut Oversize).unwrap_err().error(),
        Error::TooLarge
    ));
}

#[test]
fn nested_images_stop_at_the_depth_limit() {
    let mut image = encode(
        SampleType::U8,
        ImiEncoderConfig::lossless(),
        &Metadata::default(),
    );
    for _ in 0..4 {
        image = encode(
            SampleType::U8,
            ImiEncoderConfig::lossless(),
            &Metadata::default().with_gain_map(gain(image)),
        );
    }
    inspect(&mut SliceReader::new(&image)).unwrap();
    let over = encode(
        SampleType::U8,
        ImiEncoderConfig::lossless(),
        &Metadata::default().with_gain_map(gain(image)),
    );
    assert!(matches!(
        inspect(&mut SliceReader::new(&over)).unwrap_err().error(),
        Error::TooLarge
    ));
}

#[test]
fn previews_are_nested_but_sequences_are_out_of_scope() {
    let info = ImageInfo::new(8, 8, Channels::Rgb, SampleType::U8);
    let pixels = [17; 8 * 8 * 3];
    let image = ImageRef::packed(&pixels, &info);
    let previews = [ImageRef::packed(&pixels, &info)];
    let bytes = ImiEncoderConfig::lossless()
        .encode_samples_with_previews(image, &Metadata::default(), &previews)
        .unwrap();
    let map = inspect(&mut SliceReader::new(&bytes)).unwrap();
    let embedded = map
        .parts()
        .iter()
        .find(|p| p.kind() == K::EmbeddedImage)
        .unwrap();
    assert_eq!(
        map.get(embedded.parent().unwrap())
            .unwrap()
            .tag()
            .to_string(),
        "pRVW"
    );
    let span = embedded.range();
    assert_eq!(
        &bytes[span.start as usize..span.end as usize],
        imij::previews(&bytes).unwrap()[0]
    );

    let mut pages = imij::SequenceEncoder::new(
        imij::SequenceKind::Pages,
        imij::FrameConfig::new(ImiEncoderConfig::lossless()),
    );
    for _ in 0..2 {
        pages
            .push(imij::SequenceItem::new(&pixels, info.row_bytes(), &info))
            .unwrap();
    }
    let (ok, tsv) = cli(&pages.finish().unwrap());
    assert!(!ok && tsv.ends_with("\tunsupported\n"), "{tsv}");
}

#[test]
fn usage_and_read_failures_do_not_print_paths() {
    let bin = env!("CARGO_BIN_EXE_imi-inventory");
    let usage = Command::new(bin).output().unwrap();
    assert!(!usage.status.success() && usage.stdout.is_empty());
    assert!(usage.stderr.starts_with(b"usage:"));
    let read = Command::new(bin)
        .args(["inventory", "--tsv", "SECRET/missing.imi"])
        .output()
        .unwrap();
    assert!(!read.status.success() && read.stderr.is_empty());
    let tsv = String::from_utf8(read.stdout).unwrap();
    assert!(tsv.ends_with("\tread\n") && !tsv.contains("SECRET"));
}
