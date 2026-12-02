//! The writer/upgrade surface is independent of optional decode sample kernels.
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

#[test]
fn standalone_v4_rejects_structural_chunks_in_metadata() {
    let info = ImageInfo::new(16, 16, Channels::Rgb, SampleType::U8);
    let pixels = vec![53; info.checked_buffer_len().unwrap()];
    let image = ImageRef::packed(&pixels, &info);
    for tag in [*b"uIDX", *b"sDEF"] {
        let meta = Metadata {
            chunks: vec![imij::Chunk { tag, data: vec![] }],
            ..Metadata::default()
        };
        for checksum in [false, true] {
            for config in [
                ImiEncoderConfig::lossless(),
                ImiEncoderConfig::quick(),
                ImiEncoderConfig::lossy(80.0),
            ] {
                let result = config.with_checksum(checksum).encode_samples(image, &meta);
                assert!(
                    matches!(result, Err(imij::Error::InvalidInput(_))),
                    "{tag:?}: {result:?}"
                );
            }
        }
    }
}
#[test]
fn all_native_numeric_types_encode_and_migrate_without_extended_decoder() {
    for sample in [
        SampleType::U8,
        SampleType::U16,
        SampleType::U32,
        SampleType::U64,
        SampleType::I8,
        SampleType::I16,
        SampleType::I32,
        SampleType::I64,
        SampleType::F16,
        SampleType::F32,
        SampleType::F64,
    ] {
        let info = ImageInfo::new(17, 19, Channels::Rgba, sample);
        let pixels: Vec<u8> = (0..info.checked_buffer_len().unwrap())
            .map(|i| (i * 73 + i / 7 * 41) as u8)
            .collect();
        for config in [ImiEncoderConfig::lossless(), ImiEncoderConfig::quick()] {
            let image = ImageRef::packed(&pixels, &info);
            let output = config.encode_samples(image, &Metadata::default()).unwrap();
            assert_eq!(imij::header(&output).unwrap().version, 4);
            assert_eq!(imij::header(&output).unwrap().info, info);
            #[cfg(feature = "v3")]
            {
                let legacy = config
                    .encode_legacy_samples(image, &Metadata::default())
                    .unwrap();
                assert_eq!(imij::header(&legacy).unwrap().version, 3);
                let migrated = imij::upgrade_image(&legacy, &Default::default()).unwrap();
                let baseline_cfg = config.clone().tune_lossless(|t| {
                    t.allow_rans_v2 = false;
                    t.allow_zstd_groups = false;
                });
                let baseline_v4 = baseline_cfg
                    .encode_samples(image, &Metadata::default())
                    .unwrap();
                assert_eq!(baseline_v4, migrated);
                assert!(output.len() <= baseline_v4.len());
            }
            assert_eq!(
                imij::upgrade_image(&output, &Default::default()).unwrap(),
                output
            );
        }
    }
}
