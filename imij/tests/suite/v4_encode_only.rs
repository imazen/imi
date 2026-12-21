//! The writer/upgrade surface is independent of optional decode sample kernels.
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

#[test]
fn standalone_v4_rejects_structural_chunks_in_metadata() {
    let info = ImageInfo::new(16, 16, Channels::Rgb, SampleType::U8);
    let pixels = vec![53; info.checked_buffer_len().unwrap()];
    let image = ImageRef::packed(&pixels, &info);
    for tag in [*b"uIDX", *b"sDEF"] {
        let meta = {
            let mut _m = Metadata::default();
            _m.set_chunks(vec![imij::Chunk { tag, data: vec![] }]);
            _m
        };
        for checksum in [false, true] {
            for config in [
                ImiEncoderConfig::lossless(),
                ImiEncoderConfig::lossless(),
                ImiEncoderConfig::lossy(80.0),
            ] {
                let result = config.with_checksum(checksum).encode_samples(image, &meta);
                assert!(
                    matches!(
                        result.as_ref().map_err(|err| err.error()),
                        Err(imij::Error::InvalidInput(_))
                    ),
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
        for config in [ImiEncoderConfig::lossless(), ImiEncoderConfig::lossless()] {
            let image = ImageRef::packed(&pixels, &info);
            let output = config.encode_samples(image, &Metadata::default()).unwrap();
            assert_eq!(imij::header(&output).unwrap().version, 4);
            assert_eq!(imij::header(&output).unwrap().info, info);
            if cfg!(feature = "extended")
                || matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::F16)
            {
                let (decoded_info, decoded_px) = imij::decode(&output).unwrap();
                assert_eq!(decoded_info, info);
                assert_eq!(decoded_px, pixels);
            } else {
                assert!(
                    matches!(
                        imij::decode(&output).map_err(|err| err.decompose().0),
                        Err(imij::Error::Unsupported(_))
                    ),
                    "baseline build must refuse decoding extended sample {sample:?}"
                );
            }
        }
    }
}
