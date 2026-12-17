use crate as imij;
use alloc::{vec, vec::Vec};
use how_far::NoPulse;
use imij::planes::Rect;
use imij::science::{
    Axes, Axis, AxisBinding, AxisKind, AxisLevel, RasterF32Reader, RasterF32Source,
};
use imij::{Error, ImiEncoderConfig, Limits, LosslessTuning, RowGroups, SampleType};

fn config() -> ImiEncoderConfig {
    ImiEncoderConfig::lossless()
        .with_effort(2.0)
        .with_threads(1)
        .with_row_groups(RowGroups::new(32, 16, 4 << 20))
}

#[test]
fn exact_float32_preserves_bits_and_explicit_validity() {
    let input = [
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::from_bits(1),
        f32::MAX,
    ];
    let mask = [true, true, false, false, true, true];
    let file = RasterF32Source::new(3, 2, &input, "K")
        .unwrap()
        .with_validity(&mask)
        .unwrap()
        .encode(&config().with_checksum(true), &NoPulse)
        .unwrap();
    let (info, native) = imij::decode(&file).unwrap();
    assert_eq!(info.sample(), SampleType::F32);
    let mut reader = RasterF32Reader::open(&file, Limits::DEFAULT, &NoPulse).unwrap();
    assert_eq!(reader.metadata().unit(), "K");
    assert_eq!(reader.metadata().max_error(), 0.0);
    let raster = reader.read_all(1, &NoPulse).unwrap();
    assert_eq!(raster.validity().collect::<Vec<_>>(), mask);
    for (i, (value, native)) in raster
        .values()
        .iter()
        .zip(native.as_chunks::<4>().0)
        .enumerate()
    {
        let expected = if mask[i] {
            input[i].to_bits()
        } else {
            0x7fc0_0000
        };
        assert_eq!(value.to_bits(), expected);
        assert_eq!(u32::from_ne_bytes(*native), expected);
    }
}

#[test]
fn calibrated_bounds_mask_and_crops_match_under_each_worker_count() {
    let (width, height) = (113, 67);
    let n = (width * height) as usize;
    let mut values = (0..n)
        .map(|i| (i as f32 - 1000.0) / 13.0)
        .collect::<Vec<_>>();
    values[0] = 0.0;
    values[1] = 0.0; // Same source bits as a valid cell.
    let mut valid = (0..n).map(|i| i % 29 != 1).collect::<Vec<_>>();
    valid[0] = true;
    let mut axes = Axes::new(vec![
        Axis::new("x", AxisKind::Space, AxisBinding::Columns),
        Axis::new("y", AxisKind::Space, AxisBinding::Rows),
    ]);
    axes.levels
        .push(AxisLevel::new(vec![2.0, -3.0], vec![100.5, 200.5]));
    let tolerance = 0.01;
    let source = RasterF32Source::new(width, height, &values, "m")
        .unwrap()
        .with_axes(&axes)
        .unwrap()
        .with_validity(&valid)
        .unwrap()
        .with_max_error(tolerance)
        .unwrap();
    let file = source.encode(&config(), &NoPulse).unwrap();
    let (info, bytes) = imij::decode(&file).unwrap();
    assert_eq!(info.sample(), SampleType::U16);
    let (_, metadata) = imij::probe(&file).unwrap();
    let records = imij::science::ScienceRecords::from_metadata(&info, &metadata).unwrap();
    let c = &records.calibration[0];
    let mut reader = RasterF32Reader::open(&file, Limits::DEFAULT, &NoPulse).unwrap();
    assert_eq!(reader.metadata().axes(), Some(&axes));
    assert_eq!(reader.metadata().unit(), "m");
    assert_eq!(reader.metadata().max_error(), tolerance);
    let full = reader.read_all(1, &NoPulse).unwrap();
    assert_eq!(full.validity().collect::<Vec<_>>(), valid);
    for (i, stored) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let code = u16::from_ne_bytes(*stored);
        assert_eq!(code != 0, valid[i]);
        if valid[i] {
            let expected = (f64::from(code) * c.slope + c.offset) as f32;
            assert_eq!(full.values()[i].to_bits(), expected.to_bits());
            assert!((f64::from(full.values()[i]) - f64::from(values[i])).abs() <= tolerance);
        }
    }

    let rect = Rect::new(11, 8, 97, 43);
    for workers in [1, 2, 4, 8] {
        let crop = reader.read(rect, workers, &NoPulse).unwrap();
        assert_eq!(crop.rect(), rect);
        assert_eq!(crop.metadata().unit(), "m");
        let map = crop.metadata().axes().unwrap();
        let origin = [f64::from(crop.rect().x()), f64::from(crop.rect().y())];
        assert_eq!(map.to_physical(0, &origin).unwrap(), [122.5, 176.5]);
        for (y, row) in crop.values().as_chunks::<97>().0.iter().enumerate() {
            let start = (8 + y) * width as usize + 11;
            for (actual, expected) in row.iter().zip(&full.values()[start..start + row.len()]) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

#[test]
fn tight_bound_can_use_exact_storage_and_wide_grid_uses_u32() {
    let input = [f32::from_bits(1), -0.0, 6000.0];
    let source = RasterF32Source::new(3, 1, &input, "m").unwrap();
    for (bound, sample) in [(1e-100, SampleType::F32), (0.01, SampleType::U32)] {
        let file = source
            .with_max_error(bound)
            .unwrap()
            .encode(&config(), &NoPulse)
            .unwrap();
        assert_eq!(imij::header(&file).unwrap().info.sample(), sample);
        let raster = RasterF32Reader::open(&file, Limits::DEFAULT, &NoPulse)
            .unwrap()
            .read_all(1, &NoPulse)
            .unwrap();
        for (&actual, &expected) in raster.values().iter().zip(&input) {
            if sample == SampleType::F32 {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
            assert!((f64::from(actual) - f64::from(expected)).abs() <= bound);
        }
    }
}

#[test]
fn rejects_malformed_declarations_and_misuse() {
    let values = [0.0, 0.1, f32::NAN, f32::INFINITY];
    assert!(RasterF32Source::new(2, 2, &values, " ").is_err());
    assert!(RasterF32Source::new(2, 3, &values, "K").is_err());
    let input = RasterF32Source::new(2, 2, &values, "K").unwrap();
    assert!(input.with_max_error(f64::INFINITY).is_err());
    assert!(input.with_validity(&[true]).is_err());
    assert!(input.encode(&config(), &NoPulse).is_err());
    let input = input
        .with_validity(&[true, true, false, false])
        .unwrap()
        .with_max_error(0.001)
        .unwrap();
    let inexact = config().with_lossless_tuning(LosslessTuning::default().with_max_error(1));
    assert!(input.encode(&inexact, &NoPulse).is_err());

    let file = input.encode(&config(), &NoPulse).unwrap();
    let (info, bytes) = imij::decode(&file).unwrap();
    let image = imij::ImageRef::packed(&bytes, &info);
    let plain = config()
        .encode_samples(image, &imij::Metadata::default())
        .unwrap();
    assert!(RasterF32Reader::open(&plain, Limits::DEFAULT, &NoPulse).is_err());
    let (_, mut metadata) = imij::probe(&file).unwrap();
    let mut chunks = metadata.chunks().to_vec();
    chunks.push(imij::Chunk {
        tag: super::super::CATG,
        data: vec![255],
    });
    let categorical = config()
        .encode_samples(image, &metadata.clone().with_chunks(chunks))
        .unwrap();
    assert!(RasterF32Reader::open(&categorical, Limits::DEFAULT, &NoPulse).is_err());
    let mut records = imij::science::ScienceRecords::from_metadata(&info, &metadata).unwrap();
    records.calibration[0].mask_plane = Some(1);
    records.write_metadata(&info, &mut metadata).unwrap();
    let contradictory = config().encode_samples(image, &metadata).unwrap();
    assert!(RasterF32Reader::open(&contradictory, Limits::DEFAULT, &NoPulse).is_err());
    let mut reader = RasterF32Reader::open(&file, Limits::DEFAULT, &NoPulse).unwrap();
    let error = reader
        .read(Rect::new(u32::MAX, 0, 2, 2), 1, &NoPulse)
        .unwrap_err();
    assert!(matches!(error.error(), Error::InvalidInput(_)));
}

#[test]
fn a_sub_ulp_wide_grid_competes_with_exact_float_storage() {
    let values: Vec<_> = (0..8192)
        .map(|i| 280.0 + ((i % 128 * 53 + i / 128 * 61) % 2048) as f32 / 512.0)
        .collect();
    let source = RasterF32Source::new(128, 64, &values, "K").unwrap();
    let exact = source.encode(&config(), &NoPulse).unwrap();
    let bound = 0.00001;
    let file = source
        .with_max_error(bound)
        .unwrap()
        .encode(&config(), &NoPulse)
        .unwrap();
    assert!(file.len() <= exact.len());
    let raster = RasterF32Reader::open(&file, Limits::DEFAULT, &NoPulse)
        .unwrap()
        .read_all(1, &NoPulse)
        .unwrap();
    assert_eq!(raster.metadata().max_error(), bound);
    assert_eq!(raster.values(), values);
}

#[test]
fn check_the_exact_error_when_the_difference_rounds_to_the_bound() {
    use super::within_bound;
    assert!(!within_bound(1.0, -f32::MIN_POSITIVE, 1.0));
    assert!(within_bound(1.0, f32::MIN_POSITIVE, 1.0));
    assert!(!within_bound(-1.0, f32::MIN_POSITIVE, 1.0));
    assert!(within_bound(-1.0, -f32::MIN_POSITIVE, 1.0));
    assert!(within_bound(-1.0, 0.0, 1.0));
}

#[test]
fn calibration_checks_actual_codes_when_a_type_endpoint_overflows() {
    let file = RasterF32Source::new(2, 1, &[0.0, 1.0], "K")
        .unwrap()
        .with_max_error(0.1)
        .unwrap()
        .encode(&config(), &NoPulse)
        .unwrap();
    let (info, data) = imij::decode(&file).unwrap();
    let (_, mut metadata) = imij::probe(&file).unwrap();
    let mut records = imij::science::ScienceRecords::from_metadata(&info, &metadata).unwrap();
    let slope = f64::from(f32::MAX) / 8.0;
    records.calibration[0].slope = slope;
    records.write_metadata(&info, &mut metadata).unwrap();
    let file = config()
        .encode_samples(imij::ImageRef::packed(&data, &info), &metadata)
        .unwrap();
    let finite = RasterF32Reader::open(&file, Limits::DEFAULT, &NoPulse)
        .unwrap()
        .read_all(1, &NoPulse)
        .unwrap();
    let offset = records.calibration[0].offset;
    for (code, actual) in data.as_chunks::<2>().0.iter().zip(finite.values()) {
        let expected = (f64::from(u16::from_ne_bytes(*code)) * slope + offset) as f32;
        assert!(expected.is_finite());
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    records.calibration[0].slope = f64::MAX;
    records.calibration[0].offset = f64::MAX;
    records.write_metadata(&info, &mut metadata).unwrap();
    let file = config()
        .encode_samples(imij::ImageRef::packed(&data, &info), &metadata)
        .unwrap();
    let mut reader = RasterF32Reader::open(&file, Limits::DEFAULT, &NoPulse).unwrap();
    let error = reader.read_all(1, &NoPulse).unwrap_err();
    assert!(matches!(error.error(), Error::Corrupt(_)));
}
