use imij::planar::{
    PlanarFrameDecoder, PlanarFrameEncoder, PlanarImage, decode_planar_with_limits, decode_plane,
    encode_planar,
};
use imij::{
    AlphaMode, Channels, ChromaSiting, Cicp, CustomPrimaries, FrameConfig, FrameDuration, Gamma,
    ImageInfo, ImageRef, ImiEncoderConfig, Metadata, ParametricCicp, PlanarInfo, PlanarRole,
    PlaneSlice, PlaneSpec, SampleType,
};

use crate::{FILE_CAP, control, limits, samples};

fn slices<'a>(info: &PlanarInfo, planes: &'a [Vec<u8>]) -> Vec<PlaneSlice<'a>> {
    planes
        .iter()
        .enumerate()
        .map(|(i, bytes)| PlaneSlice::packed(bytes, info.plane_row_bytes(i).unwrap()))
        .collect()
}

pub fn check(input: &[u8]) {
    let mode = control(input, 0);
    let width = 5 + 2 * u32::from(control(input, 1) % 9);
    let height = 5 + 2 * u32::from(control(input, 2) % 9);
    let (sx, sy) = [(1, 1), (2, 1), (2, 2)][usize::from(mode % 3)];
    let mut info = if mode & 4 == 0 {
        let siting = [
            ChromaSiting::Center,
            ChromaSiting::Left,
            ChromaSiting::TopLeft,
        ];
        PlanarInfo::new(
            width,
            height,
            vec![
                PlaneSpec::new(PlanarRole::Y, SampleType::U8),
                PlaneSpec::new(PlanarRole::Cb, SampleType::U8).with_subsampling(sx, sy),
                PlaneSpec::new(PlanarRole::Cr, SampleType::U8).with_subsampling(sx, sy),
                PlaneSpec::new(PlanarRole::Alpha, SampleType::U8),
            ],
        )
        .with_cicp(Cicp {
            color_primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            full_range: false,
        })
        .with_chroma_siting(siting[usize::from(control(input, 3) % 3)])
        .with_alpha_mode(AlphaMode::Straight)
    } else {
        PlanarInfo::new(
            width,
            height,
            vec![
                PlaneSpec::new(PlanarRole::Generic(0), SampleType::U8),
                PlaneSpec::new(PlanarRole::Generic(7), SampleType::U16),
                PlaneSpec::new(PlanarRole::Generic(42), SampleType::U8),
            ],
        )
    };
    let config = ImiEncoderConfig::lossless();
    let metadata = Metadata::default();
    let planes: Vec<_> = (0..info.planes().len())
        .map(|i| {
            let (_, h) = info.plane_dimensions(i).unwrap();
            samples(
                input,
                info.plane_row_bytes(i).unwrap() * h as usize,
                i as u8,
            )
        })
        .collect();
    let file = encode_planar(&info, &slices(&info, &planes), &metadata, &config).unwrap();
    assert!(file.len() <= FILE_CAP);
    let full = decode_planar_with_limits(&file, &limits()).unwrap();
    assert_eq!(full.info(), &info);
    for (i, (whole, expected)) in full.planes().iter().zip(&planes).enumerate() {
        assert_eq!(whole.data(), expected);
        let component = decode_plane(&file, i).unwrap();
        let stride = info.plane_row_bytes(i).unwrap();
        let (_, h) = info.plane_dimensions(i).unwrap();
        let x = info.planes()[i].sample().bytes();
        for y in 1..h as usize {
            let crop = y * stride + x..(y + 1) * stride;
            assert_eq!(&component.data()[crop.clone()], &whole.data()[crop]);
        }
    }

    let mut changed = planes.clone();
    changed[0][width as usize + 1] ^= control(input, 4) | 1;
    let frames = [&planes, &changed, &changed];
    let mut writer = PlanarFrameEncoder::new(
        info.clone(),
        metadata.clone(),
        FrameConfig::new(config.clone()),
    )
    .unwrap();
    for frame in frames {
        writer
            .push_frame(&slices(&info, frame), FrameDuration::from_millis(25))
            .unwrap();
    }
    let sequence = writer.finish().unwrap();
    assert!(sequence.len() <= FILE_CAP);
    let mut stream = PlanarFrameDecoder::new(&sequence).unwrap();
    let mut canvas = PlanarImage::zeroed(info.clone()).unwrap();
    for (i, frame) in frames.into_iter().enumerate() {
        let header = stream.next_frame().unwrap().unwrap();
        assert_eq!(header.index, i);
        if i == 2 {
            assert!(header.uses_previous);
        }
        stream.decode_into(&mut canvas).unwrap();
        for (actual, expected) in canvas.planes().iter().zip(frame) {
            assert_eq!(actual.data(), expected);
        }
    }
    assert!(stream.next_frame().unwrap().is_none());

    let parametric = ParametricCicp::from_custom_primaries(CustomPrimaries::ADOBE_RGB)
        .with_custom_gamma(Gamma::ADOBE_RGB);
    let mut packed = ImageInfo::new(width, height, Channels::Rgb, SampleType::U8);
    packed.set_cicp(Cicp::UNSPECIFIED);
    packed.set_parametric_cicp(Some(parametric.clone()));
    let rgb = samples(input, packed.checked_buffer_len().unwrap(), mode);
    let mut metadata = metadata;
    metadata.set_icc(Some(vec![control(input, 4); 32]));
    let encoded = config
        .encode_samples(ImageRef::packed(&rgb, &packed), &metadata)
        .unwrap();
    let (declared, decoded) = imij::decode_with_limits(&encoded, &limits()).unwrap();
    assert_eq!(decoded, rgb);
    let declared = declared.parametric_cicp().unwrap();
    assert_eq!(declared.custom_gamma(), parametric.custom_gamma());
    assert_eq!(
        declared
            .custom_primaries()
            .unwrap()
            .to_cicp_extension_bytes(),
        parametric
            .custom_primaries()
            .unwrap()
            .to_cicp_extension_bytes(),
    );

    // The same RGB-primary extension conflicts with explicitly registered RGB
    // primaries on the native planar carrier.
    info = info.with_cicp(Cicp::SRGB).with_parametric_cicp(parametric);
    assert!(encode_planar(&info, &slices(&info, &planes), &metadata, &config).is_err());
}
