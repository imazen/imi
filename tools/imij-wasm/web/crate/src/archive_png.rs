//! Lossless image export from native IMI samples in the archive worker.
//! Never route scoring data through the display preview or a canvas.
use imij::{AlphaMode, Channels, ImageInfo, SampleType};
use zencodec::{Cicp, Metadata, Unstoppable};
use zenpng::{Compression, DowncastFlags, EncodeConfig};

fn png_layout(info: &ImageInfo) -> Result<(), &'static str> {
    let color = info.cicp();
    if info.parametric_cicp().is_some() || color.matrix_coefficients != 0 || !color.full_range {
        return Err("PNG cannot preserve this IMI color description.");
    }
    if info.channels().has_alpha() && info.alpha_mode() != AlphaMode::Straight {
        return Err("PNG export requires straight alpha.");
    }
    let depth = (info.sample().bytes() * 8) as u8;
    if (0..info.channels().count()).any(|c| info.channel_bits(c) != Some(depth)) {
        return Err("PNG export requires full-width samples.");
    }
    if !matches!(info.sample(), SampleType::U8 | SampleType::U16)
        || !matches!(
            info.channels(),
            Channels::Gray | Channels::Rgb | Channels::Rgba
        )
    {
        return Err("PNG export supports 8/16-bit gray, RGB and RGBA samples.");
    }
    Ok(())
}

pub(super) fn encode_image(
    info: &ImageInfo,
    pixels: &[u8],
    icc: Option<Vec<u8>>,
) -> Result<(&'static str, Vec<u8>), String> {
    if png_layout(info).is_ok() {
        return encode_png(info, pixels, icc).map(|bytes| ("png", bytes));
    }
    let mut metadata = imij::Metadata::default();
    if !info.has_specified_cicp() {
        metadata.set_icc(icc);
    }
    let bytes = imij::ImiEncoderConfig::lossless()
        .with_effort(1.0)
        .with_threads(1)
        .encode_samples(
            imij::ImageRef::new(pixels, info.row_bytes(), info),
            &metadata,
        )
        .map_err(|error| error.to_string())?;
    Ok(("imi", bytes))
}

pub(super) fn encode(
    info: &ImageInfo,
    pixels: &[u8],
    icc: Option<Vec<u8>>,
) -> Result<Vec<u8>, String> {
    png_layout(info)?;
    encode_png(info, pixels, icc)
}

fn encode_png(info: &ImageInfo, pixels: &[u8], icc: Option<Vec<u8>>) -> Result<Vec<u8>, String> {
    if info.checked_buffer_len() != Some(pixels.len()) || pixels.is_empty() {
        return Err("Invalid IMI sample buffer.".into());
    }
    let color = info.cicp();
    let mut config = EncodeConfig::default()
        .with_compression(Compression::Fast)
        .with_parallel(false)
        .with_preserve_transparent_rgb(true)
        .with_downcast(DowncastFlags::none());
    let mut metadata = Metadata::none();
    if info.has_specified_cicp() {
        config = config.with_cicp(Some(Cicp::new(
            color.color_primaries,
            color.transfer_characteristics,
            0,
            color.full_range,
        )));
    } else if let Some(profile) = icc {
        metadata = metadata.with_icc(profile);
    }

    // The decoder produces tightly packed little-endian samples on Wasm.
    macro_rules! pack {
        ($encoder:ident) => {{
            let samples =
                bytemuck::try_cast_slice(pixels).map_err(|_| "Invalid PNG sample layout.")?;
            let image = imgref::ImgRef::new(samples, info.width() as usize, info.height() as usize);
            zenpng::$encoder(image, Some(&metadata), &config, &Unstoppable, &Unstoppable)
        }};
    }
    match (info.channels(), info.sample()) {
        (Channels::Gray, SampleType::U8) => pack!(encode_gray8),
        (Channels::Rgb, SampleType::U8) => pack!(encode_rgb8),
        (Channels::Rgba, SampleType::U8) => pack!(encode_rgba8),
        (Channels::Gray, SampleType::U16) => pack!(encode_gray16),
        (Channels::Rgb, SampleType::U16) => pack!(encode_rgb16),
        (Channels::Rgba, SampleType::U16) => pack!(encode_rgba16),
        _ => return Err("PNG export supports 8/16-bit gray, RGB and RGBA samples.".into()),
    }
    .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_samples_and_authoritative_cicp() {
        for (channels, color_type) in [(Channels::Gray, 0), (Channels::Rgb, 2), (Channels::Rgba, 6)]
        {
            for sample in [SampleType::U8, SampleType::U16] {
                let info = ImageInfo::new(3, 2, channels, sample).with_cicp(imij::Cicp::BT2100_PQ);
                let mut data: Vec<u8> = (0..info.checked_buffer_len().unwrap())
                    .map(|i| (i * 37 + 13) as u8)
                    .collect();
                if channels.has_alpha() {
                    // Invisible RGB is still part of the scoring input.
                    data[3 * sample.bytes()..4 * sample.bytes()].fill(0);
                }
                let bytes = encode(&info, &data, Some(vec![42; 128])).unwrap();
                let png = zenpng::decode(&bytes, &zenpng::PngDecodeConfig::strict(), &Unstoppable)
                    .unwrap();
                assert_eq!(png.info.cicp, Some(Cicp::BT2100_PQ_RGB));
                assert!(png.info.icc_profile.is_none());
                assert_eq!(png.info.color_type, color_type);
                assert_eq!(png.info.bit_depth as usize, sample.bytes() * 8);
                for y in 0..info.height() {
                    let start = y as usize * info.row_bytes();
                    assert_eq!(png.pixels.row(y), &data[start..start + info.row_bytes()]);
                }
            }
        }
    }

    #[test]
    fn unspecified_color_keeps_icc_without_srgb_fallback() {
        let info =
            ImageInfo::new(2, 1, Channels::Rgb, SampleType::U8).with_cicp(imij::Cicp::UNSPECIFIED);
        let icc = crate::encode_img::display_p3_icc_v4();
        for profile in [Some(icc), None] {
            let bytes = encode(&info, &[1, 2, 3, 4, 5, 6], profile.clone()).unwrap();
            let png =
                zenpng::decode(&bytes, &zenpng::PngDecodeConfig::strict(), &Unstoppable).unwrap();
            assert_eq!(png.info.icc_profile, profile);
            assert_eq!(png.info.cicp, None);
            assert_eq!(png.info.srgb_intent, None);
        }
    }

    #[test]
    fn image_export_uses_native_imi_for_exact_layouts_outside_png() {
        let profile = crate::encode_img::display_p3_icc_v4();
        let narrow = ImageInfo::new(2, 1, Channels::Rgb, SampleType::U16)
            .with_cicp(imij::Cicp::UNSPECIFIED)
            .with_significant_bits(&[10, 10, 10])
            .unwrap();
        let parametric = ImageInfo::new(2, 1, Channels::Rgb, SampleType::U8)
            .with_cicp(imij::Cicp::UNSPECIFIED)
            .with_parametric_cicp(imij::ParametricCicp::from_gamma(imij::Gamma::ADOBE_RGB));
        let signed = ImageInfo::new(2, 1, Channels::Gray, SampleType::I16);
        let float = ImageInfo::new(2, 1, Channels::Gray, SampleType::F32);
        for info in [narrow, parametric, signed, float] {
            let pixels: Vec<u8> = (0..info.row_bytes()).map(|i| (i as u8 + 1) % 4).collect();
            let (extension, encoded) = encode_image(&info, &pixels, Some(profile.clone())).unwrap();
            assert_eq!(extension, "imi");
            let (decoded, actual) = imij::decode(&encoded).unwrap();
            assert_eq!(decoded, info);
            assert_eq!(actual, pixels);
            let metadata = imij::FrameDecoder::new(&encoded).unwrap();
            let expected = (!info.has_specified_cicp()).then_some(profile.as_slice());
            assert_eq!(metadata.metadata().icc(), expected);
        }
    }

    #[test]
    fn image_export_prefers_png_when_color_and_samples_fit() {
        let info = ImageInfo::new(2, 1, Channels::Rgb, SampleType::U8).with_cicp(imij::Cicp::SRGB);
        let pixels = [1, 2, 3, 4, 5, 6];
        let (extension, encoded) = encode_image(&info, &pixels, None).unwrap();
        assert_eq!(extension, "png");
        let png =
            zenpng::decode(&encoded, &zenpng::PngDecodeConfig::strict(), &Unstoppable).unwrap();
        assert_eq!(png.pixels.row(0), &pixels);
        assert_eq!(png.info.cicp, Some(Cicp::SRGB));
    }

    #[test]
    fn rejects_samples_that_need_conversion() {
        let rgba = ImageInfo::new(1, 1, Channels::Rgba, SampleType::U8);
        assert!(encode(&rgba, &[1, 2, 3], None).is_err());
        for info in [
            rgba.clone()
                .with_cicp(imij::Cicp::UNSPECIFIED)
                .with_parametric_cicp(imij::ParametricCicp::from_gamma(imij::Gamma::ADOBE_RGB)),
            rgba.clone().with_alpha_mode(AlphaMode::Premultiplied),
            rgba.with_significant_bits(&[6, 6, 6, 8]).unwrap(),
            ImageInfo::new(1, 1, Channels::Cmyk, SampleType::U8),
            ImageInfo::new(1, 1, Channels::Gray, SampleType::F16),
        ] {
            assert!(encode(&info, &vec![0; info.row_bytes()], None).is_err());
        }
    }
}
