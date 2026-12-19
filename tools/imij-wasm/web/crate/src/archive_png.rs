//! Lossless image export from native IMI samples in the archive worker.
//! Never route scoring data through the display preview or a canvas.
use imij::{AlphaMode, Channels, SampleType, codec::DecodedRaster};
use zencodec::encode::{EncodeJob, EncodePolicy, Encoder, EncoderConfig};
use zencodec::{Cicp, ColorEmitPolicy};
use zenpng::{Compression, DowncastFlags, PngEncoderConfig};

fn png_layout(image: &DecodedRaster) -> Result<(), &'static str> {
    let info = &image.native().image;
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
            Channels::Gray | Channels::GrayAlpha | Channels::Rgb | Channels::Rgba
        )
    {
        return Err("PNG export supports 8/16-bit gray and RGB samples with optional alpha.");
    }
    if image.native().metadata.icc().is_some()
        && !info.has_specified_cicp()
        && !matches!(
            image.pixels().format().color(),
            zenpixels::ColorSpace::Icc { .. }
        )
    {
        return Err("PNG export requires a valid ICC profile for these samples.");
    }
    Ok(())
}

pub(super) fn encode_image(image: &DecodedRaster) -> Result<(&'static str, Vec<u8>), String> {
    if png_layout(image).is_ok() {
        return encode_png(image).map(|bytes| ("png", bytes));
    }
    let native = image.native();
    let (pixels, stride) = image
        .pixels()
        .as_strided()
        .ok_or("Expected a contiguous IMI raster.")?;
    let bytes = imij::ImiEncoderConfig::lossless()
        .with_effort(1.0)
        .with_threads(1)
        .encode_samples(
            imij::ImageRef::new(pixels, stride, &native.image),
            &native.metadata,
        )
        .map_err(|error| error.to_string())?;
    Ok(("imi", bytes))
}

pub(super) fn encode(image: &DecodedRaster) -> Result<Vec<u8>, String> {
    png_layout(image)?;
    encode_png(image)
}

fn encode_png(image: &DecodedRaster) -> Result<Vec<u8>, String> {
    let info = &image.native().image;
    let color = info.cicp();
    let config = PngEncoderConfig::new()
        .with_compression(Compression::Fast)
        .with_max_threads(1)
        .with_preserve_transparent_rgb(true)
        .with_downcast(DowncastFlags::none())
        .with_cicp(info.has_specified_cicp().then_some(Cicp::new(
            color.color_primaries,
            color.transfer_characteristics,
            0,
            color.full_range,
        )));
    let job = config
        .job()
        .try_with_policy(EncodePolicy::none().with_color(ColorEmitPolicy::Verbatim))
        .map_err(|error| error.to_string())?;
    let encoder = job.encoder().map_err(|error| error.to_string())?;
    encoder
        .encode(image.pixels())
        .map(|output| output.into_vec())
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use imij::ImageInfo;
    use zencodec::Unstoppable;

    fn raster(info: &ImageInfo, pixels: &[u8], icc: Option<Vec<u8>>) -> DecodedRaster {
        let mut metadata = imij::Metadata::default();
        if !info.has_specified_cicp() {
            metadata.set_icc(icc);
        }
        DecodedRaster::from_native(info.clone(), pixels.to_vec(), metadata).unwrap()
    }

    #[test]
    fn lossless_samples_and_authoritative_cicp() {
        for (channels, color_type) in [
            (Channels::Gray, 0),
            (Channels::GrayAlpha, 4),
            (Channels::Rgb, 2),
            (Channels::Rgba, 6),
        ] {
            for sample in [SampleType::U8, SampleType::U16] {
                let info = ImageInfo::new(3, 2, channels, sample).with_cicp(imij::Cicp::BT2100_PQ);
                let mut data: Vec<u8> = (0..info.checked_buffer_len().unwrap())
                    .map(|i| (i * 37 + 13) as u8)
                    .collect();
                if channels.has_alpha() {
                    // Invisible RGB is still part of the scoring input.
                    let alpha = (channels.count() - 1) * sample.bytes();
                    data[alpha..alpha + sample.bytes()].fill(0);
                }
                let bytes = encode(&raster(&info, &data, Some(vec![42; 128]))).unwrap();
                let png = zenpng::decode(&bytes, &zenpng::PngDecodeConfig::strict(), &Unstoppable)
                    .unwrap();
                assert_eq!(png.info.cicp, Some(Cicp::BT2100_PQ_RGB));
                assert!(png.info.icc_profile.is_none());
                assert_eq!(png.info.color_type, color_type);
                assert_eq!(png.info.bit_depth as usize, sample.bytes() * 8);
                for y in 0..info.height() {
                    let start = y as usize * info.row_bytes();
                    let source = &data[start..start + info.row_bytes()];
                    if channels == Channels::GrayAlpha && sample == SampleType::U8 {
                        // ZenPNG's convenience decoder expands 8-bit gray with alpha to RGBA.
                        let sample_bytes = sample.bytes();
                        let mut rgba = Vec::new();
                        for pixel in source.chunks_exact(2 * sample_bytes) {
                            let (gray, alpha) = pixel.split_at(sample_bytes);
                            rgba.extend_from_slice(gray);
                            rgba.extend_from_slice(gray);
                            rgba.extend_from_slice(gray);
                            rgba.extend_from_slice(alpha);
                        }
                        assert_eq!(png.pixels.row(y), rgba);
                    } else {
                        assert_eq!(png.pixels.row(y), source);
                    }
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
            let bytes = encode(&raster(&info, &[1, 2, 3, 4, 5, 6], profile.clone())).unwrap();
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
            let (extension, encoded) =
                encode_image(&raster(&info, &pixels, Some(profile.clone()))).unwrap();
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
        let (extension, encoded) = encode_image(&raster(&info, &pixels, None)).unwrap();
        assert_eq!(extension, "png");
        let png =
            zenpng::decode(&encoded, &zenpng::PngDecodeConfig::strict(), &Unstoppable).unwrap();
        assert_eq!(png.pixels.row(0), &pixels);
        assert_eq!(png.info.cicp, Some(Cicp::SRGB));
    }

    #[test]
    fn rejects_samples_that_need_conversion() {
        let rgba = ImageInfo::new(1, 1, Channels::Rgba, SampleType::U8);
        assert!(
            DecodedRaster::from_native(rgba.clone(), vec![1, 2, 3], imij::Metadata::default())
                .is_err()
        );
        for info in [
            rgba.clone()
                .with_cicp(imij::Cicp::UNSPECIFIED)
                .with_parametric_cicp(imij::ParametricCicp::from_gamma(imij::Gamma::ADOBE_RGB)),
            rgba.clone().with_alpha_mode(AlphaMode::Premultiplied),
            rgba.with_significant_bits(&[6, 6, 6, 8]).unwrap(),
            ImageInfo::new(1, 1, Channels::Cmyk, SampleType::U8),
            ImageInfo::new(1, 1, Channels::Gray, SampleType::F16),
        ] {
            assert!(encode(&raster(&info, &vec![0; info.row_bytes()], None)).is_err());
        }
    }
}
