//! Lossless PNG export from native IMI samples in the archive worker.
//! Never route scoring data through the display preview or a canvas.
use imij::{AlphaMode, Channels, ImageInfo, SampleType};
use zencodec::{Cicp, Metadata, Unstoppable};
use zenpng::{Compression, DowncastFlags, EncodeConfig};

pub(super) fn encode(
    info: &ImageInfo,
    pixels: &[u8],
    icc: Option<Vec<u8>>,
) -> Result<Vec<u8>, String> {
    let color = info.cicp();
    if info.parametric_cicp().is_some() || color.matrix_coefficients != 0 {
        return Err("PNG cannot represent this IMI color description.".into());
    }
    if info.channels().has_alpha() && info.alpha_mode() != AlphaMode::Straight {
        return Err("PNG export requires straight alpha.".into());
    }
    let depth = (info.sample().bytes() * 8) as u8;
    if (0..info.channels().count()).any(|c| info.channel_bits(c) != Some(depth)) {
        return Err("PNG export requires full-width samples.".into());
    }
    if info.checked_buffer_len() != Some(pixels.len()) || pixels.is_empty() {
        return Err("Invalid IMI sample buffer.".into());
    }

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
