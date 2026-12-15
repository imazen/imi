use crate::{Result, require};
use imij::{FrameConfig, ImageRef, ImiEncoderConfig, SequenceEncoder, SequenceItem, SequenceKind};
use std::collections::BTreeMap;
use std::io;

const MAX_REFERENCE_BYTES: usize = 1 << 30;
const MAX_METADATA_BYTES: usize = 16 << 20;

pub fn config(preset: &str, threads: usize) -> Result<ImiEncoderConfig> {
    use imij::{FastLzBackend, FastLzPreset};
    let base = ImiEncoderConfig::lossless().with_threads(threads);
    let (backend, tier) = match preset {
        "minlz-compact" => (FastLzBackend::Minlz, FastLzPreset::Compact),
        "minlz-balanced" => (FastLzBackend::Minlz, FastLzPreset::Heavy),
        "minlz-fast" => (FastLzBackend::Minlz, FastLzPreset::UltraFast),
        "misa-compact" => (FastLzBackend::Misa77, FastLzPreset::Compact),
        "default" => return Ok(base),
        _ => return Err(io::Error::other(format!("unknown preset {preset}")).into()),
    };
    Ok(base.tune_lossless(|t| {
        t.set_fast_lz(Some(tier));
        t.set_fast_lz_backend(backend);
    }))
}

pub fn cicp(value: legacy_imij::Cicp) -> imij::Cicp {
    imij::Cicp {
        color_primaries: value.color_primaries,
        transfer_characteristics: value.transfer_characteristics,
        matrix_coefficients: value.matrix_coefficients,
        full_range: value.full_range,
    }
}

fn info(value: &legacy_imij::ImageInfo) -> Result<imij::ImageInfo> {
    use imij::{AlphaMode, Channels, SampleType};
    let channel = match value.channels {
        legacy_imij::Channels::Gray => Channels::Gray,
        legacy_imij::Channels::GrayAlpha => Channels::GrayAlpha,
        legacy_imij::Channels::Rgb => Channels::Rgb,
        legacy_imij::Channels::Rgba => Channels::Rgba,
        legacy_imij::Channels::Cmyk => Channels::Cmyk,
        legacy_imij::Channels::Oklab => Channels::Oklab,
        legacy_imij::Channels::OklabAlpha => Channels::OklabAlpha,
        legacy_imij::Channels::Scalar => Channels::Scalar,
        _ => return Err(io::Error::other("unsupported historical channel layout").into()),
    };
    let sample = match value.sample {
        legacy_imij::SampleType::U8 => SampleType::U8,
        legacy_imij::SampleType::I8 => SampleType::I8,
        legacy_imij::SampleType::U16 => SampleType::U16,
        legacy_imij::SampleType::I16 => SampleType::I16,
        legacy_imij::SampleType::F16 => SampleType::F16,
        legacy_imij::SampleType::U32 => SampleType::U32,
        legacy_imij::SampleType::I32 => SampleType::I32,
        legacy_imij::SampleType::F32 => SampleType::F32,
        legacy_imij::SampleType::U64 => SampleType::U64,
        legacy_imij::SampleType::I64 => SampleType::I64,
        legacy_imij::SampleType::F64 => SampleType::F64,
        _ => return Err(io::Error::other("unsupported historical sample type").into()),
    };
    let alpha = match value.alpha_mode {
        legacy_imij::AlphaMode::Undefined => AlphaMode::Undefined,
        legacy_imij::AlphaMode::Straight => AlphaMode::Straight,
        legacy_imij::AlphaMode::Premultiplied => AlphaMode::Premultiplied,
        legacy_imij::AlphaMode::Opaque => AlphaMode::Opaque,
        _ => return Err(io::Error::other("unsupported historical alpha mode").into()),
    };
    let layout = imij::ImageInfo::new(value.width, value.height, channel, sample)
        .with_cicp(cicp(value.cicp))
        .with_alpha_mode(alpha);
    if value.significant_bits == [0; 4] {
        return Ok(layout);
    }
    let full_width = (sample.bytes() * 8) as u8;
    let bits = value
        .significant_bits
        .map(|bits| if bits == 0 { full_width } else { bits });
    Ok(layout.with_significant_bits(&bits[..channel.count()])?)
}

fn metadata(value: &legacy_imij::Metadata) -> Result<imij::Metadata> {
    let mut out = imij::Metadata::default().with_orientation(value.orientation);
    out.set_icc(value.icc.clone());
    out.set_exif(value.exif.clone());
    out.set_xmp(value.xmp.clone());
    out.set_mastering_display(value.mastering_display);
    out.set_content_light_level(value.content_light_level);
    let diffuse_white = value
        .diffuse_white
        .map(|white| {
            zenpixels::hdr::DiffuseWhite::new(white.nits())
                .ok_or_else(|| io::Error::other("diffuse white outside current domain"))
        })
        .transpose()?;
    out.set_diffuse_white(diffuse_white);
    out.set_chunks(
        value
            .chunks
            .iter()
            .map(|chunk| imij::Chunk {
                tag: if chunk.tag == *b"kVMD" {
                    *b"kVAL"
                } else {
                    chunk.tag
                },
                data: chunk.data.clone(),
            })
            .collect(),
    );
    Ok(out)
}

fn gain_params(value: &legacy_imij::GainMap) -> Result<zenpixels::GainMapMetadata> {
    let data = legacy_zencodec::gainmap::serialize_iso21496_fmt(
        &value.params,
        legacy_zencodec::Iso21496Format::JxlJhgm,
    );
    Ok(zenmeta::gainmap::parse_iso21496_metadata(
        &data,
        zenmeta::gainmap::Iso21496Format::JxlJhgm,
    )?)
}

struct References {
    last_use: BTreeMap<usize, usize>,
    pixels: BTreeMap<usize, Vec<u8>>,
    bytes: usize,
}

impl References {
    fn new(count: usize, mut earlier: impl FnMut(usize) -> Result<Option<usize>>) -> Result<Self> {
        let mut last_use = BTreeMap::new();
        for index in 0..count {
            if let Some(reference) = earlier(index)? {
                require(reference < index, "reference must point to an earlier item")?;
                last_use.insert(reference, index);
            }
        }
        Ok(Self {
            last_use,
            pixels: BTreeMap::new(),
            bytes: 0,
        })
    }

    fn get(&self, index: usize) -> Result<&[u8]> {
        self.pixels
            .get(&index)
            .map(Vec::as_slice)
            .ok_or_else(|| io::Error::other("reference raster unavailable").into())
    }

    fn advance(&mut self, index: usize, earlier: Option<usize>, pixels: Vec<u8>) -> Result<()> {
        if let Some(reference) = earlier
            && self.last_use.get(&reference) == Some(&index)
            && let Some(expired) = self.pixels.remove(&reference)
        {
            self.bytes -= expired.len();
        }
        if self.last_use.contains_key(&index) {
            self.bytes += pixels.len();
            require(
                self.bytes <= MAX_REFERENCE_BYTES,
                "reference rasters exceed 1 GiB",
            )?;
            self.pixels.insert(index, pixels);
        }
        Ok(())
    }
}

fn raster(info: &imij::ImageInfo) -> Result<Vec<u8>> {
    let len = info
        .checked_buffer_len()
        .ok_or_else(|| io::Error::other("invalid raster extent"))?;
    require(len <= MAX_REFERENCE_BYTES, "raster exceeds 1 GiB")?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(len)?;
    pixels.resize(len, 0);
    Ok(pixels)
}

fn legacy_raster(
    decoder: &mut legacy_imij::FrameDecoder<'_>,
    refs: &References,
    threads: usize,
) -> Result<(imij::ImageInfo, Vec<u8>)> {
    let layout = if decoder.kind() == legacy_imij::FrameKind::Animation {
        info(decoder.info())?
    } else {
        info(
            &decoder
                .frame_info()
                .ok_or_else(|| io::Error::other("missing page description"))?,
        )?
    };
    let mut pixels = raster(&layout)?;
    if let Some(reference) = decoder.reference_index() {
        let reference = refs.get(reference)?;
        require(
            reference.len() == pixels.len(),
            "legacy animation canvas extent changed",
        )?;
        pixels.copy_from_slice(reference);
    }
    decoder.decode_into(&mut pixels, layout.row_bytes(), threads)?;
    Ok((layout, pixels))
}

pub fn transcode(
    bytes: &[u8],
    config: &ImiEncoderConfig,
    threads: usize,
    depth: usize,
) -> Result<Vec<u8>> {
    require(depth <= 8, "nested gain-map depth exceeds 8")?;
    let mut old = legacy_imij::FrameDecoder::new(bytes)?;
    let mut refs = References::new(old.frame_count(), |i| {
        let seek = old.frame_seek_info(i)?;
        if let Some(span) = seek.encoded {
            let frame = &bytes[span.start as usize..span.end as usize];
            require(
                matches!(legacy_imij::header(frame)?.version, 2 | 3),
                "expected a V2 or V3 image",
            )?;
            require(
                !frame
                    .get(frame.len().saturating_sub(37)..)
                    .is_some_and(|tail| tail.len() == 37 && tail.starts_with(b"sLOC")),
                "plane-set migration is unsupported",
            )?;
            require(
                legacy_imij::previews(frame)?.is_empty(),
                "preview migration is unsupported",
            )?;
        }
        Ok(seek.reference_index)
    })?;
    let mut settings = FrameConfig::new(config.clone());
    settings.loop_count = old.loop_count();
    let mut sequence = SequenceEncoder::new(
        if old.kind() == legacy_imij::FrameKind::Animation {
            SequenceKind::Animation
        } else {
            SequenceKind::Pages
        },
        settings,
    );
    while let Some(frame) = old.next_frame()? {
        let (layout, pixels) = legacy_raster(&mut old, &refs, threads)?;
        let meta = old
            .resolved_frame_metadata(MAX_METADATA_BYTES)?
            .ok_or_else(|| io::Error::other("missing historical image metadata"))?;
        let mut output = metadata(&meta)?;
        if let Some(gain) = &meta.gain_map {
            output.set_gain_map(Some(imij::GainMap {
                params: gain_params(gain)?,
                alt_cicp: gain.alt_cicp.map(cicp),
                alt_parametric_cicp: None,
                alt_icc: gain.alt_icc.clone(),
                image: transcode(&gain.image, config, threads, depth + 1)?,
            }));
        }
        if old.kind() == legacy_imij::FrameKind::Still {
            return Ok(config.encode_samples(ImageRef::packed(&pixels, &layout), &output)?);
        }
        let stride = layout.row_bytes();
        let earlier = old.reference_index();
        let mut item = SequenceItem::new(&pixels, stride, &layout)
            .with_metadata(&output)
            .with_duration(imij::FrameDuration {
                num: frame.duration.num,
                den: frame.duration.den,
            });
        if let Some(index) = earlier {
            item = item.with_reference(imij::ImageReference {
                index,
                pixels: refs.get(index)?,
                stride,
            });
        }
        sequence.push(item)?;
        refs.advance(frame.index, earlier, pixels)?;
    }
    Ok(sequence.finish()?)
}

pub fn verify(source: &[u8], output: &[u8], threads: usize) -> Result<(u64, u64)> {
    require(imij::header(output)?.version == 4, "expected a V4 output")?;
    let mut old = legacy_imij::FrameDecoder::new(source)?;
    let mut new = imij::FrameDecoder::new(output)?;
    let expected_kind = match old.kind() {
        legacy_imij::FrameKind::Still => imij::FrameKind::Still,
        legacy_imij::FrameKind::Animation => imij::FrameKind::Animation,
        _ => imij::FrameKind::MixedPages,
    };
    require(
        new.kind() == expected_kind
            && old.frame_count() == new.frame_count()
            && old.loop_count() == new.loop_count(),
        "sequence presentation changed",
    )?;
    let mut a = References::new(old.frame_count(), |i| {
        Ok(old.frame_seek_info(i)?.reference_index)
    })?;
    let mut b = References::new(new.frame_count(), |i| {
        Ok(new.frame_seek_info(i)?.reference_index)
    })?;
    let mut pixel_bytes = 0;
    let mut frames = 0;
    while let Some(frame) = old.next_frame()? {
        let at = new.seek_frame(frame.index)?;
        require(
            frame.duration.num == at.duration.num && frame.duration.den == at.duration.den,
            "item duration changed",
        )?;
        let (layout, pixels) = legacy_raster(&mut old, &a, threads)?;
        let earlier = new.reference_index();
        let new_layout = new
            .frame_info()
            .ok_or(imij::Error::Corrupt("missing V4 item description"))?;
        let mut new_pixels = raster(&new_layout)?;
        if let Some(reference) = earlier {
            let pixels = b.get(reference)?;
            require(
                pixels.len() == new_pixels.len(),
                "V4 reference extent changed",
            )?;
            new_pixels.copy_from_slice(pixels);
        }
        new.decode_into(&mut new_pixels, new_layout.row_bytes(), threads)?;
        require(
            layout == new_layout,
            format!("frame {} geometry/color changed", frame.index),
        )?;
        require(
            pixels == new_pixels,
            format!("frame {} pixel bytes changed", frame.index),
        )?;
        let old_meta = old
            .resolved_frame_metadata(MAX_METADATA_BYTES)?
            .ok_or_else(|| io::Error::other("missing historical image metadata"))?;
        let mut new_meta = new
            .frame_metadata()
            .cloned()
            .ok_or_else(|| io::Error::other("missing output image metadata"))?;
        match (&old_meta.gain_map, new_meta.gain_map()) {
            (Some(x), Some(y)) => {
                require(
                    gain_params(x)? == y.params
                        && x.alt_cicp.map(cicp) == y.alt_cicp
                        && x.alt_icc == y.alt_icc
                        && y.alt_parametric_cicp.is_none(),
                    "gain map declarations changed",
                )?;
                let (nested, bytes) = verify(&x.image, &y.image, threads)?;
                frames += nested;
                pixel_bytes += bytes;
            }
            (None, None) => {}
            _ => return Err(io::Error::other("gain map presence changed").into()),
        }
        new_meta.set_gain_map(None);
        require(
            metadata(&old_meta)? == new_meta,
            format!("frame {} metadata changed", frame.index),
        )?;
        pixel_bytes += pixels.len() as u64;
        frames += 1;
        a.advance(frame.index, old.reference_index(), pixels)?;
        b.advance(frame.index, earlier, new_pixels)?;
    }
    Ok((frames, pixel_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_changed_bit_fails_verification() {
        let old_info = legacy_imij::ImageInfo::new(
            2,
            1,
            legacy_imij::Channels::Gray,
            legacy_imij::SampleType::U8,
        );
        let old = legacy_imij::ImiEncoderConfig::lossless()
            .encode_legacy_samples(
                legacy_imij::ImageRef::packed(&[1, 2], &old_info),
                &Default::default(),
            )
            .unwrap();
        let layout = info(&old_info).unwrap();
        let current = config("minlz-compact", 1).unwrap();
        let good = current
            .encode_samples(ImageRef::packed(&[1, 2], &layout), &Default::default())
            .unwrap();
        let bad = current
            .encode_samples(ImageRef::packed(&[1, 3], &layout), &Default::default())
            .unwrap();
        assert_eq!(verify(&old, &good, 1).unwrap(), (1, 2));
        let error = verify(&old, &bad, 1).unwrap_err();
        assert!(error.to_string().contains("pixel bytes changed"));
    }
}
