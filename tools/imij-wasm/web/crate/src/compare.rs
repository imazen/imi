//! On-demand, single-threaded Encoder Lab bindings. Only decode our own probes.
#![forbid(unsafe_code)]
#![cfg(any(feature = "compare", feature = "compare-avif"))]

use how_far::{SharedPulse, Stop, StopOnly, StopReason};
use how_far_along::{Execution, Outcome, Phase, PhaseSpec, Report, Total};
use wasm_bindgen::prelude::*;
use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};
use zenpixels::{PixelFormat, PixelView, SampleLayout};
#[cfg(feature = "compare")]
use zenwebp::zencodec::{WebpDecoderConfig, WebpEncoderConfig};

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = globalThis, js_name = labCancelled)]
    fn cancelled() -> bool;
}

#[derive(Clone, Copy)]
struct BrowserStop;

impl Stop for BrowserStop {
    fn check(&self) -> Result<(), StopReason> {
        if cancelled() {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

fn js_err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

type Bytes = Result<Vec<u8>, String>;
fn message(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn encode(
    codec: &str,
    data: &[u8],
    w: u32,
    h: u32,
    q: u8,
    exact: bool,
    stop: impl Stop + 'static,
) -> Bytes {
    stop.check().map_err(message)?;
    if !(1..=2048).contains(&w)
        || !(1..=2048).contains(&h)
        || w * h > 1024 * 1024
        || data.len() != (w * h * 4) as usize
    {
        return Err("Choose a crop up to 1 MP".into());
    }
    #[cfg(feature = "compare")]
    if codec == "jxl" {
        // Published zenjxl uses zencodec 0.1 and its owned StopToken.
        use legacy_codec::encode::{EncodeJob, Encoder, EncoderConfig};
        use legacy_pixels::{PixelDescriptor, PixelSlice};
        let pixels = PixelSlice::new(data, w, h, w as usize * 4, PixelDescriptor::RGBA8_SRGB)
            .map_err(message)?;
        return zenjxl::JxlEncoderConfig::new()
            .with_generic_quality(q.into())
            .with_generic_effort(2)
            .with_lossless(exact)
            .job()
            .with_stop(legacy_codec::StopToken::new(stop))
            .encoder()
            .map_err(message)?
            .encode(pixels)
            .map(|out| out.into_vec())
            .map_err(message);
    }
    let pixels = PixelView::from_bytes(data, w, h, PixelFormat::RGBA8_SRGB).map_err(message)?;
    let pulse = SharedPulse::new(StopOnly::new(stop));
    fn run(config: impl EncoderConfig, pixels: PixelView<'_>, pulse: SharedPulse) -> Bytes {
        config
            .with_generic_effort(1)
            .job()
            .with_pulse(pulse)
            .encoder()
            .map_err(message)?
            .encode(pixels)
            .map(|out| out.into_vec())
            .map_err(message)
    }
    match codec {
        #[cfg(feature = "compare")]
        "png" => run(
            zenpng::PngEncoderConfig::new().with_lossless(true),
            pixels,
            pulse,
        ),
        #[cfg(feature = "compare")]
        "webp" => run(
            if exact {
                WebpEncoderConfig::lossless().with_exact(true)
            } else {
                WebpEncoderConfig::lossy().with_quality(q.into())
            },
            pixels,
            pulse,
        ),
        #[cfg(feature = "compare")]
        "jpeg" if !exact => run(
            zenjpeg::JpegEncoderConfig::ycbcr(q.into(), zenjpeg::encoder::ChromaSubsampling::None),
            pixels,
            pulse,
        ),
        #[cfg(feature = "compare-avif")]
        "avif" => {
            let mut config = zenavif::AvifEncoderConfig::new()
                .with_quality(q.into())
                .with_lossless_mode(exact);
            if exact {
                *config.inner_mut() = config
                    .inner()
                    .clone()
                    .color_model(zenavif::EncodeColorModel::Rgb)
                    .alpha_color_mode(zenavif::EncodeAlphaMode::UnassociatedDirty);
            }
            run(config, pixels, pulse)
        }
        _ => Err("Unsupported codec or mode".into()),
    }
}

fn expand(w: u32, h: u32, n: usize, rows: impl Iterator<Item = impl AsRef<[u8]>>) -> Bytes {
    let mut out = Vec::new();
    out.try_reserve_exact(w as usize * h as usize * 4)
        .map_err(message)?;
    for row in rows {
        match n {
            4 => out.extend_from_slice(row.as_ref()),
            3 => {
                for rgb in row.as_ref().as_chunks::<3>().0 {
                    out.extend_from_slice(rgb);
                    out.push(255)
                }
            }
            _ => return Err("Expected RGB8 or RGBA8".into()),
        }
    }
    Ok(out)
}

fn decode(codec: &str, data: &[u8], stop: impl Stop + 'static) -> Bytes {
    stop.check().map_err(message)?;
    fn run(config: impl DecoderConfig, data: &[u8], pulse: SharedPulse) -> Bytes {
        let image = config
            .job()
            .with_pulse(pulse)
            .decoder(
                data.into(),
                &[PixelFormat::RGBA8_SRGB, PixelFormat::RGB8_SRGB],
            )
            .map_err(message)?
            .decode()
            .map_err(message)?;
        let p = image.pixels();
        let n = match p.format().layout() {
            SampleLayout::RGBA8 => 4,
            SampleLayout::RGB8 => 3,
            _ => return Err("Unexpected pixel layout".into()),
        };
        expand(p.width(), p.height(), n, (0..p.height()).map(|y| p.row(y)))
    }
    let pulse = SharedPulse::new(StopOnly::new(stop));
    match codec {
        #[cfg(feature = "compare")]
        "jxl" => run(
            zenjxl_decoder::codec::JxlDecoderConfig::default(),
            data,
            pulse,
        ),
        #[cfg(feature = "compare")]
        "png" => run(zenpng::PngDecoderConfig::default(), data, pulse),
        #[cfg(feature = "compare")]
        "webp" => run(WebpDecoderConfig::default(), data, pulse),
        #[cfg(feature = "compare")]
        "jpeg" => run(zenjpeg::JpegDecoderConfig::default(), data, pulse),
        #[cfg(feature = "compare-avif")]
        "avif" => run(
            zenavif::AvifDecoderConfig::default().with_threads(1),
            data,
            pulse,
        ),
        _ => Err("Unknown codec".into()),
    }
}

#[wasm_bindgen]
pub fn lab_encode(
    codec: &str,
    data: &[u8],
    w: u32,
    h: u32,
    q: u8,
    exact: bool,
) -> Result<Vec<u8>, JsError> {
    encode(codec, data, w, h, q, exact, BrowserStop).map_err(js_err)
}
#[wasm_bindgen]
pub fn lab_decode(codec: &str, data: &[u8]) -> Result<Vec<u8>, JsError> {
    decode(codec, data, BrowserStop).map_err(js_err)
}

#[wasm_bindgen]
pub struct LabProgress {
    root: Phase,
    codecs: Vec<Phase>,
}
#[wasm_bindgen]
impl LabProgress {
    #[wasm_bindgen(constructor)]
    pub fn new(names: Vec<String>, steps: &[u32]) -> Result<Self, JsError> {
        if names.len() != steps.len() || names.len() > 5 {
            return Err(js_err("Invalid comparison plan"));
        }
        let mut root = Phase::new("Codec comparison", Total::Unknown);
        // Each probe contributes one encode and one quality check, followed
        // by the two timing batches. The JS driver supplies the same plan.
        let specs: Vec<_> = names
            .iter()
            .zip(steps)
            .map(|(name, &n)| PhaseSpec::new(name, u64::from(n), Total::Exact(n.into())))
            .collect();
        let codecs = root
            .split_vec(Execution::Sequence, &specs)
            .map_err(js_err)?;
        Ok(Self { root, codecs })
    }
    pub fn advance(&mut self, codec: usize, steps: u32) -> Result<f64, JsError> {
        BrowserStop.check().map_err(js_err)?;
        let part = self
            .codecs
            .get(codec)
            .ok_or_else(|| js_err("Unknown phase"))?;
        part.reporter().advance(steps.into());
        Ok(self
            .root
            .observer()
            .snapshot()
            .fraction()
            .unwrap_or_default())
    }
    pub fn finish(&mut self, cancelled: bool) -> Result<(), JsError> {
        let outcome = if cancelled {
            Outcome::Cancelled
        } else {
            Outcome::Succeeded
        };
        for phase in &mut self.codecs {
            phase.finish_with(outcome).map_err(js_err)?;
        }
        self.root.finish_with(outcome).map_err(js_err)
    }
}

#[cfg(all(test, feature = "compare", feature = "compare-avif"))]
mod tests {
    use super::*;
    use how_far::Unstoppable;
    fn fixture() -> Vec<u8> {
        (0..4096)
            .flat_map(|i| [(i % 64 * 4) as u8, (i / 64 * 4) as u8, 90, 255])
            .collect()
    }
    #[test]
    fn roundtrips() {
        let data = fixture();
        for codec in ["png", "webp", "jpeg", "jxl", "avif"] {
            for exact in [true, false] {
                if (codec == "jpeg" && exact) || (codec == "png" && !exact) {
                    continue;
                }
                eprintln!("{codec} exact={exact}");
                let bytes = encode(codec, &data, 64, 64, 80, exact, Unstoppable).unwrap();
                let out = decode(codec, &bytes, Unstoppable).unwrap();
                assert_eq!(data.len(), out.len());
                let error: u32 = out
                    .iter()
                    .zip(&data)
                    .map(|(a, b)| u32::from(a.abs_diff(*b)))
                    .sum();
                assert!(
                    if exact {
                        error == 0
                    } else {
                        error < 8 * data.len() as u32
                    },
                    "{codec} error {error}"
                );
            }
        }
    }
    #[test]
    fn stops_inside_encoder() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Countdown(AtomicUsize);
        impl Stop for Countdown {
            fn check(&self) -> Result<(), StopReason> {
                if self.0.fetch_add(1, Ordering::Relaxed) >= 2 {
                    Err(StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
        }
        let err = encode(
            "png",
            &fixture(),
            64,
            64,
            80,
            true,
            Countdown(AtomicUsize::new(0)),
        )
        .unwrap_err();
        assert!(err.to_lowercase().contains("cancel"), "{err}");
    }
}
