// Phase D: Broad Real-World Image Corpus & Full 13-Level MinLZ Pareto Sweep
// (`#![forbid(unsafe_code)]`).
//
// Evaluates 35 real images (29 RGB8 = 159.0 MP across 7 content groups:
// photo, clic-2k, small-512, render-art, doc-scan, screenshot-ui, graphic-ai;
// plus 6 real 16-bit camera `.hdr.png` captures = 68.0 MP) across:
//   - All 13 MinLZ levels (SuperFast/Fastest/Balanced/Smallest/Ultra x
//     SIMD, SIMD+Delta, Classic) + Strip-Adaptive Classic/SIMD, decoded by
//     pure-safe `safe_minlz`, plus upstream `unsafe` `minio-minlz` parity anchors
//     across all 5 SIMD levels (`xfast`, `1`, `2`, `3`, `ultra`).
//   - `reference_codec` (L1, L3, L5 Light; L6 Heavy; L11, L12, L13 Entropy).
//   - `zenzstd` (L-3, L1, L3, L9), `zenflate` (L1, L6), `lz4_flex`, `qoi-32r`,
//     and end-to-end `imij` V4 (`v4-default-e1`, `v4-rans-v1-e5`, `v4-default-e5`).

use crate::filters::{PlanarReconScratch, planar_green_delta_decode, planar_green_delta_encode};
use crate::phase_a::encode_adaptive_minlz;
use crate::phase_c::{Planar16Scratch, planar16_green_delta_decode, planar16_green_delta_encode};
use crate::safe_minlz;
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::error::Error;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

pub type BoxErr = Box<dyn Error + Send + Sync>;

fn xxh3_hex(bytes: &[u8]) -> String {
    format!("{:032x}", zenhash::xxh3_128(bytes))
}

struct BenchJob {
    label: String,
    elements: u64,
    rounds: usize,
    target_ms: u64,
    warmup_ms: u64,
    max_wall_s: u64,
    f: Box<dyn FnMut() -> u64 + Send + 'static>,
}

fn run_bench_batch(jobs: Vec<BenchJob>) -> HashMap<String, f64> {
    let report = zenbench::run(|suite| {
        for job in jobs {
            let mut f = job.f;
            suite.group(&job.label, move |group| {
                group
                    .config()
                    .min_rounds(job.rounds)
                    .max_rounds(job.rounds)
                    .auto_rounds(false)
                    .sample_target_ns(job.target_ms * 1_000_000)
                    .min_sample_ns(job.target_ms * 1_000_000)
                    .warmup_time(Duration::from_millis(job.warmup_ms))
                    .max_wall_time(Duration::from_secs(job.max_wall_s));
                group.throughput(zenbench::Throughput::Elements(job.elements));
                group.bench("run", move |b| {
                    b.iter(|| black_box(f()));
                });
            });
        }
    });
    let mut out = HashMap::with_capacity(report.comparisons.len());
    for g in &report.comparisons {
        let mut ts: Vec<f64> = g
            .samples
            .iter()
            .filter(|s| s.iterations > 0)
            .map(|s| s.compensated_ns[0] as f64 / s.iterations as f64)
            .collect();
        ts.sort_by(|a, b| a.total_cmp(b));
        let ms = if ts.is_empty() {
            g.benchmarks
                .first()
                .map(|b| b.summary.mean / 1e6)
                .unwrap_or(0.0)
        } else {
            ts[ts.len() / 2] / 1e6
        };
        out.insert(g.group_name.clone(), ms);
    }
    out
}

fn ref_stream_format(mode: reference_codec::CompressionMode) -> reference_codec::StreamFormat {
    match mode {
        reference_codec::CompressionMode::LightFast
        | reference_codec::CompressionMode::LightSwift
        | reference_codec::CompressionMode::LightBalanced
        | reference_codec::CompressionMode::LightKeen
        | reference_codec::CompressionMode::LightOptimal => reference_codec::StreamFormat::Light,
        reference_codec::CompressionMode::Heavy
        | reference_codec::CompressionMode::HeavyOptimal => reference_codec::StreamFormat::Heavy,
        _ => reference_codec::StreamFormat::Entropy,
    }
}

#[derive(Deserialize)]
struct ImgManifestEntry {
    id: String,
    group: String,
    file: String,
    w: usize,
    h: usize,
}

struct LoadedImage {
    id: String,
    group: String,
    w: usize,
    h: usize,
    bytes: Arc<Vec<u8>>, // RGB8 (3 B/px) or LE RGB16 (6 B/px)
    digest: String,
}

fn load_png_rgb8(path: &Path) -> Result<(usize, usize, Vec<u8>), BoxErr> {
    let dec = png::Decoder::new(BufReader::new(File::open(path)?));
    let mut reader = dec.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png buf size")?];
    let info = reader.next_frame(&mut buf)?;
    assert_eq!(info.bit_depth, png::BitDepth::Eight, "expected 8-bit PNG");
    let w = info.width as usize;
    let h = info.height as usize;
    let bytes = &buf[..info.buffer_size()];
    let rgb = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => {
            let mut out = Vec::with_capacity(w * h * 3);
            for px in bytes.as_chunks::<4>().0 {
                out.extend_from_slice(&px[..3]);
            }
            out
        }
        other => return Err(format!("unsupported RGB8 PNG color type: {other:?}").into()),
    };
    assert_eq!(rgb.len(), w * h * 3);
    Ok((w, h, rgb))
}

fn load_png_rgb16_le(path: &Path) -> Result<(usize, usize, Vec<u8>), BoxErr> {
    let dec = png::Decoder::new(BufReader::new(File::open(path)?));
    let mut reader = dec.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png buf size")?];
    let info = reader.next_frame(&mut buf)?;
    assert_eq!(
        info.bit_depth,
        png::BitDepth::Sixteen,
        "expected 16-bit PNG"
    );
    let w = info.width as usize;
    let h = info.height as usize;
    let bytes = &buf[..info.buffer_size()];
    let mut le = Vec::with_capacity(w * h * 6);
    match info.color_type {
        png::ColorType::Rgb => {
            for pair in bytes.as_chunks::<2>().0 {
                let v = u16::from_be_bytes(*pair);
                le.extend_from_slice(&v.to_le_bytes());
            }
        }
        png::ColorType::Rgba => {
            for px in bytes.as_chunks::<8>().0 {
                for c in 0..3 {
                    let v = u16::from_be_bytes([px[c * 2], px[c * 2 + 1]]);
                    le.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        other => return Err(format!("unsupported RGB16 PNG color type: {other:?}").into()),
    }
    assert_eq!(le.len(), w * h * 6);
    Ok((w, h, le))
}

#[derive(Clone, Copy)]
enum ImgTierCodec {
    MinlzSafe(minlz::Level),
    MinlzUnsafe(minlz::Level),
    MinlzAdapt(minlz::Level),
    Ref(reference_codec::CompressionMode),
    ZenZstd(i32),
    ZenFlate(u32),
    Lz4Flex,
    Qoi32,
    ImiV4 {
        effort: f32,
        rans_v1_only: bool,
        fast_lz: Option<imij::FastLzPreset>,
    },
}

impl ImgTierCodec {
    fn safety(self) -> &'static str {
        match self {
            ImgTierCodec::MinlzUnsafe(_) => "unsafe-simd",
            ImgTierCodec::Lz4Flex | ImgTierCodec::Qoi32 => "safe",
            _ => "forbid-unsafe",
        }
    }

    fn family(self) -> &'static str {
        match self {
            ImgTierCodec::MinlzSafe(l) | ImgTierCodec::MinlzUnsafe(l) => {
                if !l.is_simd() {
                    "minlz-classic"
                } else if matches!(
                    l,
                    minlz::Level::SuperFastSimdDelta
                        | minlz::Level::FastestSimdDelta
                        | minlz::Level::BalancedSimdDelta
                ) {
                    "minlz-simd-delta"
                } else {
                    "minlz-simd"
                }
            }
            ImgTierCodec::MinlzAdapt(_) => "minlz-adapt",
            ImgTierCodec::Ref(m) => match ref_stream_format(m) {
                reference_codec::StreamFormat::Light => "ref-light",
                reference_codec::StreamFormat::Heavy => "ref-heavy",
                _ => "ref-entropy",
            },
            ImgTierCodec::ZenZstd(_) => "zenzstd",
            ImgTierCodec::ZenFlate(_) => "zenflate",
            ImgTierCodec::Lz4Flex => "lz4-flex",
            ImgTierCodec::Qoi32 => "qoi",
            ImgTierCodec::ImiV4 { fast_lz, .. } => {
                if fast_lz.is_some() {
                    "imi-v4-fastlz"
                } else {
                    "imi-v4"
                }
            }
        }
    }

    fn is_slow_enc(self) -> bool {
        match self {
            ImgTierCodec::MinlzSafe(minlz::Level::Ultra | minlz::Level::UltraSimd)
            | ImgTierCodec::MinlzUnsafe(minlz::Level::Ultra | minlz::Level::UltraSimd)
            | ImgTierCodec::MinlzAdapt(minlz::Level::Ultra | minlz::Level::UltraSimd)
            | ImgTierCodec::Ref(
                reference_codec::CompressionMode::LightOptimal
                | reference_codec::CompressionMode::HeavyOptimal
                | reference_codec::CompressionMode::EntropyOptimal,
            )
            | ImgTierCodec::ZenZstd(6..=22)
            | ImgTierCodec::ZenFlate(6..=30) => true,
            ImgTierCodec::ImiV4 {
                effort, fast_lz, ..
            } => match fast_lz {
                Some(imij::FastLzPreset::Heavy | imij::FastLzPreset::Compact) => true,
                Some(_) => false,
                None => effort >= 5.0,
            },
            _ => false,
        }
    }
}

struct StripWorker {
    safe_minlz_dec: safe_minlz::Decoder,
    ref_dec: reference_codec::Decompressor,
    zstd_dec: zenzstd::Decompressor,
    flate_dec: zenflate::Decompressor,
    recon8: PlanarReconScratch,
    recon16: Planar16Scratch,
    raw_strip: Vec<u8>,
}

impl StripWorker {
    fn new() -> Self {
        Self {
            safe_minlz_dec: safe_minlz::Decoder::new(),
            ref_dec: reference_codec::Decompressor::new(),
            zstd_dec: zenzstd::Decompressor::new(),
            flate_dec: zenflate::Decompressor::new(),
            recon8: PlanarReconScratch::default(),
            recon16: Planar16Scratch::default(),
            raw_strip: Vec::new(),
        }
    }
}

thread_local! {
    static TLS_D_WS: RefCell<StripWorker> = RefCell::new(StripWorker::new());
}

fn encode_adaptive_matched(raw: &[u8], simd_level: minlz::Level) -> Result<Vec<u8>, BoxErr> {
    let classic_level = match simd_level {
        minlz::Level::SuperFastSimd | minlz::Level::SuperFastSimdDelta => minlz::Level::SuperFast,
        minlz::Level::FastestSimd | minlz::Level::FastestSimdDelta => minlz::Level::Fastest,
        minlz::Level::BalancedSimd | minlz::Level::BalancedSimdDelta => minlz::Level::Balanced,
        _ => return encode_adaptive_minlz(raw, simd_level),
    };
    let mut classic = Vec::new();
    minlz::encode(&mut classic, raw, classic_level)?;
    if raw.len() < 32_768 || classic.len() < 8_192 {
        return Ok(classic);
    }
    let mut simd = Vec::new();
    minlz::encode(&mut simd, raw, simd_level)?;
    let use_simd = if classic.len() >= 16_384 {
        simd.len() * 100 < classic.len() * 92
    } else {
        simd.len() * 100 < classic.len() * 75
    };
    if use_simd { Ok(simd) } else { Ok(classic) }
}

struct StripEncState {
    ref_comp: Option<reference_codec::Compressor>,
    zstd_comp: Option<zenzstd::Compressor>,
    flate_comp: Option<zenflate::Compressor>,
    filt: Vec<u8>,
    scratch: Vec<u8>,
}

impl StripEncState {
    fn new(codec: ImgTierCodec) -> Self {
        let ref_comp = match codec {
            ImgTierCodec::Ref(mode) => Some(reference_codec::Compressor::new().with_mode(mode)),
            _ => None,
        };
        let zstd_comp = match codec {
            ImgTierCodec::ZenZstd(lvl) => Some(zenzstd::Compressor::new(
                zenzstd::CompressionLevel::Level(lvl),
            )),
            _ => None,
        };
        let flate_comp = match codec {
            ImgTierCodec::ZenFlate(lvl) => Some(zenflate::Compressor::new(
                zenflate::CompressionLevel::libdeflate(lvl),
            )),
            _ => None,
        };
        Self {
            ref_comp,
            zstd_comp,
            flate_comp,
            filt: Vec::new(),
            scratch: Vec::new(),
        }
    }

    fn encode_strip(&mut self, raw_strip: &[u8], codec: ImgTierCodec) -> Result<Vec<u8>, BoxErr> {
        match codec {
            ImgTierCodec::MinlzSafe(lvl) | ImgTierCodec::MinlzUnsafe(lvl) => {
                let mut out = Vec::with_capacity(raw_strip.len() / 2 + 64);
                minlz::encode(&mut out, raw_strip, lvl)
                    .map_err(|e| format!("minlz strip enc {lvl:?}: {e}"))?;
                Ok(out)
            }
            ImgTierCodec::MinlzAdapt(lvl) => encode_adaptive_matched(raw_strip, lvl),
            ImgTierCodec::Ref(mode) => {
                let bound =
                    reference_codec::compress_bound(raw_strip.len(), ref_stream_format(mode));
                if self.scratch.len() < bound {
                    self.scratch.resize(bound, 0);
                }
                let n = self.ref_comp.as_mut().unwrap().compress(
                    raw_strip,
                    &mut self.scratch,
                    reference_codec::Unstoppable,
                )?;
                Ok(self.scratch[..n].to_vec())
            }
            ImgTierCodec::ZenZstd(_) => {
                self.scratch.clear();
                let n = self
                    .zstd_comp
                    .as_mut()
                    .unwrap()
                    .compress_into(raw_strip, &mut self.scratch, zenzstd::Unstoppable)
                    .map_err(|e| format!("zenzstd strip enc: {e:?}"))?;
                Ok(self.scratch[..n].to_vec())
            }
            ImgTierCodec::ZenFlate(_) => {
                let bound = zenflate::Compressor::deflate_compress_bound(raw_strip.len());
                if self.scratch.len() < bound {
                    self.scratch.resize(bound, 0);
                }
                let n = self
                    .flate_comp
                    .as_mut()
                    .unwrap()
                    .deflate_compress(raw_strip, &mut self.scratch, zenflate::Unstoppable)
                    .map_err(|e| format!("zenflate strip enc: {e:?}"))?;
                Ok(self.scratch[..n].to_vec())
            }
            ImgTierCodec::Lz4Flex => {
                let bound = lz4_flex::block::get_maximum_output_size(raw_strip.len());
                if self.scratch.len() < bound {
                    self.scratch.resize(bound, 0);
                }
                let n = lz4_flex::block::compress_into(raw_strip, &mut self.scratch)
                    .map_err(|e| format!("lz4 strip enc: {e}"))?;
                Ok(self.scratch[..n].to_vec())
            }
            ImgTierCodec::Qoi32 | ImgTierCodec::ImiV4 { .. } => unreachable!(),
        }
    }
}

fn decode_filtered_strip(
    wire: &[u8],
    expected_len: usize,
    codec: ImgTierCodec,
    ws: &mut StripWorker,
) {
    ws.raw_strip.resize(expected_len, 0);
    match codec {
        ImgTierCodec::MinlzSafe(_) | ImgTierCodec::MinlzAdapt(_) => {
            let n = ws
                .safe_minlz_dec
                .decode_into(&mut ws.raw_strip[..expected_len], wire)
                .unwrap();
            assert_eq!(n, expected_len);
        }
        ImgTierCodec::MinlzUnsafe(_) => {
            ws.raw_strip.clear();
            minlz::decode(&mut ws.raw_strip, wire).unwrap();
            assert_eq!(ws.raw_strip.len(), expected_len);
        }
        ImgTierCodec::Ref(_) => {
            let o = ws
                .ref_dec
                .decompress(
                    wire,
                    &mut ws.raw_strip[..expected_len],
                    reference_codec::Unstoppable,
                )
                .unwrap();
            assert_eq!(o.output_written, expected_len);
        }
        ImgTierCodec::ZenZstd(_) => {
            let o = ws
                .zstd_dec
                .decompress(
                    wire,
                    &mut ws.raw_strip[..expected_len],
                    zenzstd::Unstoppable,
                )
                .unwrap();
            assert_eq!(o.output_written(), expected_len);
        }
        ImgTierCodec::ZenFlate(_) => {
            let o = ws
                .flate_dec
                .deflate_decompress(
                    wire,
                    &mut ws.raw_strip[..expected_len],
                    zenflate::Unstoppable,
                )
                .unwrap();
            assert_eq!(o.output_written, expected_len);
        }
        ImgTierCodec::Lz4Flex => {
            let n =
                lz4_flex::block::decompress_into(wire, &mut ws.raw_strip[..expected_len]).unwrap();
            assert_eq!(n, expected_len);
        }
        ImgTierCodec::Qoi32 | ImgTierCodec::ImiV4 { .. } => unreachable!(),
    }
}

struct EncodedImgStrips {
    w: usize,
    h: usize,
    strip_rows: usize,
    is_16bit: bool,
    strips: Vec<Vec<u8>>, // for ImiV4, len=1 holding full .imi file
    wire_bytes: usize,
}

fn encode_image_all(
    img: &LoadedImage,
    is_16bit: bool,
    codec: ImgTierCodec,
    pool: &rayon::ThreadPool,
) -> Result<EncodedImgStrips, BoxErr> {
    let w = img.w;
    let h = img.h;
    match codec {
        ImgTierCodec::ImiV4 {
            effort,
            rans_v1_only,
            fast_lz,
        } => {
            let info = ImageInfo::new(
                w as u32,
                h as u32,
                Channels::Rgb,
                if is_16bit {
                    SampleType::U16
                } else {
                    SampleType::U8
                },
            );
            let mut cfg = ImiEncoderConfig::lossless()
                .with_effort(effort)
                .with_threads(pool.current_num_threads());
            if let Some(preset) = fast_lz {
                cfg = cfg.tune_lossless(|t| t.fast_lz = Some(preset));
            } else if rans_v1_only {
                cfg = cfg.tune_lossless(|t| {
                    t.allow_rans_v2 = false;
                    t.allow_zstd_groups = false;
                });
            }
            let file =
                cfg.encode_samples(ImageRef::packed(&img.bytes, &info), &Metadata::default())?;
            let wire_bytes = file.len();
            Ok(EncodedImgStrips {
                w,
                h,
                strip_rows: h,
                is_16bit,
                strips: vec![file],
                wire_bytes,
            })
        }
        ImgTierCodec::Qoi32 => {
            assert!(!is_16bit);
            let strip_rows = 32usize;
            let row_bytes = w * 3;
            let n_strips = h.div_ceil(strip_rows);
            let strips: Result<Vec<Vec<u8>>, BoxErr> = pool.install(|| {
                (0..n_strips)
                    .into_par_iter()
                    .map(|si| {
                        let y0 = si * strip_rows;
                        let rows = (h - y0).min(strip_rows);
                        let src = &img.bytes[y0 * row_bytes..(y0 + rows) * row_bytes];
                        qoi::encode_to_vec(src, w as u32, rows as u32)
                            .map_err(|e| format!("qoi enc: {e}").into())
                    })
                    .collect()
            });
            let strips = strips?;
            let wire_bytes = 16 + n_strips * 4 + strips.iter().map(Vec::len).sum::<usize>();
            Ok(EncodedImgStrips {
                w,
                h,
                strip_rows,
                is_16bit: false,
                strips,
                wire_bytes,
            })
        }
        other => {
            let strip_rows = if h <= 512 { 64 } else { 128 };
            let bpp_bytes = if is_16bit { 6 } else { 3 };
            let row_bytes = w * bpp_bytes;
            let n_strips = h.div_ceil(strip_rows);
            let strips: Result<Vec<Vec<u8>>, BoxErr> = pool.install(|| {
                (0..n_strips)
                    .into_par_iter()
                    .map_init(
                        || StripEncState::new(other),
                        |st, si| {
                            let y0 = si * strip_rows;
                            let rows = (h - y0).min(strip_rows);
                            let src = &img.bytes[y0 * row_bytes..(y0 + rows) * row_bytes];
                            if is_16bit {
                                planar16_green_delta_encode(src, w, rows, &mut st.filt);
                            } else {
                                planar_green_delta_encode(src, w, rows, &mut st.filt);
                            }
                            let filt = core::mem::take(&mut st.filt);
                            let res = st.encode_strip(&filt, other);
                            st.filt = filt;
                            res
                        },
                    )
                    .collect()
            });
            let strips = strips?;
            let wire_bytes = 16 + n_strips * 4 + strips.iter().map(Vec::len).sum::<usize>();
            Ok(EncodedImgStrips {
                w,
                h,
                strip_rows,
                is_16bit,
                strips,
                wire_bytes,
            })
        }
    }
}

fn decode_image_1t(
    enc: &EncodedImgStrips,
    codec: ImgTierCodec,
    dst: &mut [u8],
    ws: &mut StripWorker,
) {
    let w = enc.w;
    let h = enc.h;
    match codec {
        ImgTierCodec::ImiV4 { .. } => {
            let stride = w * if enc.is_16bit { 6 } else { 3 };
            imij::decode_into_threads(&enc.strips[0], dst, stride, 1).unwrap();
        }
        ImgTierCodec::Qoi32 => {
            let row_bytes = w * 3;
            for (si, wire) in enc.strips.iter().enumerate() {
                let y0 = si * enc.strip_rows;
                let rows = (h - y0).min(enc.strip_rows);
                let out = &mut dst[y0 * row_bytes..(y0 + rows) * row_bytes];
                qoi::decode_to_buf(out, wire).unwrap();
            }
        }
        other => {
            let bpp_bytes = if enc.is_16bit { 6 } else { 3 };
            let row_bytes = w * bpp_bytes;
            for (si, wire) in enc.strips.iter().enumerate() {
                let y0 = si * enc.strip_rows;
                let rows = (h - y0).min(enc.strip_rows);
                let n = rows * row_bytes;
                decode_filtered_strip(wire, n, other, ws);
                let out = &mut dst[y0 * row_bytes..(y0 + rows) * row_bytes];
                if enc.is_16bit {
                    planar16_green_delta_decode(&ws.raw_strip[..n], w, rows, out, &mut ws.recon16);
                } else {
                    planar_green_delta_decode(&ws.raw_strip[..n], w, rows, out, &mut ws.recon8);
                }
            }
        }
    }
}

fn decode_image_8t(
    enc: &EncodedImgStrips,
    codec: ImgTierCodec,
    dst: &mut [u8],
    pool: &rayon::ThreadPool,
) {
    let w = enc.w;
    match codec {
        ImgTierCodec::ImiV4 { .. } => {
            let stride = w * if enc.is_16bit { 6 } else { 3 };
            imij::decode_into_threads(&enc.strips[0], dst, stride, 8).unwrap();
        }
        ImgTierCodec::Qoi32 => {
            let strip_bytes = enc.strip_rows * w * 3;
            pool.install(|| {
                dst.par_chunks_mut(strip_bytes)
                    .zip(enc.strips.par_iter())
                    .for_each(|(chunk, wire)| {
                        qoi::decode_to_buf(chunk, wire).unwrap();
                    });
            });
        }
        other => {
            let bpp_bytes = if enc.is_16bit { 6 } else { 3 };
            let strip_bytes = enc.strip_rows * w * bpp_bytes;
            let row_bytes = w * bpp_bytes;
            let is_16bit = enc.is_16bit;
            pool.install(|| {
                dst.par_chunks_mut(strip_bytes)
                    .zip(enc.strips.par_iter())
                    .for_each(|(chunk, wire)| {
                        let rows = chunk.len() / row_bytes;
                        let n = chunk.len();
                        TLS_D_WS.with(|cell| {
                            let mut ws = cell.borrow_mut();
                            decode_filtered_strip(wire, n, other, &mut ws);
                            let StripWorker {
                                raw_strip,
                                recon8,
                                recon16,
                                ..
                            } = &mut *ws;
                            if is_16bit {
                                planar16_green_delta_decode(
                                    &raw_strip[..n],
                                    w,
                                    rows,
                                    chunk,
                                    recon16,
                                );
                            } else {
                                planar_green_delta_decode(&raw_strip[..n], w, rows, chunk, recon8);
                            }
                        });
                    });
            });
        }
    }
}

#[derive(Serialize)]
pub struct ImgPerFileSize {
    pub id: String,
    pub group: String,
    pub mp: f64,
    pub wire_bytes: usize,
    pub bpp: f64,
}

#[derive(Serialize)]
pub struct ImgGroupMetrics {
    pub group: String,
    pub total_mp: f64,
    pub wire_bytes: usize,
    pub bpp: f64,
    pub decode_1t_ms: f64,
    pub decode_8t_ms: f64,
    pub mp_s_1t: f64,
    pub mp_s_8t: f64,
}

#[derive(Serialize)]
pub struct ImgArmSummary {
    pub arm: String,
    pub family: String,
    pub safety: String,
    pub total_mp: f64,
    pub wire_bytes: usize,
    pub bpp: f64,
    pub encode_1t_mp_s: f64,
    pub decode_1t_mp_s: f64,
    pub decode_8t_mp_s: f64,
    pub groups: Vec<ImgGroupMetrics>,
    pub images: Vec<ImgPerFileSize>,
}

#[derive(Serialize)]
pub struct PhaseDImgReport {
    pub safe_minlz_tier: String,
    pub rgb8_digests: Vec<(String, usize, usize, String)>,
    pub rgb16_digests: Vec<(String, usize, usize, String)>,
    pub rgb8_arms: Vec<ImgArmSummary>,
    pub rgb16_arms: Vec<ImgArmSummary>,
}

fn bench_image_suite(
    tag: &str,
    images: &[LoadedImage],
    is_16bit: bool,
    group_order: &[&str],
    enc_rep_ids: &[&str],
    arms: &[(&str, ImgTierCodec)],
    pool: &Arc<rayon::ThreadPool>,
) -> Result<Vec<ImgArmSummary>, BoxErr> {
    let total_px: usize = images.iter().map(|i| i.w * i.h).sum();
    let total_mp = total_px as f64 / 1e6;
    let max_bytes = images.iter().map(|i| i.bytes.len()).max().unwrap_or(0);
    let bpp_bytes = if is_16bit { 6 } else { 3 };

    let pool1 = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap(),
    );
    let rep_imgs: Vec<Arc<LoadedImage>> = images
        .iter()
        .filter(|i| enc_rep_ids.contains(&i.id.as_str()))
        .map(|i| {
            Arc::new(LoadedImage {
                id: i.id.clone(),
                group: i.group.clone(),
                w: i.w,
                h: i.h,
                bytes: Arc::clone(&i.bytes),
                digest: i.digest.clone(),
            })
        })
        .collect();
    let rep_px: usize = rep_imgs.iter().map(|i| i.w * i.h).sum();
    let rep_mp = rep_px as f64 / 1e6;

    let mut out_arms = Vec::with_capacity(arms.len());
    for &(arm_name, codec) in arms {
        // 1. Encode all images (parallel strip prep) & verify exact 1t + 8t pixel digests!
        let mut encoded: Vec<Arc<EncodedImgStrips>> = Vec::with_capacity(images.len());
        let mut per_img = Vec::with_capacity(images.len());
        let mut ws = StripWorker::new();
        let mut chk = vec![0u8; max_bytes];

        for img in images {
            let enc = encode_image_all(img, is_16bit, codec, pool)?;
            let n = img.bytes.len();
            decode_image_1t(&enc, codec, &mut chk[..n], &mut ws);
            assert_eq!(
                xxh3_hex(&chk[..n]),
                img.digest,
                "{tag} {arm_name} 1t digest mismatch on {}",
                img.id
            );
            chk[..n].fill(0);
            decode_image_8t(&enc, codec, &mut chk[..n], pool);
            assert_eq!(
                xxh3_hex(&chk[..n]),
                img.digest,
                "{tag} {arm_name} 8t digest mismatch on {}",
                img.id
            );
            let px = img.w * img.h;
            per_img.push(ImgPerFileSize {
                id: img.id.clone(),
                group: img.group.clone(),
                mp: px as f64 / 1e6,
                wire_bytes: enc.wire_bytes,
                bpp: (enc.wire_bytes as f64 * 8.0) / (px as f64),
            });
            encoded.push(Arc::new(enc));
        }

        // 2+3. Batch 1t encode + all group 1t/8t decode jobs into ONE zenbench::run call!
        let mut jobs: Vec<BenchJob> = Vec::with_capacity(1 + group_order.len() * 2);
        let enc_label = format!("d-img/{tag}/enc1t/{arm_name}");
        {
            let reps = rep_imgs.clone();
            let p1 = Arc::clone(&pool1);
            let (enc_rounds, enc_warm, enc_wall) = if codec.is_slow_enc() {
                (2, 1, 120)
            } else {
                (5, 4, 20)
            };
            jobs.push(BenchJob {
                label: enc_label.clone(),
                elements: rep_px as u64,
                rounds: enc_rounds,
                target_ms: 2,
                warmup_ms: enc_warm,
                max_wall_s: enc_wall,
                f: Box::new(move || {
                    let mut acc = 0u64;
                    for img in &reps {
                        let e = encode_image_all(img, is_16bit, codec, &p1).unwrap();
                        acc ^= e.wire_bytes as u64;
                    }
                    acc
                }),
            });
        }

        let mut grp_meta: Vec<(&str, usize, usize, String, String)> = Vec::new();
        for &grp in group_order {
            let grp_encs: Vec<Arc<EncodedImgStrips>> = images
                .iter()
                .zip(encoded.iter())
                .filter(|(i, _)| i.group == grp)
                .map(|(_, e)| Arc::clone(e))
                .collect();
            if grp_encs.is_empty() {
                continue;
            }
            let grp_px: usize = grp_encs.iter().map(|e| e.w * e.h).sum();
            let grp_wire: usize = grp_encs.iter().map(|e| e.wire_bytes).sum();
            let grp_max_bytes = grp_encs
                .iter()
                .map(|e| e.w * e.h * bpp_bytes)
                .max()
                .unwrap_or(0);

            let lbl_1t = format!("d-img/{tag}/dec1t/{arm_name}/{grp}");
            let lbl_8t = format!("d-img/{tag}/dec8t/{arm_name}/{grp}");
            grp_meta.push((grp, grp_px, grp_wire, lbl_1t.clone(), lbl_8t.clone()));

            let e1 = grp_encs.clone();
            let mut b1 = vec![0u8; grp_max_bytes];
            let mut ws1 = StripWorker::new();
            jobs.push(BenchJob {
                label: lbl_1t,
                elements: grp_px as u64,
                rounds: 5,
                target_ms: 2,
                warmup_ms: 5,
                max_wall_s: 30,
                f: Box::new(move || {
                    let mut acc = 0u64;
                    for e in &e1 {
                        let n = e.w * e.h * bpp_bytes;
                        decode_image_1t(e, codec, &mut b1[..n], &mut ws1);
                        acc ^= u64::from(b1[0]) ^ u64::from(b1[n - 1]);
                    }
                    acc
                }),
            });

            let e8 = grp_encs;
            let mut b8 = vec![0u8; grp_max_bytes];
            let p8 = Arc::clone(pool);
            jobs.push(BenchJob {
                label: lbl_8t,
                elements: grp_px as u64,
                rounds: 5,
                target_ms: 2,
                warmup_ms: 5,
                max_wall_s: 30,
                f: Box::new(move || {
                    let mut acc = 0u64;
                    for e in &e8 {
                        let n = e.w * e.h * bpp_bytes;
                        decode_image_8t(e, codec, &mut b8[..n], &p8);
                        acc ^= u64::from(b8[0]) ^ u64::from(b8[n - 1]);
                    }
                    acc
                }),
            });
        }

        let timings = run_bench_batch(jobs);
        let enc_ms = timings[&enc_label].max(1e-6);
        let encode_1t_mp_s = rep_mp / (enc_ms / 1e3);

        let mut group_metrics = Vec::with_capacity(grp_meta.len());
        let mut sum_1t_ms = 0.0f64;
        let mut sum_8t_ms = 0.0f64;
        for (grp, grp_px, grp_wire, lbl_1t, lbl_8t) in grp_meta {
            let grp_mp = grp_px as f64 / 1e6;
            let ms_1t = timings[&lbl_1t].max(1e-6);
            let ms_8t = timings[&lbl_8t].max(1e-6);
            sum_1t_ms += ms_1t;
            sum_8t_ms += ms_8t;
            group_metrics.push(ImgGroupMetrics {
                group: grp.into(),
                total_mp: grp_mp,
                wire_bytes: grp_wire,
                bpp: (grp_wire as f64 * 8.0) / (grp_px as f64),
                decode_1t_ms: ms_1t,
                decode_8t_ms: ms_8t,
                mp_s_1t: grp_mp / (ms_1t / 1e3),
                mp_s_8t: grp_mp / (ms_8t / 1e3),
            });
        }

        let total_wire: usize = per_img.iter().map(|i| i.wire_bytes).sum();
        let bpp = (total_wire as f64 * 8.0) / (total_px as f64);
        let decode_1t_mp_s = total_mp / (sum_1t_ms / 1e3);
        let decode_8t_mp_s = total_mp / (sum_8t_ms / 1e3);

        eprintln!(
            "  [{tag}] {:24} [{:13}] | {:6.2} MB ({:5.2} bpp) | enc1t {:6.1} | dec 1t {:6.1} / 8t {:7.1} MP/s",
            arm_name,
            codec.safety(),
            total_wire as f64 / 1e6,
            bpp,
            encode_1t_mp_s,
            decode_1t_mp_s,
            decode_8t_mp_s
        );

        out_arms.push(ImgArmSummary {
            arm: arm_name.into(),
            family: codec.family().into(),
            safety: codec.safety().into(),
            total_mp,
            wire_bytes: total_wire,
            bpp,
            encode_1t_mp_s,
            decode_1t_mp_s,
            decode_8t_mp_s,
            groups: group_metrics,
            images: per_img,
        });
    }
    Ok(out_arms)
}

pub fn run_phase_d_img(corpus_root: &Path, out_json: &Path) -> Result<(), BoxErr> {
    let m8: Vec<ImgManifestEntry> = serde_json::from_str(&fs::read_to_string(
        corpus_root.join("images_rgb8_manifest.json"),
    )?)?;
    let m16: Vec<ImgManifestEntry> = serde_json::from_str(&fs::read_to_string(
        corpus_root.join("images_rgb16_manifest.json"),
    )?)?;

    let mut rgb8_imgs = Vec::with_capacity(m8.len());
    let mut rgb8_digests = Vec::with_capacity(m8.len());
    for e in &m8 {
        let (w, h, bytes) = load_png_rgb8(&corpus_root.join("images-rgb8").join(&e.file))?;
        assert_eq!((w, h), (e.w, e.h));
        let dig = xxh3_hex(&bytes);
        rgb8_digests.push((e.id.clone(), w, h, dig.clone()));
        rgb8_imgs.push(LoadedImage {
            id: e.id.clone(),
            group: e.group.clone(),
            w,
            h,
            bytes: Arc::new(bytes),
            digest: dig,
        });
    }

    let mut rgb16_imgs = Vec::with_capacity(m16.len());
    let mut rgb16_digests = Vec::with_capacity(m16.len());
    for e in &m16 {
        let (w, h, bytes) = load_png_rgb16_le(&corpus_root.join("images-rgb16").join(&e.file))?;
        assert_eq!((w, h), (e.w, e.h));
        let dig = xxh3_hex(&bytes);
        rgb16_digests.push((e.id.clone(), w, h, dig.clone()));
        rgb16_imgs.push(LoadedImage {
            id: e.id.clone(),
            group: e.group.clone(),
            w,
            h,
            bytes: Arc::new(bytes),
            digest: dig,
        });
    }

    let tier_str = safe_minlz::Decoder::new().active_tier();
    eprintln!(
        "Phase D Images: loaded {} RGB8 ({:.1} MP) + {} RGB16 HDR ({:.1} MP), safe_minlz tier = {}",
        rgb8_imgs.len(),
        rgb8_imgs.iter().map(|i| (i.w * i.h) as f64).sum::<f64>() / 1e6,
        rgb16_imgs.len(),
        rgb16_imgs.iter().map(|i| (i.w * i.h) as f64).sum::<f64>() / 1e6,
        tier_str
    );

    let pool8 = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap(),
    );

    let rgb8_arm_list: Vec<(&str, ImgTierCodec)> = vec![
        // All 5 MinLZ SIMD levels (pure-safe safe_minlz)
        (
            "minlz-simd-xfast",
            ImgTierCodec::MinlzSafe(minlz::Level::SuperFastSimd),
        ),
        (
            "minlz-simd-1",
            ImgTierCodec::MinlzSafe(minlz::Level::FastestSimd),
        ),
        (
            "minlz-simd-2",
            ImgTierCodec::MinlzSafe(minlz::Level::BalancedSimd),
        ),
        (
            "minlz-simd-3",
            ImgTierCodec::MinlzSafe(minlz::Level::SmallestSimd),
        ),
        (
            "minlz-simd-ultra",
            ImgTierCodec::MinlzSafe(minlz::Level::UltraSimd),
        ),
        // All 3 explicit SIMD+Delta levels (pure-safe safe_minlz)
        (
            "minlz-simd-xfast-d",
            ImgTierCodec::MinlzSafe(minlz::Level::SuperFastSimdDelta),
        ),
        (
            "minlz-simd-1-d",
            ImgTierCodec::MinlzSafe(minlz::Level::FastestSimdDelta),
        ),
        (
            "minlz-simd-2-d",
            ImgTierCodec::MinlzSafe(minlz::Level::BalancedSimdDelta),
        ),
        // All 5 MinLZ Classic levels (pure-safe safe_minlz)
        (
            "minlz-c-xfast",
            ImgTierCodec::MinlzSafe(minlz::Level::SuperFast),
        ),
        ("minlz-c-1", ImgTierCodec::MinlzSafe(minlz::Level::Fastest)),
        ("minlz-c-2", ImgTierCodec::MinlzSafe(minlz::Level::Balanced)),
        ("minlz-c-3", ImgTierCodec::MinlzSafe(minlz::Level::Smallest)),
        (
            "minlz-c-ultra",
            ImgTierCodec::MinlzSafe(minlz::Level::Ultra),
        ),
        // Strip-Adaptive Classic/SIMD across all 5 SIMD tiers (pure-safe)
        (
            "safe-minlz-adapt-xfast",
            ImgTierCodec::MinlzAdapt(minlz::Level::SuperFastSimd),
        ),
        (
            "safe-minlz-adapt-1",
            ImgTierCodec::MinlzAdapt(minlz::Level::FastestSimd),
        ),
        (
            "safe-minlz-adapt-2",
            ImgTierCodec::MinlzAdapt(minlz::Level::BalancedSimd),
        ),
        (
            "safe-minlz-adapt-3",
            ImgTierCodec::MinlzAdapt(minlz::Level::SmallestSimd),
        ),
        (
            "safe-minlz-adapt-ultra",
            ImgTierCodec::MinlzAdapt(minlz::Level::UltraSimd),
        ),
        // Upstream unsafe MinLZ parity anchors across all 5 SIMD levels
        (
            "minlz-simd-xfast-unsafe",
            ImgTierCodec::MinlzUnsafe(minlz::Level::SuperFastSimd),
        ),
        (
            "minlz-simd-1-unsafe",
            ImgTierCodec::MinlzUnsafe(minlz::Level::FastestSimd),
        ),
        (
            "minlz-simd-2-unsafe",
            ImgTierCodec::MinlzUnsafe(minlz::Level::BalancedSimd),
        ),
        (
            "minlz-simd-3-unsafe",
            ImgTierCodec::MinlzUnsafe(minlz::Level::SmallestSimd),
        ),
        (
            "minlz-simd-ultra-unsafe",
            ImgTierCodec::MinlzUnsafe(minlz::Level::UltraSimd),
        ),
        // reference_codec (Light, Heavy, Entropy)
        (
            "ref-L1",
            ImgTierCodec::Ref(reference_codec::CompressionMode::LightFast),
        ),
        (
            "ref-L3",
            ImgTierCodec::Ref(reference_codec::CompressionMode::LightBalanced),
        ),
        (
            "ref-L5",
            ImgTierCodec::Ref(reference_codec::CompressionMode::LightOptimal),
        ),
        (
            "ref-L6",
            ImgTierCodec::Ref(reference_codec::CompressionMode::HeavyOptimal),
        ),
        (
            "ref-L11",
            ImgTierCodec::Ref(reference_codec::CompressionMode::EntropyFast),
        ),
        (
            "ref-L12",
            ImgTierCodec::Ref(reference_codec::CompressionMode::EntropyBalanced),
        ),
        (
            "ref-L13",
            ImgTierCodec::Ref(reference_codec::CompressionMode::EntropyOptimal),
        ),
        // zenzstd 0.2.1 / zenflate / lz4_flex / qoi
        ("zenzstd-m5", ImgTierCodec::ZenZstd(-5)),
        ("zenzstd-m3", ImgTierCodec::ZenZstd(-3)),
        ("zenzstd-1", ImgTierCodec::ZenZstd(1)),
        ("zenzstd-3", ImgTierCodec::ZenZstd(3)),
        ("zenzstd-9", ImgTierCodec::ZenZstd(9)),
        ("zenflate-1", ImgTierCodec::ZenFlate(1)),
        ("zenflate-6", ImgTierCodec::ZenFlate(6)),
        ("lz4-flex", ImgTierCodec::Lz4Flex),
        ("qoi-32r", ImgTierCodec::Qoi32),
        // End-to-end IMI V4 baselines + integrated FastLz V4 tiers
        (
            "v4-default-e1",
            ImgTierCodec::ImiV4 {
                effort: 1.0,
                rans_v1_only: false,
                fast_lz: None,
            },
        ),
        (
            "v4-rans-v1-e5",
            ImgTierCodec::ImiV4 {
                effort: 5.0,
                rans_v1_only: true,
                fast_lz: None,
            },
        ),
        (
            "v4-default-e5",
            ImgTierCodec::ImiV4 {
                effort: 5.0,
                rans_v1_only: false,
                fast_lz: None,
            },
        ),
        (
            "v4-fastlz-ultrafast",
            ImgTierCodec::ImiV4 {
                effort: 1.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::UltraFast),
            },
        ),
        (
            "v4-fastlz-light",
            ImgTierCodec::ImiV4 {
                effort: 3.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::Light),
            },
        ),
        (
            "v4-fastlz-heavy",
            ImgTierCodec::ImiV4 {
                effort: 6.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::Heavy),
            },
        ),
        (
            "v4-fastlz-compact-fast",
            ImgTierCodec::ImiV4 {
                effort: 5.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::CompactFast),
            },
        ),
        (
            "v4-fastlz-compact",
            ImgTierCodec::ImiV4 {
                effort: 8.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::Compact),
            },
        ),
    ];

    let rgb8_groups = [
        "photo",
        "clic-2k",
        "small-512",
        "render-art",
        "doc-scan",
        "screenshot-ui",
        "graphic-ai",
    ];
    // 1 compact representative image per category (~12.0 MP total) for fast, exact zenbench 1t encode
    let rgb8_enc_reps = [
        "clic25-1",
        "cid512-1",
        "small-graph",
        "museum-aic",
        "ui-terminal",
        "ai-illus",
    ];
    let arm_filter: Option<Vec<String>> = std::env::var("PHASE_D_ONLY")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());
    let rgb8_arm_list: Vec<(&str, ImgTierCodec)> = match &arm_filter {
        Some(prefixes) => rgb8_arm_list
            .into_iter()
            .filter(|(name, _)| prefixes.iter().any(|p| name.starts_with(p)))
            .collect(),
        None => rgb8_arm_list,
    };

    let rgb8_arms = bench_image_suite(
        "rgb8",
        &rgb8_imgs,
        false,
        &rgb8_groups,
        &rgb8_enc_reps,
        &rgb8_arm_list,
        &pool8,
    )?;

    let rgb16_arm_list: Vec<(&str, ImgTierCodec)> = vec![
        (
            "minlz-simd-xfast",
            ImgTierCodec::MinlzSafe(minlz::Level::SuperFastSimd),
        ),
        (
            "minlz-simd-1",
            ImgTierCodec::MinlzSafe(minlz::Level::FastestSimd),
        ),
        (
            "minlz-simd-2",
            ImgTierCodec::MinlzSafe(minlz::Level::BalancedSimd),
        ),
        (
            "minlz-simd-3",
            ImgTierCodec::MinlzSafe(minlz::Level::SmallestSimd),
        ),
        (
            "minlz-simd-ultra",
            ImgTierCodec::MinlzSafe(minlz::Level::UltraSimd),
        ),
        (
            "minlz-simd-xfast-d",
            ImgTierCodec::MinlzSafe(minlz::Level::SuperFastSimdDelta),
        ),
        (
            "minlz-simd-1-d",
            ImgTierCodec::MinlzSafe(minlz::Level::FastestSimdDelta),
        ),
        (
            "minlz-simd-2-d",
            ImgTierCodec::MinlzSafe(minlz::Level::BalancedSimdDelta),
        ),
        ("minlz-c-1", ImgTierCodec::MinlzSafe(minlz::Level::Fastest)),
        ("minlz-c-3", ImgTierCodec::MinlzSafe(minlz::Level::Smallest)),
        (
            "ref-L1",
            ImgTierCodec::Ref(reference_codec::CompressionMode::LightFast),
        ),
        (
            "ref-L5",
            ImgTierCodec::Ref(reference_codec::CompressionMode::LightOptimal),
        ),
        (
            "ref-L6",
            ImgTierCodec::Ref(reference_codec::CompressionMode::HeavyOptimal),
        ),
        (
            "ref-L11",
            ImgTierCodec::Ref(reference_codec::CompressionMode::EntropyFast),
        ),
        (
            "ref-L13",
            ImgTierCodec::Ref(reference_codec::CompressionMode::EntropyOptimal),
        ),
        // zenzstd 0.2.1 (negative fast levels fixed)
        ("zenzstd-m3", ImgTierCodec::ZenZstd(-3)),
        ("zenzstd-1", ImgTierCodec::ZenZstd(1)),
        ("zenzstd-3", ImgTierCodec::ZenZstd(3)),
        ("zenflate-1", ImgTierCodec::ZenFlate(1)),
        ("zenflate-6", ImgTierCodec::ZenFlate(6)),
        ("lz4-flex", ImgTierCodec::Lz4Flex),
        (
            "v4-default-e1",
            ImgTierCodec::ImiV4 {
                effort: 1.0,
                rans_v1_only: false,
                fast_lz: None,
            },
        ),
        (
            "v4-rans-v1-e5",
            ImgTierCodec::ImiV4 {
                effort: 5.0,
                rans_v1_only: true,
                fast_lz: None,
            },
        ),
        (
            "v4-default-e5",
            ImgTierCodec::ImiV4 {
                effort: 5.0,
                rans_v1_only: false,
                fast_lz: None,
            },
        ),
        (
            "v4-fastlz-ultrafast",
            ImgTierCodec::ImiV4 {
                effort: 1.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::UltraFast),
            },
        ),
        (
            "v4-fastlz-light",
            ImgTierCodec::ImiV4 {
                effort: 3.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::Light),
            },
        ),
        (
            "v4-fastlz-heavy",
            ImgTierCodec::ImiV4 {
                effort: 6.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::Heavy),
            },
        ),
        (
            "v4-fastlz-compact-fast",
            ImgTierCodec::ImiV4 {
                effort: 5.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::CompactFast),
            },
        ),
        (
            "v4-fastlz-compact",
            ImgTierCodec::ImiV4 {
                effort: 8.0,
                rans_v1_only: false,
                fast_lz: Some(imij::FastLzPreset::Compact),
            },
        ),
    ];

    let rgb16_arm_list: Vec<(&str, ImgTierCodec)> = match &arm_filter {
        Some(prefixes) => rgb16_arm_list
            .into_iter()
            .filter(|(name, _)| prefixes.iter().any(|p| name.starts_with(p)))
            .collect(),
        None => rgb16_arm_list,
    };

    let rgb16_arms = bench_image_suite(
        "rgb16",
        &rgb16_imgs,
        true,
        &["hdr-camera"],
        &["hdr-interior-1"],
        &rgb16_arm_list,
        &pool8,
    )?;

    let report = PhaseDImgReport {
        safe_minlz_tier: tier_str.into(),
        rgb8_digests,
        rgb16_digests,
        rgb8_arms,
        rgb16_arms,
    };
    if let Some(p) = out_json.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_json, serde_json::to_string_pretty(&report)?)?;
    eprintln!("Wrote Phase D Image report to {}", out_json.display());
    Ok(())
}
