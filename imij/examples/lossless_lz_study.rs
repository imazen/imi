//! Reproducible V4 RGB8 lossless LZ comparison on a packed `pixels` witness
//! with a sibling `size` file containing width and height.
#![forbid(unsafe_code)]

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(feature = "lab-zstd")]
use imij::lab::{
    LosslessLzProbe, LosslessLzProbeArm, LosslessLzProbeScratch, RansCtxConfig, ZstdFilter,
    encode_lossless_hybrid_rans_ctx_zstd, encode_lossless_hybrid_zstd, encode_lossless_lz_zstd,
    encode_lossless_rans_ctx, encode_lossless_zstd_filter,
};
use imij::lab::{LzDistance, LzOptions, encode_lossless_lz};
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};
use xxhash_rust::xxh3::xxh3_128;
use zenbench::prelude::*;

const CACHE: u8 = 1;
const PALETTE: u8 = 2;
const PRED: u8 = 4;
const GREEN: u8 = 8;
const CROSS: u8 = 16;
const SPATIAL: u8 = 32;
const ALL: u8 = CACHE | PALETTE | PRED | GREEN | CROSS | SPATIAL;
const ROUNDS: usize = 24;

fn cases() -> impl Iterator<Item = (String, LzOptions)> {
    use LzDistance::{Linear, Off, TwoDimensional as Spatial};
    [
        ("literals", Off, 0),
        ("linear", Linear, 0),
        ("2d", Spatial, 0),
        ("no-copies", Off, ALL),
        ("linear-full", Linear, ALL),
        ("full", Spatial, ALL),
        ("no-cache", Spatial, ALL ^ CACHE),
        ("no-palette", Spatial, ALL ^ PALETTE),
        ("no-prediction", Spatial, ALL ^ PRED),
        ("no-green", Spatial, ALL ^ GREEN),
        ("no-cross", Spatial, ALL ^ CROSS),
        ("no-spatial-models", Spatial, ALL ^ SPATIAL),
        ("linear-no-cache", Linear, ALL ^ CACHE),
        ("no-color", Spatial, ALL ^ (GREEN | CROSS)),
        ("cache-only", Spatial, CACHE),
        ("palette-only", Spatial, PALETTE),
        ("prediction-only", Spatial, PRED),
        ("green-only", Spatial, GREEN),
        ("cross-only", Spatial, CROSS),
        ("spatial-only", Spatial, SPATIAL),
    ]
    .into_iter()
    .flat_map(|(name, distance, mask)| {
        [false, true].into_iter().map(move |ans| {
            let label = if ans { "ans" } else { "huff" };
            (format!("{label}-{name}"), options(distance, mask, ans))
        })
    })
}

fn options(distance: LzDistance, mask: u8, ans: bool) -> LzOptions {
    LzOptions {
        distance,
        cache: mask & CACHE != 0,
        palette: mask & PALETTE != 0,
        prediction: mask & PRED != 0,
        subtract_green: mask & GREEN != 0,
        cross_color: mask & CROSS != 0,
        spatial_models: mask & SPATIAL != 0,
        ans,
    }
}

#[cfg(feature = "lab-zstd")]
fn zstd_cases() -> impl Iterator<Item = (String, LzOptions, i32)> {
    use LzDistance::{Linear, Off, TwoDimensional as Spatial};
    [
        ("planes", Off, 0, 1),
        ("planes", Off, 0, 15),
        ("green", Off, GREEN, 1),
        ("pred", Off, ALL ^ CACHE, 15),
        ("linear", Linear, ALL, 1),
        ("linear", Linear, ALL, 15),
        ("2d", Spatial, ALL, 1),
        ("2d", Spatial, ALL, 15),
        ("2d-no-cache", Spatial, ALL ^ CACHE, 15),
        ("2d-cross", Spatial, CROSS, 15),
    ]
    .into_iter()
    .map(|(name, distance, mask, level)| {
        (
            format!("zstd-{name}-l{level}"),
            options(distance, mask, false),
            level,
        )
    })
}

#[cfg(feature = "lab-zstd")]
fn zstd_filter_cases() -> impl Iterator<Item = (String, ZstdFilter, i32)> {
    use ZstdFilter::*;
    [
        ("raw", RawPlanes, 1),
        ("raw", RawPlanes, 15),
        ("pal-byte", PaletteByte, 1),
        ("pal-byte", PaletteByte, 15),
        ("pal-pack", PalettePacked, 1),
        ("pal-pack", PalettePacked, 15),
        ("pal-xor", PaletteRowXor, 15),
        ("pal-mix", PaletteSortedRowMix, 15),
        ("up", UpPlanes, 1),
        ("up", UpPlanes, 15),
        ("up-all", UpAllPlanes, 15),
        ("sg", SubtractGreenPlanes, 1),
        ("sg", SubtractGreenPlanes, 15),
        ("sg-up", SubtractGreenUpPlanes, 1),
        ("sg-up", SubtractGreenUpPlanes, 15),
        ("sg-sub", SubtractGreenSubPlanes, 1),
        ("sg-sub", SubtractGreenSubPlanes, 15),
        ("sg-grad", SubtractGreenGradPlanes, 1),
        ("sg-grad", SubtractGreenGradPlanes, 15),
        ("sg-rowmix", SubtractGreenRowMixPlanes, 1),
        ("sg-rowmix", SubtractGreenRowMixPlanes, 15),
        ("cross-rowmix", CrossColorRowMixPlanes, 15),
        ("packed", PackedRowMix, 15),
        ("rowint", RowInterleavedRowMix, 15),
        ("all3-nosub", AutoNoSub, 1),
        ("all3-nosub", AutoNoSub, 15),
        ("all3", AutoAll, 1),
        ("all3", AutoAll, 15),
        ("v2-all", AutoV2All, 1),
        ("v2-all", AutoV2All, 3),
        ("v2-all", AutoV2All, 6),
        ("v2-all", AutoV2All, 15),
        ("v2-fast", AutoV2Fast, 1),
        ("v2-fast", AutoV2Fast, 3),
        ("v2-fast", AutoV2Fast, 6),
        ("v2-fast", AutoV2Fast, 15),
        ("paeth", PaethRowMix, 15),
        ("block2d", Block2D, 15),
        ("v3-all", AutoV3All, 15),
        ("v3-fast", AutoV3Fast, 6),
        ("v3-fast", AutoV3Fast, 15),
    ]
    .into_iter()
    .map(|(name, filter, level)| (format!("zf-{name}-l{level}"), filter, level))
}

#[cfg(feature = "lab-zstd")]
fn hybrid_cases() -> impl Iterator<Item = (String, ZstdFilter, i32, u32)> {
    use ZstdFilter::*;
    [
        ("hybrid-v2-all-l15", AutoV2All, 15, 1000u32),
        ("hybrid-v2-fast-l15", AutoV2Fast, 15, 1000),
        ("hybrid-v2-fast-l6", AutoV2Fast, 6, 1000),
        ("hybrid-v2-fast-l3", AutoV2Fast, 3, 1000),
        ("hybrid-v2-b102-l15", AutoV2Fast, 15, 1020),
        ("hybrid-v3-all-l15", AutoV3All, 15, 1000),
        ("hybrid-v3-fast-l15", AutoV3Fast, 15, 1000),
        ("hybrid-v3-fast-l6", AutoV3Fast, 6, 1000),
        ("hybrid-v3-b102-l15", AutoV3Fast, 15, 1020),
    ]
    .into_iter()
    .map(|(name, filter, level, bias)| (name.to_string(), filter, level, bias))
}

#[cfg(feature = "lab-zstd")]
fn rans_ctx_cases() -> impl Iterator<Item = (String, RansCtxConfig, Option<(ZstdFilter, i32)>)> {
    [
        ("rans-v2-compact", RansCtxConfig::l1_compact(), None),
        ("rans-v2-balanced", RansCtxConfig::l1_balanced(), None),
        ("rans-v2-max", RansCtxConfig::max_ratio(), None),
        (
            "hybrid-v4-compact-l15",
            RansCtxConfig::l1_compact(),
            Some((ZstdFilter::AutoV3Fast, 15)),
        ),
        (
            "hybrid-v4-balanced-l15",
            RansCtxConfig::l1_balanced(),
            Some((ZstdFilter::AutoV3Fast, 15)),
        ),
        (
            "hybrid-v4-max-l15",
            RansCtxConfig::max_ratio(),
            Some((ZstdFilter::AutoV3Fast, 15)),
        ),
    ]
    .into_iter()
    .map(|(name, cfg, z)| (name.to_string(), cfg, z))
}

fn study_group_rows(info: &ImageInfo) -> u32 {
    let kib: usize = std::env::var("IMIJ_STUDY_GROUP_KIB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    (kib * 1024 / info.row_bytes()).max(1) as u32
}

fn source(path: &Path) -> (ImageInfo, Vec<u8>) {
    let dimensions = fs::read_to_string(path.join("size")).unwrap();
    let mut dimensions = dimensions
        .split_whitespace()
        .map(|s| s.parse::<u32>().unwrap());
    let width = dimensions.next().unwrap();
    let height = dimensions.next().unwrap();
    assert!(dimensions.next().is_none());
    let pixels = fs::read(path.join("pixels")).unwrap();
    let info = ImageInfo::new(width, height, Channels::Rgb, SampleType::U8);
    assert_eq!(Some(pixels.len()), info.checked_buffer_len());
    (info, pixels)
}

fn verify(info: &ImageInfo, pixels: &[u8], bytes: &[u8], threads: usize, out: &mut [u8]) {
    out.fill(0xbd);
    let actual = imij::decode_into_threads(bytes, out, info.row_bytes(), threads).unwrap();
    assert_eq!(
        (actual.width, actual.height, actual.channels, actual.sample),
        (info.width, info.height, info.channels, info.sample)
    );
    assert_eq!(out, pixels);
}

fn prepare(source_dir: &Path, directory: &Path, threads: usize, selected: &[String]) {
    let (info, pixels) = source(source_dir);
    fs::create_dir_all(directory).unwrap();
    let meta = Metadata::default();
    let image = ImageRef::packed(&pixels, &info);
    let rows = (256 * 1024 / info.row_bytes()).max(1) as u32;
    let mut out = vec![0; pixels.len()];
    let pixel_digest = xxh3_128(&pixels);
    let mut record = |name: &str, bytes: Vec<u8>| {
        verify(&info, &pixels, &bytes, threads, &mut out);
        fs::write(directory.join(name), &bytes).unwrap();
        println!(
            "{name}\t{}\t{:032x}\t{:032x}",
            bytes.len(),
            xxh3_128(&bytes),
            pixel_digest
        );
    };
    let baseline = ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .with_threads(threads);
    if selected.is_empty() || selected.iter().any(|name| name == "imi") {
        record("imi", baseline.encode_samples(image, &meta).unwrap());
    }
    for (name, options) in cases() {
        if selected.is_empty() || selected.contains(&name) {
            record(
                &name,
                encode_lossless_lz(image, &meta, rows, threads, options).unwrap(),
            );
        }
    }
}

#[cfg(feature = "lab-zstd")]
fn prepare_zstd(source_dir: &Path, directory: &Path, threads: usize) {
    let (info, pixels) = source(source_dir);
    fs::create_dir_all(directory).unwrap();
    let image = ImageRef::packed(&pixels, &info);
    let meta = Metadata::default();
    let rows = (256 * 1024 / info.row_bytes()).max(1) as u32;
    let mut output = vec![0; pixels.len()];
    let pixel_digest = xxh3_128(&pixels);
    for (name, options, level) in zstd_cases() {
        let bytes = encode_lossless_lz_zstd(image, &meta, rows, threads, options, level).unwrap();
        verify(&info, &pixels, &bytes, threads, &mut output);
        fs::write(directory.join(&name), &bytes).unwrap();
        println!(
            "{name}\t{}\t{:032x}\t{pixel_digest:032x}",
            bytes.len(),
            xxh3_128(&bytes)
        );
    }
}

#[cfg(feature = "lab-zstd")]
fn prepare_filters(source_dir: &Path, directory: &Path, threads: usize, selected: &[String]) {
    let (info, pixels) = source(source_dir);
    fs::create_dir_all(directory).unwrap();
    let image = ImageRef::packed(&pixels, &info);
    let meta = Metadata::default();
    let rows = study_group_rows(&info);
    let mut output = vec![0; pixels.len()];
    let pixel_digest = xxh3_128(&pixels);
    let mut record = |name: &str, bytes: Vec<u8>| {
        verify(&info, &pixels, &bytes, threads, &mut output);
        fs::write(directory.join(name), &bytes).unwrap();
        println!(
            "{name}\t{}\t{:032x}\t{pixel_digest:032x}",
            bytes.len(),
            xxh3_128(&bytes)
        );
    };
    let baseline = ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .with_threads(threads);
    if selected.is_empty() || selected.iter().any(|name| name == "imi") {
        record("imi", baseline.encode_samples(image, &meta).unwrap());
    }
    for (name, filter, level) in zstd_filter_cases() {
        if selected.is_empty() || selected.contains(&name) {
            let bytes =
                encode_lossless_zstd_filter(image, &meta, rows, threads, filter, level).unwrap();
            record(&name, bytes);
        }
    }
    for (name, filter, level, bias) in hybrid_cases() {
        if selected.is_empty() || selected.contains(&name) {
            let bytes =
                encode_lossless_hybrid_zstd(image, &meta, &baseline, threads, filter, level, bias)
                    .unwrap();
            record(&name, bytes);
        }
    }
    for (name, cfg, zopt) in rans_ctx_cases() {
        if selected.is_empty() || selected.contains(&name) {
            let bytes = match zopt {
                None => encode_lossless_rans_ctx(image, &meta, cfg, threads).unwrap(),
                Some((filter, level)) => {
                    encode_lossless_hybrid_rans_ctx_zstd(image, &meta, cfg, threads, filter, level)
                        .unwrap()
                }
            };
            record(&name, bytes);
        }
    }
}

fn measure(
    source_dir: &Path,
    directory: &Path,
    threads: usize,
    result: &Path,
    selected: &[String],
) {
    let (info, pixels) = source(source_dir);
    let mut names = vec![
        ("imi".to_string(), "imi".to_string()),
        ("imi-aa".to_string(), "imi".to_string()),
    ];
    names.extend(cases().map(|(name, _)| (name.clone(), name)));
    #[cfg(feature = "lab-zstd")]
    if selected.iter().any(|name| name.starts_with("zstd-")) {
        names.extend(zstd_cases().map(|(name, _, _)| (name.clone(), name)));
    }
    #[cfg(feature = "lab-zstd")]
    if selected.iter().any(|name| name.starts_with("zf-")) {
        names.extend(zstd_filter_cases().map(|(name, _, _)| (name.clone(), name)));
    }
    #[cfg(feature = "lab-zstd")]
    if selected.iter().any(|name| name.starts_with("hybrid-")) {
        names.extend(hybrid_cases().map(|(name, _, _, _)| (name.clone(), name)));
    }
    // Also allow measuring any custom packet filename passed in `selected` (e.g. group-size sweeps).
    for s in selected {
        if !names.iter().any(|(n, _)| n == s) && directory.join(s).is_file() {
            names.push((s.clone(), s.clone()));
        }
    }
    names.retain(|(name, _)| {
        name.starts_with("imi") || selected.is_empty() || selected.contains(name)
    });
    let mut out = vec![0; pixels.len()];
    let inputs: Vec<_> = names
        .into_iter()
        .map(|(label, path)| {
            let bytes = fs::read(directory.join(path)).unwrap();
            verify(&info, &pixels, &bytes, threads, &mut out);
            (label, bytes)
        })
        .collect();
    let stride = info.row_bytes();
    let output = Arc::new(Mutex::new(out));
    let report = zenbench::run_gated(GateConfig::disabled(), |suite| {
        suite.group(format!("{threads}t"), |group| {
            group
                .config()
                .min_rounds(ROUNDS)
                .max_rounds(ROUNDS)
                .max_time(Duration::from_secs(600))
                .max_wall_time(Duration::from_secs(600))
                .auto_rounds(false)
                .warmup_time(Duration::from_millis(8))
                .sample_target_ns(2_000_000)
                .min_sample_ns(0)
                .cache_firewall(false);
            for (name, bytes) in inputs {
                let output = Arc::clone(&output);
                group.bench(name, move |bench| {
                    let mut output = output.lock().unwrap();
                    bench.iter(|| {
                        imij::decode_into_threads(
                            black_box(&bytes),
                            black_box(output.as_mut_slice()),
                            stride,
                            threads,
                        )
                        .unwrap();
                        black_box(&output);
                    });
                });
            }
        });
    });
    report.save(result).unwrap();
    assert!(!report.incomplete && !report.unreliable);
    assert_eq!(report.comparisons.len(), 1);
    let comparison = &report.comparisons[0];
    assert_eq!(
        comparison.completed_rounds, ROUNDS,
        "incomplete timing group"
    );
    assert!(comparison.benchmarks.iter().all(|b| b.summary.n == ROUNDS));
}

#[cfg(feature = "lab-zstd")]
fn freeze(source_dir: &Path, result: &Path) {
    use LosslessLzProbeArm::{Ans, Huffman, LinearZstd15, Zstd1, Zstd15};
    let (info, pixels) = source(source_dir);
    let rows = (256 * 1024 / info.row_bytes()).max(1);
    let probe = LosslessLzProbe::freeze(
        ImageRef::packed(&pixels, &info),
        rows,
        options(LzDistance::TwoDimensional, ALL, false),
    )
    .unwrap();
    let coders = [
        ("huff", Huffman),
        ("ans", Ans),
        ("zstd-l1", Zstd1),
        ("zstd-l15", Zstd15),
        ("linear-zstd-l15", LinearZstd15),
    ];
    let mut output = vec![0; pixels.len()];
    let mut scratch = LosslessLzProbeScratch::default();
    for (name, arm) in coders {
        probe.recover(arm, &mut scratch, true).unwrap();
        for replay in [false, true] {
            output.fill(0xbd);
            probe
                .reconstruct(arm, replay, &mut scratch, &mut output)
                .unwrap();
            assert_eq!(output, pixels, "{name} replay={replay}");
        }
        let (bytes, digest) = probe.identity(arm);
        println!("{name}\t{bytes}\t{digest:032x}\t{:032x}", xxh3_128(&pixels));
    }
    let probe = Arc::new(probe);
    let extent = output.len();
    let report = zenbench::run_gated(GateConfig::disabled(), |suite| {
        suite.group("frozen-1t", |group| {
            group
                .config()
                .min_rounds(ROUNDS)
                .max_rounds(ROUNDS)
                .auto_rounds(false)
                .max_time(Duration::from_secs(600))
                .max_wall_time(Duration::from_secs(600))
                .min_sample_ns(0)
                .sample_target_ns(2_000_000)
                .warmup_time(Duration::from_millis(8))
                .cache_firewall(false);
            for (name, arm) in coders {
                let probe = Arc::clone(&probe);
                group.bench(format!("recover-{name}"), move |b| {
                    let mut scratch = LosslessLzProbeScratch::default();
                    b.iter(|| probe.recover(arm, black_box(&mut scratch), false).unwrap());
                });
            }
            for (name, arm, replay) in [
                ("replay-2d", Zstd15, true),
                ("replay-2d-aa", Zstd15, true),
                ("replay-linear", LinearZstd15, true),
                ("decode-2d", Zstd15, false),
                ("decode-linear", LinearZstd15, false),
            ] {
                let probe = Arc::clone(&probe);
                group.bench(name, move |b| {
                    let mut scratch = LosslessLzProbeScratch::default();
                    let mut output = vec![0; extent];
                    b.iter(|| {
                        probe
                            .reconstruct(arm, replay, &mut scratch, black_box(&mut output))
                            .unwrap();
                        black_box(&output);
                    });
                });
            }
        });
    });
    report.save(result).unwrap();
    assert!(!report.incomplete && !report.unreliable);
    let comparison = &report.comparisons[0];
    assert_eq!(comparison.completed_rounds, ROUNDS);
    assert!(comparison.benchmarks.iter().all(|b| b.summary.n == ROUNDS));
}

fn profile(source_dir: &Path, directory: &Path, threads: usize, variant: &str, iterations: usize) {
    let (info, pixels) = source(source_dir);
    let bytes = fs::read(directory.join(variant)).unwrap();
    let stride = info.row_bytes();
    let mut out = vec![0; pixels.len()];
    verify(&info, &pixels, &bytes, threads, &mut out);
    for _ in 0..iterations {
        imij::decode_into_threads(black_box(&bytes), black_box(&mut out), stride, threads).unwrap();
        black_box(&out);
    }
}

#[cfg(feature = "lab-zstd")]
fn measure_encode(source_dir: &Path, result: &Path, selected: &[String]) {
    let (info, pixels) = source(source_dir);
    let rows = study_group_rows(&info);
    enum Encoding {
        Ordinary,
        Native(LzOptions),
        Zstd(LzOptions, i32),
        ZstdFilter(ZstdFilter, i32),
        Hybrid(ZstdFilter, i32, u32),
    }
    let info = Arc::new(info);
    let pixels = Arc::new(pixels);
    let report = zenbench::run_gated(GateConfig::disabled(), |suite| {
        suite.group("encode-1t", |group| {
            group
                .config()
                .min_rounds(3)
                .max_rounds(3)
                .auto_rounds(false)
                .max_time(Duration::from_secs(600))
                .max_wall_time(Duration::from_secs(600))
                .sample_target_ns(2_000_000)
                .min_sample_ns(0)
                .cache_firewall(false);
            for name in selected {
                let encoding = if name == "imi" {
                    Encoding::Ordinary
                } else if let Some((_, options)) = cases().find(|(id, _)| id == name) {
                    Encoding::Native(options)
                } else if let Some((_, options, level)) = zstd_cases().find(|(id, ..)| id == name) {
                    Encoding::Zstd(options, level)
                } else if let Some((_, filter, level, bias)) =
                    hybrid_cases().find(|(id, ..)| id == name)
                {
                    Encoding::Hybrid(filter, level, bias)
                } else {
                    let (_, filter, level) =
                        zstd_filter_cases().find(|(id, ..)| id == name).unwrap();
                    Encoding::ZstdFilter(filter, level)
                };
                let info = Arc::clone(&info);
                let pixels = Arc::clone(&pixels);
                group.bench(name.clone(), move |b| {
                    let image = ImageRef::packed(&pixels, &info);
                    let meta = Metadata::default();
                    let baseline = ImiEncoderConfig::lossless()
                        .with_effort(7.5)
                        .with_threads(1);
                    b.iter(|| {
                        let image = black_box(image);
                        black_box(
                            match encoding {
                                Encoding::Ordinary => baseline.encode_samples(image, &meta),
                                Encoding::Native(options) => {
                                    encode_lossless_lz(image, &meta, rows, 1, options)
                                }
                                Encoding::Zstd(options, level) => {
                                    encode_lossless_lz_zstd(image, &meta, rows, 1, options, level)
                                }
                                Encoding::ZstdFilter(filter, level) => encode_lossless_zstd_filter(
                                    image, &meta, rows, 1, filter, level,
                                ),
                                Encoding::Hybrid(filter, level, bias) => {
                                    encode_lossless_hybrid_zstd(
                                        image, &meta, &baseline, 1, filter, level, bias,
                                    )
                                }
                            }
                            .unwrap(),
                        )
                    });
                });
            }
        });
    });
    report.save(result).unwrap();
    assert!(!report.incomplete && !report.unreliable);
    let comparison = &report.comparisons[0];
    assert_eq!(comparison.completed_rounds, 3);
    assert!(comparison.benchmarks.iter().all(|b| b.summary.n == 3));
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = |i: usize| Path::new(&args[i]);
    let threads = args[4].parse().unwrap();
    match args[1].as_str() {
        "prepare" => prepare(path(2), path(3), threads, &args[5..]),
        #[cfg(feature = "lab-zstd")]
        "prepare-zstd" => prepare_zstd(path(2), path(3), threads),
        #[cfg(feature = "lab-zstd")]
        "prepare-filters" => prepare_filters(path(2), path(3), threads, &args[5..]),
        #[cfg(feature = "lab-zstd")]
        "freeze" => {
            assert_eq!(threads, 1);
            freeze(path(2), path(5));
        }
        "profile" => profile(
            path(2),
            path(3),
            threads,
            &args[5],
            args[6].parse().unwrap(),
        ),
        "measure" => measure(path(2), path(3), threads, path(5), &args[6..]),
        #[cfg(feature = "lab-zstd")]
        "measure-encode" => {
            assert_eq!(threads, 1);
            measure_encode(path(2), path(5), &args[6..]);
        }
        _ => panic!(
            "prepare[-zstd] <source-dir> <variants-dir> <threads> [variants...] or measure <source-dir> <variants-dir> <threads> <result.json> [variants...]"
        ),
    }
}
