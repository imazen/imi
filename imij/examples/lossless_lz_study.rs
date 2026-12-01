//! Reproducible V4 RGB8 lossless LZ comparison on a packed `pixels` witness
//! with a sibling `size` file containing width and height.
#![forbid(unsafe_code)]

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(feature = "lab-zstd")]
use imij::lab::encode_lossless_lz_zstd;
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

fn prepare(source_dir: &Path, directory: &Path, threads: usize) {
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
    record("imi", baseline.encode_samples(image, &meta).unwrap());
    for (name, options) in cases() {
        record(
            &name,
            encode_lossless_lz(image, &meta, rows, threads, options).unwrap(),
        );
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

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = |i: usize| Path::new(&args[i]);
    let threads = args[4].parse().unwrap();
    match args[1].as_str() {
        "prepare" => prepare(path(2), path(3), threads),
        #[cfg(feature = "lab-zstd")]
        "prepare-zstd" => prepare_zstd(path(2), path(3), threads),
        "measure" => measure(path(2), path(3), threads, path(5), &args[6..]),
        _ => panic!(
            "prepare[-zstd] <source-dir> <variants-dir> <threads> or measure <source-dir> <variants-dir> <threads> <result.json> [variants...]"
        ),
    }
}
