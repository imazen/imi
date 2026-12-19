//! Run with --features lab. Pass a directory of 1024x512 RGB8 rasters and a results path.
//! Add `rows` to include the second set and compare both hybrid profiles with the direct encoders.
use imij::{
    Channels, FastLzBackend, FastLzPreset, ImageInfo, ImageRef, ImiEncoderConfig, Metadata,
    SampleType,
};
use std::{fs, path::PathBuf, time::Duration};
fn encode(name: &str, p: &[u8], info: &ImageInfo) -> Vec<u8> {
    let image = ImageRef::packed(p, info);
    let meta = Metadata::default();
    if matches!(name, "balanced" | "compact") {
        let config = ImiEncoderConfig::lossless().with_threads(1);
        let config = if name == "balanced" {
            config.with_decode_speed(imij::DecodeSpeed::Balanced)
        } else {
            config
                .with_effort(9.0)
                .with_decode_speed(imij::DecodeSpeed::Compact)
        };
        config.encode_samples(image, &meta).unwrap()
    } else if name == "zstd" {
        imij::lab::encode_lossless_zstd_filter(
            image,
            &meta,
            32,
            1,
            imij::lab::ZstdFilterProfile::Full,
            3,
            &how_far::NoPulse,
        )
        .unwrap()
    } else {
        ImiEncoderConfig::lossless()
            .tune_lossless(|t| {
                t.set_fast_lz(Some(FastLzPreset::Compact));
                if name.ends_with("-exact") {
                    t.set_fast_lz_filters(imij::FastLzFilterSearch::Exact);
                }
                t.set_fast_lz_backend(if name.starts_with("minlz") {
                    FastLzBackend::Minlz
                } else {
                    FastLzBackend::Misa77
                });
            })
            .encode_samples(image, &meta)
            .unwrap()
    }
}

fn main() {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let root = args.next().unwrap();
    let results = args.next().unwrap();
    let study = args.next();
    let full = study.as_ref().is_some_and(|v| v.as_os_str() == "full");
    let rows = study.as_ref().is_some_and(|v| v.as_os_str() == "rows");
    let mut methods = vec!["misa77", "minlz", "zstd"];
    if full {
        methods.extend(["misa77-exact", "minlz-exact"]);
    }
    let info = ImageInfo::new(1024, 512, Channels::Rgb, SampleType::U8);
    let mut names = vec![
        "baby-lossless",
        "city-lossless",
        "grass-lossless",
        "night-lossless",
        "codec_wiki",
        "graph",
        "terminal",
        "windows95",
    ];
    if rows {
        methods = vec!["misa77-exact", "minlz-exact", "zstd", "balanced", "compact"];
        names.extend([
            "bulb-lossless",
            "dog-lossless",
            "flowers-lossless",
            "girl-lossless",
            "gmessages",
            "gui",
            "imac_dark",
            "imac_g3",
        ]);
    }
    let px: Vec<_> = names
        .iter()
        .map(|name| {
            let p = fs::read(root.join(format!("{name}.rgb"))).unwrap();
            assert_eq!(p.len(), 1024 * 512 * 3);
            p
        })
        .collect();
    let cases: Vec<_> = methods
        .into_iter()
        .map(|name| {
            let files: Vec<_> = px.iter().map(|p| encode(name, p, &info)).collect();
            println!(
                "{name} bytes {:?}",
                files.iter().map(Vec::len).collect::<Vec<_>>()
            );
            (name, files)
        })
        .collect();
    for workers in [1, 2, 4, 8] {
        for (_, files) in &cases {
            for (file, expected) in files.iter().zip(&px) {
                let mut out = vec![0; expected.len()];
                imij::decode_into_threads(file, &mut out, 3072, workers).unwrap();
                assert_eq!(out, *expected);
            }
        }
    }
    let result = zenbench::run(|s| {
        for workers in [1, 2, 4, 8] {
            s.group(format!("decode-{workers}"), |g| {
                let cfg = g.config();
                cfg.min_rounds(15)
                    .max_rounds(15)
                    .auto_rounds(false)
                    .warmup_time(Duration::from_millis(if rows { 50 } else { 120 }));
                cfg.min_iterations = 1;
                cfg.max_iterations = 1;
                g.throughput(zenbench::Throughput::Elements(1024 * 512 * px.len() as u64));
                for (name, files) in &cases {
                    let files = files.clone();
                    let mut out = vec![0; 1024 * 512 * 3];
                    g.bench(*name, move |b| {
                        b.iter(|| {
                            for f in &files {
                                imij::decode_into_threads(f, &mut out, 3072, workers).unwrap();
                                std::hint::black_box(&out);
                            }
                        })
                    });
                }
            });
        }
        if full {
            // Two complete 64-row strips keep the exhaustive encoder trial bounded.
            s.group("encode-strips", |g| {
                let cfg = g.config();
                cfg.min_rounds(5)
                    .max_rounds(5)
                    .auto_rounds(false)
                    .warmup_time(Duration::from_millis(10));
                cfg.min_iterations = 1;
                cfg.max_iterations = 1;
                g.throughput(zenbench::Throughput::Elements(1024 * 64 * 2));
                for &(name, _) in &cases {
                    let strips = [0, 6].map(|i| px[i][..1024 * 64 * 3].to_vec());
                    let info = ImageInfo::new(1024, 64, Channels::Rgb, SampleType::U8);
                    for p in &strips {
                        assert_eq!(imij::decode(&encode(name, p, &info)).unwrap().1, *p);
                    }
                    g.bench(name, move |b| {
                        b.iter(|| {
                            for p in &strips {
                                std::hint::black_box(encode(name, p, &info));
                            }
                        })
                    });
                }
            });
        }
    });
    result.save(results).unwrap();
    zenbench::postprocess_result(&result);
}
