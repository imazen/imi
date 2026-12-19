//! Writes small V4 Adaptive `NorthOnly` rANS files (`P_NCTX_U8`/`P_NCTX_U16`,
//! feature 33 `adaptive_models`) for the file-level targets (`decode`,
//! `differential`, ...): every format × {NorthOnly only, mixed with a fast-LZ
//! preset (baseline or byte-filter selector), mixed with adaptive color lifting}. Each output
//! is checked to decode to its source pixels and to declare `AdaptiveModels`.
//!
//! `cargo +nightly run --release --example nctx_file_seeds -- <out dir>`
#![forbid(unsafe_code)]

use std::path::PathBuf;

use imij::{Channels, FastLzPreset, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

/// Two 8-row stripes: a repetitive one (fast-LZ wins in mixed files) and a
/// gradient with low-amplitude noise (North-context rANS wins).
fn pixels(info: &ImageInfo) -> Vec<u8> {
    let rb = info.row_bytes();
    let n = info.checked_buffer_len().unwrap();
    (0..n)
        .map(|i| {
            let (y, x) = (i / rb, i % rb);
            if y < 8 {
                (x % 7 * 9) as u8
            } else {
                let noise = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) >> 11 & 3;
                (x / 3 + y * 2 + noise) as u8
            }
        })
        .collect()
}

fn main() {
    let out_dir = PathBuf::from(std::env::args().nth(1).expect("output directory"));
    std::fs::create_dir_all(&out_dir).unwrap();
    let formats = [
        (Channels::Gray, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Gray, SampleType::U16),
        (Channels::Rgb, SampleType::U16),
        (Channels::Rgba, SampleType::U16),
        (Channels::Gray, SampleType::F16),
        (Channels::Rgb, SampleType::F16),
        (Channels::Rgba, SampleType::F16),
    ];
    let mut n = 0;
    for (fi, &(ch, st)) in formats.iter().enumerate() {
        // 17..=57 columns (padded lane steps), two 8-row stripes.
        let (w, h) = (17 + fi as u32 * 5, 16);
        let info = ImageInfo::new(w, h, ch, st);
        let px = pixels(&info);
        for (label, fast, adaptive) in [
            ("only", None, false),
            ("mixed", Some(FastLzPreset::Light), false),
            ("mixed-adaptive", Some(FastLzPreset::CompactFast), true),
        ] {
            if adaptive && st != SampleType::U8 {
                continue;
            }
            let file = ImiEncoderConfig::lossless()
                .tune_lossless(|t| {
                    t.set_fast_lz(fast);
                    t.set_rans_nctx(true);
                    t.set_rans_nctx_adaptive_color(adaptive);
                    t.set_stripe_rows(Some(8));
                })
                .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
                .unwrap();
            assert!(
                imij::header(&file)
                    .unwrap()
                    .features
                    .contains(imij::Feature::AdaptiveModels)
            );
            let (got_info, got) = imij::decode(&file).unwrap();
            assert_eq!((got_info, &got), (info.clone(), &px), "{label}");
            let tag = format!("{ch:?}-{st:?}-{w}x{h}").to_lowercase();
            let name = format!("62-seed-v4-nctx-{label}-{tag}.imi");
            std::fs::write(out_dir.join(&name), &file).unwrap();
            n += 1;
        }
    }
    eprintln!("wrote {n} files into {}", out_dir.display());
}
