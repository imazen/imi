//! Writes small V4 fast-LZ files for the file-level targets (`decode`,
//! `differential`, ...): every format × its natural filter and the raw
//! filter × method 4 (misa77, from imij's encoder) and method 3 (MinLZ blocks
//! from the upstream encoder at a classic and a SIMD level).
//!
//! MinLZ files are made by decompressing each misa77 group to its filtered
//! raw bytes and re-encoding them as one MinLZ block. imij cannot recompute
//! the per-object digests here, so every file is written with object
//! integrity None (trailers stripped, index dropped) — still a valid V4
//! file. Each output is checked to decode to the source pixels.
//!
//! `cargo +nightly run --release --example fastlz_file_seeds -- <out dir>`
#![forbid(unsafe_code)]

use std::path::PathBuf;

use imij::{Channels, FastLzPreset, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

#[path = "../fuzz_targets/v4_surgery.rs"]
mod surgery;
use surgery::{data_chunk, force_filter_zero, read_varint, recode, split};

fn pixels(info: &ImageInfo) -> Vec<u8> {
    let n = info.checked_buffer_len().unwrap();
    let rb = info.row_bytes();
    (0..n)
        .map(|i| {
            let (y, x) = (i / rb, i % rb);
            ((x / 3) * 5 + y * 3 + ((x * 7 + y) % 5) * ((x / 9 + y / 2) & 1)) as u8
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
    let mut simd_groups = 0usize;
    let big = [
        (Channels::Rgb, SampleType::U8, 160u32, 40u32),
        (Channels::Rgba, SampleType::U16, 96, 33),
        (Channels::Gray, SampleType::U8, 509, 37),
    ];
    let jobs = formats
        .iter()
        .enumerate()
        .map(|(fi, &(ch, st))| (fi, ch, st, 23 + fi as u32 * 5, 7 + fi as u32 % 3, 4usize))
        .chain(
            big.iter()
                .enumerate()
                .map(|(i, &(ch, st, w, h))| (i, ch, st, w, h, 32usize)),
        );
    for (fi, ch, st, w, h, rows) in jobs {
        let info = ImageInfo::new(w, h, ch, st);
        let mut px = pixels(&info);
        if st == SampleType::F16 {
            for v in px.as_chunks_mut::<2>().0 {
                v[1] = 0x38 | (v[1] & 0x03);
            }
        }
        let base = ImiEncoderConfig::lossless()
            .tune_lossless(|t| {
                t.set_fast_lz(Some(if fi.is_multiple_of(2) {
                    FastLzPreset::Light
                } else {
                    FastLzPreset::CompactFast
                }));
                t.set_stripe_rows(Some(rows as u32));
            })
            .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
            .unwrap();
        let tag = format!("{ch:?}-{st:?}-{w}x{h}").to_lowercase();
        let mut emit = |name: String, file: Vec<u8>| {
            let (got_info, got) = imij::decode(&file).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!((got_info, &got), (info.clone(), &px), "{name}");
            simd_groups += count_simd_groups(&file);
            std::fs::write(out_dir.join(&name), &file).unwrap();
            n += 1;
        };
        // misa77 groups, natural filter (encoder output as is, with digests).
        emit(format!("60-seed-v4-fastlz-misa77-{tag}.imi"), base.clone());
        // Raw filter with misa77, and MinLZ classic/SIMD with both filters.
        for (label, raw_filter, level) in [
            ("misa77-raw", true, None),
            ("minlz-classic", false, Some(minlz::Level::Balanced)),
            ("minlz-simd", false, Some(minlz::Level::SmallestSimd)),
            ("minlz-simd-raw", true, Some(minlz::Level::FastestSimd)),
        ] {
            let file = if raw_filter {
                rebuild_raw(&base, &info, &px, rows, level)
            } else {
                recode(&base, |_, raw| {
                    let mut b = Vec::new();
                    minlz::encode(&mut b, raw, level.unwrap()).unwrap();
                    (1, b)
                })
            };
            emit(format!("61-seed-v4-fastlz-{label}-{tag}.imi"), file);
        }
    }
    eprintln!(
        "wrote {n} files into {} ({simd_groups} MinLZ SIMD-block groups)",
        out_dir.display()
    );
    assert!(simd_groups > 0, "no SIMD-block groups produced");
}

/// Every group re-encoded from the source pixels with filter 0 (raw rows),
/// misa77 (`level == None`) or MinLZ at `level`.
fn rebuild_raw(
    base: &[u8],
    info: &ImageInfo,
    px: &[u8],
    rows: usize,
    level: Option<minlz::Level>,
) -> Vec<u8> {
    // One group per stripe of `rows` rows (no column groups).
    let rb = info.row_bytes();
    let (_, ps, pe) = data_chunk(base);
    let (_, objs) = split(&base[ps..pe]);
    let mut stripe = 0usize;
    let mut groups = Vec::new();
    for (kind, _) in &objs {
        if *kind == 59 {
            let y0 = stripe * rows;
            let y1 = (y0 + rows).min(info.height() as usize);
            groups.push(px[y0 * rb..y1 * rb].to_vec());
            stripe += 1;
        }
    }
    let mut it = groups.into_iter();
    let file = recode(base, |_, _| {
        let raw = it.next().unwrap();
        match level {
            None => {
                let mut c = misa77::Compressor::new().with_mode(misa77::CompressionMode::LightFast);
                let mut out = vec![0u8; c.bound(raw.len())];
                let n = c.compress(&raw, &mut out, misa77::Unstoppable).unwrap();
                out.truncate(n);
                (0, out)
            }
            Some(l) => {
                let mut b = Vec::new();
                minlz::encode(&mut b, &raw, l).unwrap();
                (1, b)
            }
        }
    });
    // recode kept each group's filter bits; force filter 0.
    force_filter_zero(&file)
}

/// Stripe units whose group is a MinLZ SIMD block (method 3, header varint >= 1 << 24).
fn count_simd_groups(file: &[u8]) -> usize {
    let (_, ps, pe) = data_chunk(file);
    let mut p = 0;
    let payload = &file[ps..pe];
    let n = read_varint(payload, &mut p) as usize;
    let mut q = 0;
    for _ in 0..3 {
        read_varint(&payload[p..p + n], &mut q);
    }
    let trailer = if payload[p + q] == 0 { 0 } else { 16 };
    split(payload)
        .1
        .iter()
        .filter(|(k, b)| {
            if *k != 59 {
                return false;
            }
            let b = &b[..b.len() - trailer];
            let mut q = 0;
            read_varint(b, &mut q);
            if b.len() < q + 3 || b[q] & 7 != 3 || b[q + 1] != 0 {
                return false;
            }
            let mut r = q + 2;
            read_varint(b, &mut r) >= 1 << 24
        })
        .count()
}
