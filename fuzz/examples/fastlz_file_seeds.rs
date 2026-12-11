//! Writes small V4 fast-LZ files for the file-level targets (`decode`,
//! `differential`, ...): every format × its natural filter and the raw
//! filter × codec 0 (misa77, from imij's encoder) and codec 1 (MinLZ blocks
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

fn read_varint(b: &[u8], p: &mut usize) -> u64 {
    let (mut out, mut shift) = (0u64, 0);
    loop {
        let c = b[*p];
        *p += 1;
        out |= u64::from(c & 0x7f) << shift;
        if c & 0x80 == 0 {
            return out;
        }
        shift += 7;
    }
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn data_chunk(file: &[u8]) -> (usize, usize, usize) {
    let mut i = 10;
    loop {
        if &file[i..i + 4] == b"DATA" {
            let mut p = i + 4;
            let n = read_varint(file, &mut p) as usize;
            if n > 0 && p + n - 1 <= file.len() {
                return (i, p, p + n - 1);
            }
        }
        i += 1;
    }
}

/// `(setup, [(kind, body)])`.
fn split(payload: &[u8]) -> (Vec<u8>, Vec<(u64, Vec<u8>)>) {
    let mut p = 0;
    let n = read_varint(payload, &mut p) as usize;
    let setup = payload[p..p + n].to_vec();
    p += n;
    match read_varint(payload, &mut p) {
        0 | 1 => {}
        2 => {
            let n = read_varint(payload, &mut p) as usize;
            p += n;
        }
        t => panic!("directory prefix {t}"),
    }
    let mut objs = Vec::new();
    while p < payload.len() {
        let kind = read_varint(payload, &mut p);
        let len = read_varint(payload, &mut p) as usize;
        objs.push((kind, payload[p..p + len].to_vec()));
        p += len;
    }
    (setup, objs)
}

fn assemble(setup: &[u8], objs: &[(u64, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    push_varint(&mut out, setup.len() as u64);
    out.extend_from_slice(setup);
    push_varint(&mut out, 0);
    let base = out.len();
    let (mut start, mut children) = (0usize, 0u64);
    for (kind, body) in objs {
        let off = out.len() - base;
        let body = if *kind == 67 {
            let mut q = 0;
            let id = read_varint(body, &mut q);
            let mut b = Vec::new();
            push_varint(&mut b, id);
            push_varint(&mut b, (off - start) as u64);
            push_varint(&mut b, children);
            b
        } else {
            if *kind == 65 {
                start = off;
                children = 0;
            } else {
                children += 1;
            }
            body.clone()
        };
        push_varint(&mut out, *kind);
        push_varint(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
    }
    out
}

/// Rewrites every stripe unit with `recode(filter, raw) -> (codec, stream)`;
/// returns a bare (integrity None) file.
fn recode(file: &[u8], mut f: impl FnMut(u8, &[u8]) -> (u8, Vec<u8>)) -> Vec<u8> {
    let (start, ps, pe) = data_chunk(file);
    let (mut setup, mut objs) = split(&file[ps..pe]);
    let mut p = 0;
    for _ in 0..3 {
        read_varint(&setup, &mut p);
    }
    assert_eq!(setup[p], 1, "per-object integrity expected");
    setup[p] = 0;
    for (kind, body) in &mut objs {
        body.truncate(body.len() - 16);
        if *kind != 59 {
            continue;
        }
        let mut q = 0;
        let id = read_varint(body, &mut q);
        let (filter, codec, stream) = (body[q], body[q + 1], &body[q + 2..]);
        assert_eq!(codec, 0);
        let mut dec = misa77::Decompressor::new();
        let mut raw = vec![0u8; 4 << 20];
        let out = dec
            .decompress(stream, &mut raw, misa77::Unstoppable)
            .unwrap();
        raw.truncate(out.output_written);
        let (c, s) = f(filter, &raw);
        let mut nb = Vec::new();
        push_varint(&mut nb, id);
        nb.extend_from_slice(&[filter, c]);
        nb.extend_from_slice(&s);
        *body = nb;
    }
    let payload = assemble(&setup, &objs);
    let mut out = file[..start].to_vec();
    out.extend_from_slice(b"DATA");
    push_varint(&mut out, payload.len() as u64 + 1);
    out.extend_from_slice(&payload);
    out
}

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
            for v in px.chunks_exact_mut(2) {
                v[1] = 0x38 | (v[1] & 0x03);
            }
        }
        let base = ImiEncoderConfig::lossless()
            .tune_lossless(|t| {
                t.fast_lz = Some(if fi % 2 == 0 {
                    FastLzPreset::Light
                } else {
                    FastLzPreset::CompactFast
                });
                t.stripe_rows = Some(rows as u32);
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
            let y1 = (y0 + rows).min(info.height as usize);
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
    // recode kept each group's filter byte; force filter 0.
    force_filter_zero(&file)
}

fn force_filter_zero(file: &[u8]) -> Vec<u8> {
    let (start, ps, pe) = data_chunk(file);
    let (setup, mut objs) = split(&file[ps..pe]);
    for (kind, body) in &mut objs {
        if *kind == 59 {
            let mut q = 0;
            read_varint(body, &mut q);
            body[q] = 0;
        }
    }
    let payload = assemble(&setup, &objs);
    let mut out = file[..start].to_vec();
    out.extend_from_slice(b"DATA");
    push_varint(&mut out, payload.len() as u64 + 1);
    out.extend_from_slice(&payload);
    out
}

/// Stripe units whose group is a MinLZ SIMD block (codec 1, header varint >= 1 << 24).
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
            if b.len() < q + 4 || b[q + 1] != 1 || b[q + 2] != 0 {
                return false;
            }
            let mut r = q + 3;
            read_varint(b, &mut r) >= 1 << 24
        })
        .count()
}
