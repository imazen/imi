//! Fuzz crash regression suite.
//!
//! Runs every file in `fuzz/regression/` and every seed in `fuzz/seeds/`
//! through every fuzz target's logic (`fuzz/fuzz_targets/*_core.rs`, included
//! here so the stable replay shares one source with the nightly fuzz bins).
//! Each input must not panic; the `roundtrip_*` targets additionally assert
//! their pixel oracles, and `region`/`differential` their parity contracts.
//!
//! A second test runs the `differential` routes in child processes with the
//! documented `IMIJ_SCALAR=1` and `IMIJ_NO_AVX512=1` switches and compares
//! their per-input hashes against this process's default-tier hashes, so
//! scalar/AVX2/default outputs are checked bit-identical on every regression
//! seed and seed without needing fuzzing infrastructure.
//!
//! Reproduces what the eight fuzz targets do; failures here mean a codec
//! regression or a stale false assertion in a harness, never a missing
//! nightly toolchain. To add a regression: drop the `cargo fuzz tmin` output
//! into `fuzz/regression/`; to add a seed, add the file to `fuzz/seeds/`.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

mod header_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/header_core.rs"
    ));
}
mod decode_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/decode_core.rs"
    ));
}
mod region_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/region_core.rs"
    ));
}
mod frames_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/frames_core.rs"
    ));
}
mod checksum_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/checksum_core.rs"
    ));
}
mod roundtrip_lossless_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/roundtrip_lossless_core.rs"
    ));
}
mod roundtrip_lossy_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/roundtrip_lossy_core.rs"
    ));
}
mod differential_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/differential_core.rs"
    ));
}

/// Inputs as `(name, bytes)`: regression artifacts first, then seeds, sorted
/// per directory so the replay order is stable.
fn inputs() -> Vec<(String, Vec<u8>)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fuzz");
    let mut all = Vec::new();
    for dir in ["regression", "seeds"] {
        let path = root.join(dir);
        let mut entries: Vec<_> = fs::read_dir(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
            // The directory's README documents it; it is not an input.
            .filter(|e| e.file_name() != "README.md")
            .map(|e| e.path())
            .collect();
        entries.sort();
        for entry in entries {
            let name = format!(
                "{dir}/{}",
                entry.file_name().and_then(|n| n.to_str()).unwrap_or("?")
            );
            let data = fs::read(&entry).unwrap_or_else(|e| panic!("read {name}: {e}"));
            all.push((name, data));
        }
    }
    all
}

#[test]
fn fuzz_regression_seeds_do_not_panic() {
    let all = inputs();
    assert!(
        !all.is_empty(),
        "fuzz/seeds/ and fuzz/regression/ are empty; at least the curated seeds must be present"
    );
    let mut regression = 0;
    for (name, data) in &all {
        // Every entry point may return Err but must not panic. The panicking
        // oracles live inside the shared cores.
        header_impl::run(data);
        decode_impl::run(data);
        region_impl::run(data);
        frames_impl::run(data);
        checksum_impl::run(data);
        roundtrip_lossless_impl::run(data);
        roundtrip_lossy_impl::run(data);
        differential_impl::run(data);
        if name.starts_with("regression/") {
            regression += 1;
        }
        eprintln!("ok: {name} ({} bytes)", data.len());
    }
    eprintln!(
        "replayed {} inputs ({} regression artifacts, {} seeds) through 8 targets",
        all.len(),
        regression,
        all.len() - regression
    );
}

/// Positive encoded seeds must reach their intended V4 decode paths; a clean
/// rejection alone cannot establish that coverage.
#[cfg(feature = "extended")]
#[test]
fn curated_encoded_seeds_retain_decode_coverage() {
    for (name, data) in inputs()
        .into_iter()
        .filter(|(n, _)| n.starts_with("seeds/"))
    {
        assert_eq!(
            data.get(9),
            Some(&1),
            "{name}: curated seeds must use frozen v1 wire version 1"
        );
        let (info, _) = imij::decode(&data).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let mut decoder =
            imij::FrameDecoder::new(&data).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let mut canvas = vec![0; info.checked_buffer_len().unwrap()];
        while decoder.next_frame().unwrap().is_some() {
            let frame = if decoder.kind() == imij::FrameKind::Animation {
                info.clone()
            } else {
                decoder.frame_info().unwrap()
            };
            canvas.resize(frame.checked_buffer_len().unwrap(), 0);
            decoder
                .decode_into(&mut canvas, frame.row_bytes(), 1)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}

/// Test name invoked in child processes by [`tier_hashes_match_default`].
const CHILD_FILTER: &str = "fuzz_regression::tier_child_hashes";
/// Set in child processes to a label describing the forced tier.
const CHILD_ENV: &str = "IMIJ_FUZZ_TIER_CHILD";
/// Child output line prefix.
const CHILD_PREFIX: &str = "IMIJFUZZ ";

/// Child mode: print one line per input with the 1-thread and 4-thread route
/// hashes. A no-op in a normal test run.
#[test]
fn tier_child_hashes() {
    let Some(label) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    eprintln!("child tier {label:?}");
    for (name, data) in inputs() {
        let (one, four) = match differential_impl::hash_routes(&data) {
            Some(r) => r,
            None => {
                println!("{CHILD_PREFIX}{name} skip skip");
                continue;
            }
        };
        let show = |r: Result<u64, ()>| match r {
            Ok(h) => format!("{h:016x}"),
            Err(()) => "err".to_string(),
        };
        println!("{CHILD_PREFIX}{name} {} {}", show(one), show(four));
    }
}

fn tier_child(label: &str, env: (&str, &str)) -> HashMap<String, (String, String)> {
    let exe = std::env::current_exe().expect("current test binary");
    let out = std::process::Command::new(exe)
        .args([
            "--exact",
            CHILD_FILTER,
            "--nocapture",
            "--test-threads",
            "1",
        ])
        .env(CHILD_ENV, label)
        .env(env.0, env.1)
        .output()
        .unwrap_or_else(|e| panic!("spawn tier child {label}: {e}"));
    assert!(
        out.status.success(),
        "tier child {label} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut map = HashMap::new();
    for line in stdout.lines() {
        // libtest may prefix the first printed line with "test <name> ... ".
        let Some(at) = line.find(CHILD_PREFIX) else {
            continue;
        };
        let rest = &line[at + CHILD_PREFIX.len()..];
        let mut it = rest.split_whitespace();
        let (Some(name), Some(one), Some(four)) = (it.next(), it.next(), it.next()) else {
            panic!("bad child line {line:?}");
        };
        map.insert(name.to_string(), (one.to_string(), four.to_string()));
    }
    assert!(!map.is_empty(), "tier child {label} produced no hashes");
    map
}

/// The documented tier switches (`IMIJ_SCALAR`, `IMIJ_NO_AVX512`) must select
/// bit-identical decoded pixels: for every seed and regression input, the
/// child's per-route hashes must equal this process's. Zero tolerance.
#[test]
fn tier_hashes_match_default() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let all = inputs();
    let our: HashMap<String, (String, String)> = all
        .iter()
        .map(|(name, data)| {
            let (one, four) = differential_impl::hash_routes(data)
                .map(|(a, b)| {
                    let show = |r: Result<u64, ()>| match r {
                        Ok(h) => format!("{h:016x}"),
                        Err(()) => "err".to_string(),
                    };
                    (show(a), show(b))
                })
                .unwrap_or_else(|| ("skip".to_string(), "skip".to_string()));
            (name.clone(), (one, four))
        })
        .collect();
    for (label, env) in [
        ("scalar", ("IMIJ_SCALAR", "1")),
        ("no_avx512", ("IMIJ_NO_AVX512", "1")),
    ] {
        let child = tier_child(label, env);
        for (name, expected) in &our {
            let got = child
                .get(name)
                .unwrap_or_else(|| panic!("tier child {label} omitted {name}"));
            assert_eq!(
                got, expected,
                "tier {label} and default disagree on {name} (1t, 4t)"
            );
        }
    }
}

#[cfg(feature = "encode")]
mod tier1_fuzz {
    use super::*;
    use imij::decode_resources::{DecodePolicy, DecodeSession};
    use imij::{
        Channels, DecoderMemoryLimit, Error, Feature, ImageInfo, ImageRef, ImiEncoderConfig,
        Limits, Metadata, SampleType, decode, decode_with_limits, header,
    };

    fn read_varint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            let b = *bytes.get(*pos)?;
            *pos += 1;
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Some(out);
            }
            shift += 7;
            if shift >= 64 {
                return None;
            }
        }
    }

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    /// Locate the `DATA` chunk payload range `(chunk_start, payload_start, payload_end)`
    /// inside an encoded V4 file.
    fn find_data_chunk(file: &[u8]) -> (usize, usize, usize) {
        // Walk from byte 0 scanning for the bounded `DATA` chunk marker after the V4 header.
        let mut i = 10usize;
        while i + 5 <= file.len() {
            if &file[i..i + 4] == b"DATA" {
                let mut p = i + 4;
                if let Some(len_plus_1) = read_varint(file, &mut p)
                    && len_plus_1 > 0
                {
                    let len = (len_plus_1 - 1) as usize;
                    if p + len <= file.len() {
                        return (i, p, p + len);
                    }
                }
            }
            i += 1;
        }
        panic!("V4 DATA chunk not found");
    }

    /// Rewrite the `DATA` chunk payload with a new byte vector (updating `length+1`)
    /// and drop any trailing `uIDX` chunk so mutations reach model/group parsing directly.
    fn replace_data_payload(file: &[u8], new_payload: &[u8]) -> Vec<u8> {
        let (chunk_start, _, _) = find_data_chunk(file);
        let mut out = Vec::with_capacity(chunk_start + 16 + new_payload.len());
        out.extend_from_slice(&file[..chunk_start]);
        out.extend_from_slice(b"DATA");
        push_varint(&mut out, (new_payload.len() as u64) + 1);
        out.extend_from_slice(new_payload);
        out
    }

    /// Parse a V4 `DATA` payload into `(setup_bytes, objects)` where each object is
    /// `(kind, body_including_optional_trailer)`.
    fn split_v4_data(data_payload: &[u8]) -> (Vec<u8>, Vec<(u64, Vec<u8>)>) {
        let mut p = 0usize;
        let setup_len = read_varint(data_payload, &mut p).expect("setup len") as usize;
        let setup = data_payload[p..p + setup_len].to_vec();
        p += setup_len;
        // Directory prefix: `0` = None, `1` = Tail, `2` = Front.
        let dir_tag = read_varint(data_payload, &mut p).expect("dir placement");
        match dir_tag {
            0 | 1 => {}
            2 => {
                let cap = read_varint(data_payload, &mut p).expect("front dir len") as usize;
                p += cap;
            }
            other => panic!("unexpected V4 directory prefix tag {other}"),
        }
        let mut objects = Vec::new();
        while p < data_payload.len() {
            let kind = read_varint(data_payload, &mut p).expect("object kind");
            let len = read_varint(data_payload, &mut p).expect("object len") as usize;
            let body = data_payload[p..p + len].to_vec();
            p += len;
            objects.push((kind, body));
        }
        (setup, objects)
    }

    /// Reassemble a V4 `DATA` payload with `DirectoryPlacement::None` (`0`) and
    /// updated `TILE_END` byte extents so setup/group mutations reach the Tier-1 parsers directly.
    fn assemble_v4_data(setup: &[u8], objects: &[(u64, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        push_varint(&mut out, setup.len() as u64);
        out.extend_from_slice(setup);
        push_varint(&mut out, 0); // DirectoryPlacement::None
        let objs_base = out.len();
        let mut tile_start = 0usize;
        let mut tile_children = 0u64;
        for (kind, body) in objects {
            let cur_off = out.len() - objs_base;
            if *kind == 65 {
                tile_start = cur_off;
                tile_children = 0;
                push_varint(&mut out, *kind);
                push_varint(&mut out, body.len() as u64);
                out.extend_from_slice(body);
            } else if *kind == 67 {
                let mut p = 0usize;
                let tile_id = read_varint(body, &mut p).unwrap();
                let mut new_end = Vec::new();
                push_varint(&mut new_end, tile_id);
                push_varint(&mut new_end, (cur_off - tile_start) as u64);
                push_varint(&mut new_end, tile_children);
                push_varint(&mut out, *kind);
                push_varint(&mut out, new_end.len() as u64);
                out.extend_from_slice(&new_end);
            } else {
                tile_children += 1;
                push_varint(&mut out, *kind);
                push_varint(&mut out, body.len() as u64);
                out.extend_from_slice(body);
            }
        }
        out
    }

    /// Parse the 3 V4 setup prefix varints `[tile_cols, tile_rows, order]`
    /// and detect any trailing default `Checks` suffix, returning
    /// `(checks_tail_len, has_encoded_digest, head_start)`.
    fn setup_head_start(setup: &[u8]) -> (usize, bool, usize) {
        let mut p = 0usize;
        let _tc = read_varint(setup, &mut p).unwrap();
        let _tr = read_varint(setup, &mut p).unwrap();
        let _ord = read_varint(setup, &mut p).unwrap();
        let tail = if setup[p..].ends_with(&[12, 1, 1, 16, 0, 1, 1, 16, 0]) {
            9
        } else if setup[p..].ends_with(&[4, 1, 1, 16, 0]) {
            5
        } else {
            0
        };
        (tail, tail != 0, p)
    }

    fn photo_u8(w: usize, h: usize, nch: usize, alpha_bands: bool) -> Vec<u8> {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || -> u32 {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
        };
        let mut field = vec![0i32; w * h];
        for y in 0..h {
            let fy = y as f32 / h as f32;
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let base = 128.0
                    + 55.0 * (fx * 5.3 + fy * 3.7).sin()
                    + 35.0 * (fx * 11.1 - fy * 8.9).cos();
                let env = (0.5 + 0.5 * ((fx * 4.0).sin() * (fy * 3.0).cos())).powi(2);
                let u1 = (next() & 255) as f32 / 256.0;
                let u2 = (next() & 255) as f32 / 256.0;
                let lap = (u1 * u1 - u2 * u2) * (1.5 + 36.0 * env);
                field[y * w + x] = (base + lap).round().clamp(16.0, 240.0) as i32;
            }
        }
        let mut px = Vec::with_capacity(w * h * nch);
        for y in 0..h {
            let fy = y as f32 / h as f32;
            for x in 0..w {
                let g = field[y * w + x];
                if nch == 1 {
                    px.push(g as u8);
                } else {
                    let fx = x as f32 / w as f32;
                    let u1 = ((next() & 63) as i32) - ((next() & 63) as i32);
                    let u2 = ((next() & 63) as i32) - ((next() & 63) as i32);
                    let env = if (x / 64 + y / 64) % 2 == 0 { 1 } else { 8 };
                    let r = (g + (28.0 * (fx * 3.1 + fy * 2.3).cos()) as i32 + (u1 * env) / 32)
                        .clamp(0, 255) as u8;
                    let b = (g - (24.0 * (fx * 2.7 - fy * 4.1).sin()) as i32 + (u2 * env) / 32)
                        .clamp(0, 255) as u8;
                    if nch == 3 {
                        px.extend_from_slice(&[r, g as u8, b]);
                    } else if alpha_bands && (x < 64 || x + 64 >= w) && (64..192).contains(&y) {
                        px.extend_from_slice(&[0, 0, 0, 0]);
                    } else {
                        let a = if !alpha_bands || y < 32 {
                            255
                        } else {
                            ((g + ((x * 3 + y * 5) & 31) as i32) & 255) as u8
                        };
                        px.extend_from_slice(&[r, g as u8, b, a]);
                    }
                }
            }
        }
        px
    }

    fn ui_u8(w: usize, h: usize, nch: usize, opaque: bool) -> Vec<u8> {
        let mut px = Vec::with_capacity(w * h * nch);
        for y in 0..h {
            for x in 0..w {
                let panel = ((x / 32) + (y / 24)) % 4;
                let border = x % 32 == 0 || y % 24 == 0;
                let glyph = (x % 32 >= 6 && x % 32 <= 22)
                    && (y % 24 >= 6 && y % 24 <= 16)
                    && (((x ^ y) & 3) == 0);
                let rgba = if border {
                    [30, 34, 42, 255]
                } else if glyph {
                    [245, 245, 250, 255]
                } else {
                    match panel {
                        0 => [24, 28, 36, 255],
                        1 => [36, 44, 58, if opaque { 255 } else { 220 }],
                        2 => [18, 92, 168, if opaque { 255 } else { 240 }],
                        _ => [240, 242, 246, 255],
                    }
                };
                match nch {
                    1 => px.push(rgba[1]),
                    3 => px.extend_from_slice(&rgba[..3]),
                    _ => px.extend_from_slice(&rgba),
                }
            }
        }
        px
    }

    fn repeating_stripes_rgb8(w: usize, h: usize) -> Vec<u8> {
        let tile_h = 16usize;
        let mut tile = vec![0u8; w * tile_h * 3];
        let mut s = 0x517c_c1b7_2722_0a95_u64;
        for p in tile.as_chunks_mut::<3>().0 {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
            p[0] = (v >> 48) as u8;
            p[1] = (v >> 40) as u8;
            p[2] = (v >> 32) as u8;
        }
        let mut px = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let stripe = y / tile_h;
            let ly = y % tile_h;
            let shift = (stripe * 7) % w;
            for x in 0..w {
                let sx = (x + shift) % w;
                let off = (ly * w + sx) * 3;
                px.extend_from_slice(&tile[off..off + 3]);
            }
        }
        px
    }

    fn replay_all_decode_fuzz_cores(data: &[u8]) {
        header_impl::run(data);
        decode_impl::run(data);
        region_impl::run(data);
        frames_impl::run(data);
        checksum_impl::run(data);
        differential_impl::run(data);
    }

    #[test]
    fn tier1_lossless_roundtrip_and_differential_fuzz_routes() {
        let meta = Metadata::default();
        let def = ImiEncoderConfig::lossless();

        // 1. AdaptiveModels (RGB8, RGBA8 with alpha zero-runs, Gray8)
        let p_rgb = photo_u8(512, 256, 3, false);
        let p_rgb_info = ImageInfo::new(512, 256, Channels::Rgb, SampleType::U8);
        let f_rans_rgb = def
            .encode_samples(ImageRef::packed(&p_rgb, &p_rgb_info), &meta)
            .unwrap();
        assert!(
            header(&f_rans_rgb)
                .unwrap()
                .features
                .contains(Feature::AdaptiveModels)
        );

        let p_rgba = photo_u8(512, 256, 4, true);
        let p_rgba_info = ImageInfo::new(512, 256, Channels::Rgba, SampleType::U8);
        let f_rans_rgba = def
            .encode_samples(ImageRef::packed(&p_rgba, &p_rgba_info), &meta)
            .unwrap();
        assert!(
            header(&f_rans_rgba)
                .unwrap()
                .features
                .contains(Feature::AdaptiveModels)
        );

        let p_gray = photo_u8(512, 512, 1, false);
        let p_gray_info = ImageInfo::new(512, 512, Channels::Gray, SampleType::U8);
        let f_rans_gray = def
            .encode_samples(ImageRef::packed(&p_gray, &p_gray_info), &meta)
            .unwrap();
        assert!(
            header(&f_rans_gray)
                .unwrap()
                .features
                .contains(Feature::AdaptiveModels)
        );

        // 2. ZstdGroups (RGBA8 opaque + alpha, Gray8, U16, F16)
        let u_rgba = ui_u8(193, 129, 4, false);
        let u_rgba_info = ImageInfo::new(193, 129, Channels::Rgba, SampleType::U8);
        let f_zstd_rgba = def
            .encode_samples(ImageRef::packed(&u_rgba, &u_rgba_info), &meta)
            .unwrap();
        assert!(
            header(&f_zstd_rgba)
                .unwrap()
                .features
                .contains(Feature::ZstdGroups)
        );

        let u_op = ui_u8(193, 129, 4, true);
        let f_zstd_op = def
            .encode_samples(ImageRef::packed(&u_op, &u_rgba_info), &meta)
            .unwrap();
        assert!(
            header(&f_zstd_op)
                .unwrap()
                .features
                .contains(Feature::ZstdGroups)
        );

        let u16_info = ImageInfo::new(129, 97, Channels::Rgb, SampleType::U16);
        let mut u16_px = Vec::with_capacity(129 * 97 * 6);
        for y in 0..97u16 {
            for x in 0..129u16 {
                let base = ((x / 16 + y / 16) & 7) * 6000 + (x & 15) * 17;
                for c in 0..3u16 {
                    u16_px.extend_from_slice(&base.wrapping_add(c * 131).to_le_bytes());
                }
            }
        }
        let f_zstd_u16 = def
            .encode_samples(ImageRef::packed(&u16_px, &u16_info), &meta)
            .unwrap();
        assert!(
            header(&f_zstd_u16)
                .unwrap()
                .features
                .contains(Feature::ZstdGroups)
        );

        // 3. SharedZstdContext (`Feature::ZstdDict`)
        let dict_info = ImageInfo::new(256, 256, Channels::Rgb, SampleType::U8);
        let dict_px = repeating_stripes_rgb8(256, 256);
        let f_dict = ImiEncoderConfig::lossless()
            .tune_lossless(|t| t.set_stripe_rows(Some(16)))
            .encode_samples(ImageRef::packed(&dict_px, &dict_info), &meta)
            .unwrap();
        assert!(
            header(&f_dict)
                .unwrap()
                .features
                .contains(Feature::ZstdDict)
        );

        // 4. 512x512 Rgba/F16 (byte-cap split regression)
        let f16_info = ImageInfo::new(512, 512, Channels::Rgba, SampleType::F16);
        let mut f16_px = Vec::with_capacity(512 * 512 * 8);
        for y in 0..512usize {
            for x in 0..512usize {
                let v = (0x3800u16).wrapping_add((((x / 8) ^ (y / 8)) as u16) << 4);
                for c in 0..4u16 {
                    f16_px.extend_from_slice(&v.wrapping_add(c).to_le_bytes());
                }
            }
        }
        let f_f16_512 = def
            .encode_samples(ImageRef::packed(&f16_px, &f16_info), &meta)
            .unwrap();
        assert_eq!(decode(&f_f16_512).unwrap().1, f16_px);

        // 5. Multi-coder hybrid (AdaptiveModels + ZstdGroups with 1-byte group tags)
        let hyb_info = ImageInfo::new(512, 256, Channels::Rgb, SampleType::U8);
        let mut hyb_px = photo_u8(512, 128, 3, false);
        hyb_px.extend_from_slice(&ui_u8(512, 128, 3, true));
        let f_hyb = ImiEncoderConfig::lossless()
            .tune_lossless(|t| t.set_stripe_rows(Some(64)))
            .encode_samples(ImageRef::packed(&hyb_px, &hyb_info), &meta)
            .unwrap();
        let hfeats = header(&f_hyb).unwrap().features;
        assert!(hfeats.contains(Feature::AdaptiveModels) && hfeats.contains(Feature::ZstdGroups));

        for (label, file, expected) in [
            ("rans_rgb", &f_rans_rgb, &p_rgb),
            ("rans_rgba", &f_rans_rgba, &p_rgba),
            ("rans_gray", &f_rans_gray, &p_gray),
            ("zstd_rgba", &f_zstd_rgba, &u_rgba),
            ("zstd_opaque", &f_zstd_op, &u_op),
            ("zstd_u16", &f_zstd_u16, &u16_px),
            ("zstd_dict", &f_dict, &dict_px),
            ("hybrid", &f_hyb, &hyb_px),
        ] {
            assert_eq!(decode(file).unwrap().1, *expected, "{label}");
            replay_all_decode_fuzz_cores(file);
        }
        // 512x512 Rgba/F16 is 2 MiB raw (> fuzz common MAX_BYTES), still exercise cores without panic.
        replay_all_decode_fuzz_cores(&f_f16_512);
    }

    #[test]
    fn tier1_malformed_headers_and_reserved_tags_fail_closed_under_tight_limits() {
        let meta = Metadata::default();

        // Build real P_CRES AdaptiveModels, ZstdDict, and multi-coder hybrid streams to mutate surgically.
        let p_info = ImageInfo::new(512, 256, Channels::Rgb, SampleType::U8);
        let p_px = photo_u8(512, 256, 3, false);
        let f_rans = ImiEncoderConfig::lossless()
            .with_decode_speed(imij::DecodeSpeed::Compact)
            .tune_lossless(|t| t.set_allow_zstd_groups(false))
            .encode_samples(ImageRef::packed(&p_px, &p_info), &meta)
            .unwrap();
        assert!(
            header(&f_rans)
                .unwrap()
                .features
                .contains(Feature::AdaptiveModels)
        );
        // Also verify default Balanced (NorthOnly P_NCTX_U8) AdaptiveModelTable fails closed on corruption.
        let f_nctx = ImiEncoderConfig::lossless()
            .tune_lossless(|t| t.set_allow_zstd_groups(false))
            .encode_samples(ImageRef::packed(&p_px, &p_info), &meta)
            .unwrap();
        assert!(
            header(&f_nctx)
                .unwrap()
                .features
                .contains(Feature::AdaptiveModels)
        );
        {
            let (_, ps, pe) = find_data_chunk(&f_nctx);
            let (setup, objects) = split_v4_data(&f_nctx[ps..pe]);
            let (_, _, mut q) = setup_head_start(&setup);
            let present = read_varint(&setup, &mut q).unwrap();
            assert_eq!(present, 1 << 5);
            q += 1; // lanes u8
            let _hs = read_varint(&setup, &mut q).unwrap();
            let _gc = read_varint(&setup, &mut q).unwrap();
            q += 3 * 4;
            let tbl_len_pos = q;
            let tbl_len = read_varint(&setup, &mut q).unwrap() as usize;
            let tbl_start = q;
            assert!(tbl_len >= 4 && tbl_start + tbl_len <= setup.len());
            for (offset, bad_val, desc) in [
                (0usize, setup[tbl_start] | 0x04, "nctx table_flags bit 2"),
                (1usize, 0u8, "nctx model_count=0"),
                (1usize, 17u8, "nctx model_count=17"),
                (
                    2usize,
                    (setup[tbl_start + 2] & !0x07) | 0x03,
                    "nctx ctx_model=3",
                ),
            ] {
                let mut bad_setup = setup.clone();
                bad_setup[tbl_start + offset] = bad_val;
                let mutated =
                    replace_data_payload(&f_nctx, &assemble_v4_data(&bad_setup, &objects));
                assert!(
                    matches!(
                        decode(&mutated).map_err(|err| err.decompose().0),
                        Err(Error::Corrupt(_))
                    ),
                    "expected Corrupt for {desc}"
                );
                replay_all_decode_fuzz_cores(&mutated);
            }
            for trunc in 0..tbl_len {
                let mut bad_setup = setup[..tbl_len_pos].to_vec();
                push_varint(&mut bad_setup, trunc as u64);
                bad_setup.extend_from_slice(&setup[tbl_start..tbl_start + trunc]);
                let mutated =
                    replace_data_payload(&f_nctx, &assemble_v4_data(&bad_setup, &objects));
                assert!(
                    decode(&mutated).is_err(),
                    "truncated nctx table len={trunc}"
                );
                replay_all_decode_fuzz_cores(&mutated);
            }
        }

        let d_info = ImageInfo::new(256, 256, Channels::Rgb, SampleType::U8);
        let d_px = repeating_stripes_rgb8(256, 256);
        let f_dict = ImiEncoderConfig::lossless()
            .tune_lossless(|t| {
                t.set_allow_rans_v2(false);
                t.set_stripe_rows(Some(16));
            })
            .encode_samples(ImageRef::packed(&d_px, &d_info), &meta)
            .unwrap();
        assert!(
            header(&f_dict)
                .unwrap()
                .features
                .contains(Feature::ZstdDict)
        );

        let h_info = ImageInfo::new(512, 256, Channels::Rgb, SampleType::U8);
        let mut h_px = photo_u8(512, 128, 3, false);
        h_px.extend_from_slice(&ui_u8(512, 128, 3, true));
        let f_hyb = ImiEncoderConfig::lossless()
            .tune_lossless(|t| t.set_stripe_rows(Some(64)))
            .encode_samples(ImageRef::packed(&h_px, &h_info), &meta)
            .unwrap();
        let hf = header(&f_hyb).unwrap().features;
        assert!(hf.contains(Feature::AdaptiveModels) && hf.contains(Feature::ZstdGroups));

        // A. Malformed & truncated AdaptiveModelTable (`H_ADAPTIVE_MODELS`, bit 5).
        {
            let (_, ps, pe) = find_data_chunk(&f_rans);
            let (setup, objects) = split_v4_data(&f_rans[ps..pe]);
            let (_, _, mut q) = setup_head_start(&setup);
            let present = read_varint(&setup, &mut q).unwrap();
            assert_eq!(
                present,
                1 << 5,
                "expected H_ADAPTIVE_MODELS present mask 0x20, got 0x{present:x}"
            );
            assert_eq!(setup[q], 16, "expected 16 lanes for P_CRES");
            q += 1; // lanes u8
            let _hs = read_varint(&setup, &mut q).unwrap();
            let _gc = read_varint(&setup, &mut q).unwrap();
            q += 3 * 4; // 3 identity U8 channel maps (mode, bits, u16 LE value)
            let tbl_len_pos = q;
            let tbl_len = read_varint(&setup, &mut q).unwrap() as usize;
            let tbl_start = q;
            assert!(tbl_len > 8 && tbl_start + tbl_len <= setup.len());

            // Reserved table_flags bits (2..=7), invalid model_count (0, 17),
            // and reserved header_0/header_1 codes must fail closed with Corrupt.
            for (offset, bad_val, desc) in [
                (0usize, setup[tbl_start] | 0x04, "table_flags bit 2"),
                (0usize, setup[tbl_start] | 0x80, "table_flags bit 7"),
                (1usize, 0u8, "model_count=0"),
                (1usize, 17u8, "model_count=17"),
                (2usize, (setup[tbl_start + 2] & !0x07) | 0x03, "ctx_model=3"),
                (2usize, setup[tbl_start + 2] | 0x18, "scale_code=3"),
                (2usize, setup[tbl_start + 2] | 0x60, "pred_set=3"),
                (3usize, setup[tbl_start + 3] | 0x03, "nctx_code=3"),
                (3usize, setup[tbl_start + 3] | 0x40, "header_1 bit 6"),
            ] {
                let mut bad_setup = setup.clone();
                bad_setup[tbl_start + offset] = bad_val;
                let mutated =
                    replace_data_payload(&f_rans, &assemble_v4_data(&bad_setup, &objects));
                assert!(
                    matches!(
                        decode(&mutated).map_err(|err| err.decompose().0),
                        Err(Error::Corrupt(_))
                    ),
                    "expected Corrupt for AdaptiveModelTable {desc} (0x{bad_val:02x})"
                );
                replay_all_decode_fuzz_cores(&mutated);
            }

            // Truncated AdaptiveModelTable inside V4 setup must fail closed without panic.
            for trunc in [0usize, 1, 2, 16, tbl_len / 2, tbl_len - 1] {
                let mut bad_setup = setup[..tbl_len_pos].to_vec();
                push_varint(&mut bad_setup, trunc as u64);
                bad_setup.extend_from_slice(&setup[tbl_start..tbl_start + trunc]);
                let mutated =
                    replace_data_payload(&f_rans, &assemble_v4_data(&bad_setup, &objects));
                assert!(
                    decode(&mutated).is_err(),
                    "truncated AdaptiveModelTable len={trunc}"
                );
                replay_all_decode_fuzz_cores(&mutated);
            }
        }

        // B. Malformed & truncated SharedZstdContext (`flags` reserved 0x00, 0x02, 0x03, 0xff).
        {
            let (_, ps, pe) = find_data_chunk(&f_dict);
            let (setup, objects) = split_v4_data(&f_dict[ps..pe]);
            let (_, _, mut q) = setup_head_start(&setup);
            let present = read_varint(&setup, &mut q).unwrap();
            assert_eq!(
                present,
                (1 << 2) | (1 << 3) | (1 << 4),
                "expected compact ZstdDict present mask 0x1c, got 0x{present:x}"
            );
            q += 1; // lanes u8
            let _hs = read_varint(&setup, &mut q).unwrap();
            let _gc = read_varint(&setup, &mut q).unwrap();
            let shared_len_pos = q;
            let shared_len = read_varint(&setup, &mut q).unwrap() as usize;
            let shared_flags_pos = q;
            assert!(shared_len > 16 && shared_flags_pos + shared_len <= setup.len());

            for bad_flag in [0x00u8, 0x02, 0x03, 0x80, 0xff] {
                let mut bad_setup = setup.clone();
                bad_setup[shared_flags_pos] = bad_flag;
                let mutated =
                    replace_data_payload(&f_dict, &assemble_v4_data(&bad_setup, &objects));
                assert!(
                    matches!(
                        decode(&mutated).map_err(|err| err.decompose().0),
                        Err(Error::Corrupt(_))
                    ),
                    "expected Corrupt for SharedZstdContext flags=0x{bad_flag:02x}"
                );
                replay_all_decode_fuzz_cores(&mutated);
            }

            for trunc in [0usize, 1, 2, 8, shared_len / 2] {
                let mut bad_setup = setup[..shared_len_pos].to_vec();
                push_varint(&mut bad_setup, trunc as u64);
                bad_setup.extend_from_slice(&setup[shared_flags_pos..shared_flags_pos + trunc]);
                let mutated =
                    replace_data_payload(&f_dict, &assemble_v4_data(&bad_setup, &objects));
                assert!(
                    decode(&mutated).is_err(),
                    "truncated SharedZstdContext len={trunc}"
                );
                replay_all_decode_fuzz_cores(&mutated);
            }
        }

        // C. Reserved or disabled methods in Adaptive+Zstd hybrid UNIT_STRIPE objects must fail closed.
        {
            let (_, ps, pe) = find_data_chunk(&f_hyb);
            let (mut setup, mut objects) = split_v4_data(&f_hyb[ps..pe]);
            // Strip per-object XXH3-128 trailers so tag mutation reaches
            // `decode_rectangle_inner`'s group-tag match rather than failing on digest mismatch.
            let (checks_tail, has_digest, _) = setup_head_start(&setup);
            if has_digest {
                let new_setup_len = setup.len() - checks_tail;
                setup.truncate(new_setup_len);
                for (_, body) in &mut objects {
                    let new_len = body.len().saturating_sub(16);
                    body.truncate(new_len);
                }
            }
            // Confirm the unmutated `integrity = 0` reassembly still decodes cleanly!
            let clean_hyb = replace_data_payload(&f_hyb, &assemble_v4_data(&setup, &objects));
            assert_eq!(decode(&clean_hyb).unwrap().1, h_px);

            let unit_idx = objects
                .iter()
                .position(|(k, _)| *k == 59)
                .expect("UNIT_STRIPE");
            let ubody = &objects[unit_idx].1;
            let mut q = 0usize;
            let _unit_id = read_varint(ubody, &mut q).unwrap();
            assert!(
                q < ubody.len(),
                "expected 1-byte group tag in multi-coder hybrid unit"
            );
            assert!(
                ubody[q] == 0 || (ubody[q] & 7 == 2 && ubody[q] >> 3 <= 24),
                "expected baseline or Zstd, got {}",
                ubody[q]
            );

            for reserved_tag in [1u8, 3, 4, 5, 6, 7, 15, 127, 255] {
                let mut bad_objs = objects.clone();
                bad_objs[unit_idx].1[q] = reserved_tag;
                let mutated = replace_data_payload(&f_hyb, &assemble_v4_data(&setup, &bad_objs));
                assert!(
                    matches!(
                        decode(&mutated).map_err(|err| err.decompose().0),
                        Err(Error::Corrupt("V4 lossless group tag"))
                    ),
                    "expected Corrupt(\"V4 lossless group tag\") for reserved tag {reserved_tag}"
                );
                replay_all_decode_fuzz_cores(&mutated);
            }
        }

        // D. Truncated files at outer & inner boundaries + tight DecoderMemoryLimit / DecodePolicy.
        for file in [&f_rans, &f_dict, &f_hyb] {
            for frac in [
                0usize,
                10,
                32,
                file.len() / 4,
                file.len() / 2,
                file.len() - 1,
            ] {
                let cut = &file[..frac.min(file.len())];
                assert!(decode(cut).is_err());
                replay_all_decode_fuzz_cores(cut);
            }
            // Tight output and working-memory limits must refuse before allocating full decode tables/scratch.
            let mut tight_limits = Limits::DEFAULT;
            tight_limits.max_bytes = 8 * 1024;
            assert!(
                matches!(
                    decode_with_limits(file, &tight_limits).map_err(|err| err.decompose().0),
                    Err(Error::TooLarge)
                ),
                "expected TooLarge under 8 KiB max_bytes"
            );
            let mut tight_session =
                DecodeSession::new(DecodePolicy::default().with_max_working_bytes(8 * 1024));
            assert!(
                matches!(
                    tight_session.decode(file).map_err(|err| err.decompose().0),
                    Err(Error::TooLarge)
                ),
                "expected TooLarge under 8 KiB max_working_bytes"
            );
        }

        // Encoder rejects an impossible DecoderMemoryLimit cleanly and honors a tight feasible budget.
        let impossible = ImiEncoderConfig::lossless()
            .with_decoder_memory_limit(DecoderMemoryLimit::new(64 * 1024).with_threads(1))
            .encode_samples(ImageRef::packed(&p_px, &p_info), &meta);
        assert!(matches!(
            impossible.map_err(|err| err.decompose().0),
            Err(Error::InvalidInput(_))
        ));
        let bounded = ImiEncoderConfig::lossless()
            .with_decoder_memory_limit(DecoderMemoryLimit::new(512 * 1024).with_threads(1))
            .encode_samples(ImageRef::packed(&p_px, &p_info), &meta)
            .unwrap();
        assert_eq!(decode(&bounded).unwrap().1, p_px);
    }
}
