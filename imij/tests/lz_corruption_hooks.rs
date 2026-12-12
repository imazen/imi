//! Raw MinLZ block and fast-LZ group corruption through the doc-hidden
//! `imij::__fuzz` hooks (feature `__fuzz`):
//!
//! `cargo test -p imij --features __fuzz --test lz_corruption_hooks`
//!
//! - replays the committed seeds and regression artifacts of the
//!   `minlz_block` and `fast_lz_group` fuzz targets through the same cores
//!   the nightly fuzz bins run (`fuzz/fuzz_targets/*_core.rs`), including
//!   every archmage token permutation;
//! - deterministic MinLZ block sweeps (truncation at every byte, every bit
//!   flip, extreme varints) over every committed MinLZ seed block: each must
//!   be refused or decode, never panic or write outside its output, and
//!   every tier must agree;
//! - fast-LZ groups of every format × filter × misa77 mode, with raw-size
//!   payload checks and exact admission accounting via `allocation_counter`;
//! - fast-LZ round trips (`fast_lz_roundtrip` core): pixels of every format
//!   (F16 NaN/Inf/subnormal bit patterns included) through every preset,
//!   re-coded and raw-filter variants, must come back exactly on every
//!   decode route, compared by XXH3-128 digest.
#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

mod block {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/minlz_block_core.rs"
    ));
}
mod pivco_impl {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/pivco_core.rs"
    ));
}
mod group {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/fast_lz_group_core.rs"
    ));
}
#[allow(dead_code)]
mod surgery {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/v4_surgery.rs"
    ));
}
mod rt {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/fast_lz_roundtrip_core.rs"
    ));
}

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use imij::__fuzz::{FastLzGroup, minlz};
use imij::{Channels, SampleType};

/// Files of `fuzz/<dir>/<target>/`, sorted; a missing directory is an error
/// (no graceful skips).
fn files(dir: &str, target: &str) -> Vec<(String, Vec<u8>)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../fuzz")
        .join(dir)
        .join(target);
    let mut out: Vec<_> = fs::read_dir(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()) && e.file_name() != "README.md")
        .map(|e| {
            let name = format!("{dir}/{target}/{}", e.file_name().to_string_lossy());
            (name, fs::read(e.path()).unwrap())
        })
        .collect();
    out.sort();
    out
}

fn tier_outcomes(data: &[u8]) -> Option<Result<Vec<u8>, ()>> {
    let first = block::decode_once(data);
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        let got = block::decode_once(data);
        assert!(
            got == first,
            "MinLZ tier {} ({perm}) differs",
            minlz::active_tier()
        );
    });
    assert!(report.permutations_run >= 1);
    first
}

#[test]
fn minlz_block_seeds_and_regressions_replay() {
    let mut n = 0;
    for dir in ["seeds", "regression"] {
        for (name, data) in files(dir, "minlz_block") {
            block::run(&data);
            tier_outcomes(&data);
            eprintln!("ok: {name}");
            n += 1;
        }
    }
    assert!(n > 0, "no minlz_block seeds committed");
}

#[test]
fn fast_lz_group_seeds_and_regressions_replay() {
    let mut n = 0;
    for dir in ["seeds", "regression"] {
        for (name, data) in files(dir, "fast_lz_group") {
            // misa77 only in the stable build; MinLZ-encode inputs replay as
            // raw-stream inputs are skipped by the core (no compressor).
            group::run(&data, &group::compress_misa77);
            eprintln!("ok: {name}");
            n += 1;
        }
    }
    assert!(n > 0, "no fast_lz_group seeds committed");
}

#[test]
fn pivco_seeds_and_regressions_replay_on_every_tier() {
    let mut n = 0;
    for dir in ["seeds", "regression"] {
        for (name, data) in files(dir, "pivco") {
            pivco_impl::run(&data);
            eprintln!("ok: {name}");
            n += 1;
        }
    }
    assert!(n > 0, "no pivco seeds committed");
}

#[test]
fn fast_lz_roundtrip_seeds_and_regressions_replay() {
    let mut n = 0;
    for dir in ["seeds", "regression"] {
        for (name, data) in files(dir, "fast_lz_roundtrip") {
            rt::run(&data, &group::compress_misa77);
            eprintln!("ok: {name}");
            n += 1;
        }
    }
    assert!(n > 0, "no fast_lz_roundtrip seeds committed");
}

/// Every format × preset × file variant, on random, smooth and (F16)
/// special-value pixels and three geometries, round-trips exactly on every
/// decode route (misa77 re-coding; MinLZ re-coding runs in the fuzz target).
#[test]
fn fast_lz_roundtrip_every_format_preset_and_variant() {
    // F16 bit patterns: NaN (quiet, signalling, negative), +-Inf, -0,
    // smallest/largest subnormal, largest finite, all ones.
    const SPECIAL: [u16; 10] = [
        0x7e00, 0x7c01, 0xfe00, 0x7c00, 0xfc00, 0x8000, 0x0001, 0x03ff, 0x7bff, 0xffff,
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed as u8
            })
            .collect()
    };
    let mut runs = 0;
    // (width, height, stripe byte, cols byte): one row; odd sizes with
    // 3-row stripes and automatic column groups; column groups of 5.
    for (w, h, stripe, cols) in [(1u16, 1u8, 0u8, 1u8), (37, 11, 3, 0), (70, 9, 0, 5)] {
        for fmt in 0..rt::FORMATS.len() as u8 {
            let f16 = rt::FORMATS[fmt as usize].1 == SampleType::F16;
            for preset in 0..5u8 {
                for variant in 0..4u8 {
                    for pattern in 0..3u8 {
                        if pattern == 2 && !f16 {
                            continue;
                        }
                        let level = (preset + variant) % 5;
                        let flags = (variant << 1)
                            | u8::from(preset % 2 == 0)
                            | (level << 4)
                            | if pattern == 1 { 0x80 } else { 0 };
                        let mut data =
                            vec![((w - 1) & 0xff) as u8, ((w - 1) >> 8) as u8, h - 1, fmt];
                        data.extend_from_slice(&[preset, stripe, cols, flags]);
                        match pattern {
                            2 => data.extend(SPECIAL.iter().flat_map(|v| v.to_le_bytes())),
                            _ => data.extend(random(97)),
                        }
                        // Token permutations on the small geometries only.
                        rt::run_with(&data, &group::compress_misa77, w < 64);
                        runs += 1;
                    }
                }
            }
        }
    }
    eprintln!("fast-LZ round trips: {runs}");
    assert!(runs >= 400);
}

/// The round-trip oracle is not vacuous: a source that differs from the
/// encoded pixels in one bit must be reported, with its row.
#[test]
fn fast_lz_roundtrip_oracle_reports_a_one_bit_difference() {
    use imij::{FastLzPreset, ImageInfo, ImageRef, ImiEncoderConfig, Metadata};
    let info = ImageInfo::new(19, 7, Channels::Rgb, SampleType::U16);
    let px: Vec<u8> = (0..info.row_bytes() * 7)
        .map(|i| (i * 7 % 251) as u8)
        .collect();
    let file = ImiEncoderConfig::lossless()
        .tune_lossless(|t| t.fast_lz = Some(FastLzPreset::Light))
        .encode_samples(ImageRef::packed(&px, &info), &Metadata::default())
        .unwrap();
    rt::check_routes(&file, &info, &px, xxhash_rust::xxh3::xxh3_128(&px), true);
    let mut wrong = px.clone();
    let at = info.row_bytes() * 4 + 3;
    wrong[at] ^= 1;
    let err = std::panic::catch_unwind(|| {
        rt::check_routes(
            &file,
            &info,
            &wrong,
            xxhash_rust::xxh3::xxh3_128(&wrong),
            false,
        )
    })
    .expect_err("a one-bit source difference was not reported");
    let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        msg.contains("first differing row 4"),
        "unexpected report: {msg}"
    );
}

/// Committed MinLZ seed blocks that decode (valid encoder output of every
/// upstream level).
fn valid_blocks() -> Vec<(String, Vec<u8>, Vec<u8>)> {
    files("seeds", "minlz_block")
        .into_iter()
        .filter_map(|(name, b)| match block::decode_once(&b) {
            Some(Ok(px)) => Some((name, b, px)),
            _ => None,
        })
        .collect()
}

fn check_mutant(m: &[u8]) {
    // `run` asserts the write bounds and route agreement on its own.
    block::run(m);
}

#[test]
fn minlz_blocks_truncation_bitflip_and_trailing_bytes() {
    let blocks = valid_blocks();
    assert!(
        blocks.len() >= 8,
        "too few valid MinLZ seed blocks: {}",
        blocks.len()
    );
    let full = std::env::var("IMIJ_LZ_SWEEP").is_ok_and(|v| v == "full");
    let (mut err, mut same, mut other) = (0usize, 0usize, 0usize);
    // One reused decoder (as a group worker holds it) for every mutant; the
    // full multi-route `run` contract on every 32nd mutant.
    let mut dec = minlz::Decoder::new();
    let mut k = 0usize;
    for (name, b, px) in &blocks {
        let mut tally = |m: &[u8]| {
            k += 1;
            if k % 32 == 0 {
                check_mutant(m);
            }
            match block::decode_exact(&mut dec, m) {
                Some(Ok(got)) if &got == px => same += 1,
                Some(Ok(_)) => other += 1,
                _ => err += 1,
            }
        };
        // Every truncation; a truncated block can never reproduce the
        // original (exact consumption), except the trivial empty literal.
        for cut in 0..b.len() {
            let m = &b[..cut];
            if let Some(Ok(got)) = block::decode_once(m) {
                assert!(
                    got != *px || px.is_empty(),
                    "{name}: truncation at {cut} still decoded the original"
                );
            }
            tally(m);
        }
        // Bit flips: all for small blocks (or full sweep), sampled otherwise.
        let bits = b.len() * 8;
        let picks: Vec<usize> = if full || bits <= 8 * 384 {
            (0..bits).collect()
        } else {
            let mut s = 0x9e37_79b9u64 ^ bits as u64;
            (0..1024)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    s as usize % bits
                })
                .collect()
        };
        let mut m = b.clone();
        for bit in picks {
            m[bit / 8] ^= 1 << (bit % 8);
            tally(&m);
            m[bit / 8] ^= 1 << (bit % 8);
        }
        // Trailing bytes: the block format requires exact consumption.
        for tail in [&[0u8][..], &[0xff], &[0; 64]] {
            let mut m = b.clone();
            m.extend_from_slice(tail);
            tally(&m);
        }
        eprintln!("{name}: {} bytes", b.len());
    }
    eprintln!("MinLZ block sweep: {err} refused, {same} neutral, {other} other output");
    assert!(err > 0);
}

#[test]
fn minlz_extreme_header_varints() {
    let mut cases: Vec<Vec<u8>> = Vec::new();
    let varint = |mut v: u64| {
        let mut o = Vec::new();
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                o.push(b);
                return o;
            }
            o.push(b | 0x80);
        }
    };
    for v in [
        0u64,
        1,
        63,
        64,
        (8 << 20) - 1,
        8 << 20,
        (8 << 20) + 1,
        (1 << 24) - 1,
        1 << 24,
        (1 << 24) | 1,
        (1 << 24) | (8 << 20),
        (1 << 24) | ((1 << 24) - 1),
        2 << 24,
        u32::MAX as u64,
        u32::MAX as u64 + 1,
        u64::MAX,
    ] {
        for body in [&[][..], &[0u8], &[0u8; 80], &[0xffu8; 80]] {
            let mut b = vec![0u8];
            b.extend_from_slice(&varint(v));
            b.extend_from_slice(body);
            cases.push(b);
        }
    }
    // Overlong and unterminated varints.
    cases.push([&[0u8][..], &[0x80; 10], &[0]].concat());
    cases.push([&[0u8][..], &[0xff; 9], &[0x02]].concat());
    cases.push([&[0u8][..], &[0x80; 20]].concat());
    for c in &cases {
        check_mutant(c);
        tier_outcomes(c);
        // The block header admits at most 8 MiB.
        if let Ok(n) = minlz::decoded_len(c) {
            assert!(n <= minlz::MAX_BLOCK_SIZE);
        }
    }
}

/// Every format × filter × misa77 mode × geometry: valid groups decode on
/// every tier, filter 0 reproduces the raw rows, and every truncation of
/// the group is refused.
#[test]
fn fast_lz_groups_every_format_filter_and_mode() {
    let geoms = [(1usize, 1usize), (2, 3), (7, 9), (67, 5), (33, 1), (1, 9)];
    let mut n = 0;
    for &(ch, st) in &group::FORMATS {
        for filter in 0..=7u8 {
            for codec in [0u8, 1, 2] {
                for (k, &(w, rows)) in geoms.iter().enumerate() {
                    let g = group::Geom {
                        width: w,
                        rows,
                        ch,
                        st,
                        pad: k % 3,
                    };
                    let raw_len = g.row_bytes() * rows;
                    let raw: Vec<u8> = (0..raw_len).map(|i| (i * 13 + i / 7) as u8).collect();
                    let mode = (k + filter as usize) as u8;
                    let stream = if codec == 1 {
                        // MinLZ literal block: magic, uvarint 0, raw bytes.
                        [&[0u8, 0][..], &raw].concat()
                    } else {
                        group::compress_misa77(0, mode, &raw).unwrap()
                    };
                    let bytes = [&[filter, codec][..], &stream].concat();
                    let got = group::decode_all(g, &bytes);
                    let valid = group::filter_valid(filter, ch, st) && codec <= 1;
                    assert_eq!(
                        got.is_ok(),
                        valid,
                        "{ch:?}/{st:?} filter {filter} codec {codec}: {got:?}"
                    );
                    if valid && filter == 0 {
                        assert_eq!(got.unwrap(), raw);
                    }
                    if valid {
                        for cut in 0..bytes.len() {
                            let r = group::decode_all(g, &bytes[..cut]);
                            assert!(
                                r.is_err(),
                                "{ch:?}/{st:?} f{filter} c{codec}: cut {cut} accepted"
                            );
                        }
                    }
                    n += 1;
                }
            }
        }
    }
    eprintln!("{n} fast-LZ groups checked");
}

/// Group decode allocations on the calling thread stay within the admitted
/// working bytes (`execution_cost`), for both codecs, the largest group
/// geometry and a reused scratch (which must not allocate again).
#[test]
fn fast_lz_group_allocations_stay_within_admission() {
    use allocation_counter::measure;
    let cases = [
        (Channels::Rgb, SampleType::U8, 1024usize, 64usize),
        (Channels::Rgba, SampleType::U16, 257, 255),
        (Channels::Gray, SampleType::U8, 4096, 127),
        // Largest admitted groups: pixel cap (524,288) and raw cap (~2 MiB).
        (Channels::Rgb, SampleType::U8, 1023, 512),
        (Channels::Rgba, SampleType::U16, 512, 511),
    ];
    for (ch, st, w, rows) in cases {
        let g = group::Geom {
            width: w,
            rows,
            ch,
            st,
            pad: 0,
        };
        let raw_len = g.row_bytes() * rows;
        assert!(raw_len <= FastLzGroup::MAX_RAW_BYTES, "{raw_len}");
        let bpp = (ch.count() * st.bytes()) as u64;
        let (admitted, _) =
            FastLzGroup::execution_cost(w as u64, rows as u64, bpp).expect("admitted geometry");
        let raw: Vec<u8> = (0..raw_len).map(|i| ((i * 7) ^ (i >> 9)) as u8).collect();
        let filter = group::natural_filter(ch, st);
        for (codec, stream) in [
            (0u8, group::compress_misa77(0, 4, &raw).unwrap()),
            (0u8, group::compress_misa77(0, 0, &raw).unwrap()),
            (1u8, [&[0u8, 0][..], &raw].concat()),
        ] {
            let bytes = [&[filter, codec][..], &stream].concat();
            let mut out = vec![0u8; raw_len];
            let mut dec = FastLzGroup::new();
            let mut res = None;
            let first = measure(|| {
                res = Some(dec.decode(w, rows, ch, st, &bytes, &mut out, g.row_bytes()));
            });
            res.unwrap().unwrap();
            assert!(
                u128::from(first.bytes_max) <= admitted,
                "{ch:?}/{st:?} {w}x{rows} codec {codec}: peak {} B > admitted {admitted} B",
                first.bytes_max
            );
            let again = measure(|| {
                dec.decode(w, rows, ch, st, &bytes, &mut out, g.row_bytes())
                    .unwrap();
            });
            assert_eq!(
                again.count_total, 0,
                "{ch:?}/{st:?} codec {codec}: reused scratch allocated: {again:?}"
            );
            eprintln!(
                "{ch:?}/{st:?} {w}x{rows} codec {codec}: peak {} B of {admitted} B admitted",
                first.bytes_max
            );
        }
    }
}

/// MinLZ SIMD-block groups (the committed upstream seed blocks, wrapped as
/// Gray8 `n × 1` raw-filter groups): the decoder's SIMD scratch (token,
/// offset and escape streams, literal buffer, PivCo banks) must stay within
/// the admitted working bytes, and a reused scratch must not allocate.
#[test]
fn fast_lz_minlz_simd_group_allocations_stay_within_admission() {
    use allocation_counter::measure;
    let mut simd = 0;
    for (name, b, px) in valid_blocks() {
        let n = px.len();
        let is_simd = b.len() > 4 && {
            let (mut v, mut i) = (0u64, 1usize);
            loop {
                let c = b[i];
                v |= u64::from(c & 0x7f) << (7 * (i - 1));
                i += 1;
                if c < 0x80 || i > 10 {
                    break v >= 1 << 24;
                }
            }
        };
        if n == 0 || n > 524_288 || !is_simd {
            continue;
        }
        simd += 1;
        let (admitted, _) = FastLzGroup::execution_cost(n as u64, 1, 1).unwrap();
        let bytes = [&[0u8, 1][..], &b].concat();
        let mut out = vec![0u8; n];
        let mut dec = FastLzGroup::new();
        let mut res = None;
        let first = measure(|| {
            res = Some(dec.decode(n, 1, Channels::Gray, SampleType::U8, &bytes, &mut out, n));
        });
        res.unwrap().unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(out, px, "{name}");
        assert!(
            u128::from(first.bytes_max) <= admitted,
            "{name}: SIMD group peak {} B > admitted {admitted} B",
            first.bytes_max
        );
        let again = measure(|| {
            dec.decode(n, 1, Channels::Gray, SampleType::U8, &bytes, &mut out, n)
                .unwrap();
        });
        assert_eq!(
            again.count_total, 0,
            "{name}: reused SIMD scratch allocated"
        );
        eprintln!(
            "{name}: {n} B SIMD group peak {} B of {admitted} B admitted",
            first.bytes_max
        );
    }
    assert!(simd >= 4, "too few SIMD seed blocks: {simd}");
}
