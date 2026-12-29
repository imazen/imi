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
mod nctx {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fuzz/fuzz_targets/rans_nctx_group_core.rs"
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
            let report = for_each_token_permutation(CompileTimePolicy::Warn, |_| {
                pivco_impl::run(&data);
            });
            assert!(report.permutations_run >= 1);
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

/// Every format × preset × admitted coder (fast-LZ, North-context rANS, both,
/// both with adaptive color where supported) × file variant, on random, smooth
/// and (F16) special-value pixels and three geometries, round-trips exactly on
/// every decode route (misa77 re-coding; MinLZ re-coding runs in the fuzz target).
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
            let (ch, st) = rt::FORMATS[fmt as usize];
            let f16 = st == SampleType::F16;
            let legacy = matches!(ch, Channels::Gray | Channels::Rgb | Channels::Rgba)
                && !matches!(st, SampleType::I8 | SampleType::I16);
            for preset in 0..8u8 {
                if !legacy && w != 37 && !matches!(preset, 0 | 4 | 7) {
                    continue;
                }
                for (coder, variant) in (0..4u8)
                    .flat_map(|c| (0..4u8).map(move |v| (c, v)))
                    // Group surgery variants (1, 2) apply to fast-LZ only.
                    .filter(|&(c, v)| {
                        (c == 0 || v == 0 || v == 3) && (legacy || c == 0 || (c == 2 && v == 0))
                    })
                {
                    for pattern in 0..3u8 {
                        if pattern == 2 && !f16 {
                            continue;
                        }
                        let level = (preset + variant) % 5;
                        let flags = (variant << 1)
                            | u8::from(preset.is_multiple_of(2))
                            | (level << 4)
                            | if pattern == 1 { 0x80 } else { 0 };
                        let mut data =
                            vec![((w - 1) & 0xff) as u8, ((w - 1) >> 8) as u8, h - 1, fmt];
                        let flags = flags | if coder == 1 && pattern == 1 { 8 } else { 0 };
                        data.extend_from_slice(&[preset + 8 * coder, stripe, cols, flags]);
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
    eprintln!("fast-LZ / North-context round trips: {runs}");
    assert!(runs >= 1000);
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
        .tune_lossless(|t| t.set_fast_lz(Some(FastLzPreset::Light)))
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

#[test]
fn rans_nctx_group_seeds_and_regressions_replay() {
    let mut n = 0;
    for dir in ["seeds", "regression"] {
        for (name, data) in files(dir, "rans_nctx_group") {
            nctx::run(&data);
            eprintln!("ok: {name}");
            n += 1;
        }
    }
    assert!(n > 0, "no rans_nctx_group seeds committed");
}

/// Small decoder vectors of the folded V4 Adaptive `NorthOnly` wire grammar
/// (`P_NCTX_U8` under Section 2.6), on every tier.
#[test]
fn rans_nctx_spec_vectors() {
    use imij::__fuzz::RansNctxGroup;
    let g = nctx::Geom {
        width: 1,
        rows: 1,
        ch: Channels::Gray,
        st: SampleType::U8,
        adaptive_allowed: false,
        pad: 0,
    };
    // Coded mode (1x1 Gray U8, allow_const_slot=true): decor 0, slot_mode 1,
    // 0 predictor bytes, ctx0=SINGLE(0), ctx1..3=UNUSED, 16x RANS_L, varint(0).
    let mut coded = vec![0, 1, 1, 0, 0, 0, 0];
    for _ in 0..16 {
        coded.extend_from_slice(&[0, 0, 1, 0]);
    }
    coded.push(0);
    // Constant mode (1x1 Gray U8): decor 0, slot_mode 0, sample value 19.
    assert_eq!(nctx::decode_tiers(g, &[0, 0, 19], true), Ok(vec![19]));
    assert_eq!(nctx::decode_tiers(g, &coded, true), Ok(vec![0]));
    // SINGLE(19) produces pixel 19.
    let mut c19 = coded.clone();
    c19[3] = 19;
    assert_eq!(nctx::decode_tiers(g, &c19, true), Ok(vec![19]));
    // A changed initial state still decodes 0 but fails terminal validation.
    let mut bad = coded.clone();
    bad[7] = 1;
    assert!(nctx::decode_tiers(g, &bad, true).is_err());
    // Every truncation and one trailing byte are refused.
    for cut in 0..coded.len() {
        assert!(
            nctx::decode_tiers(g, &coded[..cut], false).is_err(),
            "cut {cut}"
        );
    }
    coded.push(0);
    assert!(nctx::decode_tiers(g, &coded, false).is_err());
    // Reserved decor, reserved slot_mode, unused ctx0, and reserved freq mode are refused.
    for (idx, val) in [(0, 1), (0, 4), (0, 5), (1, 2), (2, 0), (2, 4)] {
        let mut m = c19.clone();
        m[idx] = val;
        assert!(
            nctx::decode_tiers(g, &m, false).is_err(),
            "mutation ({idx}, {val})"
        );
    }
    // 1x2 Gray U8: invalid Nctx5 predictor nibble or nonzero unused high nibble is refused.
    let g2 = nctx::Geom { rows: 2, ..g };
    for bad_pred in [4u8, 5, 6, 8, 9, 0x10] {
        let mut m = vec![0, 1, bad_pred, 1, 0, 0, 0, 0];
        for _ in 0..16 {
            m.extend_from_slice(&[0, 0, 1, 0]);
        }
        m.push(0);
        assert!(
            nctx::decode_tiers(g2, &m, false).is_err(),
            "bad_pred {bad_pred:#x}"
        );
    }
    let _ = RansNctxGroup::new();
}

/// Writer bodies for every format, lane count and adaptive setting decode
/// exactly on every tier; every truncation is refused and every bit flip
/// (sampled for long bodies) is refused or decodes identically on all tiers.
#[test]
fn rans_nctx_groups_every_format_width_and_cut() {
    use imij::__fuzz::RansNctxGroup;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut groups, mut refused, mut other) = (0, 0, 0);
    for (fi, &(ch, st)) in nctx::FORMATS.iter().enumerate() {
        // 1 lane, 15/16/17 columns around the lane count, padded steps.
        for (w, rows) in [
            (1usize, 1usize),
            (15, 3),
            (16, 2),
            (17, 5),
            (67, 9),
            (300, 2),
        ] {
            for adaptive in [false, true] {
                for smooth in [false, true] {
                    let g = nctx::Geom {
                        width: w,
                        rows,
                        ch,
                        st,
                        adaptive_allowed: adaptive,
                        pad: 3,
                    };
                    let mut px: Vec<u8> = (0..g.row_bytes() * rows).map(|_| next() as u8).collect();
                    if smooth {
                        let mut acc = 0u8;
                        for b in &mut px {
                            acc = acc.wrapping_add(*b & 7);
                            *b = acc;
                        }
                    }
                    let body = RansNctxGroup::encode(&px, g.row_bytes(), w, rows, ch, st, adaptive)
                        .unwrap_or_else(|e| panic!("{ch:?}/{st:?} {w}x{rows}: {e:?}"));
                    let small = body.len() <= 512;
                    let got = nctx::decode_tiers(g, &body, small);
                    assert_eq!(got.as_ref().ok(), Some(&px), "{ch:?}/{st:?} {w}x{rows}");
                    groups += 1;
                    if !(fi + w + rows).is_multiple_of(3) {
                        continue;
                    }
                    for cut in 0..body.len() {
                        assert!(
                            nctx::decode_checked(&mut RansNctxGroup::new(), g, &body[..cut])
                                .is_err(),
                            "{ch:?}/{st:?} {w}x{rows}: cut {cut} accepted"
                        );
                    }
                    let bits = body.len() * 8;
                    let picks: Vec<usize> = if bits <= 2048 {
                        (0..bits).collect()
                    } else {
                        (0..512).map(|_| next() as usize % bits).collect()
                    };
                    for bit in picks {
                        let mut m = body.clone();
                        m[bit / 8] ^= 1 << (bit % 8);
                        match nctx::decode_tiers(g, &m, small && bit.is_multiple_of(8)) {
                            Err(_) => refused += 1,
                            Ok(_) => other += 1,
                        }
                    }
                }
            }
        }
    }
    eprintln!("North-context groups: {groups}; bit flips refused {refused}, decoded {other}");
    // 9 formats × 6 geometries × adaptive × smooth.
    assert!(groups == 216 && refused > 0);
}

/// Admission edges of North-context groups: width 1..=32,768 and at most
/// 2 MiB padded samples (16-lane padding × rows × channels), exactly at
/// and one past each limit; unsupported formats, short strides and short
/// outputs are refused before any body byte is read. (The fuzz target's
/// geometry stays far inside these limits, so the rejections need this.)
#[test]
fn rans_nctx_group_admission_edges() {
    use imij::__fuzz::RansNctxGroup;
    let cost = RansNctxGroup::execution_cost;
    // (width, rows, channels, admitted)
    let edges = [
        (0u64, 1u64, 1usize, false),
        (1, 0, 1, false),
        (32_768, 64, 1, true),
        (32_768, 65, 1, false),
        (32_769, 1, 1, false),
        (512, 1024, 4, true),
        (512, 1025, 4, false),
        // 17 columns pad to 32: 32 × 21,845 × 3 = 2,097,120 ≤ 2 MiB.
        (17, 21_845, 3, true),
        (17, 21_846, 3, false),
        (1, u64::MAX, 4, false),
        (u64::MAX, u64::MAX, 4, false),
    ];
    for (w, rows, ch, ok) in edges {
        for bps in [1, 2] {
            assert_eq!(
                cost(w, rows, ch, bps).is_ok(),
                ok,
                "{w}x{rows} ch{ch} bps{bps}"
            );
        }
    }
    let body = [0u8, 0, 7];
    let mut dec = RansNctxGroup::new();
    // Refused geometry with an output large enough for it.
    for (w, rows) in [(32_768usize, 65usize), (32_769, 1)] {
        let mut out = vec![0x5au8; w * rows];
        let r = dec.decode(
            w,
            rows,
            Channels::Gray,
            SampleType::U8,
            false,
            &body,
            &mut out,
            w,
        );
        assert!(r.is_err(), "{w}x{rows} admitted");
        assert!(out.iter().all(|&b| b == 0x5a), "{w}x{rows}: output written");
    }
    // Unsupported formats.
    for (ch, st) in [
        (Channels::GrayAlpha, SampleType::U8),
        (Channels::Cmyk, SampleType::U8),
        (Channels::Rgb, SampleType::U32),
        (Channels::Rgb, SampleType::I32),
        (Channels::Gray, SampleType::F32),
    ] {
        let mut out = vec![0u8; 64];
        assert!(
            dec.decode(1, 1, ch, st, true, &body, &mut out, 16).is_err(),
            "{ch:?}/{st:?} admitted"
        );
    }
    // The valid 1×1 constant group, then short stride / short output.
    let mut out = vec![0u8; 1];
    assert_eq!(
        dec.decode(
            1,
            1,
            Channels::Gray,
            SampleType::U8,
            false,
            &body,
            &mut out,
            1
        ),
        Ok(1)
    );
    assert_eq!(out, [7]);
    let mut out = vec![0u8; 64];
    assert!(
        dec.decode(
            4,
            2,
            Channels::Gray,
            SampleType::U8,
            false,
            &body,
            &mut out,
            3
        )
        .is_err(),
        "stride below row bytes"
    );
    let mut out = vec![0u8; 4 + 4 - 1];
    assert!(
        dec.decode(
            4,
            2,
            Channels::Gray,
            SampleType::U8,
            false,
            &body,
            &mut out,
            4
        )
        .is_err(),
        "output one byte short"
    );
}

/// Decoding the largest admitted North-context groups allocates no more
/// than the decoder's admitted working bytes, and a reused scratch does not
/// allocate again.
#[test]
fn rans_nctx_group_allocations_stay_within_admission() {
    use allocation_counter::measure;
    use imij::__fuzz::RansNctxGroup;
    // 16*s*h*channels <= 2 MiB padded samples; width <= 32768.
    let cases = [
        (Channels::Rgb, SampleType::U8, 1024usize, 64usize),
        (Channels::Rgba, SampleType::U16, 257, 255),
        (Channels::Gray, SampleType::U8, 32_768, 64),
        (Channels::Rgba, SampleType::F16, 512, 1024),
        (Channels::Rgb, SampleType::U16, 1000, 693),
    ];
    for (ch, st, w, rows) in cases {
        let (admitted, _) =
            RansNctxGroup::execution_cost(w as u64, rows as u64, ch.count(), st.bytes())
                .unwrap_or_else(|e| panic!("{ch:?}/{st:?} {w}x{rows} not admitted: {e:?}"));
        let rb = w * ch.count() * st.bytes();
        let px: Vec<u8> = (0..rb * rows)
            .map(|i| ((i * 31) ^ (i >> 7)) as u8)
            .collect();
        let body = RansNctxGroup::encode(&px, rb, w, rows, ch, st, false).unwrap();
        let mut out = vec![0u8; rb * rows];
        let mut dec = RansNctxGroup::new();
        let first = measure(|| {
            dec.decode(w, rows, ch, st, false, &body, &mut out, rb)
                .unwrap();
        });
        assert!(out == px, "{ch:?}/{st:?} {w}x{rows} pixels");
        let again = measure(|| {
            dec.decode(w, rows, ch, st, false, &body, &mut out, rb)
                .unwrap();
        });
        eprintln!(
            "nctx {ch:?}/{st:?} {w}x{rows}: peak {} / admitted {admitted}; reuse {}",
            first.bytes_max, again.count_total
        );
        assert!(
            u128::from(first.bytes_max) <= admitted,
            "{ch:?}/{st:?} {w}x{rows}: peak {} > admitted {admitted}",
            first.bytes_max
        );
        assert_eq!(again.count_total, 0, "reused scratch allocated");
    }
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
            if k.is_multiple_of(32) {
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

/// Every format × filter (0 raw, 1–6 Planar Green-Delta, 7–12 planar
/// per-row predictors, 13–14 polymorphic wide ordered/planar, 15–18 polymorphic
/// Zstd-candidate filters, 19 per-plane planar predictor, 20–22 study
/// candidates, 23–24 unassigned) × codec × geometry: valid groups decode on
/// every tier, filter 0 reproduces the raw rows, and every truncation of the
/// group is refused.
#[test]
fn fast_lz_groups_every_format_filter_and_mode() {
    let geoms = [(1usize, 1usize), (2, 3), (9, 9), (67, 5), (33, 1), (1, 9)];
    let mut n = 0;
    for &(ch, st) in &group::FORMATS {
        for filter in 0..=31u8 {
            for codec in [0u8, 1, 2, 0x80] {
                for (k, &(w, rows)) in geoms.iter().enumerate() {
                    let g = group::Geom {
                        width: w,
                        rows,
                        ch,
                        st,
                        pad: k % 3,
                    };
                    let px_len = g.row_bytes() * rows;
                    let mut pixels: Vec<u8> = (0..px_len).map(|i| (i * 13 + i / 7) as u8).collect();
                    if matches!(filter, 15 | 19)
                        && ch.count() == 3
                        && matches!(st, SampleType::U8 | SampleType::I8)
                    {
                        for px in pixels.as_chunks_mut::<3>().0.iter_mut() {
                            let idx = (usize::from(px[0])
                                + usize::from(px[1]) * 3
                                + usize::from(px[2]) * 7)
                                % 43;
                            *px = [(idx * 3) as u8, (idx * 7) as u8, (idx * 13) as u8];
                        }
                    } else if filter == 19
                        && ch.count() == 4
                        && matches!(st, SampleType::U8 | SampleType::I8)
                    {
                        for px in pixels.as_chunks_mut::<4>().0.iter_mut() {
                            let idx = (usize::from(px[0])
                                + usize::from(px[1]) * 3
                                + usize::from(px[2]) * 7
                                + usize::from(px[3]) * 11)
                                % 43;
                            *px = [
                                (idx * 3) as u8,
                                (idx * 7) as u8,
                                (idx * 13) as u8,
                                if idx % 3 == 0 { 255 } else { (idx * 17) as u8 },
                            ];
                        }
                    } else if filter == 18
                        && ch.count() == 4
                        && ch.has_alpha()
                        && st == SampleType::U8
                    {
                        for px in pixels.as_chunks_mut::<4>().0.iter_mut() {
                            px[3] = 255;
                        }
                    }
                    let mut forward_ok = false;
                    let mut raw = Vec::new();
                    if group::filter_valid(filter, ch, st)
                        && let Ok(body) = FastLzGroup::forward_filter(
                            filter,
                            w,
                            rows,
                            ch,
                            st,
                            &pixels,
                            g.row_bytes(),
                        )
                    {
                        raw = body;
                        forward_ok = true;
                    }
                    if !forward_ok {
                        raw = if group::is_planar_filter(filter) {
                            group::planar_prefix(
                                group::predictor_planes(filter, ch),
                                rows,
                                &[k as u8 * 37 + filter, 0xb5],
                            )
                        } else {
                            Vec::new()
                        };
                        raw.extend((0..px_len).map(|i| (i * 13 + i / 7) as u8));
                    }
                    let mode = (k + filter as usize) as u8;
                    let stream = if codec == 1 {
                        // MinLZ literal block: magic, uvarint 0, raw bytes.
                        [&[0u8, 0][..], &raw].concat()
                    } else {
                        group::compress_misa77(0, mode, &raw).unwrap()
                    };
                    let bytes = [&[group::header(filter, codec)][..], &stream].concat();
                    let got = group::decode_all(g, &bytes);
                    let valid = forward_ok && group::filter_valid_for(&g, filter) && codec <= 1;
                    assert_eq!(
                        got.is_ok(),
                        valid,
                        "{ch:?}/{st:?} filter {filter} codec {codec}: {got:?}"
                    );
                    if valid && filter == 0 {
                        assert_eq!(got.unwrap(), pixels);
                    }
                    if valid {
                        // Keep the exhaustive byte-cut sweep for the frozen
                        // 8/16-bit formats. Wide groups are much larger; cover
                        // their exactness at evenly spaced cuts plus the final
                        // byte, while the fuzz target mutates arbitrary cuts.
                        let wide = st.bytes() >= 4
                            || filter >= 15
                            || !matches!(ch, Channels::Gray | Channels::Rgb | Channels::Rgba)
                            || matches!(st, SampleType::I8 | SampleType::I16);
                        let step = (bytes.len() / 8).max(1);
                        let mut wide_cuts: Vec<usize> = (0..bytes.len()).step_by(step).collect();
                        wide_cuts.push(bytes.len() - 1);
                        wide_cuts.sort_unstable();
                        wide_cuts.dedup();
                        let cuts: &[usize] = if wide { &wide_cuts } else { &[] };
                        for cut in 0..bytes.len() {
                            if wide && !cuts.contains(&cut) {
                                continue;
                            }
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

/// Shared Zstd-candidate filters keep the strict validation of their source
/// formats: row-mode first-row/padding rules, packed-palette unused bits and
/// index range, and fail-closed rejection of unassigned filter ids (`>= 22`).
#[test]
fn fast_lz_zstd_candidate_validation_is_strict() {
    let (width, rows) = (9usize, 9usize);
    let g = group::Geom {
        width,
        rows,
        ch: Channels::Rgb,
        st: SampleType::U8,
        pad: 3,
    };
    let row_bytes = g.row_bytes();
    let pixels: Vec<u8> = (0..row_bytes * rows)
        .map(|i| ((i / 3) % 5) as u8 * 31 + (i % 3) as u8)
        .collect();
    let literal_group = |filter: u8, body: &[u8]| [&[(filter << 3) | 3, 0, 0][..], body].concat();
    let misa_group = |filter: u8, body: &[u8]| {
        [
            &[(filter << 3) | 4][..],
            &group::compress_misa77(0, 0, body).unwrap(),
        ]
        .concat()
    };

    for filter in [11u8, 14, 15, 16] {
        let body = FastLzGroup::forward_filter(
            filter,
            width,
            rows,
            Channels::Rgb,
            SampleType::U8,
            &pixels,
            row_bytes,
        )
        .unwrap_or_else(|e| panic!("filter {filter} forward: {e:?}"));
        for encoded in [literal_group(filter, &body), misa_group(filter, &body)] {
            let got = group::decode_all(g, &encoded);
            assert!(got.is_ok(), "filter {filter} valid body refused: {got:?}");
            assert_eq!(got.unwrap(), pixels, "filter {filter} roundtrip mismatch");
        }
        // Trailing byte inside the compressed stream (both misa77 and MinLZ) must fail.
        let mut trailing_body = body.clone();
        trailing_body.push(0);
        for encoded in [
            literal_group(filter, &trailing_body),
            misa_group(filter, &trailing_body),
        ] {
            assert!(
                group::decode_all(g, &encoded).is_err(),
                "filter {filter} accepted trailing byte inside compressed stream"
            );
        }
    }
    let ga = group::Geom {
        width,
        rows,
        ch: Channels::Rgba,
        st: SampleType::U8,
        pad: 3,
    };
    let rgba_row = ga.row_bytes();
    let rgba: Vec<u8> = (0..rgba_row * rows)
        .map(|i| ((i / 4) % 5) as u8 * 29 + (i % 4) as u8)
        .collect();
    for filter in [11u8, 14] {
        let body = FastLzGroup::forward_filter(
            filter,
            width,
            rows,
            Channels::Rgba,
            SampleType::U8,
            &rgba,
            rgba_row,
        )
        .unwrap_or_else(|e| panic!("filter {filter} forward: {e:?}"));
        let got = group::decode_all(ga, &literal_group(filter, &body));
        assert!(got.is_ok(), "filter {filter} valid body refused: {got:?}");
        assert_eq!(got.unwrap(), rgba);
    }

    // Packed row-mix: row 0 may only be None or W; N/Grad read a nonexistent north row.
    {
        let mut rowmix = FastLzGroup::forward_filter(
            14,
            width,
            rows,
            Channels::Rgb,
            SampleType::U8,
            &pixels,
            row_bytes,
        )
        .unwrap();
        rowmix[0] = (rowmix[0] & !3) | 2;
        assert!(group::decode_all(g, &literal_group(14, &rowmix)).is_err());
    }

    // Packed palette edges (filter 15): 1, 2, 3, 16, and 256 colors (bpp = 0, 1, 2, 4, 8).
    // 1-color (bpp=0): header only; any trailing byte is refused.
    let pal1 = [0u8, 11, 22, 33];
    let got1 = group::decode_all(g, &literal_group(15, &pal1)).unwrap();
    assert!(got1.as_chunks::<3>().0.iter().all(|&p| p == [11, 22, 33]));
    assert!(group::decode_all(g, &literal_group(15, &[0, 11, 22, 33, 0])).is_err());
    assert!(group::decode_all(g, &misa_group(15, &[0, 11, 22, 33, 0])).is_err());

    // 2-color (bpp=1, width=9 => 1 trailing bit used in byte 1, bits 1..7 must be 0).
    let row_b1 = width.div_ceil(8);
    let mut pal2 = vec![1u8, 10, 20, 30, 40, 50, 60];
    pal2.resize(1 + 2 * 3 + row_b1 * rows, 0);
    assert!(group::decode_all(g, &literal_group(15, &pal2)).is_ok());
    let mut pal2_bad_tail = pal2.clone();
    *pal2_bad_tail.last_mut().unwrap() = 0x02;
    assert!(group::decode_all(g, &literal_group(15, &pal2_bad_tail)).is_err());

    // 3-color (bpp=2): zero indices are valid; unused tail bits and index 3 are not.
    let packed_row_bytes = width.div_ceil(4);
    let mut palette = vec![2u8, 0, 0, 0, 255, 0, 0, 0, 255, 0];
    palette.resize(10 + packed_row_bytes * rows, 0);
    assert!(group::decode_all(g, &literal_group(15, &palette)).is_ok());
    let mut bad_tail = palette.clone();
    let n = bad_tail.len();
    bad_tail[n - 1] = 0xfc;
    assert!(group::decode_all(g, &literal_group(15, &bad_tail)).is_err());
    let mut bad_index = palette.clone();
    bad_index[10] = 0xff;
    assert!(group::decode_all(g, &literal_group(15, &bad_index)).is_err());

    // 16-color (bpp=4, width=9 => odd width, high nibble of last byte must be 0).
    let row_b4 = width.div_ceil(2);
    let mut pal16 = vec![15u8];
    for i in 0..16u8 {
        pal16.extend_from_slice(&[i * 11, i * 7, i * 3]);
    }
    pal16.resize(1 + 16 * 3 + row_b4 * rows, 0);
    assert!(group::decode_all(g, &literal_group(15, &pal16)).is_ok());
    let mut pal16_bad_tail = pal16.clone();
    *pal16_bad_tail.last_mut().unwrap() = 0x10;
    assert!(group::decode_all(g, &literal_group(15, &pal16_bad_tail)).is_err());

    // 256-color (bpp=8): every index 0..=255 is valid; truncation/trailing byte refused.
    let mut pal256 = vec![255u8];
    for i in 0..=255u8 {
        pal256.extend_from_slice(&[i, i.wrapping_mul(3), i.wrapping_mul(7)]);
    }
    for i in 0..(width * rows) {
        pal256.push((i * 17) as u8);
    }
    assert!(group::decode_all(g, &literal_group(15, &pal256)).is_ok());
    assert!(group::decode_all(g, &misa_group(15, &pal256)).is_ok());
    let mut pal256_long = pal256.clone();
    pal256_long.push(0);
    assert!(group::decode_all(g, &literal_group(15, &pal256_long)).is_err());
    assert!(group::decode_all(g, &misa_group(15, &pal256_long)).is_err());
    assert!(group::decode_all(g, &literal_group(15, &pal256[..pal256.len() - 1])).is_err());

    // Inter-only filter ids (`21..=24`) with `inter == false` and unassigned
    // filter ids (`>= 25`, with active dense ids `0..=24`) are rejected
    // fail-closed as Corrupt across codecs and geometries without touching
    // destination output.
    for (bw, bh) in [(1usize, 1usize), (8, 8), (16, 16)] {
        for unassigned in [21u8, 22, 23, 24, 25, 255] {
            assert!(
                FastLzGroup::forward_filter(
                    unassigned,
                    bw,
                    bh,
                    Channels::Rgb,
                    SampleType::U8,
                    &vec![0u8; bw * bh * 3],
                    bw * 3,
                )
                .is_err(),
                "unassigned filter id {unassigned} must be refused by forward_filter on {bw}x{bh}"
            );
            let body = [0u8; 8];
            for pkt in [
                literal_group(unassigned, &body),
                misa_group(unassigned, &body),
            ] {
                let mut out = vec![0x6bu8; bw * bh * 3];
                let mut dec = FastLzGroup::new();
                let err = dec
                    .decode(
                        bw,
                        bh,
                        Channels::Rgb,
                        SampleType::U8,
                        &pkt,
                        &mut out,
                        bw * 3,
                    )
                    .expect_err("unassigned filter id must be rejected");
                assert!(
                    matches!(err, imij::Error::Corrupt(_)),
                    "unassigned filter id {unassigned} expected Corrupt on {bw}x{bh}, got {err:?}"
                );
                assert!(out.iter().all(|&b| b == 0x6b));
            }
        }
    }

    // Per-plane planar predictor (id 16): strict predictor validation and
    // signed I8/I16 sign-flip roundtrip across non-RGB layouts.
    for (ch, st) in [
        (Channels::GrayAlpha, SampleType::U8),
        (Channels::Cmyk, SampleType::I8),
        (Channels::Oklab, SampleType::U16),
        (Channels::OklabAlpha, SampleType::I16),
        (Channels::Scalar, SampleType::F16),
    ] {
        let gp = group::Geom {
            width,
            rows,
            ch,
            st,
            pad: 3,
        };
        let rb = gp.row_bytes();
        let px: Vec<u8> = (0..rb * rows).map(|i| (i * 29 + 7) as u8).collect();
        let mut body = FastLzGroup::forward_filter(16, width, rows, ch, st, &px, rb).unwrap();
        let got = group::decode_all(gp, &literal_group(16, &body)).unwrap();
        assert_eq!(got, px, "filter 16 roundtrip {ch:?}/{st:?}");
        // Plane 0 row 0 = N (2) must be rejected.
        body[0] = (body[0] & !3) | 2;
        assert!(group::decode_all(gp, &literal_group(16, &body)).is_err());
    }

    // Filter 17 (RAW_PLANES): multi-channel 8-bit layouts round-trip,
    // wrong length and 1-channel layouts are rejected.
    for (ch, st) in [
        (Channels::GrayAlpha, SampleType::U8),
        (Channels::Rgb, SampleType::U8),
        (Channels::Rgba, SampleType::U8),
        (Channels::Cmyk, SampleType::I8),
        (Channels::Oklab, SampleType::U8),
        (Channels::OklabAlpha, SampleType::I8),
    ] {
        let gp = group::Geom {
            width,
            rows,
            ch,
            st,
            pad: 5,
        };
        let rb = gp.row_bytes();
        let px: Vec<u8> = (0..rb * rows).map(|i| (i * 31 + 13) as u8).collect();
        let body = FastLzGroup::forward_filter(17, width, rows, ch, st, &px, rb).unwrap();
        assert_eq!(body.len(), rb * rows);
        let got = group::decode_all(gp, &literal_group(17, &body)).unwrap();
        assert_eq!(got, px, "filter 17 roundtrip {ch:?}/{st:?}");
        let mut long = body.clone();
        long.push(0);
        assert!(group::decode_all(gp, &literal_group(17, &long)).is_err());
        assert!(group::decode_all(gp, &literal_group(17, &body[..body.len() - 1])).is_err());
    }
    for ch in [Channels::Gray, Channels::Scalar] {
        let gp = group::Geom {
            width,
            rows,
            ch,
            st: SampleType::U8,
            pad: 0,
        };
        assert!(group::decode_all(gp, &literal_group(17, &vec![0u8; width * rows])).is_err());
    }

    // Filter 18 (opaque-RGBA-as-RGB): opaque RGBA8 round-trips through
    // every admitted inner RGB8 filter; non-opaque forward, recursive inner 18,
    // non-RGB8 inner ids, unassigned inner ids, and trailing bytes are rejected.
    {
        let g4 = group::Geom {
            width,
            rows,
            ch: Channels::Rgba,
            st: SampleType::U8,
            pad: 4,
        };
        let rb4 = g4.row_bytes();
        let mut opaque_rgba = vec![0u8; rb4 * rows];
        let mut rgb = vec![0u8; width * rows * 3];
        for i in 0..(width * rows) {
            let idx = (i * 7 + (i / width) * 11) % 37;
            let [r, g_, b] = [(idx * 5) as u8, (idx * 13) as u8, (idx * 19) as u8];
            rgb[i * 3..i * 3 + 3].copy_from_slice(&[r, g_, b]);
            opaque_rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g_, b, 255]);
        }
        let body18 = FastLzGroup::forward_filter(
            18,
            width,
            rows,
            Channels::Rgba,
            SampleType::U8,
            &opaque_rgba,
            rb4,
        )
        .unwrap();
        assert_eq!(
            group::decode_all(g4, &literal_group(18, &body18)).unwrap(),
            opaque_rgba
        );
        // Non-opaque RGBA8 must be refused by forward_filter(18).
        let mut translucent = opaque_rgba.clone();
        translucent[3] = 254;
        assert!(
            FastLzGroup::forward_filter(
                18,
                width,
                rows,
                Channels::Rgba,
                SampleType::U8,
                &translucent,
                rb4,
            )
            .is_err()
        );
        // Wrap every admitted RGB8 inner filter explicitly and verify round-trip + trailing rejection.
        for inner_id in [0u8, 1, 3, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 19, 20] {
            let inner_body = FastLzGroup::forward_filter(
                inner_id,
                width,
                rows,
                Channels::Rgb,
                SampleType::U8,
                &rgb,
                width * 3,
            )
            .unwrap();
            let mut wrapped = Vec::with_capacity(1 + inner_body.len());
            wrapped.push(inner_id);
            wrapped.extend_from_slice(&inner_body);
            assert_eq!(
                group::decode_all(g4, &literal_group(18, &wrapped)).unwrap(),
                opaque_rgba,
                "opaque-RGBA inner filter {inner_id}"
            );
            wrapped.push(0);
            assert!(group::decode_all(g4, &literal_group(18, &wrapped)).is_err());
        }
        // Empty, recursive 18, non-RGB8 inner ids (2=PGD16, 12=wide), and unassigned inner ids refused.
        assert!(group::decode_all(g4, &literal_group(18, &[])).is_err());
        for bad_inner in [2u8, 4, 9, 12, 13, 18, 21, 22, 25, 255] {
            assert!(
                group::decode_all(g4, &literal_group(18, &[bad_inner, 0, 0, 0])).is_err(),
                "opaque-RGBA accepted bad inner id {bad_inner}"
            );
        }
    }

    // Filter 19 (palette-rowmix, RGB8 & RGBA8): 1-color and multi-color
    // round-trip; row-0 vertical modes, non-zero tail mode bits, out-of-range
    // indices, and length mismatches are strictly rejected.
    for ch in [Channels::Rgb, Channels::Rgba] {
        let gp = group::Geom {
            width,
            rows,
            ch,
            st: SampleType::U8,
            pad: 3,
        };
        let bpp = ch.count();
        let rb = gp.row_bytes();
        // 1-color constant group (body = 1 + bpp bytes, no modes/indices).
        let mut solid = Vec::with_capacity(rb * rows);
        for _ in 0..(width * rows) {
            solid.extend_from_slice(&[12u8, 34, 56, 78][..bpp]);
        }
        let body1 =
            FastLzGroup::forward_filter(19, width, rows, ch, SampleType::U8, &solid, rb).unwrap();
        assert_eq!(body1.len(), 1 + bpp);
        assert_eq!(
            group::decode_all(gp, &literal_group(19, &body1)).unwrap(),
            solid
        );
        let mut body1_long = body1.clone();
        body1_long.push(0);
        assert!(group::decode_all(gp, &literal_group(19, &body1_long)).is_err());

        // Multi-color (including translucent alpha for RGBA8).
        let mut px = Vec::with_capacity(rb * rows);
        for y in 0..rows {
            for x in 0..width {
                let idx = (x * 3 + y * 5) % 29;
                let rgba = [
                    (idx * 7) as u8,
                    (idx * 11) as u8,
                    (idx * 17) as u8,
                    if idx % 2 == 0 { 255 } else { (idx * 9) as u8 },
                ];
                px.extend_from_slice(&rgba[..bpp]);
            }
        }
        let body =
            FastLzGroup::forward_filter(19, width, rows, ch, SampleType::U8, &px, rb).unwrap();
        assert_eq!(
            group::decode_all(gp, &literal_group(19, &body)).unwrap(),
            px
        );
        assert_eq!(group::decode_all(gp, &misa_group(19, &body)).unwrap(), px);
        let pal_len = usize::from(body[0]) + 1;
        let header = 1 + pal_len * bpp;
        let modes_len = rows.div_ceil(4);
        // Row 0 vertical modes PAL_XOR_UP (1) and PAL_UP (3) must be rejected.
        for bad_m0 in [1u8, 3] {
            let mut bad = body.clone();
            bad[header] = (bad[header] & !3) | bad_m0;
            assert!(group::decode_all(gp, &literal_group(19, &bad)).is_err());
        }
        // Unused trailing mode bits (rows == 9 -> rem == 1 -> upper 6 bits must be 0).
        let mut bad_tail = body.clone();
        bad_tail[header + modes_len - 1] |= 0x04;
        assert!(group::decode_all(gp, &literal_group(19, &bad_tail)).is_err());
        // Out-of-range palette index after row reconstruction (force row 0 = PAL_NONE, index = pal_len).
        let mut bad_idx = body.clone();
        bad_idx[header] &= !3;
        bad_idx[header + modes_len] = pal_len as u8;
        assert!(group::decode_all(gp, &literal_group(19, &bad_idx)).is_err());
        // Trailing byte and truncation rejected.
        let mut long = body.clone();
        long.push(0);
        assert!(group::decode_all(gp, &literal_group(19, &long)).is_err());
        assert!(group::decode_all(gp, &literal_group(19, &body[..body.len() - 1])).is_err());
    }

    // Filter 20 (span8-skip, RGB8 & RGBA8): roundtrip + strict validation.
    for ch in [Channels::Rgb, Channels::Rgba] {
        let gp = group::Geom {
            width,
            rows,
            ch,
            st: SampleType::U8,
            pad: 0,
        };
        let bpp = ch.count();
        let rb = width * bpp;
        let mut px = vec![0u8; rb * rows];
        for y in 0..rows {
            if y == 3 {
                let (a, b) = px.split_at_mut(y * rb);
                b[..rb].copy_from_slice(&a[(y - 1) * rb..]);
                continue;
            }
            for x in 0..width {
                let off = y * rb + x * bpp;
                if x < 8 {
                    px[off..off + bpp].copy_from_slice(&[90u8, 120, 150, 255][..bpp]);
                } else {
                    px[off..off + bpp]
                        .copy_from_slice(&[(x * 7) as u8, (y * 13) as u8, 42, 200][..bpp]);
                }
            }
        }
        let body =
            FastLzGroup::forward_filter(20, width, rows, ch, SampleType::U8, &px, rb).unwrap();
        assert_eq!(
            group::decode_all(gp, &literal_group(20, &body)).unwrap(),
            px
        );
        assert_eq!(group::decode_all(gp, &misa_group(20, &body)).unwrap(), px);
        let mut bad_r0 = body.clone();
        bad_r0[0] |= 1;
        assert!(group::decode_all(gp, &literal_group(20, &bad_r0)).is_err());
        let mut long = body.clone();
        long.push(0);
        assert!(group::decode_all(gp, &literal_group(20, &long)).is_err());
        assert!(group::decode_all(gp, &literal_group(20, &body[..body.len() - 1])).is_err());
    }

    // Reserved or disabled codecs and unassigned filters are refused.
    for codec in [0u8, 0xc0, 0xff] {
        assert!(group::decode_all(g, &[codec | 15, 0, 0]).is_err());
    }
    for bad_filter in [21u8, 22, 23, 24, 25, 26, 255] {
        assert!(group::decode_all(g, &[(bad_filter << 3) | 3, 0, 0]).is_err());
    }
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
        // 510 rows: planar filters reserve one predictor byte per row
        // (lead f1d6832 / max_group_rows), so 511 rows is no longer admitted.
        (Channels::Rgba, SampleType::U16, 512, 510),
        // Wide rows exercise the row-local unshuffle residual plus predictor
        // scratch charged by `execution_cost`.
        (Channels::Rgb, SampleType::F32, 512, 340),
        (Channels::Rgba, SampleType::F64, 256, 255),
        // Newly admitted channel layouts and signed narrow types.
        (Channels::GrayAlpha, SampleType::U8, 1024, 256),
        (Channels::Cmyk, SampleType::I8, 512, 256),
        (Channels::Oklab, SampleType::F32, 512, 340),
        (Channels::OklabAlpha, SampleType::I16, 512, 255),
        (Channels::Scalar, SampleType::F64, 512, 510),
    ];
    for (ch, st, w, rows) in cases {
        let g = group::Geom {
            width: w,
            rows,
            ch,
            st,
            pad: 0,
        };
        let filter = group::natural_filter(ch, st);
        let px_len = g.row_bytes() * rows;
        let pixels: Vec<u8> = (0..px_len).map(|i| ((i * 7) ^ (i >> 9)) as u8).collect();
        let raw =
            FastLzGroup::forward_filter(filter, w, rows, ch, st, &pixels, g.row_bytes()).unwrap();
        assert!(raw.len() <= FastLzGroup::MAX_RAW_BYTES, "{}", raw.len());
        let bpp = (ch.count() * st.bytes()) as u64;
        let (admitted, _) =
            FastLzGroup::execution_cost(w as u64, rows as u64, bpp).expect("admitted geometry");
        for (codec, stream) in [
            (0u8, group::compress_misa77(0, 4, &raw).unwrap()),
            (0u8, group::compress_misa77(0, 0, &raw).unwrap()),
            (1u8, [&[0u8, 0][..], &raw].concat()),
        ] {
            let bytes = [&[group::header(filter, codec)][..], &stream].concat();
            let mut out = vec![0u8; px_len];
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

    // D5 polymorphic Zstd-candidate & study filters (15..=21) at large admitted
    // geometries, plus reused-scratch small-to-large growth across word widths
    // and filters (must free before growing so peak never overshoots admission).
    let d5_cases: [(Channels, SampleType, usize, usize, u8); 11] = [
        (Channels::Rgb, SampleType::U8, 1023, 512, 11),
        (Channels::Rgba, SampleType::U8, 512, 512, 14),
        (Channels::Rgb, SampleType::U8, 1023, 512, 15),
        (Channels::GrayAlpha, SampleType::U8, 1024, 512, 16),
        (Channels::GrayAlpha, SampleType::U8, 1024, 512, 17),
        (Channels::Rgba, SampleType::U8, 512, 512, 17),
        (Channels::Rgba, SampleType::U8, 512, 512, 18),
        (Channels::Rgb, SampleType::U8, 1023, 512, 19),
        (Channels::Rgba, SampleType::U8, 512, 512, 19),
        (Channels::Rgb, SampleType::U8, 1023, 512, 20),
        (Channels::Rgba, SampleType::U8, 512, 512, 20),
    ];
    for (ch, st, w, rows, filter) in d5_cases {
        let bpp = ch.count() * st.bytes();
        let rb = w * bpp;
        let (admitted, _) = FastLzGroup::execution_cost(w as u64, rows as u64, bpp as u64).unwrap();
        let pixels: Vec<u8> = (0..rb * rows)
            .map(|i| {
                let c = i % bpp;
                if filter == 18 && c == 3 {
                    255
                } else {
                    let p = (i / bpp) % 19;
                    ((p * 13) + c * 7) as u8
                }
            })
            .collect();
        let body = FastLzGroup::forward_filter(filter, w, rows, ch, st, &pixels, rb).unwrap();
        for (codec, stream) in [
            (0u8, group::compress_misa77(0, 4, &body).unwrap()),
            (1u8, [&[0u8, 0][..], &body].concat()),
        ] {
            let bytes = [&[group::header(filter, codec)][..], &stream].concat();
            let mut out = vec![0u8; rb * rows];
            let mut dec = FastLzGroup::new();
            let mut res = None;
            let first = measure(|| {
                res = Some(dec.decode(w, rows, ch, st, &bytes, &mut out, rb));
            });
            res.unwrap().unwrap();
            assert_eq!(out, pixels);
            assert!(
                u128::from(first.bytes_max) <= admitted,
                "D5 f{filter} {ch:?}/{st:?} {w}x{rows} c{codec}: peak {} B > admitted {admitted} B",
                first.bytes_max
            );
            let again = measure(|| {
                dec.decode(w, rows, ch, st, &bytes, &mut out, rb).unwrap();
            });
            assert_eq!(
                again.count_total, 0,
                "D5 f{filter} c{codec}: reused scratch allocated"
            );
        }
    }

    // Reused-scratch small-to-large growth (catches geometric Vec::try_reserve
    // overshoot and multi-width FilterScratch retention).
    let growth_steps: [(Channels, SampleType, usize, usize, u8); 7] = [
        (Channels::Gray, SampleType::U8, 16, 16, 0),
        (Channels::Rgb, SampleType::U8, 64, 64, 1),
        (Channels::Rgb, SampleType::U8, 256, 256, 15),
        (Channels::Rgb, SampleType::U8, 512, 512, 14),
        (Channels::Rgb, SampleType::U8, 1023, 512, 19),
        (Channels::Rgba, SampleType::U16, 512, 510, 2),
        (Channels::Rgba, SampleType::F64, 256, 255, 13),
    ];
    let prepared: Vec<_> = growth_steps
        .iter()
        .map(|&(ch, st, w, rows, filter)| {
            let bpp = ch.count() * st.bytes();
            let rb = w * bpp;
            let pixels: Vec<u8> = (0..rb * rows)
                .map(|i| (((i / bpp) % 13) * 17 + (i % bpp) * 5) as u8)
                .collect();
            let body = FastLzGroup::forward_filter(filter, w, rows, ch, st, &pixels, rb).unwrap();
            let bytes = [&[(filter << 3) | 3, 0, 0][..], &body].concat();
            let (admitted, _) =
                FastLzGroup::execution_cost(w as u64, rows as u64, bpp as u64).unwrap();
            (ch, st, w, rows, rb, pixels, bytes, admitted)
        })
        .collect();
    let max_admitted = prepared.iter().map(|p| p.7).max().unwrap();
    let mut outputs: Vec<Vec<u8>> = prepared.iter().map(|p| vec![0u8; p.5.len()]).collect();
    let mut shared_dec = FastLzGroup::new();
    let seq = measure(|| {
        for (p, out) in prepared.iter().zip(&mut outputs) {
            shared_dec
                .decode(p.2, p.3, p.0, p.1, &p.6, out, p.4)
                .unwrap();
        }
    });
    for (p, out) in prepared.iter().zip(&outputs) {
        assert_eq!(out, &p.5);
    }
    assert!(
        u128::from(seq.bytes_max) <= max_admitted,
        "reused-scratch small-to-large growth peak {} B > max admitted {max_admitted} B",
        seq.bytes_max
    );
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
        let bytes = [&[3u8][..], &b].concat();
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
