// Phase A: Pure-safe (`#![forbid(unsafe_code)]`) MinLZ v1.1 cross-oracle audit,
// generic byte corpus benchmark, 48 MP image pool comparison (including `UltraSimd`,
// `reference_codec` Light/Heavy/Entropy, and `zenzstd` L1/L3/L9), and full
// 16-witness x {1t, 2t, 4t, 8t} QOI sweep with strip-adaptive MinLZ.

use crate::filters::{
    PlanarReconScratch, packed_north_delta_decode_inplace, packed_north_delta_encode,
    planar_green_delta_decode, planar_green_delta_encode,
};
use crate::safe_minlz;
use rayon::prelude::*;
use serde::Serialize;
use std::cell::RefCell;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

struct SharedWorkerScratch {
    sdec: safe_minlz::Decoder,
    rdec: reference_codec::Decompressor,
    zdec: zenzstd::Decompressor,
    tmp: Vec<u8>,
    psc: PlanarReconScratch,
}

impl SharedWorkerScratch {
    fn new() -> Self {
        Self {
            sdec: safe_minlz::Decoder::new(),
            rdec: reference_codec::Decompressor::new(),
            zdec: zenzstd::Decompressor::new(),
            tmp: Vec::new(),
            psc: PlanarReconScratch::default(),
        }
    }
}

thread_local! {
    static TLS_WORKER: RefCell<SharedWorkerScratch> = RefCell::new(SharedWorkerScratch::new());
}

pub type BoxErr = Box<dyn Error + Send + Sync>;

fn xxh3_hex(bytes: &[u8]) -> String {
    format!("{:032x}", zenhash::xxh3_128(bytes))
}

fn read_witness(dir: &Path) -> Result<(usize, usize, Vec<u8>), BoxErr> {
    let size = fs::read_to_string(dir.join("size"))?;
    let mut it = size.split_whitespace();
    let w: usize = it.next().ok_or("missing width")?.parse()?;
    let h: usize = it.next().ok_or("missing height")?.parse()?;
    let raw = fs::read(dir.join("pixels"))?;
    assert_eq!(raw.len(), w * h * 3);
    Ok((w, h, raw))
}

fn bench_ms<F: FnMut() -> u64 + Send + 'static>(
    label: &str,
    elements: u64,
    rounds: usize,
    mut f: F,
) -> f64 {
    let report = zenbench::run(|suite| {
        suite.group(label, move |group| {
            group
                .config()
                .min_rounds(rounds)
                .max_rounds(rounds)
                .auto_rounds(false)
                .sample_target_ns(2_000_000)
                .min_sample_ns(2_000_000)
                .warmup_time(Duration::from_millis(12))
                .max_wall_time(Duration::from_secs(12));
            group.throughput(zenbench::Throughput::Elements(elements));
            group.bench("run", move |b| {
                b.iter(|| black_box(f()));
            });
        });
    });
    if let Some(g) = report.comparisons.first() {
        let mut ts: Vec<f64> = g
            .samples
            .iter()
            .map(|s| s.compensated_ns[0] as f64 / s.iterations as f64)
            .collect();
        ts.sort_by(|a, b| a.total_cmp(b));
        return ts[ts.len() / 2] / 1e6;
    }
    0.0
}

// ============================================================================
// 1. Cross-Oracle & Adversarial Malformed Audit for `safe_minlz`
// ============================================================================

pub fn verify_safe_minlz(witness_root: &Path) -> Result<(), BoxErr> {
    let mut dec_safe = safe_minlz::Decoder::new();
    eprintln!(
        "Verifying safe_minlz (tier: {}) against upstream minlz across all 13 levels...",
        dec_safe.active_tier()
    );

    let all_levels = [
        minlz::Level::SuperFast,
        minlz::Level::Fastest,
        minlz::Level::Balanced,
        minlz::Level::Smallest,
        minlz::Level::Ultra,
        minlz::Level::SuperFastSimd,
        minlz::Level::FastestSimd,
        minlz::Level::BalancedSimd,
        minlz::Level::SmallestSimd,
        minlz::Level::UltraSimd,
        minlz::Level::SuperFastSimdDelta,
        minlz::Level::FastestSimdDelta,
        minlz::Level::BalancedSimdDelta,
    ];

    // Synthetic mixed corpus covering short repeats, overlaps, delta counters, literals, edge lengths.
    let mut mixed = Vec::with_capacity(210_000);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    while mixed.len() < 200_000 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let n = ((s >> 48) as usize % 64) + 1;
        match (s >> 40) % 5 {
            0 if mixed.len() > 80 => {
                let off = ((s >> 24) as usize % 64) + 1;
                for _ in 0..n {
                    let b = mixed[mixed.len() - off];
                    mixed.push(b);
                }
            }
            1 => {
                for i in 0..n {
                    mixed.extend_from_slice(
                        &((i as u32).wrapping_mul(7).wrapping_add(s as u32)).to_le_bytes(),
                    );
                }
            }
            2 => {
                let b = (s >> 32) as u8;
                mixed.extend(std::iter::repeat_n(b, n * 3));
            }
            3 => {
                mixed.extend((0..n).map(|i| b"etaoin shrdlu cmfwyp vbgkqjxz\n"[(i + n) % 30]));
            }
            _ => {
                for _ in 0..n {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    mixed.push((s >> 32) as u8);
                }
            }
        }
    }

    let mut enc_buf = Vec::new();
    let mut out_safe = Vec::new();
    let mut out_ref = Vec::new();
    let mut sample_blocks: Vec<Vec<u8>> = Vec::new();

    for &sz in &[
        0usize, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129, 1000, 30_000, 65_536, 200_000,
    ] {
        let input = &mixed[..sz];
        for &lvl in &all_levels {
            minlz::encode(&mut enc_buf, input, lvl)?;
            minlz::decode(&mut out_ref, &enc_buf)?;
            assert_eq!(out_ref, input, "ref mismatch sz={sz} lvl={lvl:?}");
            assert_eq!(
                safe_minlz::decoded_len(&enc_buf)?,
                sz,
                "decoded_len mismatch sz={sz} lvl={lvl:?}"
            );
            dec_safe.decode(&mut out_safe, &enc_buf)?;
            assert_eq!(out_safe, input, "safe_minlz mismatch sz={sz} lvl={lvl:?}");

            if sz == 30_000 || sz == 200_000 {
                sample_blocks.push(enc_buf.clone());
            }
        }
    }

    // Real image strips from witnesses
    for cname in ["photo-4000", "map-4000", "screen-4000", "indexed-4000"] {
        let (w, h, rgb) = read_witness(&witness_root.join(cname))?;
        let rows = h.min(128);
        let mut pgd = Vec::new();
        planar_green_delta_encode(&rgb[..w * rows * 3], w, rows, &mut pgd);
        for &lvl in &[
            minlz::Level::Fastest,
            minlz::Level::Smallest,
            minlz::Level::FastestSimd,
            minlz::Level::SmallestSimd,
            minlz::Level::UltraSimd,
            minlz::Level::BalancedSimdDelta,
        ] {
            minlz::encode(&mut enc_buf, &pgd, lvl)?;
            dec_safe.decode(&mut out_safe, &enc_buf)?;
            assert_eq!(out_safe, pgd, "real strip mismatch {cname} {lvl:?}");
            sample_blocks.push(enc_buf.clone());
        }
    }

    // Adversarial malformed / truncated / mutated inputs: ZERO panics and strict parity with upstream!
    let mut malformed_tested = 0usize;
    let mut rng = 0xd1b5_4a32_d192_ed03u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for bad_edge in [
        &[][..],
        &[1u8],
        &[0u8, 0xff],
        &[
            0u8, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02,
        ],
        &[0u8, 0x00, 0x00, 0x00, 0x01, 0x00],
        &[0u8, 0x01, 0x00, 0x00, 0x02, 0x00],
    ] {
        let r_ref = minlz::decode(&mut out_ref, bad_edge);
        let r_safe = dec_safe.decode(&mut out_safe, bad_edge);
        assert_eq!(r_ref.is_ok(), r_safe.is_ok(), "edge mismatch {bad_edge:?}");
        malformed_tested += 1;
    }

    for blk in &sample_blocks {
        if blk.len() < 4 {
            continue;
        }
        // Truncations
        for cut in [1usize, 2, 3, blk.len() / 2, blk.len() - 1] {
            let mut sub = blk[..cut].to_vec();
            let r_ref = minlz::decode(&mut out_ref, &sub);
            let r_safe = dec_safe.decode(&mut out_safe, &sub);
            assert_eq!(r_ref.is_ok(), r_safe.is_ok(), "trunc cut={cut} parity");
            if r_ref.is_ok() {
                assert_eq!(out_safe, out_ref);
            }
            sub.clear();
            malformed_tested += 1;
        }
        // Single-byte flips + deletions + trailing garbage
        for _ in 0..8 {
            let mut mut_blk = blk.clone();
            let idx = (next_u64() as usize) % mut_blk.len();
            match next_u64() % 3 {
                0 => mut_blk[idx] ^= 1u8 << ((next_u64() & 7) as u8),
                1 => {
                    mut_blk.remove(idx);
                }
                _ => {
                    mut_blk.push(0x42);
                }
            }
            let r_ref = minlz::decode(&mut out_ref, &mut_blk);
            let r_safe = dec_safe.decode(&mut out_safe, &mut_blk);
            assert_eq!(
                r_ref.is_ok(),
                r_safe.is_ok(),
                "mutated parity mismatch idx={idx}"
            );
            if r_ref.is_ok() {
                assert_eq!(out_safe, out_ref, "mutated ok-output mismatch");
            }
            malformed_tested += 1;
        }
    }

    eprintln!(
        "safe_minlz cross-oracle audit PASSED: 100% byte-exact across all 13 levels, real strips, and {malformed_tested} malformed cases!"
    );
    Ok(())
}

// ============================================================================
// 2. Strip-Adaptive MinLZ Helper (100% Standard MinLZ v1.1 Blocks!)
// ============================================================================

/// Chooses between Classic (`Level::Smallest`) and SIMD (`simd_level`) per strip using
/// standard MinLZ v1.1 blocks (zero wire format changes). Picks Classic when the strip
/// payload is tiny (`< 16 KiB`) or SIMD saves `< 8%` (or `< 25%` under `16 KiB` down to `8 KiB`).
pub fn encode_adaptive_minlz(raw: &[u8], simd_level: minlz::Level) -> Result<Vec<u8>, BoxErr> {
    let mut classic = Vec::new();
    minlz::encode(&mut classic, raw, minlz::Level::Smallest)?;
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

// ============================================================================
// 3. Generic Byte Corpora Benchmark (`safe_minlz` vs `minlz` vs `ref` vs `zenzstd`)
// ============================================================================

#[derive(Serialize)]
pub struct GenericArmRow {
    pub arm: String,
    pub safety: String,
    pub compressed_bytes: usize,
    pub ratio_pct: f64,
    pub decode_ms: f64,
    pub decode_gb_s: f64,
}

#[derive(Serialize)]
pub struct GenericCorpusRow {
    pub corpus: String,
    pub raw_bytes: usize,
    pub digest: String,
    pub arms: Vec<GenericArmRow>,
}

fn collect_sorted_files(root: &Path, ext: &str, max_bytes: usize) -> Vec<u8> {
    let mut paths: Vec<PathBuf> = Vec::new();
    fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = fs::read_dir(dir) {
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
            entries.sort();
            for p in entries {
                if p.is_dir() {
                    walk(&p, ext, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some(ext) {
                    out.push(p);
                }
            }
        }
    }
    walk(root, ext, &mut paths);
    paths.sort();
    let mut buf = Vec::new();
    for p in paths {
        if let Ok(bytes) = fs::read(&p) {
            buf.extend_from_slice(&bytes);
            if buf.len() >= max_bytes {
                buf.truncate(max_bytes);
                break;
            }
        }
    }
    buf
}

fn build_generic_corpora(corpus_root: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();

    // If pre-staged files exist under `corpus_root` (so Zen 4 & M6 run on identical bytes!), read them.
    for name in ["rust-src-1m", "markdown-docs"] {
        let p = corpus_root.join(format!("{name}.bin"));
        if let Ok(b) = fs::read(&p)
            && !b.is_empty()
        {
            out.push((name.into(), b));
        }
    }
    if out.is_empty() {
        let rs = collect_sorted_files(&corpus_root.join("imij/src"), "rs", 1 << 20);
        if rs.len() >= 65_536 {
            out.push(("rust-src-1m".into(), rs));
        }
        let mut md = Vec::new();
        for rel in ["SPEC.md", "README.md"] {
            if let Ok(b) = fs::read(corpus_root.join(rel)) {
                md.extend_from_slice(&b);
            }
        }
        let more_md = collect_sorted_files(&corpus_root.join("docs"), "md", 512 << 10);
        md.extend_from_slice(&more_md);
        if md.len() > (512 << 10) {
            md.truncate(512 << 10);
        }
        if md.len() >= 32_768 {
            out.push(("markdown-docs".into(), md));
        }
    }

    // 3. Deterministic structured JSON logs (512 KiB)
    let mut json = Vec::with_capacity(512 << 10);
    let methods = ["GET", "POST", "PUT", "DELETE"];
    let paths = [
        "/v4/images/decode",
        "/v4/images/encode",
        "/v4/healthz",
        "/v4/metrics/tiles",
        "/v4/codecs/lossless",
    ];
    let statuses = [200, 200, 200, 201, 204, 304, 400, 404, 503];
    let mut st = 0x1234_5678_9abc_def1u64;
    let mut seq = 0u64;
    while json.len() < (512 << 10) {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let m = methods[(st >> 56) as usize % methods.len()];
        let p = paths[(st >> 48) as usize % paths.len()];
        let code = statuses[(st >> 40) as usize % statuses.len()];
        let lat_us = 120 + ((st >> 20) & 4095);
        let bytes = 4096 + ((st >> 8) & 65535);
        let line = format!(
            "{{\"ts\":179680{:06},\"seq\":{},\"method\":\"{}\",\"path\":\"{}\",\"status\":{},\"lat_us\":{},\"bytes\":{},\"host\":\"node-{:02}\"}}\n",
            seq / 10,
            seq,
            m,
            p,
            code,
            lat_us,
            bytes,
            (st & 15)
        );
        json.extend_from_slice(line.as_bytes());
        seq += 1;
    }
    json.truncate(512 << 10);
    out.push(("json-logs-512k".into(), json));

    // 4. Deterministic structured binary telemetry (512 KiB: timestamp u64 + 4x i32 counters + u16 flags)
    let mut bin = Vec::with_capacity(512 << 10);
    let mut ts = 1_796_800_000_000u64;
    let mut c = [1000i32, -500, 4096, 12];
    let mut st2 = 0xf00d_cafe_beef_1234u64;
    while bin.len() < (512 << 10) {
        st2 = st2.wrapping_mul(6364136223846793005).wrapping_add(1);
        ts += 1000 + ((st2 >> 56) & 31);
        bin.extend_from_slice(&ts.to_le_bytes());
        for (k, val) in c.iter_mut().enumerate() {
            let delta = (((st2 >> (k * 8)) & 31) as i32) - 16;
            *val = val.wrapping_add(delta);
            bin.extend_from_slice(&val.to_le_bytes());
        }
        let flags = ((st2 >> 48) as u16) & 0x00ff;
        bin.extend_from_slice(&flags.to_le_bytes());
    }
    bin.truncate(512 << 10);
    out.push(("bin-telem-512k".into(), bin));

    out
}

fn bench_generic_corpora(repo_root: &Path) -> Result<Vec<GenericCorpusRow>, BoxErr> {
    let corpora = build_generic_corpora(repo_root);
    let mut rows = Vec::new();

    for (name, raw) in corpora {
        let n = raw.len();
        let digest = xxh3_hex(&raw);
        let mut arms = Vec::new();

        // MinLZ pairs (upstream unsafe vs pure-safe safe_minlz on identical wire bytes!)
        for &(tag, lvl) in &[
            ("minlz-fast", minlz::Level::Fastest),
            ("minlz-small", minlz::Level::Smallest),
            ("minlz-simd-fast", minlz::Level::FastestSimd),
            ("minlz-simd-small", minlz::Level::SmallestSimd),
            ("minlz-simd-ultra", minlz::Level::UltraSimd),
        ] {
            let mut wire = Vec::new();
            minlz::encode(&mut wire, &raw, lvl)?;
            let cbytes = wire.len();
            let ratio_pct = (cbytes as f64 / n as f64) * 100.0;

            // Verify both
            let mut out = vec![0u8; n];
            minlz::decode(&mut out, &wire)?;
            assert_eq!(out, raw, "{name} {tag} unsafe mismatch");
            out.fill(0);
            let mut sdec = safe_minlz::Decoder::new();
            sdec.decode(&mut out, &wire)?;
            assert_eq!(out, raw, "{name} {tag} safe mismatch");

            // Bench upstream unsafe minlz
            let w_ref = Arc::new(wire);
            let w1 = Arc::clone(&w_ref);
            let mut buf_ref = vec![0u8; n];
            let ms_ref = bench_ms(
                &format!("gen/{name}/{tag}-unsafe"),
                n as u64,
                20,
                move || {
                    minlz::decode(&mut buf_ref, &w1).unwrap();
                    u64::from(buf_ref[0] ^ buf_ref[n - 1])
                },
            );
            arms.push(GenericArmRow {
                arm: format!("{tag}-unsafe"),
                safety: "unsafe-simd".into(),
                compressed_bytes: cbytes,
                ratio_pct,
                decode_ms: ms_ref,
                decode_gb_s: (n as f64) / (ms_ref * 1e6),
            });

            // Bench pure-safe safe_minlz
            let w2 = Arc::clone(&w_ref);
            let mut buf_safe = vec![0u8; n];
            let mut sdec = safe_minlz::Decoder::new();
            let ms_safe = bench_ms(&format!("gen/{name}/{tag}-safe"), n as u64, 20, move || {
                sdec.decode(&mut buf_safe, &w2).unwrap();
                u64::from(buf_safe[0] ^ buf_safe[n - 1])
            });
            arms.push(GenericArmRow {
                arm: format!("{tag}-safe"),
                safety: "forbid-unsafe".into(),
                compressed_bytes: cbytes,
                ratio_pct,
                decode_ms: ms_safe,
                decode_gb_s: (n as f64) / (ms_safe * 1e6),
            });
        }

        // reference_codec (Light 5, Heavy 6, Entropy 13)
        for &(tag, mode) in &[
            (
                "ref-light-5",
                reference_codec::CompressionMode::LightOptimal,
            ),
            (
                "ref-heavy-6",
                reference_codec::CompressionMode::HeavyOptimal,
            ),
            (
                "ref-entropy-13",
                reference_codec::CompressionMode::EntropyOptimal,
            ),
        ] {
            let wire = Arc::new(reference_codec::compress(&raw, mode)?);
            let cbytes = wire.len();
            let mut out = vec![0u8; n];
            let mut dec = reference_codec::Decompressor::new();
            dec.decompress(&wire, &mut out, reference_codec::Unstoppable)?;
            assert_eq!(out, raw, "{name} {tag} mismatch");

            let w1 = Arc::clone(&wire);
            let mut buf = vec![0u8; n];
            let mut dec = reference_codec::Decompressor::new();
            let ms = bench_ms(&format!("gen/{name}/{tag}"), n as u64, 20, move || {
                dec.decompress(&w1, &mut buf, reference_codec::Unstoppable)
                    .unwrap();
                u64::from(buf[0] ^ buf[n - 1])
            });
            arms.push(GenericArmRow {
                arm: tag.into(),
                safety: "forbid-unsafe".into(),
                compressed_bytes: cbytes,
                ratio_pct: (cbytes as f64 / n as f64) * 100.0,
                decode_ms: ms,
                decode_gb_s: (n as f64) / (ms * 1e6),
            });
        }

        // zenzstd L1, L3, L9 (pure-safe)
        for &(tag, lvl) in &[("zenzstd-1", 1i32), ("zenzstd-3", 3), ("zenzstd-9", 9)] {
            let wire = Arc::new(zenzstd::compress(
                &raw,
                zenzstd::CompressionLevel::Level(lvl),
            ));
            let cbytes = wire.len();
            let mut out = vec![0u8; n];
            let mut dec = zenzstd::Decompressor::new();
            let outcome = dec
                .decompress(&wire, &mut out, zenzstd::Unstoppable)
                .map_err(|e| format!("zenzstd dec err: {e:?}"))?;
            assert_eq!(outcome.output_written(), n);
            assert_eq!(out, raw, "{name} {tag} mismatch");

            let w1 = Arc::clone(&wire);
            let mut buf = vec![0u8; n];
            let mut dec = zenzstd::Decompressor::new();
            let ms = bench_ms(&format!("gen/{name}/{tag}"), n as u64, 20, move || {
                dec.decompress(&w1, &mut buf, zenzstd::Unstoppable).unwrap();
                u64::from(buf[0] ^ buf[n - 1])
            });
            arms.push(GenericArmRow {
                arm: tag.into(),
                safety: "forbid-unsafe".into(),
                compressed_bytes: cbytes,
                ratio_pct: (cbytes as f64 / n as f64) * 100.0,
                decode_ms: ms,
                decode_gb_s: (n as f64) / (ms * 1e6),
            });
        }

        eprintln!("=== GENERIC CORPUS: {name} ({n} B) ===");
        for a in &arms {
            eprintln!(
                "  {:24} [{:13}] | {:9} B ({:5.1}%) | {:6.2} GB/s ({:5.2} ms)",
                a.arm, a.safety, a.compressed_bytes, a.ratio_pct, a.decode_gb_s, a.decode_ms
            );
        }
        rows.push(GenericCorpusRow {
            corpus: name,
            raw_bytes: n,
            digest,
            arms,
        });
    }
    Ok(rows)
}

// ============================================================================
// 4. 48 MP Image Pool Comparison (safe_minlz vs unsafe minlz vs ref vs zenzstd)
// ============================================================================

#[derive(Serialize)]
pub struct ImageArmRow {
    pub arm: String,
    pub safety: String,
    pub wire_bytes: usize,
    pub pixel_digest: String,
    pub ms_1t: f64,
    pub ms_8t: f64,
    pub mp_s_1t: f64,
    pub mp_s_8t: f64,
}

#[derive(Serialize)]
pub struct ImageCaseRow {
    pub id: String,
    pub width: usize,
    pub height: usize,
    pub strip_rows: usize,
    pub arms: Vec<ImageArmRow>,
}

#[derive(Clone, Copy)]
enum ImageCodecKind {
    MinlzUnsafe(minlz::Level),
    SafeMinlz(minlz::Level),
    SafeMinlzAdaptive(minlz::Level),
    RefCodec(reference_codec::CompressionMode),
    ZenZstd(i32),
}

fn bench_image_pool(witness_root: &Path) -> Result<Vec<ImageCaseRow>, BoxErr> {
    let pool8 = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(8).build()?);
    let cases = [
        "photo-4000",
        "map-4000",
        "screen-4000",
        "indexed-4000",
        "photo-512",
        "map-512",
        "screen-512",
        "indexed-512",
    ];
    let strip_rows = 128usize;

    let arm_specs: &[(&str, &str, ImageCodecKind)] = &[
        (
            "minlz-simd-small-unsafe",
            "unsafe-simd",
            ImageCodecKind::MinlzUnsafe(minlz::Level::SmallestSimd),
        ),
        (
            "safe-minlz-simd-small",
            "forbid-unsafe",
            ImageCodecKind::SafeMinlz(minlz::Level::SmallestSimd),
        ),
        (
            "minlz-simd-ultra-unsafe",
            "unsafe-simd",
            ImageCodecKind::MinlzUnsafe(minlz::Level::UltraSimd),
        ),
        (
            "safe-minlz-simd-ultra",
            "forbid-unsafe",
            ImageCodecKind::SafeMinlz(minlz::Level::UltraSimd),
        ),
        (
            "safe-minlz-simd-fast",
            "forbid-unsafe",
            ImageCodecKind::SafeMinlz(minlz::Level::FastestSimd),
        ),
        (
            "safe-minlz-classic-small",
            "forbid-unsafe",
            ImageCodecKind::SafeMinlz(minlz::Level::Smallest),
        ),
        (
            "safe-minlz-adapt-small",
            "forbid-unsafe",
            ImageCodecKind::SafeMinlzAdaptive(minlz::Level::SmallestSimd),
        ),
        (
            "safe-minlz-adapt-ultra",
            "forbid-unsafe",
            ImageCodecKind::SafeMinlzAdaptive(minlz::Level::UltraSimd),
        ),
        (
            "ref-light-5",
            "forbid-unsafe",
            ImageCodecKind::RefCodec(reference_codec::CompressionMode::LightOptimal),
        ),
        (
            "ref-heavy-6",
            "forbid-unsafe",
            ImageCodecKind::RefCodec(reference_codec::CompressionMode::HeavyOptimal),
        ),
        (
            "ref-entropy-13",
            "forbid-unsafe",
            ImageCodecKind::RefCodec(reference_codec::CompressionMode::EntropyOptimal),
        ),
        ("zenzstd-1", "forbid-unsafe", ImageCodecKind::ZenZstd(1)),
        ("zenzstd-3", "forbid-unsafe", ImageCodecKind::ZenZstd(3)),
        ("zenzstd-9", "forbid-unsafe", ImageCodecKind::ZenZstd(9)),
    ];

    let mut rows = Vec::new();
    for &cname in &cases {
        let (w, h, rgb) = read_witness(&witness_root.join(cname))?;
        let orig_digest = xxh3_hex(&rgb);
        let npix = (w * h) as u64;
        let mp = npix as f64 / 1e6;
        let rounds = if w >= 4000 { 16 } else { 20 };

        let mut bands = Vec::new();
        let mut y = 0usize;
        while y < h {
            let r = (h - y).min(strip_rows);
            let mut pgd = Vec::new();
            planar_green_delta_encode(&rgb[y * w * 3..(y + r) * w * 3], w, r, &mut pgd);
            bands.push((r, pgd));
            y += r;
        }
        let outer = 14 + 4 * bands.len();
        let mut arms = Vec::new();

        for &(arm_name, safety, kind) in arm_specs {
            let pkts: Vec<Vec<u8>> = bands
                .iter()
                .map(|(_, s)| -> Result<Vec<u8>, BoxErr> {
                    match kind {
                        ImageCodecKind::MinlzUnsafe(lvl) | ImageCodecKind::SafeMinlz(lvl) => {
                            let mut v = Vec::new();
                            minlz::encode(&mut v, s, lvl)?;
                            Ok(v)
                        }
                        ImageCodecKind::SafeMinlzAdaptive(lvl) => encode_adaptive_minlz(s, lvl),
                        ImageCodecKind::RefCodec(m) => Ok(reference_codec::compress(s, m)?),
                        ImageCodecKind::ZenZstd(lvl) => {
                            Ok(zenzstd::compress(s, zenzstd::CompressionLevel::Level(lvl)))
                        }
                    }
                })
                .collect::<Result<_, _>>()?;
            let wire_bytes = outer + pkts.iter().map(Vec::len).sum::<usize>();
            let pkts = Arc::new(pkts);
            let len = rgb.len();

            let decode_one = move |pkt: &[u8],
                                   rows: usize,
                                   dst: &mut [u8],
                                   ws: &mut SharedWorkerScratch| {
                let raw_len = w * rows * 3;
                match kind {
                    ImageCodecKind::MinlzUnsafe(_) => {
                        minlz::decode(&mut ws.tmp, pkt).unwrap();
                    }
                    ImageCodecKind::SafeMinlz(_) | ImageCodecKind::SafeMinlzAdaptive(_) => {
                        ws.sdec.decode(&mut ws.tmp, pkt).unwrap();
                    }
                    ImageCodecKind::RefCodec(_) => {
                        if ws.tmp.len() < raw_len {
                            ws.tmp.resize(raw_len, 0);
                        }
                        ws.rdec
                            .decompress(pkt, &mut ws.tmp[..raw_len], reference_codec::Unstoppable)
                            .unwrap();
                    }
                    ImageCodecKind::ZenZstd(_) => {
                        if ws.tmp.len() < raw_len {
                            ws.tmp.resize(raw_len, 0);
                        }
                        ws.zdec
                            .decompress(pkt, &mut ws.tmp[..raw_len], zenzstd::Unstoppable)
                            .unwrap();
                    }
                }
                planar_green_delta_decode(&ws.tmp[..raw_len], w, rows, dst, &mut ws.psc);
            };

            // Verify 1t & 8t exact
            let mut out = vec![0u8; len];
            {
                let mut ws = SharedWorkerScratch::new();
                for (idx, chunk) in out.chunks_mut(w * 3 * strip_rows).enumerate() {
                    decode_one(&pkts[idx], chunk.len() / (w * 3), chunk, &mut ws);
                }
                assert_eq!(
                    xxh3_hex(&out),
                    orig_digest,
                    "{cname} {arm_name} 1t mismatch"
                );
            }
            out.fill(0);
            pool8.install(|| {
                out.par_chunks_mut(w * 3 * strip_rows)
                    .enumerate()
                    .for_each(|(idx, chunk)| {
                        TLS_WORKER.with(|cell| {
                            let mut ws = cell.borrow_mut();
                            decode_one(&pkts[idx], chunk.len() / (w * 3), chunk, &mut ws);
                        });
                    });
            });
            assert_eq!(
                xxh3_hex(&out),
                orig_digest,
                "{cname} {arm_name} 8t mismatch"
            );

            let p1 = Arc::clone(&pkts);
            let mut b1 = vec![0u8; len];
            let mut ws1 = SharedWorkerScratch::new();
            let ms_1t = bench_ms(
                &format!("img/{cname}/{arm_name}/1t"),
                npix,
                rounds,
                move || {
                    for (idx, chunk) in b1.chunks_mut(w * 3 * strip_rows).enumerate() {
                        decode_one(&p1[idx], chunk.len() / (w * 3), chunk, &mut ws1);
                    }
                    u64::from(b1[0] ^ b1[len - 1])
                },
            );

            let p8 = Arc::clone(&pkts);
            let mut b8 = vec![0u8; len];
            let pool_ref = Arc::clone(&pool8);
            let ms_8t = bench_ms(
                &format!("img/{cname}/{arm_name}/8t"),
                npix,
                rounds,
                move || {
                    pool_ref.install(|| {
                        b8.par_chunks_mut(w * 3 * strip_rows).enumerate().for_each(
                            |(idx, chunk)| {
                                TLS_WORKER.with(|cell| {
                                    let mut ws = cell.borrow_mut();
                                    decode_one(&p8[idx], chunk.len() / (w * 3), chunk, &mut ws);
                                });
                            },
                        );
                    });
                    u64::from(b8[0] ^ b8[len - 1])
                },
            );

            arms.push(ImageArmRow {
                arm: arm_name.into(),
                safety: safety.into(),
                wire_bytes,
                pixel_digest: orig_digest.clone(),
                ms_1t,
                ms_8t,
                mp_s_1t: mp / (ms_1t / 1e3),
                mp_s_8t: mp / (ms_8t / 1e3),
            });
        }

        eprintln!("=== IMAGE POOL: {cname}-pgd128 ({w}x{h}) ===");
        for a in &arms {
            eprintln!(
                "  {:25} [{:13}] | {:10} B | 1t {:7.1} MP/s | 8t {:7.1} MP/s",
                a.arm, a.safety, a.wire_bytes, a.mp_s_1t, a.mp_s_8t
            );
        }
        rows.push(ImageCaseRow {
            id: format!("{cname}-pgd128"),
            width: w,
            height: h,
            strip_rows,
            arms,
        });
    }
    Ok(rows)
}

// ============================================================================
// 5. Full 16-Witness x {1t, 2t, 4t, 8t} QOI Sweep (64 cells/host = 128 paired!)
// ============================================================================

#[derive(Serialize)]
pub struct QoiSweepArm {
    pub arm: String,
    pub wire_bytes: usize,
    pub mp_s: [f64; 4], // [1t, 2t, 4t, 8t]
    pub beats_qoi_both: [bool; 4],
}

#[derive(Serialize)]
pub struct QoiSweepCase {
    pub witness: String,
    pub width: usize,
    pub height: usize,
    pub qoi_bytes: usize,
    pub qoi_mp_s: [f64; 4],
    pub arms: Vec<QoiSweepArm>,
}

fn bench_qoi_sweep_16(witness_root: &Path) -> Result<Vec<QoiSweepCase>, BoxErr> {
    let pools: [Arc<rayon::ThreadPool>; 3] = [
        Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build()?),
        Arc::new(rayon::ThreadPoolBuilder::new().num_threads(4).build()?),
        Arc::new(rayon::ThreadPoolBuilder::new().num_threads(8).build()?),
    ];
    let witnesses = [
        "photo-512",
        "photo-1000",
        "photo-2000",
        "photo-4000",
        "map-512",
        "map-1000",
        "map-2000",
        "map-4000",
        "screen-512",
        "screen-1000",
        "screen-2000",
        "screen-4000",
        "indexed-512",
        "indexed-1000",
        "indexed-2000",
        "indexed-4000",
    ];
    let thread_counts = [1usize, 2, 4, 8];
    let mut rows = Vec::new();

    for &wname in &witnesses {
        let (w, h, rgb) = read_witness(&witness_root.join(wname))?;
        let orig_digest = xxh3_hex(&rgb);
        let npix = (w * h) as u64;
        let mp = npix as f64 / 1e6;
        let rounds = if w >= 4000 { 12 } else { 16 };
        let len = rgb.len();

        // QOI 32-row baseline
        let mut qoi_pkts = Vec::new();
        let mut y = 0usize;
        while y < h {
            let r = (h - y).min(32);
            qoi_pkts.push(qoi::encode_to_vec(
                &rgb[y * w * 3..(y + r) * w * 3],
                w as u32,
                r as u32,
            )?);
            y += r;
        }
        let qoi_bytes = 14 + 4 * qoi_pkts.len() + qoi_pkts.iter().map(Vec::len).sum::<usize>();
        let qoi_pkts = Arc::new(qoi_pkts);
        let mut qoi_mp_s = [0.0f64; 4];
        for (ti, &tc) in thread_counts.iter().enumerate() {
            let pk = Arc::clone(&qoi_pkts);
            let mut buf = vec![0u8; len];
            if tc == 1 {
                for (idx, chunk) in buf.chunks_mut(w * 3 * 32).enumerate() {
                    let _ = qoi::decode_to_buf(chunk, &pk[idx]).unwrap();
                }
                assert_eq!(xxh3_hex(&buf), orig_digest);
                let ms = bench_ms(
                    &format!("sweep/{wname}/qoi/{tc}t"),
                    npix,
                    rounds,
                    move || {
                        for (idx, chunk) in buf.chunks_mut(w * 3 * 32).enumerate() {
                            let _ = qoi::decode_to_buf(chunk, &pk[idx]).unwrap();
                        }
                        u64::from(buf[0] ^ buf[len - 1])
                    },
                );
                qoi_mp_s[ti] = mp / (ms / 1e3);
            } else {
                let pool = Arc::clone(&pools[ti - 1]);
                let ms = bench_ms(
                    &format!("sweep/{wname}/qoi/{tc}t"),
                    npix,
                    rounds,
                    move || {
                        pool.install(|| {
                            buf.par_chunks_mut(w * 3 * 32)
                                .enumerate()
                                .for_each(|(idx, chunk)| {
                                    let _ = qoi::decode_to_buf(chunk, &pk[idx]).unwrap();
                                });
                        });
                        u64::from(buf[0] ^ buf[len - 1])
                    },
                );
                qoi_mp_s[ti] = mp / (ms / 1e3);
            }
        }

        // Candidate arms (all 100% forbid-unsafe!)
        let auto_rows = if h <= 512 { 64usize } else { 128usize };
        let mut arms = Vec::new();
        for &(aname, strip_rows, planar, mode_kind) in &[
            ("safe-minlz-pgd128-simd", 128usize, true, 0u8),
            ("safe-minlz-pgd-auto-adapt", auto_rows, true, 1u8),
            ("safe-minlz-nd32-adapt", 32usize, false, 1u8),
            ("heavy-6-pgd-auto", auto_rows, true, 2u8),
        ] {
            let mut pkts = Vec::new();
            let mut y = 0usize;
            while y < h {
                let r = (h - y).min(strip_rows);
                let src = &rgb[y * w * 3..(y + r) * w * 3];
                let mut filt = Vec::new();
                if planar {
                    planar_green_delta_encode(src, w, r, &mut filt);
                } else {
                    packed_north_delta_encode(src, w, r, &mut filt);
                }
                let pkt = match mode_kind {
                    0 => {
                        let mut v = Vec::new();
                        minlz::encode(&mut v, &filt, minlz::Level::SmallestSimd)?;
                        v
                    }
                    1 => encode_adaptive_minlz(&filt, minlz::Level::SmallestSimd)?,
                    _ => reference_codec::compress(
                        &filt,
                        reference_codec::CompressionMode::HeavyOptimal,
                    )?,
                };
                pkts.push(pkt);
                y += r;
            }
            let wire_bytes = 14 + 4 * pkts.len() + pkts.iter().map(Vec::len).sum::<usize>();
            let pkts = Arc::new(pkts);

            let decode_strip = move |pkt: &[u8],
                                     rows: usize,
                                     dst: &mut [u8],
                                     sdec: &mut safe_minlz::Decoder,
                                     rdec: &mut reference_codec::Decompressor,
                                     tmp: &mut Vec<u8>,
                                     psc: &mut PlanarReconScratch| {
                let raw_len = w * rows * 3;
                if mode_kind == 2 {
                    if planar {
                        if tmp.len() < raw_len {
                            tmp.resize(raw_len, 0);
                        }
                        rdec.decompress(pkt, &mut tmp[..raw_len], reference_codec::Unstoppable)
                            .unwrap();
                        planar_green_delta_decode(&tmp[..raw_len], w, rows, dst, psc);
                    } else {
                        rdec.decompress(pkt, dst, reference_codec::Unstoppable)
                            .unwrap();
                        packed_north_delta_decode_inplace(dst, w, rows);
                    }
                } else if planar {
                    sdec.decode(tmp, pkt).unwrap();
                    planar_green_delta_decode(&tmp[..raw_len], w, rows, dst, psc);
                } else {
                    sdec.decode_into(dst, pkt).unwrap();
                    packed_north_delta_decode_inplace(dst, w, rows);
                }
            };

            // Verify exactness once at 1t and 8t
            let mut chk = vec![0u8; len];
            {
                let mut ws = SharedWorkerScratch::new();
                for (idx, chunk) in chk.chunks_mut(w * 3 * strip_rows).enumerate() {
                    decode_strip(
                        &pkts[idx],
                        chunk.len() / (w * 3),
                        chunk,
                        &mut ws.sdec,
                        &mut ws.rdec,
                        &mut ws.tmp,
                        &mut ws.psc,
                    );
                }
                assert_eq!(
                    xxh3_hex(&chk),
                    orig_digest,
                    "sweep {wname} {aname} 1t mismatch"
                );
            }
            chk.fill(0);
            pools[2].install(|| {
                chk.par_chunks_mut(w * 3 * strip_rows)
                    .enumerate()
                    .for_each(|(idx, chunk)| {
                        TLS_WORKER.with(|cell| {
                            let mut ws = cell.borrow_mut();
                            let SharedWorkerScratch {
                                sdec,
                                rdec,
                                tmp,
                                psc,
                                ..
                            } = &mut *ws;
                            decode_strip(
                                &pkts[idx],
                                chunk.len() / (w * 3),
                                chunk,
                                sdec,
                                rdec,
                                tmp,
                                psc,
                            );
                        });
                    });
            });
            assert_eq!(
                xxh3_hex(&chk),
                orig_digest,
                "sweep {wname} {aname} 8t mismatch"
            );

            let mut mp_s = [0.0f64; 4];
            let mut beats = [false; 4];
            for (ti, &tc) in thread_counts.iter().enumerate() {
                let pk = Arc::clone(&pkts);
                let mut buf = vec![0u8; len];
                let ms = if tc == 1 {
                    let mut ws = SharedWorkerScratch::new();
                    bench_ms(
                        &format!("sweep/{wname}/{aname}/{tc}t"),
                        npix,
                        rounds,
                        move || {
                            for (idx, chunk) in buf.chunks_mut(w * 3 * strip_rows).enumerate() {
                                decode_strip(
                                    &pk[idx],
                                    chunk.len() / (w * 3),
                                    chunk,
                                    &mut ws.sdec,
                                    &mut ws.rdec,
                                    &mut ws.tmp,
                                    &mut ws.psc,
                                );
                            }
                            u64::from(buf[0] ^ buf[len - 1])
                        },
                    )
                } else {
                    let pool = Arc::clone(&pools[ti - 1]);
                    bench_ms(
                        &format!("sweep/{wname}/{aname}/{tc}t"),
                        npix,
                        rounds,
                        move || {
                            pool.install(|| {
                                buf.par_chunks_mut(w * 3 * strip_rows).enumerate().for_each(
                                    |(idx, chunk)| {
                                        TLS_WORKER.with(|cell| {
                                            let mut ws = cell.borrow_mut();
                                            let SharedWorkerScratch {
                                                sdec,
                                                rdec,
                                                tmp,
                                                psc,
                                                ..
                                            } = &mut *ws;
                                            decode_strip(
                                                &pk[idx],
                                                chunk.len() / (w * 3),
                                                chunk,
                                                sdec,
                                                rdec,
                                                tmp,
                                                psc,
                                            );
                                        });
                                    },
                                );
                            });
                            u64::from(buf[0] ^ buf[len - 1])
                        },
                    )
                };
                mp_s[ti] = mp / (ms / 1e3);
                beats[ti] = wire_bytes < qoi_bytes && mp_s[ti] > qoi_mp_s[ti];
            }

            arms.push(QoiSweepArm {
                arm: aname.into(),
                wire_bytes,
                mp_s,
                beats_qoi_both: beats,
            });
        }

        eprintln!(
            "SWEEP {:12} | QOI {:9}B [{:6.0}/{:6.0}/{:6.0}/{:6.0}]",
            wname, qoi_bytes, qoi_mp_s[0], qoi_mp_s[1], qoi_mp_s[2], qoi_mp_s[3]
        );
        for a in &arms {
            let cnt: usize = a.beats_qoi_both.iter().filter(|&&b| b).count();
            eprintln!(
                "  {:24} {:9}B [{:6.0}/{:6.0}/{:6.0}/{:6.0}] beats={}/4",
                a.arm, a.wire_bytes, a.mp_s[0], a.mp_s[1], a.mp_s[2], a.mp_s[3], cnt
            );
        }
        rows.push(QoiSweepCase {
            witness: wname.into(),
            width: w,
            height: h,
            qoi_bytes,
            qoi_mp_s,
            arms,
        });
    }
    Ok(rows)
}

#[derive(Serialize)]
pub struct PhaseAReport {
    pub safe_minlz_tier: String,
    pub generic_corpora: Vec<GenericCorpusRow>,
    pub image_pool: Vec<ImageCaseRow>,
    pub qoi_sweep_16: Vec<QoiSweepCase>,
}

pub fn run_phase_a(repo_root: &Path, witness_root: &Path, out_json: &Path) -> Result<(), BoxErr> {
    verify_safe_minlz(witness_root)?;
    let tier = safe_minlz::Decoder::new().active_tier().to_string();
    let generic_corpora = bench_generic_corpora(repo_root)?;
    let image_pool = bench_image_pool(witness_root)?;
    let qoi_sweep_16 = bench_qoi_sweep_16(witness_root)?;

    let rep = PhaseAReport {
        safe_minlz_tier: tier,
        generic_corpora,
        image_pool,
        qoi_sweep_16,
    };
    if let Some(p) = out_json.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_json, serde_json::to_string_pretty(&rep)?)?;
    eprintln!("Wrote Phase A report to {}", out_json.display());
    Ok(())
}
