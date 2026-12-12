//! Byte-parity and round-trip oracle for the safe MinLZ encoder port.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::error::Error as StdError;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

type BoxErr = Box<dyn StdError>;

const LEVELS: [(i32, &str); 4] = [
    (-1, "superfast"),
    (1, "fastest"),
    (4, "superfast-simd"),
    (5, "fastest-simd"),
];

#[derive(Clone, Debug, Serialize)]
struct CaseFailure {
    input: String,
    level: String,
    kind: String,
    detail: String,
    input_len: usize,
    oracle_len: usize,
    safe_len: usize,
    oracle_xxh3: String,
    safe_xxh3: String,
}

#[derive(Clone, Debug, Default, Serialize)]
struct LevelSummary {
    cases: usize,
    identical: usize,
    safe_roundtrip: usize,
    oracle_roundtrip: usize,
    input_bytes: usize,
    oracle_encoded_bytes: usize,
    safe_encoded_bytes: usize,
}

#[derive(Clone, Debug, Serialize)]
struct Report {
    cases: usize,
    failures: usize,
    by_class_level: BTreeMap<String, LevelSummary>,
    failure_details: Vec<CaseFailure>,
    golden: BTreeMap<String, String>,
}

impl Report {
    fn new() -> Self {
        Self {
            cases: 0,
            failures: 0,
            by_class_level: BTreeMap::new(),
            failure_details: Vec::new(),
            golden: BTreeMap::new(),
        }
    }
}

fn oracle_level(level: i32) -> minlz::Level {
    match level {
        -1 => minlz::Level::SuperFast,
        1 => minlz::Level::Fastest,
        4 => minlz::Level::SuperFastSimd,
        5 => minlz::Level::FastestSimd,
        _ => unreachable!("fixed level table"),
    }
}

fn xxh_hex(bytes: &[u8]) -> String {
    format!("{:032x}", xxh3_128(bytes))
}

fn check_case(
    report: &mut Report,
    hook: &mut dyn FnMut(&mut Vec<u8>, &[u8], i32) -> Result<(), imij::Error>,
    decode_hook: &mut dyn FnMut(&mut Vec<u8>, &[u8]) -> Result<(), imij::Error>,
    class: &str,
    name: &str,
    src: &[u8],
) -> Result<(), BoxErr> {
    report.cases += LEVELS.len();
    for (level, level_name) in LEVELS {
        let key = format!("{class}/{level_name}");
        let summary = report.by_class_level.entry(key).or_default();
        summary.cases += 1;
        summary.input_bytes += src.len();

        let mut safe = Vec::new();
        hook(&mut safe, src, level)?;
        let mut oracle = Vec::new();
        minlz::append_encoded(&mut oracle, src, oracle_level(level))?;
        summary.safe_encoded_bytes += safe.len();
        summary.oracle_encoded_bytes += oracle.len();

        if safe == oracle {
            summary.identical += 1;
        } else {
            report.failures += 1;
            if report.failure_details.len() < 200 {
                let pos = safe
                    .iter()
                    .zip(oracle.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or_else(|| safe.len().min(oracle.len()));
                report.failure_details.push(CaseFailure {
                    input: name.to_owned(),
                    level: level_name.to_owned(),
                    kind: "encoded-bytes".to_owned(),
                    detail: format!(
                        "first difference at byte {pos}; safe {} bytes, oracle {} bytes",
                        safe.len(),
                        oracle.len()
                    ),
                    input_len: src.len(),
                    oracle_len: oracle.len(),
                    safe_len: safe.len(),
                    oracle_xxh3: xxh_hex(&oracle),
                    safe_xxh3: xxh_hex(&safe),
                });
            }
        }

        let mut safe_dec = Vec::new();
        match decode_hook(&mut safe_dec, &safe) {
            Ok(()) if safe_dec == src => summary.safe_roundtrip += 1,
            Ok(()) => {
                report.failures += 1;
                if report.failure_details.len() < 200 {
                    report.failure_details.push(CaseFailure {
                        input: name.to_owned(),
                        level: level_name.to_owned(),
                        kind: "safe-roundtrip".to_owned(),
                        detail: format!("decoded {} bytes, expected {}", safe_dec.len(), src.len()),
                        input_len: src.len(),
                        oracle_len: oracle.len(),
                        safe_len: safe.len(),
                        oracle_xxh3: xxh_hex(&oracle),
                        safe_xxh3: xxh_hex(&safe),
                    });
                }
            }
            Err(e) => {
                report.failures += 1;
                if report.failure_details.len() < 200 {
                    report.failure_details.push(CaseFailure {
                        input: name.to_owned(),
                        level: level_name.to_owned(),
                        kind: "safe-decode-error".to_owned(),
                        detail: format!("{e}"),
                        input_len: src.len(),
                        oracle_len: oracle.len(),
                        safe_len: safe.len(),
                        oracle_xxh3: xxh_hex(&oracle),
                        safe_xxh3: xxh_hex(&safe),
                    });
                }
            }
        }

        let mut oracle_dec = Vec::new();
        match minlz::decode(&mut oracle_dec, &oracle) {
            Ok(()) if oracle_dec == src => summary.oracle_roundtrip += 1,
            Ok(()) => {
                report.failures += 1;
                if report.failure_details.len() < 200 {
                    report.failure_details.push(CaseFailure {
                        input: name.to_owned(),
                        level: level_name.to_owned(),
                        kind: "oracle-roundtrip".to_owned(),
                        detail: format!(
                            "decoded {} bytes, expected {}",
                            oracle_dec.len(),
                            src.len()
                        ),
                        input_len: src.len(),
                        oracle_len: oracle.len(),
                        safe_len: safe.len(),
                        oracle_xxh3: xxh_hex(&oracle),
                        safe_xxh3: xxh_hex(&safe),
                    });
                }
            }
            Err(e) => {
                report.failures += 1;
                if report.failure_details.len() < 200 {
                    report.failure_details.push(CaseFailure {
                        input: name.to_owned(),
                        level: level_name.to_owned(),
                        kind: "oracle-decode-error".to_owned(),
                        detail: format!("{e}"),
                        input_len: src.len(),
                        oracle_len: oracle.len(),
                        safe_len: safe.len(),
                        oracle_xxh3: xxh_hex(&oracle),
                        safe_xxh3: xxh_hex(&safe),
                    });
                }
            }
        }
    }
    Ok(())
}

fn xorshift_bytes(n: usize, mut x: u64) -> Vec<u8> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

fn period_bytes(n: usize, period: usize) -> Vec<u8> {
    (0..n).map(|i| (i % period) as u8).collect()
}

fn synthetic_inputs() -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = vec![
        ("empty".into(), Vec::new()),
        ("one".into(), vec![b'x']),
        ("len15-random".into(), xorshift_bytes(15, 0x123)),
        ("len16-random".into(), xorshift_bytes(16, 0x123)),
        ("len17-random".into(), xorshift_bytes(17, 0x123)),
    ];
    for k in [63usize, 64, 65] {
        for delta in [-1isize, 0, 1] {
            let n = k * 1024;
            let n = (n as isize + delta) as usize;
            out.push((format!("len{n}-random"), xorshift_bytes(n, 0xabcdef)));
            out.push((format!("len{n}-zeros"), vec![0u8; n]));
        }
    }
    for n in [64 * 1024, 256 * 1024] {
        out.push((format!("len{n}-ff"), vec![0xffu8; n]));
        out.push((format!("len{n}-period2"), period_bytes(n, 2)));
        out.push((format!("len{n}-period3"), period_bytes(n, 3)));
        out.push((format!("len{n}-period7"), period_bytes(n, 7)));
    }
    out.push((
        "random-2mib-minus-4kib".into(),
        xorshift_bytes((2 << 20) - (4 << 10), 0x55aa),
    ));
    out.push((
        "period7-2mib-minus-4kib".into(),
        period_bytes((2 << 20) - (4 << 10), 7),
    ));
    out.push(("zeros-8mib".into(), vec![0u8; 8 << 20]));
    out.push(("random-8mib".into(), xorshift_bytes(8 << 20, 0x99aa33)));
    out
}

fn planar_green_delta_encode(rgb: &[u8], w: usize, h: usize, out: &mut Vec<u8>) {
    let plane_len = w * h;
    out.clear();
    out.resize(plane_len * 3, 0);
    let (gp, rest) = out.split_at_mut(plane_len);
    let (rp, bp) = rest.split_at_mut(plane_len);
    let mut prev_g = vec![0u8; w];
    let mut prev_dr = vec![0u8; w];
    let mut prev_db = vec![0u8; w];
    for y in 0..h {
        let row_rgb = &rgb[y * w * 3..(y + 1) * w * 3];
        let row_g = &mut gp[y * w..(y + 1) * w];
        let row_r = &mut rp[y * w..(y + 1) * w];
        let row_b = &mut bp[y * w..(y + 1) * w];
        for x in 0..w {
            let r = row_rgb[3 * x];
            let g = row_rgb[3 * x + 1];
            let b = row_rgb[3 * x + 2];
            let dr = r.wrapping_sub(g);
            let db = b.wrapping_sub(g);
            row_g[x] = g.wrapping_sub(prev_g[x]);
            row_r[x] = dr.wrapping_sub(prev_dr[x]);
            row_b[x] = db.wrapping_sub(prev_db[x]);
            prev_g[x] = g;
            prev_dr[x] = dr;
            prev_db[x] = db;
        }
    }
}

fn planar16_green_delta_encode(rgb16: &[u8], w: usize, rows: usize, out: &mut Vec<u8>) {
    let n = w * rows;
    out.clear();
    out.resize(n * 6, 0);
    let (p_gh, rest) = out.split_at_mut(n);
    let (p_rh, rest) = rest.split_at_mut(n);
    let (p_bh, rest) = rest.split_at_mut(n);
    let (p_gl, rest) = rest.split_at_mut(n);
    let (p_rl, p_bl) = rest.split_at_mut(n);
    let mut prev_g = vec![0u16; w];
    let mut prev_rg = vec![0u16; w];
    let mut prev_bg = vec![0u16; w];
    for y in 0..rows {
        let row_px = y * w;
        let row_bytes = &rgb16[row_px * 6..(row_px + w) * 6];
        for x in 0..w {
            let b = &row_bytes[x * 6..x * 6 + 6];
            let r = u16::from_le_bytes([b[0], b[1]]);
            let g = u16::from_le_bytes([b[2], b[3]]);
            let bl = u16::from_le_bytes([b[4], b[5]]);
            let rg = r.wrapping_sub(g);
            let bg = bl.wrapping_sub(g);
            let dg = g.wrapping_sub(prev_g[x]);
            let dr = rg.wrapping_sub(prev_rg[x]);
            let db = bg.wrapping_sub(prev_bg[x]);
            prev_g[x] = g;
            prev_rg[x] = rg;
            prev_bg[x] = bg;
            let idx = row_px + x;
            p_gh[idx] = (dg >> 8) as u8;
            p_gl[idx] = dg as u8;
            p_rh[idx] = (dr >> 8) as u8;
            p_rl[idx] = dr as u8;
            p_bh[idx] = (db >> 8) as u8;
            p_bl[idx] = db as u8;
        }
    }
}

#[derive(Deserialize)]
struct ImgManifestEntry {
    id: String,
    file: String,
    w: usize,
    h: usize,
}

#[derive(Deserialize)]
struct SciManifestEntry {
    id: String,
    group: String,
    file: String,
    bytes: usize,
}

fn load_png_rgb8(path: &Path) -> Result<(usize, usize, Vec<u8>), BoxErr> {
    let dec = png::Decoder::new(std::io::BufReader::new(fs::File::open(path)?));
    let mut reader = dec.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png output size")?];
    let info = reader.next_frame(&mut buf)?;
    let w = info.width as usize;
    let h = info.height as usize;
    let bytes = &buf[..info.buffer_size()];
    let rgb = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => {
            let mut out = Vec::with_capacity(w * h * 3);
            for px in bytes.as_chunks::<4>().0 {
                out.extend_from_slice(&px[..3]);
            }
            out
        }
        other => return Err(format!("unsupported RGB8 PNG color type: {other:?}").into()),
    };
    if rgb.len() != w * h * 3 {
        return Err("RGB8 byte length mismatch".into());
    }
    Ok((w, h, rgb))
}

fn load_png_rgb16_le(path: &Path) -> Result<(usize, usize, Vec<u8>), BoxErr> {
    let dec = png::Decoder::new(std::io::BufReader::new(fs::File::open(path)?));
    let mut reader = dec.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png output size")?];
    let info = reader.next_frame(&mut buf)?;
    if info.bit_depth != png::BitDepth::Sixteen {
        return Err("expected 16-bit PNG".into());
    }
    let w = info.width as usize;
    let h = info.height as usize;
    let bytes = &buf[..info.buffer_size()];
    let mut le = Vec::with_capacity(w * h * 6);
    match info.color_type {
        png::ColorType::Rgb => {
            for pair in bytes.as_chunks::<2>().0 {
                le.extend_from_slice(&u16::from_be_bytes(*pair).to_le_bytes());
            }
        }
        png::ColorType::Rgba => {
            for px in bytes.as_chunks::<8>().0 {
                for c in 0..3 {
                    let v = u16::from_be_bytes([px[c * 2], px[c * 2 + 1]]);
                    le.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        other => return Err(format!("unsupported RGB16 PNG color type: {other:?}").into()),
    }
    if le.len() != w * h * 6 {
        return Err("RGB16 byte length mismatch".into());
    }
    Ok((w, h, le))
}

fn run_with_hooks<R>(
    f: impl FnOnce(
        &mut Report,
        &mut dyn FnMut(&mut Vec<u8>, &[u8], i32) -> Result<(), imij::Error>,
        &mut dyn FnMut(&mut Vec<u8>, &[u8]) -> Result<(), imij::Error>,
    ) -> Result<R, BoxErr>,
) -> Result<R, BoxErr> {
    let mut hook = imij::FastLzPreset::minlz_parity_hook();
    // The hook object is a single trait object. Use rawless alternating borrows through small
    // scope-local closures; each closure ends before the next begins in `check_case`.
    let hook_ptr = &mut *hook;
    let mut enc =
        |dst: &mut Vec<u8>, src: &[u8], level: i32| hook_ptr.minlz_encode_block(dst, src, level);
    // Rust cannot mutably borrow the object in two coexistable closures. To keep the API simple,
    // the encode closure is type-erased here and decode is invoked through a second hook instance.
    let mut dec_hook = imij::FastLzPreset::minlz_parity_hook();
    let mut dec = |dst: &mut Vec<u8>, src: &[u8]| dec_hook.minlz_decode_block(dst, src);
    let mut report = Report::new();
    f(&mut report, &mut enc, &mut dec)
}

fn write_report(report: &Report, out: Option<&Path>) -> Result<(), BoxErr> {
    let json = serde_json::to_string_pretty(report)?;
    if let Some(path) = out {
        fs::write(path, json)?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn run_synthetic(out: Option<PathBuf>) -> Result<(), BoxErr> {
    run_with_hooks(|report, enc, dec| {
        for (name, input) in synthetic_inputs() {
            check_case(report, enc, dec, "synthetic", &name, &input)?;
            if input.len() <= 256 * 1024 {
                for (level, lname) in LEVELS {
                    let mut encoded = Vec::new();
                    enc(&mut encoded, &input, level)?;
                    report
                        .golden
                        .insert(format!("{name}/{lname}"), xxh_hex(&encoded));
                }
            }
        }
        write_report(report, out.as_deref())?;
        if report.failures != 0 {
            return Err(format!("{} parity/round-trip failures", report.failures).into());
        }
        Ok(())
    })
}

fn run_broad(root: &Path, out: Option<PathBuf>) -> Result<(), BoxErr> {
    run_with_hooks(|report, enc, dec| {
        let entries: Vec<SciManifestEntry> =
            serde_json::from_str(&fs::read_to_string(root.join("sci_manifest.json"))?)?;
        for e in entries {
            let path = root.join("sci_data").join(&e.file);
            let bytes = fs::read(&path)?;
            if bytes.len() != e.bytes {
                return Err(format!(
                    "{}: manifest says {} bytes, read {}",
                    path.display(),
                    e.bytes,
                    bytes.len()
                )
                .into());
            }
            check_case(
                report,
                enc,
                dec,
                &format!("broad/{}", e.group),
                &e.id,
                &bytes,
            )?;
        }
        write_report(report, out.as_deref())?;
        if report.failures != 0 {
            return Err(format!("{} parity/round-trip failures", report.failures).into());
        }
        Ok(())
    })
}

fn run_images(root: &Path, out: Option<PathBuf>) -> Result<(), BoxErr> {
    run_with_hooks(|report, enc, dec| {
        let m8: Vec<ImgManifestEntry> =
            serde_json::from_str(&fs::read_to_string(root.join("images_rgb8_manifest.json"))?)?;
        for e in m8 {
            let (w, h, rgb) = load_png_rgb8(&root.join("images-rgb8").join(&e.file))?;
            if (w, h) != (e.w, e.h) {
                return Err(format!("{} dimensions mismatch", e.id).into());
            }
            for stripe in [64usize, 128] {
                let mut y = 0;
                let mut filtered = Vec::new();
                while y < h {
                    let rows = stripe.min(h - y);
                    planar_green_delta_encode(
                        &rgb[y * w * 3..(y + rows) * w * 3],
                        w,
                        rows,
                        &mut filtered,
                    );
                    check_case(
                        report,
                        enc,
                        dec,
                        &format!("image-rgb8-pgd{stripe}"),
                        &format!("{}:{}..{}", e.id, y, y + rows),
                        &filtered,
                    )?;
                    y += rows;
                }
            }
        }
        let m16: Vec<ImgManifestEntry> = serde_json::from_str(&fs::read_to_string(
            root.join("images_rgb16_manifest.json"),
        )?)?;
        for e in m16 {
            let (w, h, rgb) = load_png_rgb16_le(&root.join("images-rgb16").join(&e.file))?;
            if (w, h) != (e.w, e.h) {
                return Err(format!("{} dimensions mismatch", e.id).into());
            }
            for stripe in [64usize, 128] {
                let mut y = 0;
                let mut filtered = Vec::new();
                while y < h {
                    let rows = stripe.min(h - y);
                    planar16_green_delta_encode(
                        &rgb[y * w * 6..(y + rows) * w * 6],
                        w,
                        rows,
                        &mut filtered,
                    );
                    check_case(
                        report,
                        enc,
                        dec,
                        &format!("image-rgb16-pgd{stripe}"),
                        &format!("{}:{}..{}", e.id, y, y + rows),
                        &filtered,
                    )?;
                    y += rows;
                }
            }
        }
        write_report(report, out.as_deref())?;
        if report.failures != 0 {
            return Err(format!("{} parity/round-trip failures", report.failures).into());
        }
        Ok(())
    })
}

#[derive(Clone, Debug, Serialize)]
struct BenchRow {
    suite: String,
    level: String,
    input_bytes: usize,
    safe_encoded_bytes: usize,
    oracle_encoded_bytes: usize,
    byte_identical: bool,
    safe_seconds: Vec<f64>,
    oracle_seconds: Vec<f64>,
    safe_mbyte_s: f64,
    oracle_mbyte_s: f64,
    safe_pct_of_oracle: f64,
}

#[derive(Clone, Debug, Serialize)]
struct BenchReport {
    mode: String,
    host: String,
    rows: Vec<BenchRow>,
}

fn median_secs(xs: &[f64]) -> f64 {
    let mut xs = xs.to_vec();
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

fn encode_safe_suite(
    hook: &mut dyn FnMut(&mut Vec<u8>, &[u8], i32) -> Result<(), imij::Error>,
    blocks: &[Vec<u8>],
    level: i32,
    out: &mut Vec<u8>,
) -> Result<usize, imij::Error> {
    let mut total = 0usize;
    for src in blocks {
        out.clear();
        hook(out, src, level)?;
        total += out.len();
        std::hint::black_box(out.as_slice());
    }
    Ok(total)
}

fn encode_oracle_suite(
    blocks: &[Vec<u8>],
    level: i32,
    out: &mut Vec<u8>,
) -> Result<usize, minlz::Error> {
    let mut total = 0usize;
    let level = oracle_level(level);
    for src in blocks {
        out.clear();
        minlz::append_encoded(out, src, level)?;
        total += out.len();
        std::hint::black_box(out.as_slice());
    }
    Ok(total)
}

fn load_bench_suites(root: &Path) -> Result<Vec<(String, Vec<Vec<u8>>)>, BoxErr> {
    let mut suites = Vec::new();

    let m8: Vec<ImgManifestEntry> =
        serde_json::from_str(&fs::read_to_string(root.join("images_rgb8_manifest.json"))?)?;
    let e8 = m8
        .iter()
        .find(|e| e.id == "photo-general")
        .ok_or("images_rgb8 manifest lacks photo-general")?;
    let (w, h, rgb) = load_png_rgb8(&root.join("images-rgb8").join(&e8.file))?;
    let mut blocks = Vec::new();
    let mut y = 0usize;
    while y < h {
        let rows = 128usize.min(h - y);
        let mut filtered = Vec::new();
        planar_green_delta_encode(&rgb[y * w * 3..(y + rows) * w * 3], w, rows, &mut filtered);
        blocks.push(filtered);
        y += rows;
    }
    suites.push(("rgb8-photo-general-pgd128".to_owned(), blocks));
    drop(rgb);

    let m16: Vec<ImgManifestEntry> = serde_json::from_str(&fs::read_to_string(
        root.join("images_rgb16_manifest.json"),
    )?)?;
    let e16 = m16.first().ok_or("empty images_rgb16 manifest")?;
    let (w, h, rgb16) = load_png_rgb16_le(&root.join("images-rgb16").join(&e16.file))?;
    let mut blocks = Vec::new();
    let mut y = 0usize;
    while y < h {
        let rows = 128usize.min(h - y);
        let mut filtered = Vec::new();
        planar16_green_delta_encode(
            &rgb16[y * w * 6..(y + rows) * w * 6],
            w,
            rows,
            &mut filtered,
        );
        blocks.push(filtered);
        y += rows;
    }
    suites.push((format!("rgb16-{}-pgd128", e16.id), blocks));
    drop(rgb16);

    let sci: Vec<SciManifestEntry> =
        serde_json::from_str(&fs::read_to_string(root.join("sci_manifest.json"))?)?;
    let bench_filter = env::var("MINLZ_BENCH_FILE").unwrap_or_default();
    let bench_min = env::var("MINLZ_BENCH_MIN_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let bench_max = env::var("MINLZ_BENCH_MAX_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    let mut blocks = Vec::new();
    for e in &sci {
        if !bench_filter.is_empty() && !e.id.contains(&bench_filter) {
            continue;
        }
        let bytes = fs::read(root.join("sci_data").join(&e.file))?;
        if bytes.len() != e.bytes {
            return Err(format!("{} byte length mismatch", e.id).into());
        }
        if bytes.len() >= bench_min && bytes.len() <= bench_max {
            blocks.push(bytes);
        }
    }
    suites.push(("broad-non-text-all".to_owned(), blocks));
    Ok(suites)
}

fn configure_isa_mode(mode: &str) -> Result<(), BoxErr> {
    match mode {
        "default" => {
            minlz::cpu::enable_all();
        }
        "avx2" => {
            #[cfg(target_arch = "x86_64")]
            {
                archmage::X64V4xToken::dangerously_disable_token_process_wide(true)
                    .map_err(|e| format!("disable X64V4x: {e}"))?;
                archmage::X64V4Token::dangerously_disable_token_process_wide(true)
                    .map_err(|e| format!("disable X64V4: {e}"))?;
            }
            minlz::cpu::enable_all();
            minlz::cpu::disable(
                minlz::cpu::AVX512 | minlz::cpu::PIVCO_AVX512 | minlz::cpu::PIVCO_HIST_AVX512,
            );
        }
        "scalar" => {
            archmage::dangerously_disable_tokens_except_wasm(true)
                .map_err(|e| format!("disable archmage tokens: {e}"))?;
            minlz::cpu::enable_all();
            minlz::cpu::disable(
                minlz::cpu::AVX2
                    | minlz::cpu::AVX512
                    | minlz::cpu::NEON
                    | minlz::cpu::PIVCO_AVX2
                    | minlz::cpu::PIVCO_AVX512
                    | minlz::cpu::PIVCO_HIST_AVX512,
            );
        }
        _ => {
            return Err(
                format!("unknown ISA mode {mode:?}; expected default, avx2 or scalar").into(),
            );
        }
    }
    Ok(())
}

fn run_bench(root: &Path, out: Option<PathBuf>, mode: &str) -> Result<(), BoxErr> {
    configure_isa_mode(mode)?;
    let suites = load_bench_suites(root)?;
    let mut hook_obj = imij::FastLzPreset::minlz_parity_hook();
    let hook_ptr = &mut *hook_obj;
    let mut hook =
        |dst: &mut Vec<u8>, src: &[u8], level: i32| hook_ptr.minlz_encode_block(dst, src, level);
    let mut rows = Vec::new();
    let host = env::var("MINLZ_PARITY_HOST").unwrap_or_else(|_| "unknown".into());

    let suite_filter = env::var("MINLZ_BENCH_SUITE").ok();
    let level_filter = env::var("MINLZ_BENCH_LEVEL").ok();
    let reps = env::var("MINLZ_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3)
        .max(1);
    let impl_filter = env::var("MINLZ_BENCH_IMPL").ok();
    for (suite, blocks) in &suites {
        if suite_filter.as_deref().is_some_and(|f| f != suite) {
            continue;
        }
        let input_bytes = blocks.iter().map(Vec::len).sum::<usize>();
        for (level, level_name) in LEVELS {
            if level_filter.as_deref().is_some_and(|f| f != level_name) {
                continue;
            }
            let mut safe_out = Vec::new();
            let mut oracle_out = Vec::new();
            // Warm both implementations and confirm that the timed forms are byte-identical
            // in aggregate length. Per-block parity is the job of the parity modes.
            let safe_warm = encode_safe_suite(&mut hook, blocks, level, &mut safe_out)?;
            let oracle_warm = encode_oracle_suite(blocks, level, &mut oracle_out)?;
            let byte_identical = safe_warm == oracle_warm;
            let mut safe_seconds = vec![0.0; reps];
            let mut oracle_seconds = vec![0.0; reps];
            for rep in 0..reps {
                if impl_filter.as_deref() != Some("oracle") {
                    let t = Instant::now();
                    let n = encode_safe_suite(&mut hook, blocks, level, &mut safe_out)?;
                    safe_seconds[rep] = t.elapsed().as_secs_f64();
                    if n != safe_warm {
                        return Err(
                            "safe encoded byte count changed between benchmark repetitions".into(),
                        );
                    }
                }
                if impl_filter.as_deref() != Some("safe") {
                    let t = Instant::now();
                    let n = encode_oracle_suite(blocks, level, &mut oracle_out)?;
                    oracle_seconds[rep] = t.elapsed().as_secs_f64();
                    if n != oracle_warm {
                        return Err(
                            "oracle encoded byte count changed between benchmark repetitions"
                                .into(),
                        );
                    }
                }
            }
            let sm = median_secs(&safe_seconds);
            let om = median_secs(&oracle_seconds);
            let mib = input_bytes as f64 / 1e6;
            rows.push(BenchRow {
                suite: suite.clone(),
                level: level_name.to_owned(),
                input_bytes,
                safe_encoded_bytes: safe_warm,
                oracle_encoded_bytes: oracle_warm,
                byte_identical,
                safe_seconds,
                oracle_seconds,
                safe_mbyte_s: mib / sm,
                oracle_mbyte_s: mib / om,
                safe_pct_of_oracle: 100.0 * om / sm,
            });
        }
    }
    let report = BenchReport {
        mode: mode.to_owned(),
        host,
        rows,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(path) = out {
        fs::write(path, json)?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn usage() -> ! {
    eprintln!("usage:");
    eprintln!("  minlz-parity synthetic [OUT_JSON]");
    eprintln!("  minlz-parity broad CORPUS_ROOT [OUT_JSON]");
    eprintln!("  minlz-parity images CORPUS_ROOT [OUT_JSON]");
    eprintln!("  minlz-parity all CORPUS_ROOT [OUT_JSON]");
    eprintln!("  minlz-parity bench CORPUS_ROOT OUT_JSON [default|avx2|scalar]");
    std::process::exit(2)
}

fn main() -> Result<(), BoxErr> {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("synthetic") => run_synthetic(args.next().map(PathBuf::from)),
        Some("broad") => {
            let root = args.next().map(PathBuf::from).unwrap_or_else(|| usage());
            run_broad(&root, args.next().map(PathBuf::from))
        }
        Some("images") => {
            let root = args.next().map(PathBuf::from).unwrap_or_else(|| usage());
            run_images(&root, args.next().map(PathBuf::from))
        }
        Some("bench") => {
            let root = args.next().map(PathBuf::from).unwrap_or_else(|| usage());
            let out = args.next().map(PathBuf::from).unwrap_or_else(|| usage());
            let mode = args.next().unwrap_or_else(|| "default".into());
            run_bench(&root, Some(out), &mode)
        }
        Some("all") => {
            let root = args.next().map(PathBuf::from).unwrap_or_else(|| usage());
            // Intentionally separate reports would overwrite one another; all writes one merged
            // report by invoking the same check helpers in one hook run in a future refinement.
            // For now run the three suites and print each report in sequence when no OUT_JSON.
            run_synthetic(None)?;
            run_broad(&root, None)?;
            run_images(&root, args.next().map(PathBuf::from))
        }
        _ => usage(),
    }
}
