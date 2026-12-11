//! Writes starting corpora for the MinLZ targets into `fuzz/corpus/<target>/`
//! (not committed; `cargo fuzz cmin` then curate a few into `fuzz/seeds/`).
//!
//! `cargo +nightly run --release --example minlz_seeds` from `fuzz/`.
#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

const LEVELS: [minlz::Level; 10] = [
    minlz::Level::SuperFast,
    minlz::Level::Fastest,
    minlz::Level::Balanced,
    minlz::Level::Smallest,
    minlz::Level::SuperFastSimd,
    minlz::Level::FastestSimd,
    minlz::Level::BalancedSimd,
    minlz::Level::SmallestSimd,
    minlz::Level::Ultra,
    minlz::Level::UltraSimd,
];

fn xorshift(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8
        })
        .collect()
}

/// Gradient RGB8 with noise: an image-like, LZ-friendly payload.
fn rgb(w: usize, h: usize, noise: u8) -> Vec<u8> {
    let r = xorshift(w as u64 * 31 + h as u64, w * h * 3);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let g = (x * 2 + y) as u8;
            out.push(g.wrapping_add(r[i] % noise.max(1)));
            out.push(g.wrapping_add(r[i + 1] % noise.max(1)));
            out.push(g.wrapping_sub(r[i + 2] % noise.max(1)));
        }
    }
    out
}

fn payloads(root: &Path) -> Vec<(String, Vec<u8>)> {
    let mut p = vec![
        ("empty".to_string(), Vec::new()),
        ("one".to_string(), vec![7]),
        ("zeros4k".to_string(), vec![0; 4096]),
        ("zeros300k".to_string(), vec![0; 300_000]),
        ("rand100".to_string(), xorshift(1, 100)),
        ("rand70k".to_string(), xorshift(2, 70_000)),
        ("rgb64x64".to_string(), rgb(64, 64, 4)),
        ("rgb256x128".to_string(), rgb(256, 128, 8)),
        ("rgb512x200".to_string(), rgb(512, 200, 16)),
        ("rgb67x9".to_string(), rgb(67, 9, 2)),
    ];
    // Short-period repeats exercise overlapping copies.
    for period in [1usize, 2, 3, 7, 63, 64, 65, 1000] {
        let unit = xorshift(period as u64, period);
        let v: Vec<u8> = unit.iter().copied().cycle().take(90_000).collect();
        p.push((format!("period{period}"), v));
    }
    let tom = root.join("../../../.cargo/git/checkouts");
    let _ = tom;
    if let Some(home) = std::env::var_os("HOME") {
        let t = PathBuf::from(home).join(
            ".cargo/git/checkouts/minlz-rs-1371e699ac7efa58/9b77da2/testdata/Mark.Twain-Tom.Sawyer.txt",
        );
        if let Ok(b) = fs::read(&t) {
            p.push(("tom".to_string(), b));
        }
    }
    // Existing IMI seeds as binary payloads.
    let mut seeds: Vec<_> = fs::read_dir(root.join("seeds"))
        .expect("fuzz/seeds")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "imi"))
        .collect();
    seeds.sort();
    for s in seeds.iter().step_by(4) {
        let name = s.file_stem().unwrap().to_string_lossy().into_owned();
        p.push((format!("imi-{name}"), fs::read(s).unwrap()));
    }
    p
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let corpus = root.join("corpus");
    for t in ["minlz_block", "minlz_differential", "minlz_mutate"] {
        fs::create_dir_all(corpus.join(t)).unwrap();
    }
    let mut n = 0;
    for (name, payload) in payloads(&root) {
        for (li, &level) in LEVELS.iter().enumerate() {
            // Ultra on big payloads is slow and adds little to a seed set.
            if li >= 8 && payload.len() > 100_000 {
                continue;
            }
            let mut block = Vec::new();
            minlz::encode(&mut block, &payload, level).unwrap();
            let file = format!("{name}-L{li}");
            fs::write(corpus.join("minlz_block").join(&file), &block).unwrap();
            fs::write(corpus.join("minlz_differential").join(&file), &block).unwrap();
            if payload.len() <= 100_000 {
                let mut m = vec![li as u8, 0];
                m.extend_from_slice(&payload);
                fs::write(corpus.join("minlz_mutate").join(&file), &m).unwrap();
                // One flip near the end (the stream tables live there).
                let mut m = vec![li as u8, 1];
                let pos = (block.len().saturating_sub(3)) as u32;
                m.extend_from_slice(&pos.to_le_bytes()[..3]);
                m.push(0x10);
                m.extend_from_slice(&payload);
                fs::write(corpus.join("minlz_mutate").join(format!("{file}-flip")), &m).unwrap();
            }
            n += 1;
        }
    }
    eprintln!("wrote {n} blocks per target into {}", corpus.display());
}
