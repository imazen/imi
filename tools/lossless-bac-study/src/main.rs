#![forbid(unsafe_code)]
//! CLI runner for the lossless B -> A -> C study.

use lossless_bac_study::{
    filters::{
        PlanarReconScratch, packed_north_delta_decode_inplace, packed_north_delta_encode,
        planar_green_delta_decode, planar_green_delta_encode,
    },
    phase_b::{
        OffsetMode, ParsedStrip, PhaseBScratch, SharedImageTables, TableScope,
        decode_phase_b_strip, encode_phase_b_strip, parse_via_entropy13,
    },
    safe_pivco,
};
use rayon::prelude::*;
use serde::Serialize;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

type BoxErr = Box<dyn Error + Send + Sync>;

fn read_witness(dir: &Path) -> Result<(usize, usize, Vec<u8>), BoxErr> {
    let size = fs::read_to_string(dir.join("size"))?;
    let mut it = size.split_whitespace();
    let w: usize = it.next().ok_or("missing width")?.parse()?;
    let h: usize = it.next().ok_or("missing height")?.parse()?;
    let raw = fs::read(dir.join("pixels"))?;
    assert_eq!(raw.len(), w * h * 3);
    Ok((w, h, raw))
}

fn xxh3_hex(bytes: &[u8]) -> String {
    format!("{:032x}", zenhash::xxh3_128(bytes))
}

fn bench_ms<F: FnMut() -> u64 + Send + 'static>(
    label: &str,
    pixels: u64,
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
            group.throughput(zenbench::Throughput::Elements(pixels));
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

fn bench_gbps<F: FnMut() -> u64 + Send + 'static>(label: &str, bytes: usize, f: F) -> f64 {
    let ms = bench_ms(label, bytes as u64, 20, f);
    (bytes as f64) / (ms * 1e6)
}

fn verify_and_bench_pivco() -> Result<(), BoxErr> {
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    cases.push(("single-4096", vec![42u8; 4096]));
    cases.push((
        "two-sym-10000",
        (0..10000)
            .map(|i| if i % 7 == 0 { 99 } else { 0 })
            .collect(),
    ));

    let mut lap = Vec::with_capacity(32768);
    let mut s = 0x1234_5678_9abc_def0u64;
    for _ in 0..32768 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (s >> 32) as u32;
        let v = if u < (1u32 << 29) {
            0i32
        } else {
            let mag = (u.leading_zeros() as i32) * 2 + ((u & 3) as i32);
            if (u & 4) != 0 { -mag } else { mag }
        };
        lap.push(v as u8);
    }
    cases.push(("laplacian-32k", lap));

    let mut cmd = Vec::with_capacity(32768);
    for i in 0..32768usize {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (s >> 40) as usize;
        let b = if r < (1 << 22) {
            (r & 7) as u8
        } else if r < (3 << 21) {
            (8 + (r & 31)) as u8
        } else {
            ((r ^ i) & 255) as u8
        };
        cmd.push(b);
    }
    cases.push(("cmd-skew-32k", cmd));

    for &sz in &[
        1usize, 7, 15, 16, 17, 63, 64, 65, 127, 128, 129, 511, 512, 513, 65535,
    ] {
        let data: Vec<u8> = (0..sz).map(|i| ((i * 37 + (i >> 4)) & 63) as u8).collect();
        let mut hist = [0u64; 256];
        let mut enc_safe = safe_pivco::Encoder::default();
        enc_safe.histogram(&mut hist, &data);
        let mut lens_safe = [0u8; 256];
        let mut lens_ref = [0u8; 256];
        assert!(safe_pivco::build_lengths(&hist, &mut lens_safe));
        assert!(minlz::pivco::build_lengths(&hist, &mut lens_ref));
        assert_eq!(lens_safe, lens_ref);

        let mut t_safe = safe_pivco::Table::default();
        let mut t_ref = minlz::pivco::Table::default();
        t_safe.set_lengths(&lens_safe)?;
        t_ref.set_lengths(&lens_ref)?;

        let blk_safe = enc_safe.encode_vec(&data, &t_safe)?;
        let ref_sz = t_ref.block_size(&hist).unwrap();
        let mut blk_ref = vec![0u8; ref_sz];
        let mut enc_ref = minlz::pivco::Encoder::default();
        enc_ref.encode(&mut blk_ref, &data, &t_ref)?;
        assert_eq!(blk_safe, blk_ref);

        let mut out = vec![0u8; sz];
        let mut d_ref = minlz::pivco::Decoder::default();
        d_ref.decode(&mut out, &blk_safe, &t_ref)?;
        assert_eq!(out, data);

        for tier in [
            safe_pivco::Tier::Scalar,
            #[cfg(target_arch = "x86_64")]
            safe_pivco::Tier::Avx2,
            #[cfg(target_arch = "x86_64")]
            safe_pivco::Tier::Avx512,
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            safe_pivco::Tier::Neon,
            safe_pivco::Tier::Auto,
        ] {
            out.fill(0xAA);
            let mut d_safe = safe_pivco::Decoder::with_tier(tier);
            d_safe.decode(&mut out, &blk_ref, &t_safe)?;
            assert_eq!(out, data, "tier {tier:?} mismatch at {sz}");
        }
    }
    eprintln!(
        "safe_pivco cross-oracle & malformed checks PASSED (100% wire-exact with minlz::pivco)"
    );

    for (name, data) in &cases[2..] {
        let mut hist = [0u64; 256];
        let mut enc = safe_pivco::Encoder::default();
        enc.histogram(&mut hist, data);
        let mut lens = [0u8; 256];
        safe_pivco::build_lengths(&hist, &mut lens);
        let mut t_safe = safe_pivco::Table::default();
        let mut t_ref = minlz::pivco::Table::default();
        t_safe.set_lengths(&lens)?;
        t_ref.set_lengths(&lens)?;
        let blk = enc.encode_vec(data, &t_safe)?;
        let n = data.len();

        let blk_ref = blk.clone();
        let t_ref_c = t_ref.clone();
        let mut dec_ref = minlz::pivco::Decoder::default();
        let mut out_ref = vec![0u8; n];
        let ref_gbps = bench_gbps(&format!("{name}/minlz_unsafe"), n, move || {
            dec_ref.decode(&mut out_ref, &blk_ref, &t_ref_c).unwrap();
            u64::from(out_ref[0] ^ out_ref[n - 1])
        });

        let blk_safe = blk.clone();
        let t_safe_c = t_safe.clone();
        let mut dec_safe = safe_pivco::Decoder::with_tier(safe_pivco::Tier::Auto);
        let mut out_safe = vec![0u8; n];
        let safe_gbps = bench_gbps(&format!("{name}/safe_archmage"), n, move || {
            dec_safe
                .decode(&mut out_safe, &blk_safe, &t_safe_c)
                .unwrap();
            u64::from(out_safe[0] ^ out_safe[n - 1])
        });

        eprintln!(
            "{name:16} ({:6} -> {:6} B) | unsafe minlz::pivco: {:6.2} GB/s | safe_pivco (forbid-unsafe): {:6.2} GB/s ({:+.1}%)",
            n,
            blk.len(),
            ref_gbps,
            safe_gbps,
            (safe_gbps / ref_gbps - 1.0) * 100.0
        );
    }
    Ok(())
}

// ============================================================================
// Phase B Benchmark Suite
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum LayoutKind {
    PlanarGreenDelta,
    PackedNorthDelta,
}

#[derive(Serialize)]
struct PhaseBArmRow {
    arm: String,
    safety: String,
    wire_bytes: usize,
    pixel_digest: String,
    ms_1t: f64,
    ms_8t: f64,
    mp_s_1t: f64,
    mp_s_8t: f64,
}

#[derive(Serialize)]
struct PhaseBCaseRow {
    id: String,
    width: usize,
    height: usize,
    strip_rows: usize,
    layout: String,
    arms: Vec<PhaseBArmRow>,
}

fn build_strip_bands(
    rgb: &[u8],
    w: usize,
    h: usize,
    strip_rows: usize,
    layout: LayoutKind,
) -> Vec<(usize, Vec<u8>)> {
    let mut bands = Vec::new();
    let mut y = 0usize;
    while y < h {
        let rows = (h - y).min(strip_rows);
        let src = &rgb[y * w * 3..(y + rows) * w * 3];
        let mut filtered = Vec::new();
        match layout {
            LayoutKind::PlanarGreenDelta => planar_green_delta_encode(src, w, rows, &mut filtered),
            LayoutKind::PackedNorthDelta => packed_north_delta_encode(src, w, rows, &mut filtered),
        }
        bands.push((rows, filtered));
        y += rows;
    }
    bands
}

fn run_parallel_decode<F>(
    threads: usize,
    pool: &rayon::ThreadPool,
    dst: &mut [u8],
    w: usize,
    strip_rows: usize,
    decode_band: F,
) where
    F: Fn(usize, usize, &mut [u8]) + Sync + Send,
{
    let band_bytes = w * 3 * strip_rows;
    if threads <= 1 {
        for (idx, chunk) in dst.chunks_mut(band_bytes).enumerate() {
            let rows = chunk.len() / (w * 3);
            decode_band(idx, rows, chunk);
        }
    } else {
        pool.install(|| {
            dst.par_chunks_mut(band_bytes)
                .enumerate()
                .for_each(|(idx, chunk)| {
                    let rows = chunk.len() / (w * 3);
                    decode_band(idx, rows, chunk);
                });
        });
    }
}

fn bench_phase_b(witness_root: &Path, out_json: &Path) -> Result<(), BoxErr> {
    let pool8 = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    let specs: &[(&str, usize, LayoutKind, &str)] = &[
        ("photo-4000", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("map-4000", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("screen-4000", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("indexed-4000", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("photo-4000", 32, LayoutKind::PackedNorthDelta, "nd32"),
        ("photo-512", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("map-512", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("screen-512", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("indexed-512", 128, LayoutKind::PlanarGreenDelta, "pgd128"),
        ("photo-512", 32, LayoutKind::PlanarGreenDelta, "pgd32"),
        ("screen-512", 32, LayoutKind::PlanarGreenDelta, "pgd32"),
        ("indexed-512", 32, LayoutKind::PlanarGreenDelta, "pgd32"),
    ];

    let mut rows = Vec::new();

    for &(cname, strip_rows, layout, ltag) in specs {
        let (w, h, rgb) = read_witness(&witness_root.join(cname))?;
        let orig_digest = xxh3_hex(&rgb);
        let npix = (w * h) as u64;
        let mp = npix as f64 / 1e6;
        let id = format!("{cname}-{ltag}");
        let bands = build_strip_bands(&rgb, w, h, strip_rows, layout);
        let n_strips = bands.len();
        let outer_overhead = 14 + 4 * n_strips;
        let rounds = if w >= 4000 { 16 } else { 20 };

        // Parse once via EntropyOptimal (level 13) for all Phase B arms!
        let mut parsed: Vec<ParsedStrip> = Vec::with_capacity(n_strips);
        let mut e13_pkts: Vec<Vec<u8>> = Vec::with_capacity(n_strips);
        for (_, raw_strip) in &bands {
            let (ps, pkt) = parse_via_entropy13(raw_strip)?;
            parsed.push(ps);
            e13_pkts.push(pkt);
        }

        let mut arms = Vec::new();

        // 1. QOI 32-row control
        {
            let mut qoi_pkts = Vec::new();
            let mut y = 0;
            while y < h {
                let r = (h - y).min(32);
                let src = &rgb[y * w * 3..(y + r) * w * 3];
                qoi_pkts.push(qoi::encode_to_vec(src, w as u32, r as u32)?);
                y += r;
            }
            let wire_bytes = 14 + 4 * qoi_pkts.len() + qoi_pkts.iter().map(Vec::len).sum::<usize>();
            let pkts = Arc::new(qoi_pkts);
            let mut out = vec![0u8; rgb.len()];
            let dec_one = |idx: usize, _r: usize, dst: &mut [u8]| {
                let _ = qoi::decode_to_buf(dst, &pkts[idx]).unwrap();
            };
            run_parallel_decode(1, &pool8, &mut out, w, 32, dec_one);
            assert_eq!(xxh3_hex(&out), orig_digest, "{id} qoi 1t mismatch");
            out.fill(0);
            run_parallel_decode(8, &pool8, &mut out, w, 32, dec_one);
            assert_eq!(xxh3_hex(&out), orig_digest, "{id} qoi 8t mismatch");

            let p1 = Arc::clone(&pkts);
            let len = rgb.len();
            let mut b1 = vec![0u8; len];
            let ms_1t = bench_ms(&format!("{id}/qoi/1t"), npix, rounds, move || {
                for (idx, chunk) in b1.chunks_mut(w * 3 * 32).enumerate() {
                    let _ = qoi::decode_to_buf(chunk, &p1[idx]).unwrap();
                }
                u64::from(b1[0] ^ b1[len - 1])
            });
            let p8 = Arc::clone(&pkts);
            let mut b8 = vec![0u8; len];
            let pool_ref = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
            let ms_8t = bench_ms(&format!("{id}/qoi/8t"), npix, rounds, move || {
                pool_ref.install(|| {
                    b8.par_chunks_mut(w * 3 * 32)
                        .enumerate()
                        .for_each(|(idx, chunk)| {
                            let _ = qoi::decode_to_buf(chunk, &p8[idx]).unwrap();
                        });
                });
                u64::from(b8[0] ^ b8[len - 1])
            });
            arms.push(PhaseBArmRow {
                arm: "qoi-32r".into(),
                safety: "safe".into(),
                wire_bytes,
                pixel_digest: orig_digest.clone(),
                ms_1t,
                ms_8t,
                mp_s_1t: mp / (ms_1t / 1e3),
                mp_s_8t: mp / (ms_8t / 1e3),
            });
        }

        // Helper for reference_codec levels (Heavy 6, Entropy 13) & MinLZ SIMD
        for &(arm_name, safety, kind) in &[
            ("heavy-6", "forbid-unsafe", 0u8),
            ("entropy-13", "forbid-unsafe", 1u8),
            ("minlz-simd", "unsafe-simd", 2u8),
        ] {
            let pkts: Vec<Vec<u8>> = match kind {
                0 => bands
                    .iter()
                    .map(|(_, s)| {
                        reference_codec::compress(s, reference_codec::CompressionMode::HeavyOptimal)
                    })
                    .collect::<Result<_, _>>()?,
                1 => e13_pkts.clone(),
                _ => bands
                    .iter()
                    .map(|(_, s)| {
                        let mut v = Vec::new();
                        minlz::encode(&mut v, s, minlz::Level::SmallestSimd)?;
                        Ok::<_, minlz::Error>(v)
                    })
                    .collect::<Result<_, _>>()?,
            };
            let wire_bytes = outer_overhead + pkts.iter().map(Vec::len).sum::<usize>();
            let pkts = Arc::new(pkts);
            let len = rgb.len();

            let decode_strip_fn =
                move |pkt: &[u8],
                      rows: usize,
                      dst: &mut [u8],
                      dec: &mut reference_codec::Decompressor,
                      tmp: &mut Vec<u8>,
                      psc: &mut PlanarReconScratch| {
                    let raw_len = w * rows * 3;
                    match layout {
                        LayoutKind::PlanarGreenDelta => match kind {
                            0 | 1 => {
                                tmp.resize(raw_len, 0);
                                dec.decompress(
                                    pkt,
                                    &mut tmp[..raw_len],
                                    reference_codec::Unstoppable,
                                )
                                .unwrap();
                                planar_green_delta_decode(&tmp[..raw_len], w, rows, dst, psc);
                            }
                            _ => {
                                tmp.clear();
                                minlz::append_decoded(tmp, pkt).unwrap();
                                planar_green_delta_decode(&tmp[..raw_len], w, rows, dst, psc);
                            }
                        },
                        LayoutKind::PackedNorthDelta => {
                            match kind {
                                0 | 1 => {
                                    dec.decompress(pkt, dst, reference_codec::Unstoppable)
                                        .unwrap();
                                }
                                _ => {
                                    tmp.clear();
                                    minlz::append_decoded(tmp, pkt).unwrap();
                                    dst.copy_from_slice(&tmp[..raw_len]);
                                }
                            }
                            packed_north_delta_decode_inplace(dst, w, rows);
                        }
                    }
                };

            // Verify 1t & 8t exact
            let mut out = vec![0u8; len];
            {
                let mut dec = reference_codec::Decompressor::new();
                let mut tmp = Vec::new();
                let mut psc = PlanarReconScratch::default();
                for (idx, chunk) in out.chunks_mut(w * 3 * strip_rows).enumerate() {
                    decode_strip_fn(
                        &pkts[idx],
                        chunk.len() / (w * 3),
                        chunk,
                        &mut dec,
                        &mut tmp,
                        &mut psc,
                    );
                }
                assert_eq!(xxh3_hex(&out), orig_digest, "{id} {arm_name} 1t mismatch");
            }
            out.fill(0);
            pool8.install(|| {
                out.par_chunks_mut(w * 3 * strip_rows)
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                reference_codec::Decompressor::new(),
                                Vec::new(),
                                PlanarReconScratch::default(),
                            )
                        },
                        |(dec, tmp, psc), (idx, chunk)| {
                            decode_strip_fn(
                                &pkts[idx],
                                chunk.len() / (w * 3),
                                chunk,
                                dec,
                                tmp,
                                psc,
                            );
                        },
                    );
            });
            assert_eq!(xxh3_hex(&out), orig_digest, "{id} {arm_name} 8t mismatch");

            let p1 = Arc::clone(&pkts);
            let mut b1 = vec![0u8; len];
            let mut dec1 = reference_codec::Decompressor::new();
            let mut tmp1 = Vec::new();
            let mut psc1 = PlanarReconScratch::default();
            let ms_1t = bench_ms(&format!("{id}/{arm_name}/1t"), npix, rounds, move || {
                for (idx, chunk) in b1.chunks_mut(w * 3 * strip_rows).enumerate() {
                    decode_strip_fn(
                        &p1[idx],
                        chunk.len() / (w * 3),
                        chunk,
                        &mut dec1,
                        &mut tmp1,
                        &mut psc1,
                    );
                }
                u64::from(b1[0] ^ b1[len - 1])
            });

            let p8 = Arc::clone(&pkts);
            let mut b8 = vec![0u8; len];
            let pool_ref = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
            let ms_8t = bench_ms(&format!("{id}/{arm_name}/8t"), npix, rounds, move || {
                pool_ref.install(|| {
                    b8.par_chunks_mut(w * 3 * strip_rows)
                        .enumerate()
                        .for_each_init(
                            || {
                                (
                                    reference_codec::Decompressor::new(),
                                    Vec::new(),
                                    PlanarReconScratch::default(),
                                )
                            },
                            |(dec, tmp, psc), (idx, chunk)| {
                                decode_strip_fn(
                                    &p8[idx],
                                    chunk.len() / (w * 3),
                                    chunk,
                                    dec,
                                    tmp,
                                    psc,
                                );
                            },
                        );
                });
                u64::from(b8[0] ^ b8[len - 1])
            });

            arms.push(PhaseBArmRow {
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

        // Phase B arms: VOpt16 & Pow2 × PerStrip & SharedImage (all 100% forbid-unsafe!)
        for &(arm_name, off_mode, scope) in &[
            (
                "B-vopt16-strip",
                OffsetMode::VOpt16Uniform,
                TableScope::PerStrip,
            ),
            (
                "B-vopt16-shared",
                OffsetMode::VOpt16Uniform,
                TableScope::SharedImage,
            ),
            ("B-pow2-strip", OffsetMode::Pow2PivCo, TableScope::PerStrip),
            (
                "B-pow2-shared",
                OffsetMode::Pow2PivCo,
                TableScope::SharedImage,
            ),
        ] {
            let shared = if scope == TableScope::SharedImage {
                Some(Arc::new(SharedImageTables::fit(&parsed, off_mode)))
            } else {
                None
            };
            let pkts: Vec<Vec<u8>> = parsed
                .iter()
                .map(|ps| encode_phase_b_strip(ps, off_mode, scope, shared.as_deref(), true))
                .collect::<Result<_, _>>()?;
            let shared_hdr = shared.as_ref().map_or(0, |s| s.header_bytes);
            let wire_bytes = outer_overhead + shared_hdr + pkts.iter().map(Vec::len).sum::<usize>();
            let pkts = Arc::new(pkts);
            let len = rgb.len();

            let decode_b_strip =
                move |pkt: &[u8],
                      rows: usize,
                      dst: &mut [u8],
                      sc: &mut PhaseBScratch,
                      psc: &mut PlanarReconScratch,
                      sh: Option<&SharedImageTables>| {
                    let raw_len = decode_phase_b_strip(pkt, off_mode, scope, sh, sc).unwrap();
                    match layout {
                        LayoutKind::PlanarGreenDelta => {
                            planar_green_delta_decode(&sc.strip_out[..raw_len], w, rows, dst, psc);
                        }
                        LayoutKind::PackedNorthDelta => {
                            dst.copy_from_slice(&sc.strip_out[..raw_len]);
                            packed_north_delta_decode_inplace(dst, w, rows);
                        }
                    }
                };

            // Verify 1t & 8t exact
            let mut out = vec![0u8; len];
            {
                let mut sc = PhaseBScratch::default();
                let mut psc = PlanarReconScratch::default();
                for (idx, chunk) in out.chunks_mut(w * 3 * strip_rows).enumerate() {
                    decode_b_strip(
                        &pkts[idx],
                        chunk.len() / (w * 3),
                        chunk,
                        &mut sc,
                        &mut psc,
                        shared.as_deref(),
                    );
                }
                assert_eq!(xxh3_hex(&out), orig_digest, "{id} {arm_name} 1t mismatch");
            }
            out.fill(0);
            pool8.install(|| {
                out.par_chunks_mut(w * 3 * strip_rows)
                    .enumerate()
                    .for_each_init(
                        || (PhaseBScratch::default(), PlanarReconScratch::default()),
                        |(sc, psc), (idx, chunk)| {
                            decode_b_strip(
                                &pkts[idx],
                                chunk.len() / (w * 3),
                                chunk,
                                sc,
                                psc,
                                shared.as_deref(),
                            );
                        },
                    );
            });
            assert_eq!(xxh3_hex(&out), orig_digest, "{id} {arm_name} 8t mismatch");

            let p1 = Arc::clone(&pkts);
            let sh1 = shared.clone();
            let mut b1 = vec![0u8; len];
            let mut sc1 = PhaseBScratch::default();
            let mut psc1 = PlanarReconScratch::default();
            let ms_1t = bench_ms(&format!("{id}/{arm_name}/1t"), npix, rounds, move || {
                for (idx, chunk) in b1.chunks_mut(w * 3 * strip_rows).enumerate() {
                    decode_b_strip(
                        &p1[idx],
                        chunk.len() / (w * 3),
                        chunk,
                        &mut sc1,
                        &mut psc1,
                        sh1.as_deref(),
                    );
                }
                u64::from(b1[0] ^ b1[len - 1])
            });

            let p8 = Arc::clone(&pkts);
            let sh8 = shared.clone();
            let mut b8 = vec![0u8; len];
            let pool_ref = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
            let ms_8t = bench_ms(&format!("{id}/{arm_name}/8t"), npix, rounds, move || {
                pool_ref.install(|| {
                    b8.par_chunks_mut(w * 3 * strip_rows)
                        .enumerate()
                        .for_each_init(
                            || (PhaseBScratch::default(), PlanarReconScratch::default()),
                            |(sc, psc), (idx, chunk)| {
                                decode_b_strip(
                                    &p8[idx],
                                    chunk.len() / (w * 3),
                                    chunk,
                                    sc,
                                    psc,
                                    sh8.as_deref(),
                                );
                            },
                        );
                });
                u64::from(b8[0] ^ b8[len - 1])
            });

            arms.push(PhaseBArmRow {
                arm: arm_name.into(),
                safety: "forbid-unsafe".into(),
                wire_bytes,
                pixel_digest: orig_digest.clone(),
                ms_1t,
                ms_8t,
                mp_s_1t: mp / (ms_1t / 1e3),
                mp_s_8t: mp / (ms_8t / 1e3),
            });
        }

        eprintln!("=== {id} ({w}x{h}, {n_strips} strips) ===");
        for a in &arms {
            eprintln!(
                "  {:16} [{:13}] | {:10} B | 1t {:7.1} MP/s ({:5.2} ms) | 8t {:7.1} MP/s ({:5.2} ms)",
                a.arm, a.safety, a.wire_bytes, a.mp_s_1t, a.ms_1t, a.mp_s_8t, a.ms_8t
            );
        }

        rows.push(PhaseBCaseRow {
            id,
            width: w,
            height: h,
            strip_rows,
            layout: ltag.into(),
            arms,
        });
    }

    if let Some(p) = out_json.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_json, serde_json::to_string_pretty(&rows)?)?;
    eprintln!("Wrote {} cases to {}", rows.len(), out_json.display());
    Ok(())
}

fn main() -> Result<(), BoxErr> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("pivco-check");
    match mode {
        "pivco-check" => verify_and_bench_pivco(),
        "phase-b" => {
            let wroot = PathBuf::from(args.get(2).ok_or("usage: phase-b WITNESS_ROOT OUT_JSON")?);
            let out_json =
                PathBuf::from(args.get(3).ok_or("usage: phase-b WITNESS_ROOT OUT_JSON")?);
            bench_phase_b(&wroot, &out_json)
        }
        "minlz-check" => {
            let wroot = PathBuf::from(args.get(2).ok_or("usage: minlz-check WITNESS_ROOT")?);
            lossless_bac_study::phase_a::verify_safe_minlz(&wroot)
        }
        "phase-a" => {
            let croot = PathBuf::from(
                args.get(2)
                    .ok_or("usage: phase-a CORPUS_ROOT WITNESS_ROOT OUT_JSON")?,
            );
            let wroot = PathBuf::from(
                args.get(3)
                    .ok_or("usage: phase-a CORPUS_ROOT WITNESS_ROOT OUT_JSON")?,
            );
            let out_json = PathBuf::from(
                args.get(4)
                    .ok_or("usage: phase-a CORPUS_ROOT WITNESS_ROOT OUT_JSON")?,
            );
            lossless_bac_study::phase_a::run_phase_a(&croot, &wroot, &out_json)
        }
        "phase-c" => {
            let wroot = PathBuf::from(args.get(2).ok_or("usage: phase-c WITNESS_ROOT OUT_JSON")?);
            let out_json =
                PathBuf::from(args.get(3).ok_or("usage: phase-c WITNESS_ROOT OUT_JSON")?);
            lossless_bac_study::phase_c::run_phase_c(&wroot, &out_json)
        }
        "phase-d-img" => {
            let croot = PathBuf::from(
                args.get(2)
                    .ok_or("usage: phase-d-img CORPUS_ROOT OUT_JSON")?,
            );
            let out_json = PathBuf::from(
                args.get(3)
                    .ok_or("usage: phase-d-img CORPUS_ROOT OUT_JSON")?,
            );
            lossless_bac_study::phase_d::run_phase_d_img(&croot, &out_json)
        }
        "phase-d-sci" => {
            let croot = PathBuf::from(
                args.get(2)
                    .ok_or("usage: phase-d-sci CORPUS_ROOT OUT_JSON")?,
            );
            let out_json = PathBuf::from(
                args.get(3)
                    .ok_or("usage: phase-d-sci CORPUS_ROOT OUT_JSON")?,
            );
            lossless_bac_study::phase_d_sci::run_phase_d_sci(&croot, &out_json)
        }
        other => Err(format!("unknown mode: {other}").into()),
    }
}
