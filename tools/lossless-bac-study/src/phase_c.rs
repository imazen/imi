// Phase C: End-to-end IMI V4 lossless revisit (RGB8 & RGB16) comparing
// production `imij` V4 lossless modes (post-PR-#20 branchless rANS-v1 NEON,
// rANS-v2, zstd_groups, default e1/e5/e9) against pure-safe (`#![forbid(unsafe_code)]`)
// fast-LZ tiers (`safe_minlz` adaptive SmallestSimd/UltraSimd, `reference_codec`
// Light 5 / Heavy 6 / Entropy 13, and 16-bit HI/LO byte-split Planar Green Delta).

use crate::filters::{PlanarReconScratch, planar_green_delta_decode, planar_green_delta_encode};
use crate::phase_a::encode_adaptive_minlz;
use crate::safe_minlz;
use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};
use rayon::prelude::*;
use serde::Serialize;
use std::cell::RefCell;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

struct WsC {
    sdec: safe_minlz::Decoder,
    rdec: reference_codec::Decompressor,
    zdec: zenzstd::Decompressor,
    tmp: Vec<u8>,
    psc8: PlanarReconScratch,
    psc16: Planar16Scratch,
}

impl WsC {
    fn new() -> Self {
        Self {
            sdec: safe_minlz::Decoder::new(),
            rdec: reference_codec::Decompressor::new(),
            zdec: zenzstd::Decompressor::new(),
            tmp: Vec::new(),
            psc8: PlanarReconScratch::default(),
            psc16: Planar16Scratch::default(),
        }
    }
}

thread_local! {
    static TLS_WSC: RefCell<WsC> = RefCell::new(WsC::new());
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
                .max_wall_time(Duration::from_secs(15));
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
// Pure-safe 16-bit RGB Planar Green Delta (6 byte planes: HI x 3, LO x 3)
// ============================================================================

#[derive(Default)]
pub(crate) struct Planar16Scratch {
    prev_g: Vec<u16>,
    prev_rg: Vec<u16>,
    prev_bg: Vec<u16>,
}

/// Encodes packed LE RGB16 (`w * rows * 6` bytes) into 6 byte planes:
/// `[dg_hi, dr_hi, db_hi, dg_lo, dr_lo, db_lo]` with exact wrapping 16-bit north delta.
pub(crate) fn planar16_green_delta_encode(rgb16: &[u8], w: usize, rows: usize, out: &mut Vec<u8>) {
    let n = w * rows;
    assert_eq!(rgb16.len(), n * 6);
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

/// Decodes 6 byte planes `[dg_hi, dr_hi, db_hi, dg_lo, dr_lo, db_lo]` back to packed LE RGB16.
pub(crate) fn planar16_green_delta_decode(
    planes: &[u8],
    w: usize,
    rows: usize,
    dst: &mut [u8],
    sc: &mut Planar16Scratch,
) {
    let n = w * rows;
    assert_eq!(planes.len(), n * 6);
    assert_eq!(dst.len(), n * 6);
    let p_gh = &planes[..n];
    let p_rh = &planes[n..2 * n];
    let p_bh = &planes[2 * n..3 * n];
    let p_gl = &planes[3 * n..4 * n];
    let p_rl = &planes[4 * n..5 * n];
    let p_bl = &planes[5 * n..6 * n];

    sc.prev_g.resize(w, 0);
    sc.prev_rg.resize(w, 0);
    sc.prev_bg.resize(w, 0);
    sc.prev_g.fill(0);
    sc.prev_rg.fill(0);
    sc.prev_bg.fill(0);

    for y in 0..rows {
        let row_px = y * w;
        let out_row = &mut dst[row_px * 6..(row_px + w) * 6];
        let gh = &p_gh[row_px..row_px + w];
        let rh = &p_rh[row_px..row_px + w];
        let bh = &p_bh[row_px..row_px + w];
        let gl = &p_gl[row_px..row_px + w];
        let rl = &p_rl[row_px..row_px + w];
        let bl_p = &p_bl[row_px..row_px + w];

        for x in 0..w {
            let dg = u16::from_le_bytes([gl[x], gh[x]]);
            let dr = u16::from_le_bytes([rl[x], rh[x]]);
            let db = u16::from_le_bytes([bl_p[x], bh[x]]);
            let g = sc.prev_g[x].wrapping_add(dg);
            let rg = sc.prev_rg[x].wrapping_add(dr);
            let bg = sc.prev_bg[x].wrapping_add(db);
            sc.prev_g[x] = g;
            sc.prev_rg[x] = rg;
            sc.prev_bg[x] = bg;

            let r = rg.wrapping_add(g).to_le_bytes();
            let gb = g.to_le_bytes();
            let b = bg.wrapping_add(g).to_le_bytes();
            let o = &mut out_row[x * 6..x * 6 + 6];
            o[0] = r[0];
            o[1] = r[1];
            o[2] = gb[0];
            o[3] = gb[1];
            o[4] = b[0];
            o[5] = b[1];
        }
    }
}

// ============================================================================
// Data structures
// ============================================================================

#[derive(Serialize)]
pub struct PhaseCArmRow {
    pub arm: String,
    pub family: String,
    pub wire_bytes: usize,
    pub bpp: f64,
    pub encode_ms: f64,
    pub ms_1t: f64,
    pub ms_8t: f64,
    pub mp_s_1t: f64,
    pub mp_s_8t: f64,
    pub pixel_digest: String,
}

#[derive(Serialize)]
pub struct PhaseCCaseRow {
    pub id: String,
    pub bit_depth: u8,
    pub width: usize,
    pub height: usize,
    pub arms: Vec<PhaseCArmRow>,
}

#[derive(Serialize)]
pub struct PhaseCReport {
    pub rgb8: Vec<PhaseCCaseRow>,
    pub rgb16: Vec<PhaseCCaseRow>,
}

// ============================================================================
// Helper: benchmark one imij V4 lossless config
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn bench_imij_arm(
    case_id: &str,
    arm_name: &str,
    raw: &[u8],
    info: &ImageInfo,
    stride: usize,
    cfg: ImiEncoderConfig,
    rounds: usize,
    orig_digest: &str,
) -> Result<PhaseCArmRow, BoxErr> {
    let meta = Metadata::default();
    let t0 = std::time::Instant::now();
    let file = cfg.encode_samples(ImageRef::packed(raw, info), &meta)?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut chk = vec![0u8; raw.len()];
    imij::decode_into_threads(&file, &mut chk, stride, 1)?;
    assert_eq!(
        xxh3_hex(&chk),
        orig_digest,
        "{case_id} {arm_name} 1t mismatch"
    );
    chk.fill(0);
    imij::decode_into_threads(&file, &mut chk, stride, 8)?;
    assert_eq!(
        xxh3_hex(&chk),
        orig_digest,
        "{case_id} {arm_name} 8t mismatch"
    );

    let wire_bytes = file.len();
    let npix = u64::from(info.width) * u64::from(info.height);
    let mp = npix as f64 / 1e6;
    let file_arc = Arc::new(file);

    let f1 = Arc::clone(&file_arc);
    let mut b1 = vec![0u8; raw.len()];
    let out_len = raw.len();
    let ms_1t = bench_ms(
        &format!("c/{case_id}/{arm_name}/1t"),
        npix,
        rounds,
        move || {
            imij::decode_into_threads(&f1, &mut b1, stride, 1).unwrap();
            u64::from(b1[0] ^ b1[out_len - 1])
        },
    );

    let f8 = Arc::clone(&file_arc);
    let mut b8 = vec![0u8; raw.len()];
    let ms_8t = bench_ms(
        &format!("c/{case_id}/{arm_name}/8t"),
        npix,
        rounds,
        move || {
            imij::decode_into_threads(&f8, &mut b8, stride, 8).unwrap();
            u64::from(b8[0] ^ b8[out_len - 1])
        },
    );

    Ok(PhaseCArmRow {
        arm: arm_name.into(),
        family: "imi-v4".into(),
        wire_bytes,
        bpp: (wire_bytes as f64 * 8.0) / (npix as f64),
        encode_ms,
        ms_1t,
        ms_8t,
        mp_s_1t: mp / (ms_1t / 1e3),
        mp_s_8t: mp / (ms_8t / 1e3),
        pixel_digest: orig_digest.into(),
    })
}

// ============================================================================
// Helper: benchmark one pure-safe fast-LZ candidate tier (RGB8 or RGB16)
// ============================================================================

#[derive(Clone, Copy)]
enum FastTierKind {
    SafeMinlzAdapt(minlz::Level),
    RefCodec(reference_codec::CompressionMode),
    ZenZstd(i32),
}

#[allow(clippy::too_many_arguments)]
fn bench_fast_tier_rgb8(
    case_id: &str,
    arm_name: &str,
    rgb: &[u8],
    w: usize,
    h: usize,
    strip_rows: usize,
    kind: FastTierKind,
    rounds: usize,
    orig_digest: &str,
    pool8: &Arc<rayon::ThreadPool>,
) -> Result<PhaseCArmRow, BoxErr> {
    let t0 = std::time::Instant::now();
    let mut pkts = Vec::new();
    let mut y = 0usize;
    while y < h {
        let r = (h - y).min(strip_rows);
        let mut pgd = Vec::new();
        planar_green_delta_encode(&rgb[y * w * 3..(y + r) * w * 3], w, r, &mut pgd);
        let pkt = match kind {
            FastTierKind::SafeMinlzAdapt(lvl) => encode_adaptive_minlz(&pgd, lvl)?,
            FastTierKind::RefCodec(m) => reference_codec::compress(&pgd, m)?,
            FastTierKind::ZenZstd(lvl) => {
                zenzstd::compress(&pgd, zenzstd::CompressionLevel::Level(lvl))
            }
        };
        pkts.push(pkt);
        y += r;
    }
    let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
    let wire_bytes = 14 + 4 * pkts.len() + pkts.iter().map(Vec::len).sum::<usize>();
    let pkts = Arc::new(pkts);
    let len = rgb.len();
    let npix = (w * h) as u64;
    let mp = npix as f64 / 1e6;

    let dec_one = move |pkt: &[u8], rows: usize, dst: &mut [u8], ws: &mut WsC| {
        let raw_len = w * rows * 3;
        match kind {
            FastTierKind::SafeMinlzAdapt(_) => ws.sdec.decode(&mut ws.tmp, pkt).unwrap(),
            FastTierKind::RefCodec(_) => {
                if ws.tmp.len() < raw_len {
                    ws.tmp.resize(raw_len, 0);
                }
                ws.rdec
                    .decompress(pkt, &mut ws.tmp[..raw_len], reference_codec::Unstoppable)
                    .unwrap();
            }
            FastTierKind::ZenZstd(_) => {
                if ws.tmp.len() < raw_len {
                    ws.tmp.resize(raw_len, 0);
                }
                ws.zdec
                    .decompress(pkt, &mut ws.tmp[..raw_len], zenzstd::Unstoppable)
                    .unwrap();
            }
        }
        planar_green_delta_decode(&ws.tmp[..raw_len], w, rows, dst, &mut ws.psc8);
    };

    let mut chk = vec![0u8; len];
    {
        let mut ws = WsC::new();
        for (idx, chunk) in chk.chunks_mut(w * 3 * strip_rows).enumerate() {
            dec_one(&pkts[idx], chunk.len() / (w * 3), chunk, &mut ws);
        }
        assert_eq!(
            xxh3_hex(&chk),
            orig_digest,
            "{case_id} {arm_name} 1t mismatch"
        );
    }
    chk.fill(0);
    pool8.install(|| {
        chk.par_chunks_mut(w * 3 * strip_rows)
            .enumerate()
            .for_each(|(idx, chunk)| {
                TLS_WSC.with(|cell| {
                    let mut ws = cell.borrow_mut();
                    dec_one(&pkts[idx], chunk.len() / (w * 3), chunk, &mut ws);
                });
            });
    });
    assert_eq!(
        xxh3_hex(&chk),
        orig_digest,
        "{case_id} {arm_name} 8t mismatch"
    );

    let p1 = Arc::clone(&pkts);
    let mut b1 = vec![0u8; len];
    let mut ws1 = WsC::new();
    let ms_1t = bench_ms(
        &format!("c/{case_id}/{arm_name}/1t"),
        npix,
        rounds,
        move || {
            for (idx, chunk) in b1.chunks_mut(w * 3 * strip_rows).enumerate() {
                dec_one(&p1[idx], chunk.len() / (w * 3), chunk, &mut ws1);
            }
            u64::from(b1[0] ^ b1[len - 1])
        },
    );

    let p8 = Arc::clone(&pkts);
    let mut b8 = vec![0u8; len];
    let pool_ref = Arc::clone(pool8);
    let ms_8t = bench_ms(
        &format!("c/{case_id}/{arm_name}/8t"),
        npix,
        rounds,
        move || {
            pool_ref.install(|| {
                b8.par_chunks_mut(w * 3 * strip_rows)
                    .enumerate()
                    .for_each(|(idx, chunk)| {
                        TLS_WSC.with(|cell| {
                            let mut ws = cell.borrow_mut();
                            dec_one(&p8[idx], chunk.len() / (w * 3), chunk, &mut ws);
                        });
                    });
            });
            u64::from(b8[0] ^ b8[len - 1])
        },
    );

    Ok(PhaseCArmRow {
        arm: arm_name.into(),
        family: "fast-lz-safe".into(),
        wire_bytes,
        bpp: (wire_bytes as f64 * 8.0) / (npix as f64),
        encode_ms,
        ms_1t,
        ms_8t,
        mp_s_1t: mp / (ms_1t / 1e3),
        mp_s_8t: mp / (ms_8t / 1e3),
        pixel_digest: orig_digest.into(),
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_fast_tier_rgb16(
    case_id: &str,
    arm_name: &str,
    rgb16: &[u8],
    w: usize,
    h: usize,
    strip_rows: usize,
    kind: FastTierKind,
    rounds: usize,
    orig_digest: &str,
    pool8: &Arc<rayon::ThreadPool>,
) -> Result<PhaseCArmRow, BoxErr> {
    let t0 = std::time::Instant::now();
    let mut pkts = Vec::new();
    let mut y = 0usize;
    while y < h {
        let r = (h - y).min(strip_rows);
        let mut pgd = Vec::new();
        planar16_green_delta_encode(&rgb16[y * w * 6..(y + r) * w * 6], w, r, &mut pgd);
        let pkt = match kind {
            FastTierKind::SafeMinlzAdapt(lvl) => encode_adaptive_minlz(&pgd, lvl)?,
            FastTierKind::RefCodec(m) => reference_codec::compress(&pgd, m)?,
            FastTierKind::ZenZstd(lvl) => {
                zenzstd::compress(&pgd, zenzstd::CompressionLevel::Level(lvl))
            }
        };
        pkts.push(pkt);
        y += r;
    }
    let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
    let wire_bytes = 14 + 4 * pkts.len() + pkts.iter().map(Vec::len).sum::<usize>();
    let pkts = Arc::new(pkts);
    let len = rgb16.len();
    let npix = (w * h) as u64;
    let mp = npix as f64 / 1e6;

    let dec_one = move |pkt: &[u8], rows: usize, dst: &mut [u8], ws: &mut WsC| {
        let raw_len = w * rows * 6;
        match kind {
            FastTierKind::SafeMinlzAdapt(_) => ws.sdec.decode(&mut ws.tmp, pkt).unwrap(),
            FastTierKind::RefCodec(_) => {
                if ws.tmp.len() < raw_len {
                    ws.tmp.resize(raw_len, 0);
                }
                ws.rdec
                    .decompress(pkt, &mut ws.tmp[..raw_len], reference_codec::Unstoppable)
                    .unwrap();
            }
            FastTierKind::ZenZstd(_) => {
                if ws.tmp.len() < raw_len {
                    ws.tmp.resize(raw_len, 0);
                }
                ws.zdec
                    .decompress(pkt, &mut ws.tmp[..raw_len], zenzstd::Unstoppable)
                    .unwrap();
            }
        }
        planar16_green_delta_decode(&ws.tmp[..raw_len], w, rows, dst, &mut ws.psc16);
    };

    let mut chk = vec![0u8; len];
    {
        let mut ws = WsC::new();
        for (idx, chunk) in chk.chunks_mut(w * 6 * strip_rows).enumerate() {
            dec_one(&pkts[idx], chunk.len() / (w * 6), chunk, &mut ws);
        }
        assert_eq!(
            xxh3_hex(&chk),
            orig_digest,
            "{case_id} {arm_name} 1t mismatch"
        );
    }
    chk.fill(0);
    pool8.install(|| {
        chk.par_chunks_mut(w * 6 * strip_rows)
            .enumerate()
            .for_each(|(idx, chunk)| {
                TLS_WSC.with(|cell| {
                    let mut ws = cell.borrow_mut();
                    dec_one(&pkts[idx], chunk.len() / (w * 6), chunk, &mut ws);
                });
            });
    });
    assert_eq!(
        xxh3_hex(&chk),
        orig_digest,
        "{case_id} {arm_name} 8t mismatch"
    );

    let p1 = Arc::clone(&pkts);
    let mut b1 = vec![0u8; len];
    let mut ws1 = WsC::new();
    let ms_1t = bench_ms(
        &format!("c/{case_id}/{arm_name}/1t"),
        npix,
        rounds,
        move || {
            for (idx, chunk) in b1.chunks_mut(w * 6 * strip_rows).enumerate() {
                dec_one(&p1[idx], chunk.len() / (w * 6), chunk, &mut ws1);
            }
            u64::from(b1[0] ^ b1[len - 1])
        },
    );

    let p8 = Arc::clone(&pkts);
    let mut b8 = vec![0u8; len];
    let pool_ref = Arc::clone(pool8);
    let ms_8t = bench_ms(
        &format!("c/{case_id}/{arm_name}/8t"),
        npix,
        rounds,
        move || {
            pool_ref.install(|| {
                b8.par_chunks_mut(w * 6 * strip_rows)
                    .enumerate()
                    .for_each(|(idx, chunk)| {
                        TLS_WSC.with(|cell| {
                            let mut ws = cell.borrow_mut();
                            dec_one(&p8[idx], chunk.len() / (w * 6), chunk, &mut ws);
                        });
                    });
            });
            u64::from(b8[0] ^ b8[len - 1])
        },
    );

    Ok(PhaseCArmRow {
        arm: arm_name.into(),
        family: "fast-lz-safe".into(),
        wire_bytes,
        bpp: (wire_bytes as f64 * 8.0) / (npix as f64),
        encode_ms,
        ms_1t,
        ms_8t,
        mp_s_1t: mp / (ms_1t / 1e3),
        mp_s_8t: mp / (ms_8t / 1e3),
        pixel_digest: orig_digest.into(),
    })
}

// ============================================================================
// Deterministic RGB16 Witness Builders
// ============================================================================

/// Smooth 16-bit photo: spatial 3x3 smoothing of 8-bit source into 16-bit precision
/// plus subtle ±3 LSB deterministic sensor dither (models clean 12–16 bit RAW/ProPhoto).
fn make_rgb16_smooth(rgb8: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb8.len() * 2);
    let mut st = 0x517c_c1b7_2722_0a95u64;
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            for c in 0..3 {
                let c0 = u32::from(rgb8[(y * w + x) * 3 + c]);
                let cl = u32::from(rgb8[(y * w + xm) * 3 + c]);
                let cr = u32::from(rgb8[(y * w + xp) * 3 + c]);
                let cu = u32::from(rgb8[(ym * w + x) * 3 + c]);
                let cd = u32::from(rgb8[(yp * w + x) * 3 + c]);
                let smooth = (c0 * 4 + cl + cr + cu + cd) * 32; // range 0..=65280
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = ((st >> 61) as i32) - 3; // -3..=+4
                let val = (smooth as i32 + noise).clamp(0, 65535) as u16;
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    out
}

/// High-noise-floor 16-bit photo (matches our PR #20 lossless NEON benchmark witness).
fn make_rgb16_noisy(rgb8: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb8.len() * 2);
    for (idx, &v) in rgb8.iter().enumerate() {
        let lo = v
            .wrapping_mul(37)
            .wrapping_add((idx as u8).wrapping_mul(13));
        let s = (u16::from(v) << 8) | u16::from(lo);
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Exact 8-to-16 bit promoted graphics/UI (`v * 257`).
fn make_rgb16_promoted(rgb8: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb8.len() * 2);
    for &v in rgb8 {
        let s = u16::from(v) * 257;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn run_phase_c(witness_root: &Path, out_json: &Path) -> Result<(), BoxErr> {
    let pool8 = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(8).build()?);

    // 1. RGB8 cases (48 MP 4000px pool + 512px suite)
    let rgb8_names = [
        "photo-4000",
        "map-4000",
        "screen-4000",
        "indexed-4000",
        "photo-512",
        "map-512",
        "screen-512",
        "indexed-512",
    ];
    let mut rgb8_rows = Vec::new();
    for &cname in &rgb8_names {
        let (w, h, rgb) = read_witness(&witness_root.join(cname))?;
        let orig_digest = xxh3_hex(&rgb);
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U8);
        let stride = w * 3;
        let rounds = if w >= 4000 { 12 } else { 16 };
        let case_id = format!("{cname}-rgb8");
        let mut arms = Vec::new();

        // Production IMI V4 lossless modes
        arms.push(bench_imij_arm(
            &case_id,
            "v4-rans-v1-e5",
            &rgb,
            &info,
            stride,
            ImiEncoderConfig::lossless()
                .with_effort(5.0)
                .tune_lossless(|t| {
                    t.allow_rans_v2 = false;
                    t.allow_zstd_groups = false;
                }),
            rounds,
            &orig_digest,
        )?);
        arms.push(bench_imij_arm(
            &case_id,
            "v4-rans-v2-e5",
            &rgb,
            &info,
            stride,
            ImiEncoderConfig::lossless()
                .with_effort(5.0)
                .tune_lossless(|t| {
                    t.allow_rans_v2 = true;
                    t.allow_zstd_groups = false;
                }),
            rounds,
            &orig_digest,
        )?);
        arms.push(bench_imij_arm(
            &case_id,
            "v4-zstd-e1",
            &rgb,
            &info,
            stride,
            ImiEncoderConfig::lossless()
                .with_effort(1.0)
                .tune_lossless(|t| {
                    t.allow_rans_v2 = false;
                    t.allow_zstd_groups = true;
                }),
            rounds,
            &orig_digest,
        )?);
        arms.push(bench_imij_arm(
            &case_id,
            "v4-default-e1",
            &rgb,
            &info,
            stride,
            ImiEncoderConfig::lossless().with_effort(1.0),
            rounds,
            &orig_digest,
        )?);
        arms.push(bench_imij_arm(
            &case_id,
            "v4-default-e5",
            &rgb,
            &info,
            stride,
            ImiEncoderConfig::lossless().with_effort(5.0),
            rounds,
            &orig_digest,
        )?);
        arms.push(bench_imij_arm(
            &case_id,
            "v4-default-e9",
            &rgb,
            &info,
            stride,
            ImiEncoderConfig::lossless().with_effort(9.0),
            rounds,
            &orig_digest,
        )?);

        // Candidate pure-safe fast-LZ tiers (128-row Planar Green Delta)
        for &(aname, kind) in &[
            (
                "tier-safe-minlz-adapt",
                FastTierKind::SafeMinlzAdapt(minlz::Level::SmallestSimd),
            ),
            (
                "tier-safe-minlz-ultra",
                FastTierKind::SafeMinlzAdapt(minlz::Level::UltraSimd),
            ),
            (
                "tier-ref-heavy-6",
                FastTierKind::RefCodec(reference_codec::CompressionMode::HeavyOptimal),
            ),
            (
                "tier-ref-light-5",
                FastTierKind::RefCodec(reference_codec::CompressionMode::LightOptimal),
            ),
            (
                "tier-ref-entropy-13",
                FastTierKind::RefCodec(reference_codec::CompressionMode::EntropyOptimal),
            ),
        ] {
            arms.push(bench_fast_tier_rgb8(
                &case_id,
                aname,
                &rgb,
                w,
                h,
                128,
                kind,
                rounds,
                &orig_digest,
                &pool8,
            )?);
        }

        eprintln!("=== PHASE C RGB8: {case_id} ({w}x{h}) ===");
        for a in &arms {
            eprintln!(
                "  {:24} [{:12}] | {:10} B ({:5.2} bpp) | enc {:6.0}ms | 1t {:7.1} MP/s | 8t {:7.1} MP/s",
                a.arm, a.family, a.wire_bytes, a.bpp, a.encode_ms, a.mp_s_1t, a.mp_s_8t
            );
        }
        rgb8_rows.push(PhaseCCaseRow {
            id: case_id,
            bit_depth: 8,
            width: w,
            height: h,
            arms,
        });
    }

    // 2. RGB16 cases (smooth 16-bit photo, noisy 16-bit photo, promoted 16-bit screen, small 512px)
    let (w2, h2, p2000) = read_witness(&witness_root.join("photo-2000"))?;
    let (ws, hs, s2000) = read_witness(&witness_root.join("screen-2000"))?;
    let (w5, h5, p512) = read_witness(&witness_root.join("photo-512"))?;

    let rgb16_specs: Vec<(&str, usize, usize, Vec<u8>)> = vec![
        (
            "photo-2000-rgb16-smooth",
            w2,
            h2,
            make_rgb16_smooth(&p2000, w2, h2),
        ),
        ("photo-2000-rgb16-noisy", w2, h2, make_rgb16_noisy(&p2000)),
        (
            "screen-2000-rgb16-promo",
            ws,
            hs,
            make_rgb16_promoted(&s2000),
        ),
        (
            "photo-512-rgb16-smooth",
            w5,
            h5,
            make_rgb16_smooth(&p512, w5, h5),
        ),
    ];

    let mut rgb16_rows = Vec::new();
    for (cid, w, h, rgb16) in rgb16_specs {
        let orig_digest = xxh3_hex(&rgb16);
        let info = ImageInfo::new(w as u32, h as u32, Channels::Rgb, SampleType::U16);
        let stride = w * 6;
        let rounds = if w >= 2000 { 12 } else { 16 };
        let mut arms = Vec::new();

        arms.push(bench_imij_arm(
            cid,
            "v4-rans-v1-e5",
            &rgb16,
            &info,
            stride,
            ImiEncoderConfig::lossless()
                .with_effort(5.0)
                .tune_lossless(|t| {
                    t.allow_rans_v2 = false;
                    t.allow_zstd_groups = false;
                }),
            rounds,
            &orig_digest,
        )?);
        arms.push(bench_imij_arm(
            cid,
            "v4-default-e1",
            &rgb16,
            &info,
            stride,
            ImiEncoderConfig::lossless().with_effort(1.0),
            rounds,
            &orig_digest,
        )?);
        arms.push(bench_imij_arm(
            cid,
            "v4-default-e5",
            &rgb16,
            &info,
            stride,
            ImiEncoderConfig::lossless().with_effort(5.0),
            rounds,
            &orig_digest,
        )?);

        for &(aname, kind) in &[
            (
                "tier16-safe-minlz-adapt",
                FastTierKind::SafeMinlzAdapt(minlz::Level::SmallestSimd),
            ),
            (
                "tier16-safe-minlz-ultra",
                FastTierKind::SafeMinlzAdapt(minlz::Level::UltraSimd),
            ),
            (
                "tier16-ref-heavy-6",
                FastTierKind::RefCodec(reference_codec::CompressionMode::HeavyOptimal),
            ),
            ("tier16-zenzstd-3", FastTierKind::ZenZstd(3)),
        ] {
            arms.push(bench_fast_tier_rgb16(
                cid,
                aname,
                &rgb16,
                w,
                h,
                128,
                kind,
                rounds,
                &orig_digest,
                &pool8,
            )?);
        }

        eprintln!("=== PHASE C RGB16: {cid} ({w}x{h}) ===");
        for a in &arms {
            eprintln!(
                "  {:24} [{:12}] | {:10} B ({:5.2} bpp) | enc {:6.0}ms | 1t {:7.1} MP/s | 8t {:7.1} MP/s",
                a.arm, a.family, a.wire_bytes, a.bpp, a.encode_ms, a.mp_s_1t, a.mp_s_8t
            );
        }
        rgb16_rows.push(PhaseCCaseRow {
            id: cid.into(),
            bit_depth: 16,
            width: w,
            height: h,
            arms,
        });
    }

    let rep = PhaseCReport {
        rgb8: rgb8_rows,
        rgb16: rgb16_rows,
    };
    if let Some(p) = out_json.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_json, serde_json::to_string_pretty(&rep)?)?;
    eprintln!("Wrote Phase C report to {}", out_json.display());
    Ok(())
}
